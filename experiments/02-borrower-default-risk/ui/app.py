"""Borrower risk UI — one page that both scores a borrower and documents the project.

Why this exists at all: the model was trained and deployed, but "what does it say, how was it
built, and what does it *not* claim" lived in three markdown files. This serves all three from
the same page, and the predict form calls the **live KServe endpoint** — not a copy of the
bundle — so the demo cannot drift from what is deployed.

    GET  /                 the page (predict form + visual documentation)
    GET  /api/sample       a random real borrower from the cleaned dataset (no Customer_ID)
    POST /api/predict      {Age, Annual_Income, Spending_Score, Purchase_Frequency,
                            Transaction_Amount} -> forwarded to KServe V2 /infer
    GET  /api/meta         run id, dataset, endpoint, segment table (JSON)
    GET  /healthz          liveness, no upstream call

Config is env-only, no secrets:
    PREDICTOR_BASE=http://192.168.10.121
    PREDICTOR_HOST=<service>-<namespace>.kserve.shuqba.co
    MLFLOW_RUN_ID=...
    MLFLOW_URI=https://mlflow.shuqba.co
"""
from __future__ import annotations

import json
import logging
import os
import random
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import pages

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("borrower-ui")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

PREDICTOR_BASE = os.environ.get("PREDICTOR_BASE", "http://192.168.10.121").rstrip("/")
PREDICTOR_HOST = os.environ.get(
    "PREDICTOR_HOST", "borrower-risk-segments-ml-serving.kserve.shuqba.co")
SERVICE = os.environ.get("SERVICE_NAME", "borrower-risk-segments")
MLFLOW_RUN_ID = os.environ.get("MLFLOW_RUN_ID", "3763ea47064b4dc1ba3a956ae0a4f003")
MLFLOW_URI = os.environ.get("MLFLOW_URI", "https://mlflow.shuqba.co")
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "borrower-risk-segmentation")

RAW_FIELDS = ["Age", "Annual_Income", "Spending_Score", "Purchase_Frequency",
              "Transaction_Amount"]


def _load(name: str, default):
    path = DATA / name
    if not path.exists():
        log.warning("missing data file %s — the page will render without it", path)
        return default
    return json.loads(path.read_text())


SUMMARY = _load("summary.json", {})
_CAND = _load("candidates.json", {})
# MLflow stored the sweep as {"candidates": [...], "stability": {...}}; accept either shape.
CANDIDATES = _CAND.get("candidates", []) if isinstance(_CAND, dict) else _CAND
STABILITY = _CAND.get("stability", {}) if isinstance(_CAND, dict) else {}
PROFILE = _load("profile.json", {})
MANIFEST = _load("manifest.json", {})
SAMPLES = _load("samples.json", {"rows": []})


class Borrower(BaseModel):
    Age: float = Field(gt=0, le=120)
    Annual_Income: float = Field(ge=0)
    Spending_Score: float = Field(ge=0, le=100)
    Purchase_Frequency: float = Field(ge=0)
    Transaction_Amount: float = Field(ge=0)


app = FastAPI(title="borrower-risk-ui", version="1.0")
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    return {
        "service": SERVICE,
        "predictor": f"{PREDICTOR_BASE}/v2/models/{SERVICE}/infer",
        "predictor_host": PREDICTOR_HOST,
        "mlflow_run_id": MLFLOW_RUN_ID,
        "mlflow_url": f"{MLFLOW_URI}/#/experiments/{MLFLOW_EXPERIMENT}/runs/{MLFLOW_RUN_ID}",
        "model": SUMMARY.get("model"),
        "k": SUMMARY.get("k"),
        "silhouette": SUMMARY.get("silhouette"),
        "stability": SUMMARY.get("stability"),
        "dataset": MANIFEST.get("dataset", "customer-transactions"),
        "n_borrowers": SUMMARY.get("n_borrowers"),
        "segments": SUMMARY.get("segments", []),
        "caveat": SUMMARY.get("caveat"),
    }


@app.get("/api/sample")
def sample():
    rows = SAMPLES.get("rows") or []
    if not rows:
        raise HTTPException(status_code=503, detail="no sample rows baked into the image")
    return {"row": random.choice(rows), "n_available": len(rows)}


@app.post("/api/predict")
def predict(body: Borrower):
    record = body.model_dump()
    payload = {
        "inputs": [{
            "name": "rows",
            "shape": [1, 1],
            "datatype": "BYTES",
            "data": [json.dumps(record)],
        }]
    }
    url = f"{PREDICTOR_BASE}/v2/models/{SERVICE}/infer"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "curl/8.5.0",
            # Routes through Envoy Gateway without needing MagicDNS from inside this pod.
            "Host": PREDICTOR_HOST,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:400]
        log.warning("predictor answered %s: %s", exc.code, detail)
        # Upstream rejected the row (e.g. missing feature): surface its reason, not a 500.
        raise HTTPException(status_code=exc.code, detail=detail) from exc
    except Exception as exc:  # noqa: BLE001 — network/timeout
        log.warning("predictor unreachable: %s", exc)
        raise HTTPException(status_code=502,
                            detail=f"predictor unreachable: {type(exc).__name__}: {exc}") from exc

    pred = json.loads(out["outputs"][0]["data"][0])
    pred["input"] = record
    return pred


@app.get("/", response_class=HTMLResponse)
def index():
    # HTMLResponse, not a bare str: a plain str return is JSON-encoded by FastAPI, so the page
    # arrives as a quoted string in application/json and the browser shows raw markup.
    return HTMLResponse(pages.render(
        summary=SUMMARY,
        candidates=CANDIDATES,
        profile=PROFILE,
        manifest=MANIFEST,
        fields=RAW_FIELDS,
        meta=meta(),
    ))


@app.get("/favicon.ico")
def favicon():
    path = HERE / "static" / "favicon.svg"
    if path.exists():
        return FileResponse(path, media_type="image/svg+xml")
    return JSONResponse(status_code=204, content=None)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
