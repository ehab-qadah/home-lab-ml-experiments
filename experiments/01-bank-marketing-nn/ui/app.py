"""Bank-marketing UI — one page that scores a customer and documents the model.

The predict form calls the **live KServe endpoint**, not a local copy of the bundle, so the demo
cannot drift from what is deployed. Everything else on the page is rendered from the MLflow run and
dataset manifest that produced the model.

    GET  /                 page (predict form + visual documentation)
    POST /api/predict      {features:{...}} -> KServe V2 /infer
    GET  /api/meta         run id, dataset, endpoint, metrics (JSON)
    GET  /healthz          liveness, no upstream call

Env only, no secrets:
    PREDICTOR_BASE=http://192.168.10.121
    PREDICTOR_HOST=bank-marketing-ml-serving.kserve.shuqba.co
    SERVICE=bank-marketing
    MLFLOW_URI=https://mlflow.shuqba.co
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import pages

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bank-marketing-ui")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

PREDICTOR_BASE = os.environ.get("PREDICTOR_BASE", "http://192.168.10.121").rstrip("/")
SERVICE = os.environ.get("SERVICE", "bank-marketing")
PREDICTOR_HOST = os.environ.get("PREDICTOR_HOST", f"{SERVICE}-ml-serving.kserve.shuqba.co")
MLFLOW_URI = os.environ.get("MLFLOW_URI", "https://mlflow.shuqba.co")


def _load(name: str) -> dict:
    return json.loads((DATA / name).read_text())


MODEL = _load("model.json")
DATASET = _load("dataset.json")
OPTIONS = _load("options.json")
KUBEFLOW = _load("kubeflow.json") if (DATA / "kubeflow.json").exists() else {}

app = FastAPI(title="bank-marketing UI", docs_url=None, redoc_url=None)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "service": SERVICE}


@app.get("/api/meta")
def meta() -> JSONResponse:
    return JSONResponse({
        "run_id": MODEL["run_id"], "service": SERVICE, "namespace": MODEL["namespace"],
        "dataset": DATASET["key"], "rows": MODEL["rows"], "metrics": MODEL["metrics"],
        "kubeflow": KUBEFLOW, "predictor_host": PREDICTOR_HOST, "mlflow": MLFLOW_URI,
    })


@app.post("/api/predict")
async def predict(request: Request) -> JSONResponse:
    body = await request.json()
    raw = body.get("features") or {}
    record = {}
    for f in MODEL["features"]:
        v = raw.get(f)
        if v is None or v == "":
            raise HTTPException(400, f"missing feature '{f}'")
        record[f] = float(v) if f in MODEL["numeric"] else str(v)

    payload = {"inputs": [{"name": "rows", "shape": [1, 1], "datatype": "BYTES",
                           "data": [json.dumps(record)]}]}
    req = urllib.request.Request(
        f"{PREDICTOR_BASE}/v2/models/{SERVICE}/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Host": PREDICTOR_HOST,
                 "User-Agent": "curl/8.5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:300]
        raise HTTPException(502, f"predictor {exc.code}: {detail}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"predictor unreachable: {exc}") from exc

    preds = out.get("outputs", [{}])[0].get("data", [])
    pred = json.loads(preds[0]) if preds and isinstance(preds[0], str) else (preds[0] if preds else {})
    # the predictor returns {"score", "label", "proba": {"yes": p, "no": 1-p}}
    prob = float((pred.get("proba") or {}).get("yes", pred.get("score", 0.0)))
    return JSONResponse({
        "probability": round(prob, 4),
        "label": pred.get("label"),
        "decision": "call" if prob >= 0.5 else "skip",
        "threshold": 0.5,
        "base_rate": MODEL["base_rate"],
        "echo": {"features": record},
        "predictor_host": PREDICTOR_HOST,
    })


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return pages.render(model=MODEL, dataset=DATASET, options=OPTIONS,
                        kubeflow=KUBEFLOW, mlflow=MLFLOW_URI, host=PREDICTOR_HOST)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
