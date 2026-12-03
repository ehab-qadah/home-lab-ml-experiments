"""Transactions-fraud UI — one page, five models, one form that switches between them.

The form posts to `/api/predict`, which forwards to the **live KServe endpoint** for the selected
model (never a bundled copy), so the page cannot drift from what is deployed.

    GET  /                page
    GET  /api/models      model metadata (input spec, metrics, caveat)
    POST /api/predict     {model, features} -> the model's own output shape
    GET  /healthz         liveness, no upstream call

Env only: PREDICTOR_BASE, MLFLOW_URI.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import pages

DATA = Path(__file__).resolve().parent / "data"
PREDICTOR_BASE = os.environ.get("PREDICTOR_BASE", "http://192.168.10.121").rstrip("/")
MLFLOW_URI = os.environ.get("MLFLOW_URI", "https://mlflow.shuqba.co")
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_ID", "0")

MODELS = json.loads((DATA / "models.json").read_text())
DATASET = json.loads((DATA / "dataset.json").read_text())
KUBEFLOW = json.loads((DATA / "kubeflow.json").read_text()) if (DATA / "kubeflow.json").exists() else {}

app = FastAPI(title="transactions-fraud UI", docs_url=None, redoc_url=None)


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "models": list(MODELS)}


@app.get("/api/models")
def api_models() -> JSONResponse:
    return JSONResponse({k: {"task": v["task"], "inputs": v["inputs"], "metrics": v["metrics"],
                            "caveat": v["caveat"]} for k, v in MODELS.items()})


@app.post("/api/predict")
async def predict(request: Request) -> JSONResponse:
    body = await request.json()
    slug = body.get("model")
    if slug not in MODELS:
        raise HTTPException(400, f"unknown model '{slug}'; known: {sorted(MODELS)}")
    feats = body.get("features") or {}
    record = {}
    for item in MODELS[slug]["inputs"]:
        v = feats.get(item["name"], item["value"])
        if item["type"] == "number":
            try:
                record[item["name"]] = float(v)
            except (TypeError, ValueError):
                raise HTTPException(400, f"feature '{item['name']}' must be numeric") from None
        else:
            record[item["name"]] = str(v)

    payload = {"inputs": [{"name": "rows", "shape": [1, 1], "datatype": "BYTES",
                           "data": [json.dumps(record)]}]}
    host = f"{slug}-ml-serving.kserve.shuqba.co"
    req = urllib.request.Request(
        f"{PREDICTOR_BASE}/v2/models/{slug}/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Host": host, "User-Agent": "curl/8.5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise HTTPException(502, f"predictor {exc.code}: {exc.read().decode()[:300]}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"predictor unreachable: {exc}") from exc

    data = out.get("outputs", [{}])[0].get("data", [])
    pred = json.loads(data[0]) if data else {}
    return JSONResponse({"model": slug, "prediction": pred, "endpoint": host})


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return pages.render(models=MODELS, dataset=DATASET, kubeflow=KUBEFLOW,
                        mlflow=MLFLOW_URI, exp_id=MLFLOW_EXPERIMENT)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
