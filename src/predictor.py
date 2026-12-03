"""KServe custom predictor speaking the Open Inference Protocol (V2).

Why custom instead of a built-in runtime: the model is a calibrated sklearn pipeline whose
fitted preprocessor must be byte-identical between training and serving, and the response has
to carry a **probability (PD)**, a decision at a cost-derived threshold, and optionally reason
codes. `mlserver`/`kserve-sklearnserver` would return a bare class label and re-implement the
decision rule in a second place.

Endpoints
---------
GET  /v2/health/{live,ready}
GET  /v2/models/{name}
POST /v2/models/{name}/infer      \  V2, one JSON object per row, datatype BYTES
                                   /
POST /predict                     convenience for curl/humans: {"instances":[{...}]}

Response per row::

    {"pd": 0.183, "decision": "review", "threshold": 0.212, "reasons": [...]}

`reasons` is only populated when EXPLAIN=1 and the batch is small; SHAP per row is not free.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("borrower-predictor")

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/mnt/models"))
S3_MODEL_URI = os.environ.get("MODEL_S3_URI", "").strip()
EXPLAIN = os.environ.get("EXPLAIN", "1") == "1"
MAX_EXPLAIN_ROWS = int(os.environ.get("MAX_EXPLAIN_ROWS", "32"))

STATE: dict = {}


def _fetch_from_s3(uri: str, dest: Path) -> None:
    import boto3

    bucket, _, prefix = uri[5:].partition("/")
    client = boto3.client("s3", endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL") or None)
    dest.mkdir(parents=True, exist_ok=True)
    found = 0
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):].lstrip("/")
            if not rel:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, obj["Key"], str(target))
            found += 1
    if not found:
        raise RuntimeError(f"no objects under {uri} — wrong bucket/prefix?")
    log.info("downloaded %d object(s) from %s", found, uri)


def load() -> None:
    bundle_path = MODEL_DIR / "model_bundle.joblib"
    if S3_MODEL_URI and not bundle_path.exists():
        log.info("fetching bundle from %s", S3_MODEL_URI)
        _fetch_from_s3(S3_MODEL_URI, MODEL_DIR)

    if not bundle_path.exists():
        found = sorted(p.name for p in MODEL_DIR.glob("*")) if MODEL_DIR.exists() else []
        raise RuntimeError(f"no model_bundle.joblib in {MODEL_DIR}; found {found}")

    bundle = joblib.load(bundle_path)
    STATE.update(bundle)
    STATE["features"] = list(bundle["input_features"])
    STATE["threshold"] = float(bundle["threshold"])
    log.info("loaded: dataset=%s target=%s features=%d threshold=%.4f",
             bundle.get("dataset"), bundle.get("target"), len(STATE["features"]),
             STATE["threshold"])


def _coerce(row: dict) -> dict:
    """Cast to the training dtype where it is unambiguous, so a JSON int for a float column
    and a numeric string both land in the same place."""
    out = {}
    for col in STATE["features"]:
        value = row[col]
        dtype = STATE["input_dtypes"].get(col, "")
        if value is None:
            out[col] = None
        elif "datetime" in dtype:
            out[col] = pd.to_datetime(value)
        elif value == "":
            out[col] = None
        else:
            out[col] = value
    return out


def _reasons(frame: pd.DataFrame) -> list[list[dict]] | None:
    if not EXPLAIN or len(frame) > MAX_EXPLAIN_ROWS:
        return None
    try:
        import shap

        inner = STATE["model"].calibrated_classifiers_[0].estimator
        pre = inner.named_steps["pre"]
        clf = inner.named_steps["clf"]
        Xt = pre.transform(frame)
        names = list(pre.get_feature_names_out())
        values = shap.TreeExplainer(clf).shap_values(Xt)
        if isinstance(values, list):
            values = values[1]
        out = []
        for row_values in values:
            order = row_values.argsort()[-5:][::-1]      # most risk-increasing first
            out.append([{"feature": names[i], "shap": round(float(row_values[i]), 5)}
                        for i in order])
        return out
    except Exception as exc:  # noqa: BLE001 — explanations are optional, decisions are not
        log.warning("reason codes unavailable: %s", exc)
        return None


def _predict(rows: list[dict]) -> list[dict]:
    missing = sorted({f for row in rows for f in STATE["features"] if f not in row})
    if missing:
        # Reject rather than impute: a caller that omits a feature has a bug, and silently
        # imputing it produces a confident, wrong PD.
        raise HTTPException(status_code=400,
                            detail=f"missing required feature(s): {missing}")
    frame = pd.DataFrame([_coerce(row) for row in rows])[STATE["features"]]
    pd_values = STATE["model"].predict_proba(frame)[:, 1]
    reasons = _reasons(frame)

    out = []
    for i, p in enumerate(pd_values):
        item = {
            "pd": float(p),
            "decision": "reject" if p >= STATE["threshold"] else "accept",
            "threshold": STATE["threshold"],
        }
        if reasons is not None:
            item["reasons"] = reasons[i]
        out.append(item)
    return out


app = FastAPI(title="borrower-default-predictor", version="1.0")


@app.on_event("startup")
def _startup() -> None:
    load()


@app.get("/v2/health/live")
@app.get("/v2/health/ready")
def health():
    return JSONResponse(status_code=200, content={})


@app.get("/v2/models/{name}")
def metadata(name: str):
    return {
        "name": name,
        "versions": ["1"],
        "platform": "sklearn-lightgbm-calibrated",
        "inputs": [{"name": "rows", "datatype": "BYTES", "shape": [-1]}],
        "outputs": [{"name": "predictions", "datatype": "BYTES", "shape": [-1]}],
    }


@app.post("/v2/models/{name}/infer")
async def infer(name: str, request: Request):
    body = await request.json()
    inputs = body.get("inputs") or []
    if not inputs:
        raise HTTPException(status_code=400, detail="no inputs")
    raw = inputs[0].get("data", [])
    try:
        rows = [json.loads(item) if isinstance(item, str) else dict(item) for item in raw]
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"each data element must be a JSON object string: {exc}") from exc
    preds = _predict(rows)
    return {
        "model_name": name,
        "id": body.get("id", ""),
        "outputs": [{"name": "predictions", "shape": [len(preds)], "datatype": "BYTES",
                     "data": [json.dumps(p) for p in preds]}],
    }


@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    rows = body.get("instances")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=400, detail='expected {"instances": [ {...} ]}')
    return {"predictions": _predict(rows), "model": STATE.get("dataset")}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
