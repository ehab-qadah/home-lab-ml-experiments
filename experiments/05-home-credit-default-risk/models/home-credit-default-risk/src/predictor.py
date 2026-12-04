"""KServe custom predictor, Open Inference Protocol (V2) — one container, two tasks.

The bundle declares its own task, so serving is a dispatch rather than a second deployment:

* `task = "binary"`        calibrated PD + accept/reject at a cost-derived threshold (+ SHAP)
* `task = "segmentation"`  discovered segment + documented risk index + drivers + atypical flag

Why custom instead of a built-in runtime: the fitted transform must be byte-identical to
training, and the response has to carry more than a class label — a PD or a segment plus a risk
band. `mlserver`/`kserve-sklearnserver` would push the decision rule into a second place to drift.

Endpoints
---------
GET  /v2/health/{live,ready}
GET  /v2/models/{name}
POST /v2/models/{name}/infer      V2, one JSON object per row, datatype BYTES
POST /predict                     convenience: {"instances":[{...}]}
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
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

# Application-time fields only. Everything else in the 177-column frame is bureau/behavioural
# history that exists only after a credit pull, so it is legitimately absent at scoring time.
CORE_FEATURES = (
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_FAM_MEMBERS", "CNT_CHILDREN",
    "CODE_GENDER", "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
)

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

    STATE.clear()
    STATE.update(joblib.load(bundle_path))
    STATE["task"] = STATE.get("task", "binary")
    STATE["features"] = list(STATE.get("input_features") or STATE.get("features") or [])
    STATE["raw_features"] = list(STATE.get("raw_features") or STATE["features"])
    log.info("loaded: task=%s dataset=%s inputs=%d",
             STATE["task"], STATE.get("dataset"), len(STATE["raw_features"]))


# --------------------------------------------------------------------------- binary
def _shap_reasons(frame: pd.DataFrame):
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
        return [[{"feature": names[i], "shap": round(float(row[i]), 5)}
                 for i in row.argsort()[-5:][::-1]] for row in values]
    except Exception as exc:  # noqa: BLE001 — explanations are optional, decisions are not
        log.warning("reason codes unavailable: %s", exc)
        return None


def _predict_binary(rows: list[dict]) -> list[dict]:
    # A 177-column bureau model cannot demand every column from a caller: most of them
    # (bureau_*, previous_application aggregates, installments history) only exist after a
    # credit pull, so a form can never fill them. Require the fields an application genuinely
    # carries, and leave the rest unknown — LightGBM routes NaN down its default branch, which
    # is exactly what "we have not pulled bureau data for this applicant" means.
    core = [f for f in CORE_FEATURES if f in STATE["features"]]
    missing = sorted({f for row in rows for f in core if f not in row})
    if missing:
        raise HTTPException(status_code=400, detail=f"missing required feature(s): {missing}")

    frame = pd.DataFrame([{c: row.get(c) for c in STATE["features"]} for row in rows])
    frame = frame.apply(pd.to_numeric, errors="coerce")
    pd_values = STATE["model"].predict_proba(frame)[:, 1]
    threshold = float(STATE["threshold"])
    reasons = _shap_reasons(frame) if EXPLAIN and len(frame) <= MAX_EXPLAIN_ROWS else None

    out = []
    for i, p in enumerate(pd_values):
        item = {"pd": float(p), "decision": "reject" if p >= threshold else "accept",
                "threshold": threshold}
        if reasons is not None:
            item["reasons"] = reasons[i]
        out.append(item)
    return out


# --------------------------------------------------------------------------- segmentation
def _predict_segment(rows: list[dict]) -> list[dict]:
    raw_features = STATE["raw_features"]
    missing = sorted({f for row in rows for f in raw_features if f not in row})
    if missing:
        raise HTTPException(status_code=400, detail=f"missing required feature(s): {missing}")

    from . import segment as seg

    raw = pd.DataFrame([{c: row[c] for c in raw_features} for row in rows])
    return seg.score_rows(STATE, raw)


def _dispatch(rows: list[dict]) -> list[dict]:
    if STATE.get("task") == "segmentation":
        return _predict_segment(rows)
    return _predict_binary(rows)


# --------------------------------------------------------------------------- app
app = FastAPI(title="borrower-risk-predictor", version="2.0")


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
        "platform": f"sklearn-{STATE.get('task', 'binary')}",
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
    preds = _dispatch(rows)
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
    return {"predictions": _dispatch(rows), "task": STATE.get("task"),
            "model": STATE.get("dataset")}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
