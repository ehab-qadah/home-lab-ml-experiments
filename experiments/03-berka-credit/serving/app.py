"""One V2 serving implementation for the three Berka models.

    MODEL_SLUG=pd-loan BUNDLE=/mnt/models/bundle.joblib python -m serving.app

Why one app and three services instead of three apps: the inference contract must be identical
across models (same V2 envelope, same 400-on-missing behaviour, one `score_rows`), and three
copies of that logic is three places for it to drift. The *models* are still separate
InferenceServices with separate artifacts — only the request handling is shared.

Tasks:
  forecast        -> {income:[3], spending:[3], surplus:[3], caveat}
  classification  -> {pd, decision, threshold, reasons}
  score           -> {score (1..1000), band, pd, caveat}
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
log = logging.getLogger("berka-serving")

MODEL_SLUG = os.environ.get("MODEL_SLUG", "pd-loan")
BUNDLE = Path(os.environ.get("BUNDLE", "/mnt/models/bundle.joblib"))
STATE: dict = {}

FORECAST_REQUIRED = ["income_lag1", "spending_lag1", "surplus_lag1", "n_income", "n_spend"]


def load() -> None:
    if not BUNDLE.exists():
        raise RuntimeError(f"no bundle at {BUNDLE}")
    STATE.clear()
    STATE["bundle"] = joblib.load(BUNDLE)
    STATE["slug"] = MODEL_SLUG
    log.info("loaded %s (%s)", MODEL_SLUG, type(STATE["bundle"]).__name__)


def _rows(rows: list[dict], required: list[str]) -> pd.DataFrame:
    missing = sorted({c for row in rows for c in required if c not in row})
    if missing:
        raise HTTPException(status_code=400, detail=f"missing required feature(s): {missing}")
    return pd.DataFrame([{c: row[c] for c in required} for row in rows])


def score_rows(rows: list[dict]) -> list[dict]:
    """The one implementation used by the endpoint and by src/verify.py."""
    b = STATE["bundle"]

    if b.get("forecast") == "multioutput":
        feats = b["features"]
        frame = _rows(rows, feats)
        out = []
        for metric in b["metrics_named"]:
            model = b["models"][metric]
            p = model.predict(frame[feats])
            out.append((metric, p))
        preds = []
        for i in range(len(frame)):
            item = {metric: [round(float(p[i][h]), 2) for h in range(3)] for metric, p in out}
            item["caveat"] = b["caveat"]
            preds.append(item)
        return preds

    if b.get("scorer") == "pdo":
        pd_bundle = b["pd_bundle"]
        frame = _rows(rows, pd_bundle["features"])
        p = pd_bundle["model"].predict_proba(frame)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        raw = b["offset"] + b["factor"] * np.log((1 - p) / p)
        scores = np.clip(raw, 1, 1000)
        cuts = b["band_cuts"]
        out = []
        for s, pi in zip(scores, p):
            band = "A" if s >= cuts["A_min"] else ("B" if s >= cuts["B_min"]
                                                   else ("C" if s >= cuts["C_min"] else "D"))
            out.append({"score": int(round(float(s))), "band": band, "pd": round(float(pi), 4),
                        "caveat": b["caveat"]})
        return out

    # classification
    feats = b["features"]
    frame = _rows(rows, feats)
    p = b["model"].predict_proba(frame)[:, 1]
    thr = float(b["threshold"])
    out = []
    for i, pr in enumerate(p):
        item = {"pd": round(float(pr), 4), "decision": "reject" if pr >= thr else "accept",
                "threshold": round(thr, 4), "caveat": b.get("caveat", "")}
        try:
            import shap

            inner = b["model"].calibrated_classifiers_[0].estimator
            Xt = inner.named_steps["pre"].transform(frame.iloc[[i]])
            sv = shap.TreeExplainer(inner.named_steps["clf"]).shap_values(Xt)
            if isinstance(sv, list):
                sv = sv[1]
            names = list(inner.named_steps["pre"].get_feature_names_out())
            row = sv[0]
            order = np.argsort(-np.abs(row))[:3]
            item["reasons"] = [{"feature": names[j], "shap": round(float(row[j]), 4)}
                               for j in order]
        except Exception:  # noqa: BLE001 — reasons are optional, the score is not
            pass
        out.append(item)
    return out


app = FastAPI(title=f"berka-{MODEL_SLUG}", version="1.0")


@app.on_event("startup")
def _startup() -> None:
    load()


@app.get("/v2/health/live")
@app.get("/v2/health/ready")
def health():
    return JSONResponse(status_code=200, content={})


@app.get("/v2/models/{name}")
def metadata(name: str):
    return {"name": name, "versions": ["1"], "platform": f"berka-{MODEL_SLUG}",
            "inputs": [{"name": "rows", "datatype": "BYTES", "shape": [-1]}],
            "outputs": [{"name": "predictions", "datatype": "BYTES", "shape": [-1]}]}


@app.post("/v2/models/{name}/infer")
async def infer(name: str, request: Request):
    body = await request.json()
    inputs = body.get("inputs") or []
    if not inputs:
        raise HTTPException(status_code=400, detail="no inputs")
    raw = inputs[0].get("data", [])
    try:
        rows = [json.loads(item) if isinstance(item, str) else dict(item) for item in raw]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400,
                            detail=f"each data element must be a JSON object string: {exc}") from exc
    preds = score_rows(rows)
    return {"model_name": name, "id": body.get("id", ""),
            "outputs": [{"name": "predictions", "shape": [len(preds)], "datatype": "BYTES",
                         "data": [json.dumps(p) for p in preds]}]}


@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    rows = body.get("instances")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=400, detail='expected {"instances": [ {...} ]}')
    return {"predictions": score_rows(rows), "model": MODEL_SLUG}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
