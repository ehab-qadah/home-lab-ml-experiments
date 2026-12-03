"""Berka credit UI — one page, three models, tailnet only.

Scoring uses a real `account_id`: features are rebuilt from the same parquet the training run
used, so the form cannot send a made-up row that the model has never plausibly seen. The page
calls the **live KServe endpoints**, never a local copy of a model.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CLEAN = EXP / "datasets/berka/clean"

PREDICTOR_BASE = os.environ.get("PREDICTOR_BASE", "http://192.168.10.121").rstrip("/")
SUFFIX = os.environ.get("PREDICTOR_SUFFIX", "-ml-serving.kserve.shuqba.co")
MLFLOW = os.environ.get("MLFLOW_URI", "https://mlflow.shuqba.co")

MODELS = json.loads((HERE / "data/models.json").read_text())
DATASET = json.loads((HERE / "data/dataset.json").read_text())

# CSV snapshots, not parquet: the serving image carries pandas but deliberately not pyarrow, and
# the UI must not need a different image from the one that serves the models.
# Regenerate with `python packaging/export_ui_data.py` after any data_prep run.
panel = pd.read_csv(HERE / "data/panel_tail.csv")
loans = pd.read_csv(HERE / "data/loans_last.csv")

LAST = panel.sort_values(["account_id", "month"]).groupby("account_id").tail(1).set_index("account_id")
ACCOUNTS = sorted(int(a) for a in LAST.index.unique()[:2000])


class Query(BaseModel):
    model: str
    account_id: int = Field(gt=0)
    amount: float = Field(default=100000, gt=0)
    duration: int = Field(default=24, gt=0)
    payments: float = Field(default=4000, gt=0)


app = FastAPI(title="berka-credit-ui", version="1.0")
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


@app.get("/healthz")
def healthz():
    return {"ok": True}


def _forecast_row(acct: int) -> dict:
    if acct not in LAST.index:
        raise HTTPException(404, f"account {acct} not in the panel")
    row = LAST.loc[acct]
    out = {}
    for f in MODELS["income-forecast"]["features"]:
        v = row.get(f)
        out[f] = float(v) if v is not None and pd.notna(v) else 0.0
    return out


def _loan_row(acct: int, amount: float, duration: int, payments: float) -> dict:
    """Behavioural features from the customer's most recent loan + the *requested* amount.

    Swapping in the requested amount/duration/payments is what makes "probability of default for
    a given loan amount" a real what-if rather than a fixed replay.
    """
    hist = loans[loans["account_id"] == acct]
    if hist.empty:
        hist = loans
    base = hist.sort_values("cutoff").tail(1).iloc[0].to_dict()
    base.update({"amount": amount, "duration": duration, "payments": payments})
    feats = MODELS["pd-loan"]["features"]
    out = {}
    for f in feats:
        v = base.get(f)
        if isinstance(v, (int, float)):
            out[f] = None if v != v else float(v)      # NaN -> null, or the body is invalid JSON
        else:
            out[f] = "NA" if v is None else str(v)
    return out


def _post(model: str, row: dict) -> dict:
    url = f"{PREDICTOR_BASE}/v2/models/{model}/infer"
    payload = {"inputs": [{"name": "rows", "shape": [1, 1], "datatype": "BYTES",
                           "data": [json.dumps(row, default=str)]}]}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "curl/8.5.0",
                                          "Host": f"{model}{SUFFIX}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise HTTPException(exc.code, exc.read().decode()[:400]) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"predictor unreachable: {type(exc).__name__}: {exc}") from exc
    return json.loads(body["outputs"][0]["data"][0])


@app.post("/api/predict")
def predict(q: Query):
    if q.model not in MODELS:
        raise HTTPException(400, f"unknown model {q.model}")
    row = (_forecast_row(q.account_id) if q.model == "income-forecast"
           else _loan_row(q.account_id, q.amount, q.duration, q.payments))
    return {"model": q.model, "prediction": _post(q.model, row)}


@app.get("/", response_class=HTMLResponse)
def index():
    from . import pages
    return HTMLResponse(pages.render(models=MODELS, dataset=DATASET,
                                     n_accounts=len(ACCOUNTS), mlflow=MLFLOW, suffix=SUFFIX))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
