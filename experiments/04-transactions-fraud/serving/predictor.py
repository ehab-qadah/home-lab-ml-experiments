"""Generic KServe V2 predictor for the five models of this experiment.

One image, five deployments: each `InferenceService` sets `MODEL_SLUG`, loads that model's
`bundle.joblib`, and this module dispatches on the bundle's `kind`. Keeping the dispatch here (rather
than five near-identical apps) means the request contract — and the 400-on-missing-feature behaviour —
cannot drift between models.

Kinds
  torch-mlp        fraud-deep        -> P(fraud) + policy decision at the cost threshold
  policy-bandit    decision-policy   -> action (allow/review/block) + both policies' view
  kmeans           segmentation      -> segment id + label + profile
  composite-index  health-index      -> 0-100 index + band + component scores
  lgbm-forecast    expense-forecast  -> spend for h=1..3 (+ synthetic income/surplus)

Payload: `{"inputs":[{"name":"rows","datatype":"BYTES","shape":[N],"data":["{...}", ...]}]}`
"""
from __future__ import annotations

import json
import os
import pathlib

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

MODEL_DIR = pathlib.Path(os.environ.get("MODEL_DIR", "/models"))
SLUG = os.environ.get("MODEL_SLUG", "fraud-deep")

app = FastAPI(title=f"txf-predictor-{SLUG}", version="1.0")
STATE: dict = {}


def load() -> None:
    path = MODEL_DIR / "bundle.joblib"
    if not path.exists():
        raise SystemExit(f"[predictor] no bundle at {path}")
    STATE["bundle"] = joblib.load(path)
    STATE["kind"] = STATE["bundle"]["kind"]
    print(f"[predictor] {SLUG}: {STATE['kind']} loaded")


def _rows(body: dict) -> list[dict]:
    inputs = body.get("inputs") or []
    if not inputs:
        raise HTTPException(400, "no inputs")
    raw = inputs[0].get("data", [])
    try:
        return [json.loads(x) if isinstance(x, str) else dict(x) for x in raw]
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"each data element must be a JSON object string: {exc}") from exc


def _require(rows: list[dict], feats: list[str]) -> None:
    missing = sorted({f for r in rows for f in feats if f not in r})
    if missing:
        raise HTTPException(400, f"missing required feature(s): {missing}")


def _predict_torch(b: dict, rows: list[dict]) -> list[dict]:
    import torch
    from torch import nn

    num, cat = b["numeric"], b["categorical"]
    _require(rows, num + cat)
    df = pd.DataFrame(rows)
    numf = df[num].apply(pd.to_numeric, errors="coerce")
    numf = numf.fillna(pd.Series(b["scaler"]["median"]))
    numf = (numf - pd.Series(b["scaler"]["mean"])) / pd.Series(b["scaler"]["std"]).replace(0, 1)
    Xn = torch.tensor(numf.to_numpy(np.float32))
    Xc = torch.tensor(np.stack([
        df[c].astype(str).map(b["cat_maps"][c]).fillna(0).astype("int64").to_numpy() for c in cat
    ], axis=1)) if cat else torch.zeros((len(df), 0), dtype=torch.int64)

    hidden, dropout = b["hidden"], b["dropout"]

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(s, min(16, (s + 1) // 2)) for s in b["cat_sizes"].values()])
            prev = len(num) + sum(e.embedding_dim for e in self.embs)
            layers: list[nn.Module] = []
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            layers += [nn.Linear(prev, 1)]
            self.mlp = nn.Sequential(*layers)

        def forward(self, xn, xc):
            if self.embs and xc.shape[1]:
                e = torch.cat([emb(xc[:, i]) for i, emb in enumerate(self.embs)], dim=1)
                return self.mlp(torch.cat([xn, e], dim=1)).squeeze(-1)
            return self.mlp(xn).squeeze(-1)

    net = Net()
    net.load_state_dict(b["state_dict"])
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(Xn, Xc)).numpy().astype("float64")
    # isotonic calibration, as fitted
    p = np.interp(p, b["isotonic_x"], b["isotonic_y"])
    thr = float(b["threshold"])
    # `df.get(x, 0)` returns a scalar when neither column is present, and a scalar has no .fillna —
    # build a Series explicitly so a caller that omits the amount cannot 500 the endpoint.
    amt_col = "amount_abs" if "amount_abs" in df else ("amount" if "amount" in df else None)
    amt = np.abs(pd.to_numeric(df[amt_col], errors="coerce").fillna(0)) if amt_col \
        else np.zeros(len(df))
    out = []
    for prob, a in zip(p, amt):
        # same cost model the model was selected with
        cost = {"allow": prob * float(a), "review": b["metrics"].get("review_cost", 3.0),
                "block": (1 - prob) * 25.0}
        out.append({"probability": float(prob), "is_fraud": bool(prob >= thr),
                    "threshold": thr, "action": min(cost, key=cost.get),
                    "expected_cost": {k: round(v, 2) for k, v in cost.items()}})
    return out


def _predict_policy(b: dict, rows: list[dict]) -> list[dict]:
    num, cat = b["numeric"], b["categorical"]
    _require(rows, num + cat)
    df = pd.DataFrame(rows)
    numf = df[num].apply(pd.to_numeric, errors="coerce").fillna(pd.Series(b["median"]))
    M = np.hstack([b["scaler"].transform(numf), b["encoder"].transform(df[cat].astype(str))])
    p = b["lgbm"].predict_proba(M)[:, 1]
    # `df.get(x, 0)` returns a scalar when neither column is present, and a scalar has no .fillna —
    # build a Series explicitly so a caller that omits the amount cannot 500 the endpoint.
    amt_col = "amount_abs" if "amount_abs" in df else ("amount" if "amount" in df else None)
    amt = np.abs(pd.to_numeric(df[amt_col], errors="coerce").fillna(0)) if amt_col \
        else np.zeros(len(df))
    out = []
    for prob, a in zip(p, amt):
        costs = {"allow": prob * a, "review": b["costs"]["review"],
                 "block": (1 - prob) * b["costs"]["lost_good"]}
        out.append({"probability": float(prob),
                    "action": b["actions"][int(np.argmin(list(costs.values())))],
                    "expected_cost": {k: round(float(v), 2) for k, v in costs.items()}})
    return out


def _predict_kmeans(b: dict, rows: list[dict]) -> list[dict]:
    _require(rows, b["features"])
    X = pd.DataFrame(rows)[b["features"]].apply(pd.to_numeric, errors="coerce").fillna(0)
    lab = b["kmeans"].predict(b["scaler"].transform(X))
    prof = {int(p["segment"]): p for p in b["profile"]}
    return [{"segment": int(x), "label": b["label_map"].get(int(x), str(x)),
             "profile": prof.get(int(x), {})} for x in lab]


def _predict_index(b: dict, rows: list[dict]) -> list[dict]:
    _require(rows, b["components"])
    df = pd.DataFrame(rows)
    out = []
    for _, r in df.iterrows():
        comp, total = {}, 0.0
        for c in b["components"]:
            lo, hi = b["cuts"][c]["p05"], b["cuts"][c]["p95"]
            hi = hi if hi > lo else lo + 1e-9
            t = min(max((float(r[c]) - lo) / (hi - lo), 0.0), 1.0)
            t = t if b["higher_is_better"][c] else 1 - t
            comp[c] = round(t, 4)
            total += t * b["weights"][c]
        idx = round(total * 100, 2)
        edges = b["band_edges"]
        band = "D" if idx < edges[0] else "C" if idx < edges[1] else "B" if idx < edges[2] else "A"
        out.append({"health_index": idx, "band": band, "components": comp})
    return out


def _predict_forecast(b: dict, rows: list[dict]) -> list[dict]:
    _require(rows, b["features"])
    df = pd.DataFrame(rows)[b["features"]].apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median(numeric_only=True))
    out = []
    for i in range(len(df)):
        row = df.iloc[[i]]
        # horizons are ints in the fitted bundle and strings after a round-trip through some stores
        spend = [float((b["models"].get(h) or b["models"].get(str(h))).predict(row)[0])
                 for h in b["horizons"]]
        income = float(row["income_synthetic"].iloc[0]) if "income_synthetic" in row else 0.0
        out.append({"horizon_months": b["horizons"],
                    "spend": [round(s, 2) for s in spend],
                    "income_synthetic": round(income, 2),
                    # `spend` is a positive magnitude in the panel, so surplus is income MINUS
                    # spend. This added them, which overstated surplus by 2x spend and still
                    # looked like a plausible number.
                    "surplus": [round(income - s, 2) for s in spend],
                    "income_note": "synthetic: yearly_income/12, flat"})
    return out


DISPATCH = {"torch-mlp": _predict_torch, "policy-bandit": _predict_policy,
            "kmeans": _predict_kmeans, "composite-index": _predict_index,
            "lgbm-forecast": _predict_forecast}


@app.on_event("startup")
def _startup() -> None:
    load()


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "model": SLUG, "kind": STATE.get("kind")}


@app.get("/v2/models/{name}")
def meta(name: str) -> dict:
    return {"name": name, "versions": ["1"], "platform": f"sklearn/{STATE.get('kind')}",
            "inputs": [{"name": "rows", "datatype": "BYTES", "shape": [-1]}],
            "outputs": [{"name": "predictions", "datatype": "BYTES", "shape": [-1]}]}


@app.post("/v2/models/{name}/infer")
async def infer(name: str, request: Request) -> dict:
    rows = _rows(await request.json())
    fn = DISPATCH.get(STATE.get("kind", ""))
    if fn is None:
        raise HTTPException(500, f"unsupported bundle kind {STATE.get('kind')}")
    preds = fn(STATE["bundle"], rows)
    return {"model_name": name, "outputs": [{"name": "predictions", "shape": [len(preds)],
                                             "datatype": "BYTES",
                                             "data": [json.dumps(p) for p in preds]}]}
