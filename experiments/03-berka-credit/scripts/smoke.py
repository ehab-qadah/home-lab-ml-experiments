"""Smoke-test all three Berka endpoints with real feature rows from the training data.

    python scripts/smoke.py [--rows 3]

Builds rows exactly the way the UI does (panel tail for the forecast, most-recent loan for PD and
score), then calls each live KServe endpoint through Envoy with the service's Host header.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.error
import urllib.request

import joblib
import pandas as pd

EXP = pathlib.Path(__file__).resolve().parent.parent
CLEAN = EXP / "datasets/berka/clean"
BASE = "http://192.168.10.121"
SUFFIX = "-ml-serving.kserve.shuqba.co"


def _clean(base: dict, feats: list[str]) -> dict:
    """Build a JSON-safe row: NaN becomes null, or the request body is invalid JSON."""
    out = {}
    for f in feats:
        v = base.get(f)
        if isinstance(v, (int, float)):
            out[f] = None if v != v else float(v)      # v != v  <=>  NaN
        else:
            out[f] = "NA" if v is None else str(v)
    return out


def post(model: str, row: dict) -> dict:
    payload = {"inputs": [{"name": "rows", "shape": [1, 1], "datatype": "BYTES",
                           "data": [json.dumps(row, default=str)]}]}
    req = urllib.request.Request(
        f"{BASE}/v2/models/{model}/infer", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "curl/8.5.0",
                 "Host": f"{model}{SUFFIX}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(json.loads(resp.read())["outputs"][0]["data"][0])



def _load_frames():
    """Clean parquets when a parquet engine is available, else the CSV snapshots.

    This script runs *inside the serving image* so it exercises the same interpreter that answers
    requests — and that image has pandas but no pyarrow. Falling back to the committed CSV
    snapshots keeps the smoke test runnable where the model actually lives.
    """
    try:
        return (pd.read_parquet(CLEAN / "monthly_panel.parquet"),
                pd.read_parquet(CLEAN / "loans.parquet"))
    except (ImportError, ValueError):
        return (pd.read_csv(EXP / "ui" / "data" / "panel_tail.csv"),
                pd.read_csv(EXP / "ui" / "data" / "loans_last.csv"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3)
    args = ap.parse_args()

    models = {m: json.loads((EXP / "models" / m / "bundle.json").read_text())
              for m in ("income-forecast", "pd-loan", "credit-score")}

    # feature lists live in the joblib bundles (bundle.json carries metrics, not the schema)
    feats = {m: joblib.load(EXP / "models" / m / "artifacts" / "bundle.joblib")
             for m in ("income-forecast", "pd-loan")}
    feats["income-forecast"] = feats["income-forecast"]["features"]
    feats["pd-loan"] = feats["pd-loan"]["features"]

    panel, loans = _load_frames()
    last = panel.sort_values(["account_id", "month"]).groupby("account_id").tail(1)
    loans = loans.sort_values("cutoff").groupby("account_id").tail(1)

    failures = 0
    print("== income-forecast")
    for _, r in last.head(args.rows).iterrows():
        row = {f: float(r.get(f) or 0.0) for f in feats["income-forecast"]}
        p = post("income-forecast", row)
        print(f"  account {int(r['account_id']):>5}  income {p['income']}  "
              f"spending {p['spending']}  surplus {p['surplus']}")

    for slug in ("pd-loan", "credit-score"):
        print(f"== {slug}")
        for _, r in loans.head(args.rows).iterrows():
            base = r.to_dict()
            base.update({"amount": 100000.0, "duration": 24, "payments": 4000.0})
            row = _clean(base, feats["pd-loan"])
            p = post(slug, row)
            if slug == "pd-loan":
                print(f"  account {int(base['account_id']):>5}  pd={p['pd']:.4f}  {p['decision']}  "
                      f"threshold={p['threshold']}  reasons={len(p.get('reasons', []))}")
            else:
                print(f"  account {int(base['account_id']):>5}  score={p['score']:>4}  "
                      f"band={p['band']}  pd={p['pd']:.4f}")
    print("\nSMOKE:", "all three endpoints answered" if failures == 0 else f"{failures} failures")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
