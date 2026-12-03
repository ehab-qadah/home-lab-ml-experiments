"""Regenerate the UI's CSV snapshots from the cleaned parquet.

The UI image is the serving image (pandas, no pyarrow), so it cannot read parquet. Export the
two frames it needs once, after every data_prep run.
"""
from __future__ import annotations

import pathlib

import joblib
import json

import pandas as pd

EXP = pathlib.Path(__file__).resolve().parent.parent
CLEAN = EXP / "datasets/berka/clean"
OUT = EXP / "ui/data"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(CLEAN / "monthly_panel.parquet")
    last = panel.sort_values(["account_id", "month"]).groupby("account_id").tail(1)
    last.to_csv(OUT / "panel_tail.csv", index=False)

    loans = pd.read_parquet(CLEAN / "loans.parquet")
    loans.sort_values("cutoff").groupby("account_id").tail(1).to_csv(OUT / "loans_last.csv", index=False)
    # models.json carries the feature list too: bundle.json holds metrics, the schema lives in the
    # joblib, and the UI must build rows in exactly the order training used.
    models = {}
    for slug in ("income-forecast", "pd-loan", "credit-score"):
        meta = json.loads((EXP / "models" / slug / "bundle.json").read_text())
        bundle = joblib.load(EXP / "models" / slug / "artifacts" / "bundle.joblib")
        meta["features"] = bundle.get("features") or bundle["pd_bundle"]["features"]
        models[slug] = meta
    (OUT / "models.json").write_text(json.dumps(models, indent=2, default=str))

    print(f"panel_tail={last.shape} loans_last={loans.shape} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
