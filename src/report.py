"""Profile + clean a dataset without training, so the data decisions are inspectable on their
own. Writes `datasets/<key>/profile.json` and prints the cleaning report.

    python -m src.report --dataset customer-transactions
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .catalog import get
from .clean import clean_transactions, profile


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="customer-transactions")
    ap.add_argument("--dedupe", default="aggregate", choices=["aggregate", "drop", "keep"])
    args = ap.parse_args(argv)

    ds = get(args.dataset)
    if not ds.local_path.exists():
        raise SystemExit(f"{ds.local_path} not found — run pull first")

    raw = pd.read_csv(ds.local_path)
    print(f"raw: {raw.shape[0]:,} rows x {raw.shape[1]} cols")
    print(f"raw missing: {raw.isna().sum().to_dict()}")
    print(f"raw duplicated rows: {raw.duplicated().sum()}")

    cleaned, report = clean_transactions(raw, id_column=ds.id_column or "Customer_ID",
                                         dedupe=args.dedupe)
    print("\n" + report.summary())

    payload = {
        "dataset": ds.key,
        "target": ds.target,
        "trainable": bool(ds.target),
        "clean_report": report.as_dict(),
        "raw_profile": profile(raw),
        "clean_profile": profile(cleaned),
    }
    out = ds.local_dir / "profile.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nprofile -> {out}")

    corr = cleaned.select_dtypes(include="number").corr().abs()
    upper = corr.where(~(corr == 1.0).values).stack().sort_values(ascending=False)
    print(f"max |corr| between any two feature columns: {upper.iloc[0]:.4f}")
    if not ds.target:
        print("\nNO TARGET COLUMN -> this dataset can be profiled and cleaned but not trained on.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
