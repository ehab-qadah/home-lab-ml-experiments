"""Berka dataset audit — shapes, dtypes, missingness, label distribution, date ranges.

Runs in the training image (pandas present). Writes datasets/berka/profile.json and prints a
compact report. Read-only: never mutates the raw bytes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pandas as pd

RAW = pathlib.Path("datasets/berka/raw")
TABLES = ["account", "card", "client", "disp", "district", "loan", "order", "trans"]


def sniff_sep(path: pathlib.Path) -> str:
    """The Kaggle copy of Berka is semicolon-separated, not comma — reading it with the
    default sep yields one column per file and no error, which silently poisons everything
    downstream. Detect it from the header line instead of assuming."""
    header = path.open(encoding="utf-8", errors="replace").readline()
    return ";" if header.count(";") > header.count(",") else ","


report: dict = {"tables": {}, "files": {}, "separator": {}}

for name in TABLES:
    path = RAW / f"{name}.csv"
    sep = sniff_sep(path)
    report["separator"][name] = sep
    df = pd.read_csv(path, sep=sep, skipinitialspace=True)
    dtype = {c: str(t) for c, t in df.dtypes.items()}
    entry = {
        "rows": int(len(df)),
        "cols": list(df.columns),
        "dtypes": dtype,
        "missing": {c: int(n) for c, n in df.isna().sum().items() if n},
        "nunique": {c: int(n) for c, n in df.nunique().items() if n <= 5000},
        "head": df.head(2).to_dict("records"),
    }
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], format="%y%m%d", errors="coerce")
        entry["date_min"] = str(d.min().date()) if d.notna().any() else None
        entry["date_max"] = str(d.max().date()) if d.notna().any() else None
        entry["date_unparsed"] = int(d.isna().sum())
    if name == "loan":
        entry["status_counts"] = {str(k): int(v) for k, v in df["status"].value_counts().items()}
    if name == "trans":
        entry["k_symbol"] = {str(k): int(v) for k, v in df["k_symbol"].fillna("(blank)").value_counts().items()}
        entry["trans_type"] = {str(k): int(v) for k, v in df["type"].value_counts().items()}
        entry["operation"] = {str(k): int(v) for k, v in df["operation"].fillna("(blank)").value_counts().items()}
    report["tables"][name] = entry
    print(f"{name:9s} rows={len(df):>9,}  cols={len(df.columns)}  missing={sum(entry['missing'].values())}")

for path in sorted(RAW.glob("*.csv")):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    report["files"][path.name] = {"sha256": h.hexdigest(), "bytes": path.stat().st_size}

print("\nloan.status:", report["tables"]["loan"]["status_counts"])
print("trans date range:", report["tables"]["trans"]["date_min"], "->", report["tables"]["trans"]["date_max"])
print("account date range:", report["tables"]["account"]["date_min"], "->", report["tables"]["account"]["date_max"])
print("\nfiles:")
for name, meta in report["files"].items():
    print(f"  {name:12s} {meta['bytes']:>10,}  sha256={meta['sha256'][:16]}…")

pathlib.Path("datasets/berka/profile.json").write_text(json.dumps(report, indent=2, default=str))
print("\nprofile -> datasets/berka/profile.json")
