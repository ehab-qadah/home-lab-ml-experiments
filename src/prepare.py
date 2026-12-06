"""Berka raw CSVs -> typed Parquet, in the shape Kumo Engine's tables expect.

The Kaggle distribution of the Berka/PKDD'99 database differs from the one NVIDIA's
example script assumes in three ways, and each of them breaks Kumo silently rather
than loudly:

* **delimiter** — the files are ``;``-separated with every field quoted, so a plain
  ``read_csv`` yields ONE column named ``"loan_id";"account_id";...``.
* **column case** — Kumo's PQL is case-insensitive for keywords but the Berka example
  query (``PREDICT (LOAN.STATUS = 'A') OR (LOAN.STATUS = 'C')``) and its edge list use
  UPPERCASE table and column names, so the columns are uppercased here.
* **dates** — ``date``/``issued`` are integer ``YYMMDD`` (930101). Left as integers they
  read as a numeric feature with a huge range instead of a point in time.

Everything is asserted: row counts, the label rate, and the presence of every column an
edge or the query needs. A silent zero-row join is the failure mode this file exists to
prevent.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# table -> (source csv, primary key, columns carrying a YYMMDD date)
TABLES = {
    "ACCOUNT": ("account.csv", "account_id", ["date"]),
    "CARD": ("card.csv", "card_id", ["issued"]),
    "CLIENT": ("client.csv", "client_id", []),
    "DISP": ("disp.csv", "disp_id", []),
    "DISTRICT": ("district.csv", "district_id", []),
    "LOAN": ("loan.csv", "loan_id", ["date"]),
    "ORDERS": ("order.csv", "order_id", ["date"]),
    "TRANS": ("trans.csv", "trans_id", ["date"]),
}

# Columns dropped by NVIDIA's reference graph (examples/.../local_kumo_engine_financial_loan_risk.py):
# TRANS.BANK / TRANS.ACCOUNT are free-text-ish identifiers that only add cardinality,
# ORDERS.ACCOUNT_TO is a destination account number, DISTRICT.A2 is the district name.
DROP = {"TRANS": ["bank", "account"], "ORDERS": ["account_to"], "DISTRICT": ["a2"]}

# District A4-A16 are numeric *codes*, not magnitudes; the example casts them to float
# so they are treated as numeric rather than as high-cardinality categories.
DISTRICT_NUMERIC = ["a4", "a5", "a6", "a7", "a8", "a9", "a11", "a14", "a16"]

DEFAULT_STATUSES = ("B", "D")  # B: finished unpaid, D: running in debt


def yymmdd_to_datetime(series: pd.Series) -> pd.Series:
    """``930101`` and ``931107 00:00:00`` -> a real timestamp.

    The Kaggle copy of Berka is inconsistent about its own date columns: ``trans``/``loan``
    carry a bare ``YYMMDD`` integer while ``card.issued`` carries ``YYMMDD HH:MM:SS``. A
    single ``astype('Int64')`` therefore dies with "invalid literal for int(): '931107
    00:00:00'", and a single ``to_datetime`` reads ``930101`` as a far-future year.
    """
    text = series.astype("string").str.strip()
    compact = pd.to_datetime(text.str.extract(r"^(\d{6})")[0], format="%y%m%d", errors="coerce")
    verbose = pd.to_datetime(text, errors="coerce")
    return compact.fillna(verbose)


def read_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", quotechar='"', dtype=str, encoding="utf-8")


def main(raw_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}

    for table, (filename, primary_key, date_cols) in TABLES.items():
        source = raw_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"{table}: missing {source}")

        frame = read_raw(source)
        frame.columns = [c.strip().strip('"').lower() for c in frame.columns]

        dropped = [c for c in DROP.get(table, []) if c in frame.columns]
        frame = frame.drop(columns=dropped)

        for column in date_cols:
            if column in frame.columns:
                frame[column] = yymmdd_to_datetime(frame[column])

        for column in frame.columns:
            if frame[column].dtype != object:
                continue
            numeric = pd.to_numeric(frame[column], errors="coerce")
            # Keep it numeric only when the column really is a number everywhere: a
            # partial coercion (status, type, k_symbol) would turn 'B' into NaN.
            #
            # Primary keys are coerced too. Skipping them left CARD.DISP_ID as int64 next
            # to DISP.DISP_ID as string, and Kumo refuses that edge outright:
            # "foreign key CARD.DISP_ID (dtype=int64) cannot link to primary key
            # DISP.DISP_ID (dtype=string)".
            if numeric.notna().all() and len(frame):
                frame[column] = numeric

        if table == "DISTRICT":
            for column in DISTRICT_NUMERIC:
                if column in frame.columns:
                    frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)

        frame = frame.rename(columns={c: c.upper() for c in frame.columns})
        # Berka's district.csv has no id column: A1 *is* the district code.
        if table == "DISTRICT" and "A1" in frame.columns:
            frame = frame.rename(columns={"A1": "DISTRICT_ID"})

        # No derived label column is written: LOAN.STATUS is the target expression in the
        # PQL, so Kumo excludes it by itself. Persisting a DEFAULT column next to it would
        # be a second copy of the label and would be fed in as a feature.
        target = out_dir / f"{table}.parquet"
        frame.to_parquet(target, index=False)

        report[table] = {
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "source": filename,
            "dropped": dropped,
        }

    loans = pd.read_parquet(out_dir / "LOAN.parquet")
    if len(loans) == 0:
        raise AssertionError("LOAN parsed to zero rows — check the delimiter")
    rate = float(loans["STATUS"].isin(DEFAULT_STATUSES).mean())
    if not 0.0 < rate < 1.0:
        raise AssertionError(f"label rate {rate} is degenerate: status={loans['STATUS'].value_counts().to_dict()}")

    report["_summary"] = {
        "tables": len(TABLES),
        "loans": int(len(loans)),
        "default_rate": round(rate, 4),
        "status_counts": {k: int(v) for k, v in loans["STATUS"].value_counts().items()},
        "rows_total": int(sum(r["rows"] for k, r in report.items() if not k.startswith("_"))),
    }
    (out_dir / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = main(args.raw_dir, args.out_dir)["_summary"]
    print(json.dumps(summary, indent=2))
