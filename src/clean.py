"""Deterministic, auditable cleaning for the customer-transactions file.

Every rule here is a decision, so each one is named, counted and written to the manifest that
gets logged to MLflow. Nothing is dropped silently: the report is the point of the module.

The "unclean" in the source filename refers to outliers and impossible values, not to dirty
types — every column already parses as numeric.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MIN_AGE = 18          # a borrower younger than this is not a borrower
MAX_AGE = 100
ID_COLUMN_DEFAULT = "Customer_ID"


@dataclass
class CleanReport:
    rows_in: int = 0
    rows_out: int = 0
    actions: dict[str, int] = field(default_factory=dict)
    dropped_columns: list[str] = field(default_factory=list)

    def record(self, action: str, n: int) -> int:
        if n:
            self.actions[action] = self.actions.get(action, 0) + int(n)
        return int(n)

    def as_dict(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_removed": self.rows_in - self.rows_out,
            "actions": self.actions,
            "dropped_columns": self.dropped_columns,
        }

    def summary(self) -> str:
        lines = [f"{self.rows_in:,} rows in -> {self.rows_out:,} rows out"]
        for action, n in sorted(self.actions.items()):
            lines.append(f"  {action:<42s} {n:>7,}")
        if self.dropped_columns:
            lines.append(f"  dropped columns: {', '.join(self.dropped_columns)}")
        return "\n".join(lines)


def clean_transactions(df: pd.DataFrame, *, id_column: str = ID_COLUMN_DEFAULT,
                       dedupe: str = "aggregate") -> tuple[pd.DataFrame, CleanReport]:
    """Clean the shipped customer-transactions frame.

    Parameters
    ----------
    dedupe:
        ``aggregate`` — collapse repeated Customer_IDs to one row (mean of behavioural
        columns), which is the shape a *borrower-level* model needs.
        ``drop`` — keep the first row per ID.
        ``keep`` — leave duplicates (row-level modelling).
    """
    report = CleanReport(rows_in=len(df))
    out = df.copy()

    # 1. Exact duplicate rows are copy noise, not extra customers.
    before = len(out)
    out = out.drop_duplicates()
    report.record("exact duplicate rows dropped", before - len(out))

    # 2. Money that cannot be negative for these fields: negative income is a data-entry sign
    #    error, a negative spend is a refund. Refunds are real but this file has no
    #    transaction-type column to distinguish them, so treat as missing and record it.
    for col in ("Annual_Income", "Transaction_Amount"):
        if col in out.columns:
            neg = out[col] < 0
            report.record(f"{col} negative -> NaN", neg.sum())
            out.loc[neg, col] = np.nan

    # 3. Age outside the plausible borrower range is unusable: an age-0 or age-11 applicant
    #    would put a nonsense point on the risk curve. Nulled rather than dropped, so the row
    #    still contributes its other features and the imputer handles it.
    if "Age" in out.columns:
        bad = (out["Age"] < MIN_AGE) | (out["Age"] > MAX_AGE)
        report.record(f"Age outside [{MIN_AGE},{MAX_AGE}] -> NaN", bad.sum())
        out.loc[bad, "Age"] = np.nan

    # 4. Purchase_Frequency is a count: fractional or negative counts are impossible.
    if "Purchase_Frequency" in out.columns:
        bad = out["Purchase_Frequency"] < 0
        report.record("Purchase_Frequency negative -> 0", bad.sum())
        out.loc[bad, "Purchase_Frequency"] = 0

    # 5. Repeated Customer_IDs. Several rows per customer means a row-level split would put the
    #    same person on both sides of the fold boundary and inflate the score — so collapse.
    if id_column in out.columns and dedupe != "keep":
        dup_rows = out.duplicated(subset=[id_column], keep=False)
        n_dup_ids = out.loc[dup_rows, id_column].nunique()
        if dedupe == "aggregate":
            num = out.select_dtypes(include=[np.number]).columns.drop(id_column, errors="ignore")
            agg = {c: "mean" for c in num}
            out = out.groupby(id_column, as_index=False).agg(agg)
            report.record(f"collapsed {n_dup_ids:,} repeated {id_column}s (mean)", len(dup_rows))
        elif dedupe == "drop":
            before = len(out)
            out = out.drop_duplicates(subset=[id_column], keep="first")
            report.record(f"kept first row for {n_dup_ids:,} repeated IDs", before - len(out))
        else:
            raise ValueError(f"dedupe must be aggregate|drop|keep, got {dedupe!r}")

    report.rows_out = len(out)
    return out.reset_index(drop=True), report


def profile(df: pd.DataFrame) -> dict:
    """Cheap, JSON-serialisable description of the frame for the run manifest."""
    desc = df.describe().T
    return {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {c: int(n) for c, n in df.isna().sum().items() if n},
        "nunique": {c: int(n) for c, n in df.nunique().items()},
        "describe": {
            c: {k: (None if pd.isna(v) else float(v)) for k, v in desc.loc[c].items()}
            for c in desc.index
        },
        "pairwise_corr": df.select_dtypes(include=[np.number]).corr().round(4).to_dict(),
    }


def write_report(report: CleanReport, path: Path) -> Path:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.as_dict(), indent=2))
    return path
