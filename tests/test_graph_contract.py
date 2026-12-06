"""Graph contract checks: the things that fail silently inside Kumo.

Kumo builds links at ingest and does not raise when a foreign key matches nothing — it just
produces a graph with fewer edges, and the model quietly trains on less context. These
assertions run on the prepared Parquet, before the engine sees it, and use pandas only, so
they work in any image (`python -m pytest tests -q`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

PARQUET_DIR = Path(__file__).resolve().parents[1] / "data" / "berka_parquet"

pytestmark = pytest.mark.skipif(
    not PARQUET_DIR.exists(),
    reason=f"{PARQUET_DIR} missing — run scripts/00_prepare.sh first",
)


def load(table: str) -> pd.DataFrame:
    return pd.read_parquet(PARQUET_DIR / f"{table}.parquet")


def test_every_table_exists():
    from src.graph import PRIMARY_KEYS

    missing = [t for t in PRIMARY_KEYS if not (PARQUET_DIR / f"{t}.parquet").exists()]
    assert not missing, f"missing parquet: {missing}"


def test_primary_keys_are_unique_and_not_null():
    from src.graph import PRIMARY_KEYS

    for table, key in PRIMARY_KEYS.items():
        frame = load(table)
        assert key in frame.columns, f"{table}: no {key} column ({list(frame.columns)})"
        assert frame[key].notna().all(), f"{table}: null {key}"
        assert frame[key].is_unique, f"{table}: duplicate {key}"


def test_every_edge_resolves():
    from src.graph import EDGES

    for src, fkey, dst in EDGES:
        child = load(src)
        parent = load(dst)
        from src.graph import PRIMARY_KEYS

        parent_key = PRIMARY_KEYS[dst]
        assert fkey in child.columns, f"{src}: no foreign key {fkey} ({list(child.columns)})"
        orphans = ~child[fkey].isin(parent[parent_key])
        orphan_count = int(orphans.sum())
        # A handful of orphans is real Berka noise (closed accounts); a large share means
        # the join column was renamed or typed differently and the edge is dead.
        assert orphan_count / max(len(child), 1) < 0.05, (
            f"{src}.{fkey} -> {dst}.{parent_key}: {orphan_count}/{len(child)} rows do not resolve"
        )


def test_dates_are_timestamps():
    for table, column in (("LOAN", "DATE"), ("TRANS", "DATE"), ("ACCOUNT", "DATE"), ("CARD", "ISSUED")):
        values = load(table)[column]
        assert pd.api.types.is_datetime64_any_dtype(values), f"{table}.{column} is {values.dtype}"

    # This distribution of Berka has no date on standing orders at all; asserting its
    # absence keeps the fact visible instead of letting a future pull add one silently.
    assert "DATE" not in load("ORDERS").columns


def test_label_rate_is_plausible():
    loans = load("LOAN")
    rate = loans["STATUS"].isin(["B", "D"]).mean()
    assert 0.05 < rate < 0.35, f"default rate {rate:.3f} is outside the expected band"

    report = json.loads((PARQUET_DIR / "prepare_report.json").read_text())
    assert report["_summary"]["loans"] == len(loans)
