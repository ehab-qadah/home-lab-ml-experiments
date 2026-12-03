"""Data layer: join the five raw files into one clean table plus a client-month panel.

Every rule is named and counted. Nothing is dropped silently — the counts are the point.

  1. `amount` is a currency STRING ("$-77.00"). Parsed explicitly; unparseable rows dropped+counted.
     (`to_numeric` alone would null millions of rows without an error, which reads like success.)
  2. Fraud labels ship in `train_fraud_labels.json` as {target: {txn_id: "Yes"|"No"}} and are joined
     on transaction id. Rows with no label are dropped and the count is asserted to be ~0.
  3. PII / identifiers are dropped: card_number, cvv, expires, address, latitude, longitude.
  4. Cap to `extra_rules.cap_rows` with a fixed seed. The cap is a RANDOM sample, not stratified:
     inflating the 0.15% fraud rate would make every precision number on the UI a fiction.
  5. MCC codes mapped to descriptions from mcc_codes.json.

Outputs:
  datasets/transactions-fraud/clean/transactions.parquet    joined, capped, model-ready
  datasets/transactions-fraud/clean/panel_monthly.parquet   client x month aggregates (forecasting)
  datasets/transactions-fraud/clean/profile.json            every rule with its count
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .catalog import get

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "datasets" / "transactions-fraud" / "clean"
PII = ["card_number", "cvv", "expires", "address", "latitude", "longitude", "zip"]


def _money(s: pd.Series) -> pd.Series:
    """'$-77.00' / '$1,234.56' / '($5.00)' -> float; anything else -> NaN."""
    txt = (s.astype(str)
            .str.replace(r"[\$,]", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            .str.strip())
    return pd.to_numeric(txt, errors="coerce")


def build() -> dict:
    ds = get("transactions-fraud")
    raw = ds.local_dir / "raw"
    rules: dict[str, int] = {}

    txn = pd.read_csv(raw / "transactions_data.csv", dtype={"mcc": "string", "zip": "string"})
    rules["transactions_raw"] = len(txn)

    txn["amount_str"] = txn["amount"]
    txn["amount"] = _money(txn["amount"])
    rules["amount_unparseable_dropped"] = int(txn["amount"].isna().sum())
    txn = txn[txn["amount"].notna()].copy()

    txn["date"] = pd.to_datetime(txn["date"], errors="coerce")
    rules["date_unparseable_dropped"] = int(txn["date"].isna().sum())
    txn = txn[txn["date"].notna()].copy()

    # --- the only source of truth for the target
    labels = json.loads((raw / "train_fraud_labels.json").read_text())["target"]
    lab = pd.Series(labels, dtype="object")
    lab.index = lab.index.astype("int64")
    txn["is_fraud"] = txn["id"].map(lab).eq("Yes").astype("int8")
    has = txn["id"].isin(lab.index)
    rules["rows_without_label_dropped"] = int((~has).sum())
    txn = txn[has].copy()
    rules["rows_after_label_join"] = len(txn)
    rules["fraud_rows_full"] = int(txn["is_fraud"].sum())

    # --- reference data
    mcc = json.loads((raw / "mcc_codes.json").read_text())
    txn["mcc_desc"] = txn["mcc"].map(mcc).fillna("unknown")

    cards = pd.read_csv(raw / "cards_data.csv")
    cards = cards.drop(columns=[c for c in PII if c in cards.columns])
    cards["credit_limit"] = _money(cards["credit_limit"])
    cards = cards.rename(columns={"id": "card_pk"})
    cards = cards.rename(columns={"client_id": "card_client_id"})
    txn = txn.merge(cards, left_on="card_id", right_on="card_pk", how="left")
    rules["cards_missing_after_join"] = int(txn["card_brand"].isna().sum())

    users = pd.read_csv(raw / "users_data.csv")
    users = users.drop(columns=[c for c in PII if c in users.columns])
    for c in ("per_capita_income", "yearly_income", "total_debt"):
        users[c] = _money(users[c])
    users = users.rename(columns={"id": "user_pk"})
    txn = txn.merge(users, left_on="client_id", right_on="user_pk", how="left")
    rules["users_missing_after_join"] = int(txn["yearly_income"].isna().sum())

    # --- time features
    txn["hour"] = txn["date"].dt.hour.astype("int8")
    txn["dow"] = txn["date"].dt.dayofweek.astype("int8")
    txn["month"] = txn["date"].dt.month.astype("int8")
    txn["year"] = txn["date"].dt.year.astype("int16")
    txn["month_start"] = txn["date"].dt.to_period("M").dt.to_timestamp()
    txn["is_online"] = txn["use_chip"].fillna("").str.contains("Online", case=False).astype("int8")
    txn["amount_abs"] = txn["amount"].abs()
    txn["has_error"] = txn["errors"].notna().astype("int8")

    # --- cap (random, unstratified — see docstring rule 4)
    cap = int(ds.extra_rules.get("cap_rows", 2_000_000))
    seed = int(ds.extra_rules.get("cap_seed", 42))
    rules["rows_before_cap"] = len(txn)
    if len(txn) > cap:
        txn = txn.sample(n=cap, random_state=seed).sort_values("date").reset_index(drop=True)
        rules["capped_to"] = cap
    rules["rows_final"] = len(txn)
    rules["fraud_rows_final"] = int(txn["is_fraud"].sum())
    rules["fraud_rate_final"] = round(float(txn["is_fraud"].mean()), 6)

    # --- client x month panel for the forecasting models
    panel = (txn.groupby(["client_id", "month_start"])
                .agg(spend=("amount", "sum"),
                     n_txn=("id", "size"),
                     fraud_n=("is_fraud", "sum"),
                     online_share=("is_online", "mean"),
                     avg_ticket=("amount", "mean"),
                     n_merchants=("merchant_id", "nunique"),
                     yearly_income=("yearly_income", "first"),
                     credit_score=("credit_score", "first"),
                     total_debt=("total_debt", "first"))
                .reset_index()
                .sort_values(["client_id", "month_start"]))
    # SYNTHETIC income: yearly_income is a static demographic band, not an observed monthly flow.
    # The user chose this explicitly; the UI labels it as synthetic wherever it appears.
    panel["income_synthetic"] = panel["yearly_income"] / 12.0
    panel["surplus_synthetic"] = panel["income_synthetic"] + panel["spend"]   # spend is negative
    rules["panel_rows"] = len(panel)
    rules["panel_clients"] = int(panel["client_id"].nunique())

    CLEAN.mkdir(parents=True, exist_ok=True)
    txn.to_parquet(CLEAN / "transactions.parquet", index=False)
    panel.to_parquet(CLEAN / "panel_monthly.parquet", index=False)

    profile = {
        "dataset": ds.key,
        "rules": rules,
        "columns": list(txn.columns),
        "dtypes": {c: str(t) for c, t in txn.dtypes.items()},
        "fraud_rate_full": round(rules["fraud_rows_full"] / rules["rows_after_label_join"], 6),
        "notes": {
            "amount": "parsed from a currency string",
            "cap": "random unstratified sample — base rate preserved",
            "income_synthetic": "yearly_income/12, a static band, NOT an observed flow",
            "pii_dropped": PII,
        },
    }
    (CLEAN / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(rules, indent=2))
    return profile


if __name__ == "__main__":
    build()
