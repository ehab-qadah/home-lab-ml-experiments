"""Berka data prep — three datasets, all causal, all counted.

    python data_prep/build.py

Outputs into datasets/berka/clean/:

  monthly_panel.parquet   account x month: income, spending, surplus, counts   (model 1)
  loans.parquet           one row per loan with features AS OF the loan date   (model 2, 3)
  accounts.parquet        current snapshot per account                        (model 1 serving)

Two definitions that are judgement calls, stated here rather than buried:

* **income** = sum of `credit` transactions, **spending** = sum of `debit`, **surplus** = the
  difference. Berka has no labelled income field; `k_symbol` is too sparse to filter on
  (SIPO/SLUZBY/UROK/POJISTNE cover a minority of rows), so credits-vs-debits is the honest
  proxy. It measures *cash in vs cash out*, not salary.
* **default** = `loan.status` in {B, D}: B = finished and not paid, D = running and in trouble.
  A/C are the non-default side. `status` is the label and is never a feature.

Causality rule: for loans, every behavioural feature is computed from transactions **strictly
before** `loan.date`. Anything at or after that date is post-decision and would be leakage.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

RAW = pathlib.Path("datasets/berka/raw")
OUT = pathlib.Path("datasets/berka/clean")
OUT.mkdir(parents=True, exist_ok=True)

CLEAN = {"rules": {}, "rows": {}}

# Czech transaction types. PRIJEM is the only incoming side; VYDAJ and VYBER are both money out.
INCOME_TYPES = {"prijem"}
SPEND_TYPES = {"vydaj", "vyber"}


def note(rule: str, n: int) -> None:
    if n:
        CLEAN["rules"][rule] = CLEAN["rules"].get(rule, 0) + int(n)


def sniff(path: pathlib.Path) -> str:
    head = path.open(encoding="utf-8", errors="replace").readline()
    return ";" if head.count(";") > head.count(",") else ","


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{name}.csv", sep=sniff(RAW / f"{name}.csv"), skipinitialspace=True)


def parse_date(s: pd.Series) -> pd.Series:
    # YYMMDD integers; cast to str first — pandas 3 warns/treats ints as epochs otherwise.
    return pd.to_datetime(s.astype("Int64").astype(str), format="%y%m%d", errors="coerce")


# ---------------------------------------------------------------- base tables
trans = load("trans")
trans["dt"] = parse_date(trans["date"])
note("trans rows with unparseable date", int(trans["dt"].isna().sum()))
trans = trans.dropna(subset=["dt"])
trans["amount"] = pd.to_numeric(trans["amount"], errors="coerce").fillna(0.0)
note("trans rows with negative amount -> absolute", int((trans["amount"] < 0).sum()))
trans["amount"] = trans["amount"].abs()
# Berka's type values are Czech: PRIJEM = incoming (credit), VYDAJ = outgoing (debit),
# VYBER = cash withdrawal — also money out, so it counts as spending.
trans["kind"] = trans["type"].str.lower().str.strip()
note("trans rows with an unknown type (dropped)", int((~trans["kind"].isin(INCOME_TYPES | SPEND_TYPES)).sum()))
trans = trans[trans["kind"].isin(INCOME_TYPES | SPEND_TYPES)]
trans["month"] = trans["dt"].dt.to_period("M")
trans["is_income"] = trans["kind"].isin(INCOME_TYPES)
trans["income"] = np.where(trans["is_income"], trans["amount"], 0.0)
trans["spend"] = np.where(trans["is_income"], 0.0, trans["amount"])

CLEAN["rows"]["trans_used"] = int(len(trans))
print(f"trans: {len(trans):,} usable rows, {trans['dt'].min().date()} -> {trans['dt'].max().date()}")

# ---------------------------------------------------------------- model 1 panel
panel = (trans.groupby(["account_id", "month"], observed=True)
               .agg(income=("income", "sum"),
                    spending=("spend", "sum"),
                    n_income=("is_income", "sum"),
                    n_spend=("spend", lambda s: int((s > 0).sum())),
                    balance_end=("balance", "last"))
               .reset_index())
panel["surplus"] = panel["income"] - panel["spending"]
panel["month"] = panel["month"].dt.to_timestamp()
panel = panel.sort_values(["account_id", "month"]).reset_index(drop=True)

# A calendar month with no transaction is a real zero, not a missing row: build the full
# account x month grid so lags mean "the previous calendar month".
grid = (panel.groupby("account_id")["month"]
             .agg(["min", "max"]).reset_index())
full = []
for r in grid.itertuples():
    months = pd.date_range(r.min, r.max, freq="MS")
    full.append(pd.DataFrame({"account_id": r.account_id, "month": months}))
full = pd.concat(full, ignore_index=True)
panel = full.merge(panel, on=["account_id", "month"], how="left")
for col in ("income", "spending", "surplus", "n_income", "n_spend"):
    n_na = int(panel[col].isna().sum())
    note(f"panel {col} missing months -> 0", n_na)
    panel[col] = panel[col].fillna(0.0)
panel["balance_end"] = panel.groupby("account_id")["balance_end"].ffill()

# Lags and forward targets are computed on the FULL series first. Truncating before the
# shift(-h) targets exist is what produced NaN labels: the future rows the targets refer to
# had already been dropped.
for lag in (1, 2, 3):
    for col in ("income", "spending", "surplus"):
        panel[f"{col}_lag{lag}"] = panel.groupby("account_id")[col].shift(lag)
for w in (3, 6):
    for col in ("income", "spending", "surplus"):
        panel[f"{col}_roll{w}"] = (panel.groupby("account_id")[col]
                                        .transform(lambda s: s.rolling(w, min_periods=1).mean()))
for h in (1, 2, 3):
    for col in ("income", "spending", "surplus"):
        panel[f"y{h}_{col}"] = panel.groupby("account_id")[col].shift(-h)

before = len(panel)
required = [c for c in panel.columns if "_lag" in c or "_roll" in c or c.startswith("y")]
panel = panel.dropna(subset=required)
note("panel rows dropped (lags or 3-month horizon unavailable)", before - len(panel))

panel.to_parquet(OUT / "monthly_panel.parquet", index=False)
CLEAN["rows"]["monthly_panel"] = int(len(panel))
print(f"monthly_panel: {len(panel):,} account-months -> {OUT/'monthly_panel.parquet'}")

# ---------------------------------------------------------------- loans (models 2, 3)
loan = load("loan")
loan["date_dt"] = parse_date(loan["date"])
loan = loan.dropna(subset=["date_dt"])
loan["amount"] = pd.to_numeric(loan["amount"], errors="coerce")
loan["duration"] = pd.to_numeric(loan["duration"], errors="coerce")
loan["payments"] = pd.to_numeric(loan["payments"], errors="coerce")
loan["default"] = loan["status"].isin(["B", "D"]).astype(int)
CLEAN["rows"]["loans"] = int(len(loan))
print(f"loans: {len(loan):,} | default={int(loan['default'].sum())} "
      f"({loan['default'].mean():.3f}) | status={loan['status'].value_counts().to_dict()}")

account = load("account")
account["date_dt"] = parse_date(account["date"])
account["frequency"] = account["frequency"].str.upper().str.strip()
client = load("client")
disp = load("disp")
# The Kaggle copy of district.csv has no header names, just A1..A16. Mapping from the
# PKDD'99 data dictionary (district.asc) — decoding, not inference.
DISTRICT_COLS = {
    "A1": "district_id", "A2": "district_name", "A3": "region", "A4": "population",
    "A5": "mun_lt499", "A6": "mun_500_1999", "A7": "mun_2000_9999", "A8": "mun_gt10000",
    "A9": "n_cities", "A10": "urban_ratio", "A11": "avg_salary", "A12": "unemp_95",
    "A13": "unemp_96", "A14": "entrepreneurs_per_1000", "A15": "crimes_95",
    "A16": "crimes_96",
}
district = load("district").rename(columns=DISTRICT_COLS)
for c in ("population", "urban_ratio", "avg_salary", "unemp_95", "unemp_96",
          "entrepreneurs_per_1000", "crimes_95", "crimes_96", "n_cities"):
    district[c] = pd.to_numeric(district[c], errors="coerce")


def birth_features(birth_number: pd.Series) -> pd.DataFrame:
    """Berka encodes sex in the month field (+50 for women) and YY in the year field.

    This is a decoding of the documented format, not an inference: month 1-12 male, 51-62 female.
    """
    bn = birth_number.astype("Int64").astype(str).str.zfill(6)
    yy = bn.str[:2].astype(int)
    mm = bn.str[2:4].astype(int)
    dd = bn.str[4:6].astype(int)
    female = (mm > 50).astype(int)
    month = np.where(female == 1, mm - 50, mm)
    year = np.where(yy <= 5, 2000 + yy, 1900 + yy)     # dataset ends 1998; cut at 05
    dob = pd.to_datetime({"year": year, "month": month, "day": dd}, errors="coerce")
    return pd.DataFrame({"female": female, "dob": dob})


client = pd.concat([client.reset_index(drop=True),
                    birth_features(client["birth_number"])], axis=1)


def account_features(keys: pd.DataFrame | None, window_months: int = 12) -> pd.DataFrame:
    """Account behaviour, optionally truncated at a per-row cutoff date.

    `keys` is (account_id, cutoff) for the loan table or None for the current snapshot. Both
    paths run the same aggregations — training and serving cannot drift — and grouping is by
    account_id *and* cutoff, so an account with two loans gets two independent feature rows.
    """
    if keys is None:
        sub = trans.copy()
        sub["cutoff"] = pd.Timestamp("1999-01-01")
        group_cols = ["account_id"]
    else:
        sub = trans.merge(keys, on="account_id", how="inner")
        sub = sub[sub["dt"] < sub["cutoff"]].copy()
        group_cols = ["account_id", "cutoff"]

    g = sub.groupby(group_cols)
    last = g["dt"].transform("max")
    window_start = last - pd.Timedelta(days=int(window_months * 30.44))
    win = sub[sub["dt"] >= window_start]
    wg = win.groupby(group_cols)

    feats = pd.DataFrame({
        "n_txn_total": g.size(),
        "n_txn_12m": wg.size(),
        "income_12m": wg["income"].sum(),
        "spend_12m": wg["spend"].sum(),
        "mean_amount_12m": wg["amount"].mean(),
        "max_amount_12m": wg["amount"].max(),
        "n_distinct_k": wg["k_symbol"].nunique(),
        "days_since_last_txn": ((pd.Timestamp("1998-12-31") if keys is None
                                 else sub.groupby(group_cols)["cutoff"].first())
                                - g["dt"].max()).dt.days,
        "balance_mean": g["balance"].mean(),
        "balance_last": g["balance"].last(),
        "negative_balance_share": g["balance"].apply(lambda s: float((s < 0).mean())),
    })
    feats["surplus_12m"] = feats["income_12m"] - feats["spend_12m"]
    feats["spend_income_ratio"] = (feats["spend_12m"] /
                                   feats["income_12m"].replace(0, np.nan)).clip(0, 5)
    return feats.reset_index()


# owner per account (disp.type = OWNER); fall back to any disposition holder
owner = disp[disp["type"].str.upper().str.strip() == "OWNER"][["account_id", "client_id"]]
note("accounts without an OWNER disposition", int(account["account_id"].nunique() - owner["account_id"].nunique()))
owner = owner.drop_duplicates("account_id")

acct_base = (account.merge(owner, on="account_id", how="left")
                    .merge(client[["client_id", "female", "dob", "district_id"]],
                           on="client_id", how="left", suffixes=("", "_client"))
                    .merge(district, on="district_id", how="left", suffixes=("", "_district")))
acct_base["age_at_1998"] = (pd.Timestamp("1998-12-31") - acct_base["dob"]).dt.days / 365.25
acct_base["is_1993_opened"] = (acct_base["date_dt"].dt.year == 1993).astype(int)
acct_base["frequency"] = acct_base["frequency"].astype(str)

# loan rows: features as of each loan's own date
loan_keys = loan[["loan_id", "account_id", "date_dt"]].rename(columns={"date_dt": "cutoff"})
per_loan = account_features(loan_keys)
loan_feat = (loan_keys.merge(per_loan, on=["account_id", "cutoff"], how="left")
                      .merge(acct_base.drop(columns=["date_dt", "district_id"], errors="ignore"),
                             on="account_id", how="left", suffixes=("", "_acct")))

# Age is computed at the row's own cutoff, not at a fixed 1998 snapshot: a 1995 applicant was
# younger then, and using one reference date smuggles the loan year into a demographic feature.
loan_feat["age_at_loan"] = (loan_feat["cutoff"] - loan_feat["dob"]).dt.days / 365.25
loan_feat = loan_feat.drop(columns=["age_at_1998"], errors="ignore")

for col in ("amount", "duration", "payments", "balance", "frequency", "age_at_loan",
            "income_12m", "spend_12m", "surplus_12m", "spend_income_ratio"):
    loan_feat[col] = pd.to_numeric(loan_feat.get(col), errors="coerce")

loan_feat["loan_to_income"] = (loan_feat["amount"] /
                               loan_feat["income_12m"].replace(0, np.nan)).clip(0, 20)
loan_feat["payment_to_surplus"] = (loan_feat["payments"] * 12 /
                                   loan_feat["surplus_12m"].replace(0, np.nan)).clip(0, 20)
loan_feat["default"] = loan["default"].values
loan_feat["status"] = loan["status"].values
loan_feat["loan_year"] = loan_feat["cutoff"].dt.year

CLEAN["rows"]["loan_rows_without_history"] = int(loan_feat["income_12m"].isna().sum())
loan_feat = loan_feat[loan_feat["income_12m"].notna()].copy()
CLEAN["rows"]["loans_final"] = int(len(loan_feat))
loan_feat.to_parquet(OUT / "loans.parquet", index=False)
print(f"loans.parquet: {len(loan_feat):,} loans with history, "
      f"default={loan_feat['default'].mean():.3f}")

# current snapshot for model 1 serving
snap = (account_features(None).merge(
    acct_base.drop(columns=["date_dt", "district_id"], errors="ignore"),
    on="account_id", how="left", suffixes=("", "_acct")))
snap.to_parquet(OUT / "accounts.parquet", index=False)
CLEAN["rows"]["accounts_snapshot"] = int(len(snap))
print(f"accounts.parquet: {len(snap):,} accounts")

pathlib.Path("datasets/berka/clean_report.json").write_text(json.dumps(CLEAN, indent=2))
print("\nclean report:")
for rule, n in sorted(CLEAN["rules"].items(), key=lambda kv: -kv[1]):
    print(f"  {rule:<48s} {n:>9,}")
