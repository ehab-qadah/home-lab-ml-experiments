"""Build the modelling frame from Home Credit's nine tables.

Data preparation, not training: this runs as a plain container job and writes parquet. Training
(R8) reads the parquet from `s3://datasets/home-credit/clean/` inside a Kubeflow TrainJob.

Every rule is named and counted, because a silent filter is the failure mode this dataset invites:
five grains, 27M-row monthly snapshots, and categorical columns whose codes are easy to get wrong.
Aggregates are computed over the **whole** history and then joined — truncating first changes what
`count` means.

Output:
    clean/train.parquet   application_train + aggregates (carries TARGET)
    clean/test.parquet    application_test  + the same aggregates
    clean/profile.json    counts and the target rate, for docs/01
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[3] / "datasets" / "home-credit"
CLEAN = RAW / "clean"

# DAYS_EMPLOYED uses 365243 as "not employed" — 1000 years. Left in, it becomes the strongest
# numeric column in the model and means nothing.
SENTINEL_EMPLOYED = 365243
IDS = ("SK_ID_CURR", "SK_ID_BUREAU", "SK_ID_PREV")


def _log(name: str, before: int, after: int) -> None:
    print(f"  {name:<34s} {before:>10,} -> {after:>10,}  ({after - before:+,})")


def load_application() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = pd.read_csv(RAW / "application_train.csv", low_memory=False)
    te = pd.read_csv(RAW / "application_test.csv", low_memory=False)
    out = []
    for df in (tr, te):
        n = len(df)
        emp = df["DAYS_EMPLOYED"] == SENTINEL_EMPLOYED
        df.loc[emp, "DAYS_EMPLOYED"] = float("nan")
        df["FLAG_EMPLOYED_SENTINEL"] = emp.astype("int8")
        _log("DAYS_EMPLOYED sentinel -> NaN", n, int(emp.sum()))

        # Ratios the winners all used: affordability, not raw amounts.
        df["CREDIT_ANNUITY_RATIO"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, pd.NA)
        df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, pd.NA)
        df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, pd.NA)
        df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, pd.NA)
        df["DAYS_EMPLOYED_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"].replace(0, pd.NA)
        df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
        out.append(df)
    return out[0], out[1]


def agg_bureau() -> pd.DataFrame:
    b = pd.read_csv(RAW / "bureau.csv", usecols=[
        "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG"])

    g = b.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "BB_CREDIT_COUNT": g.size(),
        "BB_ACTIVE_COUNT": b[b["CREDIT_ACTIVE"] == "Active"].groupby("SK_ID_CURR").size(),
        "BB_CLOSED_COUNT": b[b["CREDIT_ACTIVE"] == "Closed"].groupby("SK_ID_CURR").size(),
        "BB_DAYS_CREDIT_MEAN": g["DAYS_CREDIT"].mean(),
        "BB_DAYS_CREDIT_MAX": g["DAYS_CREDIT"].max(),
        "BB_DEBT_SUM": g["AMT_CREDIT_SUM_DEBT"].sum(),
        "BB_CREDIT_SUM": g["AMT_CREDIT_SUM"].sum(),
        "BB_MAX_OVERDUE": g["AMT_CREDIT_MAX_OVERDUE"].max(),
        "BB_PROLONG_SUM": g["CNT_CREDIT_PROLONG"].sum(),
        "BB_OVERDUE_COUNT": b[b["CREDIT_DAY_OVERDUE"] > 0].groupby("SK_ID_CURR").size(),
    })
    out["BB_UTILISATION"] = out["BB_DEBT_SUM"] / out["BB_CREDIT_SUM"].replace(0, pd.NA)
    _log("bureau aggregated", len(b), len(out))

    # Monthly status codes: 1-5 are days-past-due buckets, C closed, X unknown. The share of months
    # spent in 2+ is the "was this person ever seriously late" signal.
    bb = pd.read_csv(RAW / "bureau_balance.csv")
    bb = bb.merge(b[["SK_ID_BUREAU", "SK_ID_CURR"]], on="SK_ID_BUREAU", how="left")
    bad = bb["STATUS"].isin(["2", "3", "4", "5"])
    gb = bb.groupby("SK_ID_CURR")
    extra = pd.DataFrame({
        "BB_MONTHS": gb.size(),
        "BB_BAD_MONTHS": bb[bad].groupby("SK_ID_CURR").size(),
    })
    extra["BB_BAD_SHARE"] = extra["BB_BAD_MONTHS"] / extra["BB_MONTHS"]
    _log("bureau_balance aggregated", len(bb), len(extra))
    return out.join(extra, how="outer")


def agg_previous() -> pd.DataFrame:
    p = pd.read_csv(RAW / "previous_application.csv", usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
        "AMT_ANNUITY", "DAYS_DECISION", "CNT_PAYMENT", "RATE_INTEREST_PRIMARY"])
    g = p.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "PA_COUNT": g.size(),
        "PA_AMT_APPLICATION_SUM": g["AMT_APPLICATION"].sum(),
        "PA_AMT_CREDIT_MEAN": g["AMT_CREDIT"].mean(),
        "PA_ANNUITY_MEAN": g["AMT_ANNUITY"].mean(),
        "PA_DAYS_DECISION_MEAN": g["DAYS_DECISION"].mean(),
        "PA_DAYS_DECISION_MAX": g["DAYS_DECISION"].max(),
        "PA_TERM_MEAN": g["CNT_PAYMENT"].mean(),
        "PA_RATE_MEAN": g["RATE_INTEREST_PRIMARY"].mean(),
        "PA_APPROVED": p[p["NAME_CONTRACT_STATUS"] == "Approved"].groupby("SK_ID_CURR").size(),
        "PA_REFUSED": p[p["NAME_CONTRACT_STATUS"] == "Refused"].groupby("SK_ID_CURR").size(),
    })
    out["PA_APPROVAL_RATE"] = out["PA_APPROVED"] / out["PA_COUNT"].replace(0, pd.NA)
    out["PA_CREDIT_RATIO"] = out["PA_AMT_CREDIT_MEAN"] / out["PA_AMT_APPLICATION_SUM"].replace(0, pd.NA)
    _log("previous_application aggregated", len(p), len(out))
    return out


def agg_installments() -> pd.DataFrame:
    """Punctuality, not amounts. DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT > 0 means paid late."""
    d = pd.read_csv(RAW / "installments_payments.csv", usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"])
    d["LATE_DAYS"] = d["DAYS_ENTRY_PAYMENT"] - d["DAYS_INSTALMENT"]
    d["PAY_RATIO"] = d["AMT_PAYMENT"] / d["AMT_INSTALMENT"].replace(0, pd.NA)
    late = d["LATE_DAYS"] > 0
    g = d.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "INS_COUNT": g.size(),
        "INS_LATE_MEAN": g["LATE_DAYS"].mean(),
        "INS_LATE_MAX": g["LATE_DAYS"].max(),
        "INS_LATE_COUNT": d[late].groupby("SK_ID_CURR").size(),
        "INS_PAY_RATIO_MEAN": g["PAY_RATIO"].mean(),
        "INS_UNDERPAY_MEAN": d.assign(U=d["AMT_INSTALMENT"] - d["AMT_PAYMENT"])
                              .groupby("SK_ID_CURR")["U"].mean(),
    })
    out["INS_LATE_SHARE"] = out["INS_LATE_COUNT"] / out["INS_COUNT"].replace(0, pd.NA)
    _log("installments aggregated", len(d), len(out))
    return out


def agg_pos_cash() -> pd.DataFrame:
    d = pd.read_csv(RAW / "POS_CASH_balance.csv", usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
        "SK_DPD", "SK_DPD_DEF", "NAME_CONTRACT_STATUS"])
    g = d.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "POS_MONTHS": g.size(),
        "POS_DPD_MEAN": g["SK_DPD"].mean(),
        "POS_DPD_MAX": g["SK_DPD"].max(),
        "POS_DPD_DEF_MAX": g["SK_DPD_DEF"].max(),
        "POS_TERM_MEAN": g["CNT_INSTALMENT"].mean(),
        "POS_REMAINING_MEAN": g["CNT_INSTALMENT_FUTURE"].mean(),
        "POS_COMPLETED": d[d["NAME_CONTRACT_STATUS"] == "Completed"]
                          .groupby("SK_ID_CURR").size(),
    })
    out["POS_COMPLETION_RATE"] = out["POS_COMPLETED"] / out["POS_MONTHS"].replace(0, pd.NA)
    _log("POS_CASH aggregated", len(d), len(out))
    return out


def agg_credit_card() -> pd.DataFrame:
    d = pd.read_csv(RAW / "credit_card_balance.csv", usecols=[
        "SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_PAYMENT_CURRENT", "AMT_DRAWINGS_CURRENT", "SK_DPD", "SK_DPD_DEF"])
    d["UTIL"] = d["AMT_BALANCE"] / d["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, pd.NA)
    g = d.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "CC_MONTHS": g.size(),
        "CC_BALANCE_MEAN": g["AMT_BALANCE"].mean(),
        "CC_BALANCE_MAX": g["AMT_BALANCE"].max(),
        "CC_UTIL_MEAN": g["UTIL"].mean(),
        "CC_UTIL_MAX": g["UTIL"].max(),
        "CC_PAYMENT_MEAN": g["AMT_PAYMENT_CURRENT"].mean(),
        "CC_DRAWINGS_MEAN": g["AMT_DRAWINGS_CURRENT"].mean(),
        "CC_DPD_MAX": g["SK_DPD"].max(),
        "CC_DPD_MEAN": g["SK_DPD"].mean(),
    })
    _log("credit_card aggregated", len(d), len(out))
    return out


def main() -> int:
    CLEAN.mkdir(parents=True, exist_ok=True)
    print("[prepare] application")
    tr, te = load_application()

    blocks = {}
    for name, fn in [("bureau", agg_bureau), ("previous", agg_previous),
                     ("installments", agg_installments), ("pos_cash", agg_pos_cash),
                     ("credit_card", agg_credit_card)]:
        print(f"[prepare] {name}")
        blocks[name] = fn()

    def join(df: pd.DataFrame) -> pd.DataFrame:
        for block in blocks.values():
            # Left join on the application row: a client with no history keeps NaN, which LightGBM
            # treats as "missing" rather than as zero. Zero would claim "no bureau debt" for
            # someone we simply have no record of.
            df = df.join(block, on="SK_ID_CURR")
        return df

    tr, te = join(tr), join(te)
    for df in (tr, te):
        for c in IDS:
            if c in df.columns:
                df.drop(columns=c, inplace=True)

    tr.to_parquet(CLEAN / "train.parquet", index=False)
    te.to_parquet(CLEAN / "test.parquet", index=False)

    profile = {
        "rows_train": int(len(tr)),
        "rows_test": int(len(te)),
        "columns": int(tr.shape[1]),
        "target_rate": round(float(tr["TARGET"].mean()), 5),
        "positives": int(tr["TARGET"].sum()),
        "aggregate_blocks": {k: int(v.shape[1]) for k, v in blocks.items()},
        "days_employed_sentinel_nulled": int(tr.get("FLAG_EMPLOYED_SENTINEL", pd.Series(dtype=int)).sum()),
        "null_extension_source_1": round(float(tr["EXT_SOURCE_1"].isna().mean()), 4),
        "notes": "Home Credit: 9 tables aggregated onto SK_ID_CURR; no rows dropped.",
    }
    (CLEAN / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
