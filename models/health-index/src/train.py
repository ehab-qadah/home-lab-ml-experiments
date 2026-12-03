"""Financial health indicators (model 3): a documented composite index, not a probability.

There is no "financial health" label anywhere in this dataset, so nothing can be supervised here.
What this builds is a transparent index, 0-100, from seven components that a credit analyst would
recognise, each with a stated weight and direction:

    savings_rate      (25%)  income_synthetic - spend, over income      [higher = better]
    spend_volatility  (15%)  coefficient of variation of monthly spend  [lower  = better]
    utilisation       (15%)  monthly spend / credit limit               [lower  = better]
    debt_to_income    (20%)  total_debt / yearly_income                 [lower  = better]
    buffer_months     (10%)  liquid headroom in months of spend         [higher = better]
    category_diversity(10%)  distinct merchant categories               [higher = better]
    fraud_exposure     (5%)  share of the client's transactions flagged  [lower  = better]

Honesty rails:
  * It is **not** a credit score and the page says so. The one validation that is possible is
    agreement with the bureau-style `credit_score` column the dataset ships — Spearman is reported
    precisely so the reader can see how much the index is a re-derivation and how much is new.
  * Weights are a stated opinion, not fitted to a target. Nothing here is optimised against the
    credit score; if it were, the index would just be a bad copy of it.
"""
from __future__ import annotations

import json
import os
import pathlib

import joblib
import mlflow
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN = ROOT.parent.parent / "datasets/transactions-fraud/clean"
ART = ROOT / "artifacts"
SEED = 42

WEIGHTS = {"savings_rate": 0.25, "spend_volatility": 0.15, "utilisation": 0.15,
           "debt_to_income": 0.20, "buffer_months": 0.10, "category_diversity": 0.10,
           "fraud_exposure": 0.05}
# direction: True = higher raw value is better
HIGHER_IS_BETTER = {"savings_rate": True, "spend_volatility": False, "utilisation": False,
                    "debt_to_income": False, "buffer_months": True, "category_diversity": True,
                    "fraud_exposure": False}

COMPONENTS = ["savings_rate", "spend_volatility", "utilisation", "debt_to_income",
              "buffer_months", "category_diversity", "fraud_exposure"]


def build_components() -> pd.DataFrame:
    panel = pd.read_parquet(CLEAN / "panel_monthly.parquet")
    txn = pd.read_parquet(CLEAN / "transactions.parquet",
                          columns=["client_id", "amount", "credit_limit", "mcc", "is_fraud"])
    monthly = (panel.groupby("client_id")
                 .agg(months=("month_start", "nunique"), spend=("spend", "sum"),
                      spend_sd=("spend", "std"), income=("income_synthetic", "first"),
                      debt=("total_debt", "first"), score=("credit_score", "first"),
                      fraud_n=("fraud_n", "sum"), n_txn=("n_txn", "sum"))
                 .reset_index())
    lim = txn.groupby("client_id")["credit_limit"].first().rename("credit_limit").reset_index()
    cats = txn.groupby("client_id")["mcc"].nunique().rename("category_diversity").reset_index()
    f = monthly.merge(lim, on="client_id", how="left").merge(cats, on="client_id", how="left")

    monthly_spend = f["spend"] / f["months"].clip(lower=1)          # spend is negative
    income_m = f["income"].replace(0, np.nan)
    f["savings_rate"] = ((income_m + monthly_spend) / income_m).clip(-1, 1)
    f["spend_volatility"] = (f["spend_sd"] / f["spend"].abs().replace(0, np.nan)).clip(0, 3)
    f["utilisation"] = (monthly_spend.abs() / f["credit_limit"].replace(0, np.nan)).clip(0, 5)
    f["debt_to_income"] = (f["debt"] / f["income"].replace(0, np.nan)).clip(0, 5)
    f["buffer_months"] = ((income_m + monthly_spend) / monthly_spend.abs().replace(0, np.nan)).clip(-3, 12)
    f["fraud_exposure"] = (f["fraud_n"] / f["n_txn"].clip(lower=1)).clip(0, 1)
    return f.dropna(subset=["savings_rate", "utilisation", "debt_to_income"]).reset_index(drop=True)


def score(df: pd.DataFrame, cuts: dict) -> pd.DataFrame:
    """Map each component to 0..1 via fixed quantile cuts learned on the training population."""
    out = pd.DataFrame(index=df.index)
    for c in COMPONENTS:
        v = df[c].astype(float)
        lo, hi = cuts[c]["p05"], cuts[c]["p95"]
        if hi <= lo:
            hi = lo + 1e-9
        t = ((v - lo) / (hi - lo)).clip(0, 1)
        out[c] = t if HIGHER_IS_BETTER[c] else 1 - t
    out["health_index"] = (out[list(WEIGHTS)] * pd.Series(WEIGHTS)).sum(axis=1) * 100
    return out


def main() -> int:
    from scipy.stats import spearmanr

    np.random.seed(SEED)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "transactions-fraud"))
    f = build_components()
    cuts = {c: {"p05": float(f[c].quantile(0.05)), "p95": float(f[c].quantile(0.95)),
                "median": float(f[c].median())} for c in COMPONENTS}
    scored = score(f, cuts)
    f["health_index"] = scored["health_index"]

    # bands by quantile — the UI shows default/fraud exposure per band as the only outcome check
    f["band"] = pd.qcut(f["health_index"], 4, labels=["D", "C", "B", "A"], duplicates="drop")

    rho, pval = spearmanr(f["health_index"], f["score"].fillna(f["score"].median()))
    band_stats = (f.groupby("band", observed=True)
                    .agg(n=("health_index", "size"), health=("health_index", "mean"),
                         fraud_exposure=("fraud_exposure", "mean"),
                         credit_score=("score", "mean"))
                    .reset_index())

    with mlflow.start_run(run_name="health-index") as run:
        metrics = {"spearman_vs_credit_score": float(rho), "spearman_pvalue": float(pval),
                   "n_clients": float(len(f)), "index_min": float(f["health_index"].min()),
                   "index_max": float(f["health_index"].max()),
                   "index_median": float(f["health_index"].median())}
        for _, row in band_stats.iterrows():
            metrics[f"band_{row['band']}_mean_index"] = float(row["health"])
            metrics[f"band_{row['band']}_fraud_exposure"] = float(row["fraud_exposure"])
        mlflow.log_params({f"w_{k}": v for k, v in WEIGHTS.items()})
        mlflow.log_params({"higher_is_better": json.dumps(HIGHER_IS_BETTER), "seed": SEED})
        mlflow.log_metrics(metrics)
        print("[train] " + json.dumps({k: round(v, 5) for k, v in metrics.items()}))

        ART.mkdir(parents=True, exist_ok=True)
        bundle = {"kind": "composite-index", "weights": WEIGHTS, "cuts": cuts,
                  "higher_is_better": HIGHER_IS_BETTER, "components": COMPONENTS,
                  "band_edges": [float(x) for x in f["health_index"].quantile([0.25, 0.5, 0.75])],
                  "metrics": metrics, "run_id": run.info.run_id}
        joblib.dump(bundle, ART / "health_index.joblib")
        mlflow.log_artifact(str(ART / "health_index.joblib"), artifact_path="models/health-index")
        (ROOT / "bundle.json").write_text(json.dumps({
            "model_slug": "health-index", "task": "composite financial-health index (0-100)",
            "run_id": run.info.run_id, "metrics": metrics, "features": COMPONENTS,
            "weights": WEIGHTS, "bands": band_stats.to_dict(orient="records"),
            "caveat": ("A documented weighted composite, NOT a credit score and NOT a probability. "
                       "Spearman vs the dataset's credit_score shows how much it is a re-derivation."),
        }, indent=2, default=float))
        print(f"[train] run {run.info.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
