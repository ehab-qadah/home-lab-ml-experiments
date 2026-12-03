"""Model 1 — forecast a customer's income, spending and surplus for the next 3 months.

    python -m src.train            # from models/income-forecast/

Design, and why:

* **One model per metric, three outputs each** (MultiOutputRegressor over LightGBM): income,
  spending and surplus are forecast independently, so a bad month in one does not have to
  contaminate the other two. 158k account-months on CPU keeps this under a minute.
* **Time-based split, not random**: train on account-months before 1998-07, test after. A random
  split would let the model see the future of the same account.
* **Seasonal-naive baseline is mandatory**: "carry last month forward". A forecaster that cannot
  beat that is a very expensive way to say 'no change', so the skill score is reported per metric.
* The target is the *cash-flow proxy* defined in data_prep (credits vs debits), not salary.
"""
from __future__ import annotations

import os
import json
import pathlib

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN = ROOT.parent.parent / "datasets/berka/clean"
BUNDLE_DIR = ROOT / "artifacts"
MODEL_SLUG = "income-forecast"
METRICS = ["income", "spending", "surplus"]
CUTOFF = pd.Timestamp("1998-07-01")          # train < cutoff <= test

cfg = json.loads((ROOT / "configs" / "income-forecast.json").read_text())


def load() -> pd.DataFrame:
    df = pd.read_parquet(CLEAN / "monthly_panel.parquet")
    df["month"] = pd.to_datetime(df["month"])
    return df.sort_values(["account_id", "month"]).reset_index(drop=True)


def feature_cols(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns
            if c.startswith(("income_", "spending_", "surplus_"))
            or c in ("n_income", "n_spend", "month_num", "year")]
    cols = [c for c in cols if not c.startswith("y")]
    return sorted(set(cols))


def build(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_num"] = df["month"].dt.month
    df["year"] = df["month"].dt.year
    return df


def main() -> int:
    df = build(load())
    feats = feature_cols(df)
    targets = [f"y{h}_{m}" for h in (1, 2, 3) for m in METRICS]

    train = df[df["month"] < CUTOFF]
    test = df[df["month"] >= CUTOFF]
    print(f"panel: {len(df):,} account-months | train={len(train):,} test={len(test):,} "
          f"| cutoff={CUTOFF.date()} | features={len(feats)}")

    results: dict = {}
    preds: dict[str, np.ndarray] = {}
    baseline: dict[str, np.ndarray] = {}

    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "berka-credit"))
    with mlflow.start_run(run_name=f"{MODEL_SLUG}-lgbm") as run:
        mlflow.log_params({
            "model": "lightgbm-multioutput", "features": len(feats),
            "targets": len(targets), "cutoff": str(CUTOFF.date()),
            "n_train": len(train), "n_test": len(test),
            **{f"lgbm_{k}": v for k, v in cfg["lgbm"].items()},
        })

        for metric in METRICS:
            y_cols = [f"y{h}_{metric}" for h in (1, 2, 3)]
            model = MultiOutputRegressor(lgb.LGBMRegressor(**cfg["lgbm"]), n_jobs=3)
            model.fit(train[feats], train[y_cols])
            p = model.predict(test[feats])

            # seasonal-naive: repeat the last observed value for all three horizons
            naive = np.repeat(test[[f"{metric}_lag1"]].to_numpy(), 3, axis=1)

            m = {
                "mae": float(mean_absolute_error(test[y_cols], p)),
                "rmse": float(np.sqrt(mean_squared_error(test[y_cols], p))),
                "r2": float(r2_score(test[y_cols], p)),
                "naive_mae": float(mean_absolute_error(test[y_cols], naive)),
                **{f"mae_h{h}": float(mean_absolute_error(test[y_cols[h - 1]], p[:, h - 1]))
                   for h in (1, 2, 3)},
            }
            m["skill_vs_naive"] = float(1 - m["mae"] / m["naive_mae"]) if m["naive_mae"] else 0.0
            results[metric] = m
            preds[metric] = p
            baseline[metric] = naive
            mlflow.log_metrics({f"{metric}_{k}": v for k, v in m.items()})
            print(f"{metric:9s} MAE={m['mae']:9.2f} naive={m['naive_mae']:9.2f} "
                  f"skill={m['skill_vs_naive']:+.3f} r2={m['r2']:+.3f}")

            bundle_path = BUNDLE_DIR / MODEL_SLUG / f"{metric}.joblib"
            bundle_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "features": feats, "metric": metric,
                         "metrics": m, "run_id": run.info.run_id}, bundle_path)

        out = {
            "model_slug": MODEL_SLUG, "task": "forecast", "dataset": "berka",
            "horizon_months": 3, "metrics_named": METRICS,
            "run_id": run.info.run_id, "features": feats,
            "results": results,
            "kind": "cash_flow_proxy",
            "caveat": ("income/spending here are credit-vs-debit cash flows, not salary; "
                       "the forecast is conditional on behaviour staying similar"),
            "trained_at": pd.Timestamp.utcnow().isoformat(timespec="seconds") + "Z",
        }
        (ROOT / "bundle.json").write_text(json.dumps(out, indent=2))
        mlflow.log_dict(out, "models/income-forecast/bundle.json")
        mlflow.set_tags({"dataset": "berka", "stage": "candidate",
                         "target": "income/spending/surplus next 3 months"})
        print(f"[train] run {run.info.run_id} -> {ROOT/'bundle.json'}")
        print(json.dumps({k: round(v["skill_vs_naive"], 3) for k, v in results.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
