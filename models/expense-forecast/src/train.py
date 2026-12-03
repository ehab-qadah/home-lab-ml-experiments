"""Income & expenses forecasting (model 1): 3-month horizon per client, with the income caveat built in.

**The income series is synthetic and the page says so.** This dataset records card purchases, not
salary credits. `users_data.yearly_income` is a static demographic band, so monthly income here is
`yearly_income / 12`, held flat — a constant is not a forecast, and reporting a flat line as a
predicted income would be a lie dressed as a model. What is genuinely forecast is **monthly spend**
(and therefore surplus = synthetic income - spend, which moves only because spend moves).

Method: per-client monthly panel, lag features (l1..l3 spend, rolling mean, transaction count,
online share), LightGBM per horizon (h=1,2,3). Baseline is the strongest naive rule available —
carry last month forward — and the reported skill is `1 - MAE_model / MAE_naive`, per horizon.
A model that cannot beat carry-forward has learned nothing, however good its MAE looks alone.

Rows are built on the full per-client series and then the rows without a forward target are dropped
(ml-work: truncating first makes every `shift(-h)` NaN and the fit dies far from the cause).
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
HORIZONS = (1, 2, 3)
FEATURES = ["spend_l1", "spend_l2", "spend_l3", "spend_roll3", "n_txn_l1", "online_share_l1",
            "avg_ticket_l1", "n_merchants_l1", "income_synthetic", "credit_score"]


def panel() -> pd.DataFrame:
    p = pd.read_parquet(CLEAN / "panel_monthly.parquet")
    p = p.sort_values(["client_id", "month_start"]).reset_index(drop=True)
    g = p.groupby("client_id", sort=False)
    p["spend"] = p["spend"].astype(float)                 # negative = money out
    p["spend_l1"] = g["spend"].shift(1)
    p["spend_l2"] = g["spend"].shift(2)
    p["spend_l3"] = g["spend"].shift(3)
    p["spend_roll3"] = g["spend"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    p["n_txn_l1"] = g["n_txn"].shift(1)
    p["online_share_l1"] = g["online_share"].shift(1)
    p["avg_ticket_l1"] = g["avg_ticket"].shift(1)
    p["n_merchants_l1"] = g["n_merchants"].shift(1)
    for h in HORIZONS:
        p[f"y_h{h}"] = g["spend"].shift(-h)
    return p


def main() -> int:
    from lightgbm import LGBMRegressor
    from sklearn.metrics import mean_absolute_error

    np.random.seed(SEED)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "transactions-fraud"))
    p = panel()

    # time-based split: train on months before the last 6, test on the final 6 months
    cutoff = p["month_start"].max() - pd.DateOffset(months=6)
    train = p[p["month_start"] < cutoff].dropna(subset=FEATURES).copy()
    test = p[p["month_start"] >= cutoff].dropna(subset=FEATURES).copy()

    with mlflow.start_run(run_name="expense-forecast") as run:
        mlflow.log_params({"horizons": list(HORIZONS), "features": ",".join(FEATURES),
                           "split": f"time-based, cutoff {cutoff.date()}", "seed": SEED,
                           "baseline": "carry last month forward",
                           "income": "SYNTHETIC yearly_income/12 (static band, not a flow)"})
        models, metrics = {}, {}
        for h in HORIZONS:
            tr = train.dropna(subset=[f"y_h{h}"]); te = test.dropna(subset=[f"y_h{h}"])
            m = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.9, colsample_bytree=0.8, random_state=SEED,
                              n_jobs=4, verbose=-1)
            m.fit(tr[FEATURES], tr[f"y_h{h}"])
            pred = m.predict(te[FEATURES])
            naive = te["spend_l1"].to_numpy()
            mae = mean_absolute_error(te[f"y_h{h}"], pred)
            mae_naive = mean_absolute_error(te[f"y_h{h}"], naive)
            skill = 1 - mae / mae_naive if mae_naive else 0.0
            models[h] = m
            metrics[f"h{h}_mae"] = float(mae)
            metrics[f"h{h}_mae_naive"] = float(mae_naive)
            metrics[f"h{h}_skill_vs_naive"] = float(skill)
            metrics[f"h{h}_n"] = float(len(te))
            print(f"[train] h{h} mae={mae:,.1f} naive={mae_naive:,.1f} skill={skill:+.3f}")
        mlflow.log_metrics(metrics)

        ART.mkdir(parents=True, exist_ok=True)
        bundle = {"kind": "lgbm-forecast", "models": models, "features": FEATURES,
                  "horizons": list(HORIZONS), "metrics": metrics, "run_id": run.info.run_id,
                  "income_note": "income_synthetic = yearly_income/12, flat"}
        joblib.dump(bundle, ART / "expense_forecast.joblib")
        mlflow.log_artifact(str(ART / "expense_forecast.joblib"), artifact_path="models/expense-forecast")
        (ROOT / "bundle.json").write_text(json.dumps({
            "model_slug": "expense-forecast", "task": "3-month spend forecast per client",
            "run_id": run.info.run_id, "metrics": metrics, "features": FEATURES,
            "horizons": list(HORIZONS),
            "caveat": ("Forecasts SPEND. Income is a synthetic flat band (yearly_income/12), so the "
                       "surplus line moves only because spend moves."),
        }, indent=2, default=float))
        print(f"[train] run {run.info.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
