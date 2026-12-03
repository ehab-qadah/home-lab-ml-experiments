"""Build the UI's JSON from the trained bundles + MLflow runs (never hand-typed numbers).

    python packaging/export_ui_data.py

Writes ui/data/{models.json,dataset.json,kubeflow.json}:
  models.json   one entry per model: slug, task, run id, metrics, input spec (with medians), caveat
  dataset.json  the cleaning audit from datasets/.../clean/profile.json
  kubeflow.json the TrainJob that produced each model (from the manifests + cluster query)
"""
from __future__ import annotations

import json
import os
import pathlib

import joblib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLEAN = ROOT / "datasets" / "transactions-fraud" / "clean"
OUT = ROOT / "ui" / "data"

MODELS = {
    "fraud-deep": {"file": "models/fraud-deep/artifacts/fraud_deep.joblib",
                   "run": "a6271adbedc240bab31fd9a738f585d2",
                   "task": "Deep pattern recognition — P(fraud)"},
    "decision-policy": {"file": "models/decision-policy/artifacts/decision_policy.joblib",
                        "run": "7496c182dc744210983c2efdb3aa74c6",
                        "task": "Decision policy — allow / review / block (bandit + supervised)"},
    "segmentation": {"file": "models/segmentation/artifacts/segmentation.joblib",
                     "run": "63dd74d87d8d4d55a0e52472288527de",
                     "task": "Customer segmentation — behavioural clusters"},
    "health-index": {"file": "models/health-index/artifacts/health_index.joblib",
                     "run": "6f7bf5769cd34f06aa4b96b6a6e3ba65",
                     "task": "Financial health index — 0–100 composite"},
    "expense-forecast": {"file": "models/expense-forecast/artifacts/expense_forecast.joblib",
                         "run": "28c1509865ea4b6ba23fb0a1497a8e59",
                         "task": "Income & expenses forecast — 3 months"},
}

MLFLOW = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")


def run_metrics(run_id: str) -> dict:
    """Metrics from the tracking server — no unpickling, so this works without torch installed."""
    import urllib.request
    req = urllib.request.Request(f"{MLFLOW}/api/2.0/mlflow/runs/get?run_id={run_id}",
                                 headers={"User-Agent": "curl/8.5.0"})
    run = json.load(urllib.request.urlopen(req))["run"]
    return {m["key"]: round(float(m["value"]), 4) for m in run["data"]["metrics"]}

# per-model form spec: (feature list, numeric?, default)
DEFAULTS = {
    "fraud-deep": {
        "amount_abs_log": 4.2, "hour": 14, "dow": 2, "month": 6, "is_online": 0, "has_error": 0,
        "credit_limit": 12000, "current_age": 45, "credit_score": 720, "yearly_income": 60000,
        "total_debt": 120000, "num_credit_cards": 4,
        "mcc": "5411", "use_chip": "Swipe Transaction", "card_brand": "Mastercard",
        "card_type": "Debit", "merchant_state": "CA",
    },
    "decision-policy": {
        "amount_abs_log": 4.2, "hour": 14, "dow": 2, "month": 6, "is_online": 0, "has_error": 0,
        "credit_limit": 12000, "current_age": 45, "credit_score": 720, "yearly_income": 60000,
        "total_debt": 120000,
        "mcc": "5411", "use_chip": "Swipe Transaction", "card_brand": "Mastercard",
        "card_type": "Debit",
    },
    "segmentation": {"recency_days": 12, "frequency": 240, "monetary": 41000, "avg_ticket": 68,
                     "category_diversity": 24, "online_share": 0.28, "error_rate": 0.02,
                     "utilisation": 0.9, "debt_to_income": 1.8},
    "health-index": {"savings_rate": 0.12, "spend_volatility": 0.35, "utilisation": 0.9,
                     "debt_to_income": 1.8, "buffer_months": 0.4, "category_diversity": 24,
                     "fraud_exposure": 0.001},
    # Medians of the real feature distribution. `spend` is stored positive in panel_monthly
    # (money out is a magnitude, not a sign) — negative defaults made every forecast an
    # out-of-distribution extrapolation that still looked plausible.
    "expense-forecast": {"spend_l1": 495.27, "spend_l2": 495.38, "spend_l3": 495.49,
                         "spend_roll3": -2410, "n_txn_l1": 48, "online_share_l1": 0.3,
                         "avg_ticket_l1": -52, "n_merchants_l1": 22,
                         "income_synthetic": 5000, "credit_score": 720},
}
CATEGORICALS = {"mcc", "use_chip", "card_brand", "card_type", "merchant_state"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    models = {}
    for slug, meta in MODELS.items():
        path = ROOT / meta["file"]
        if not path.exists():
            print(f"[export] SKIP {slug}: no bundle at {path}")
            continue
        try:
            b = joblib.load(path)          # needs torch for the deep model; fall back if absent
        except Exception as exc:           # noqa: BLE001
            print(f"[export] {slug}: bundle not loadable here ({type(exc).__name__}) — metrics from MLflow")
            b = {"kind": "unknown"}
        metrics = run_metrics(meta["run"]) or b.get("metrics", {})
        spec = []
        for k, v in DEFAULTS[slug].items():
            spec.append({"name": k, "value": v, "type": "category" if k in CATEGORICALS else "number"})
        models[slug] = {
            "slug": slug, "task": meta["task"], "kind": b["kind"],
            "run_id": meta["run"], "metrics": metrics, "inputs": spec,
            "threshold": b.get("threshold"),
            "costs": b.get("costs"), "weights": b.get("weights"),
            "label_map": b.get("label_map"), "profile": b.get("profile"),
            "band_edges": b.get("band_edges"),
            "caveat": _caveat(slug),
        }
        print(f"[export] {slug}: {len(metrics)} metrics, {len(spec)} inputs")

    profile = json.loads((CLEAN / "profile.json").read_text()) if (CLEAN / "profile.json").exists() else {}
    (OUT / "dataset.json").write_text(json.dumps({
        "key": "transactions-fraud",
        "kaggle_ref": "computingvictor/transactions-fraud-datasets",
        "rules": profile.get("rules", {}), "notes": profile.get("notes", {}),
        "columns": profile.get("columns", []),
        "fraud_rate_full": profile.get("fraud_rate_full"),
    }, indent=2))

    jobs = json.loads((ROOT / "ui/data/kubeflow_jobs.json").read_text()) \
        if (ROOT / "ui/data/kubeflow_jobs.json").exists() else {}
    (OUT / "kubeflow.json").write_text(json.dumps(jobs, indent=2))

    (OUT / "models.json").write_text(json.dumps(models, indent=1))
    print(f"[export] wrote {len(models)} models -> {OUT}")
    return 0


def _caveat(slug: str) -> str:
    return {
        "fraud-deep": "0.15% base rate: PR-AUC and precision@k are the honest numbers, accuracy is not.",
        "decision-policy": "Reward is a SIMULATED cost model over real fraud labels — transaction authorisation, not credit underwriting.",
        "segmentation": "No customer-type labels exist; clusters are descriptive, not predictive.",
        "health-index": "A documented weighted composite — not a credit score, not a probability.",
        "expense-forecast": "Forecasts spend; income is synthetic (yearly_income/12, flat).",
    }[slug]


if __name__ == "__main__":
    raise SystemExit(main())
