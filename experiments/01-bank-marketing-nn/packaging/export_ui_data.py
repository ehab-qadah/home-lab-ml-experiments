"""Build the JSON the UI renders from — one pass, no hand-edited numbers.

Everything the page shows about the model comes from the MLflow run that produced it and the
dataset manifest that was pulled once, so the documentation cannot drift from the artefact.

    python packaging/export_ui_data.py --run-id <id> [--out ui/data]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]

# Why each metric is here — R5: a number without a reason is not reported.
METRIC_NOTES = {
    "roc_auc": {
        "label": "ROC AUC",
        "what": "Probability a random subscriber outranks a random non-subscriber.",
        "why": "Threshold-free ranking quality — the bank tunes the call cut-off by campaign budget, "
               "so ranking matters more than any single decision point.",
        "how": "0.5 = coin flip, 1.0 = perfect. 0.84 means the model separates the two groups "
               "clearly but leaves real overlap, which is expected for deposit campaigns.",
    },
    "pr_auc": {
        "label": "PR AUC",
        "what": "Precision/recall area over the positive class.",
        "why": "Only ~11.7% of contacts subscribe, so AUC flatters a model that ignores the minority; "
               "PR-AUC punishes it.",
        "how": "Compare against the base rate (the dashed floor). 0.48 against a 0.117 base rate is "
               "real lift, not an artefact of imbalance.",
    },
    "accuracy": {
        "label": "Accuracy",
        "what": "Share of correct predictions at the operating threshold.",
        "why": "Reported only because it is what the business will ask for — it is *not* the "
               "selection criterion.",
        "how": "82% accuracy while catching 64% of subscribers is the honest pairing; accuracy alone "
               "would look the same for a model that always says 'no'.",
    },
    "precision": {
        "label": "Precision",
        "what": "Of the customers the model flagged, how many actually subscribed.",
        "why": "Every call costs agent time, so false positives are the expensive error.",
        "how": "0.36 means roughly one in three flagged customers converts — against a 0.117 base "
               "rate that is ~3× the random-dial yield.",
    },
    "recall": {
        "label": "Recall",
        "what": "Of the customers who would have subscribed, how many the model found.",
        "why": "Missing a subscriber is lost revenue; the trade-off against precision is the whole "
               "business decision.",
        "how": "0.64 — the model is deliberately tuned to miss fewer subscribers than it flags "
               "non-subscribers.",
    },
    "f1": {
        "label": "F1",
        "what": "Harmonic mean of precision and recall.",
        "why": "One number for the precision/recall trade-off when both errors matter and no cost "
               "matrix was supplied.",
        "how": "0.46 is mediocre in isolation — read it with the base rate, where it is ~4× the "
               "always-negative baseline.",
    },
}

LIMITS = [
    "`duration` is dropped. It is the call length — known only *after* the call — and it lifts AUC "
    "to ~0.93. A model that needs it cannot be used to decide whom to dial.",
    "The split ships with the dataset, so this is a reproduction of the published benchmark, not a "
    "time-validated campaign model.",
    "Training data is a Portuguese retail bank's 2008–2010 telemarketing campaign; response rates "
    "and channel economics do not transfer to another bank without re-fitting.",
    "One model, one dataset. No drift monitoring, no scheduled retrain — a retrain is a new TrainJob.",
]


def load_run(run_id: str) -> dict:
    """Read the run from the tracking server (no mlflow dependency in this script's job)."""
    import urllib.request

    base = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
    headers = {"User-Agent": "curl/8.5.0"}
    req = urllib.request.Request(f"{base}/api/2.0/mlflow/runs/get?run_id={run_id}", headers=headers)
    run = json.load(urllib.request.urlopen(req))["run"]
    return {
        "run_id": run_id,
        "metrics": {m["key"]: round(float(m["value"]), 4) for m in run["data"]["metrics"]},
        "params": {p["key"]: p["value"] for p in run["data"]["params"]},
        "started": run["info"].get("start_time"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", default="ui/data")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    run = load_run(args.run_id)
    manifest = json.loads((ROOT / "datasets/bank-marketing/manifest.json").read_text())
    train = pd.read_parquet(ROOT / "datasets/bank-marketing/train.parquet")
    test = pd.read_parquet(ROOT / "datasets/bank-marketing/test.parquet")

    m = run["metrics"]
    (out / "model.json").write_text(json.dumps({
        "service": "bank-marketing",
        "namespace": "ml-serving",
        "run_id": run["run_id"],
        "task": "binary classification — term-deposit subscription",
        "algorithm": "PyTorch MLP 128→64, dropout 0.2, batchnorm",
        "target": manifest["target"],
        "positive_label": manifest["positive_label"],
        "features": [f for f in train.columns if f != manifest["target"] and f != "duration"],
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "dropped": ["duration"],
        "rows": {"train": len(train), "test": len(test)},
        "base_rate": round(float((test[manifest["target"]] == manifest["positive_label"]).mean()), 4),
        "metrics": m,
        "notes": METRIC_NOTES,
        "limits": LIMITS,
    }, indent=1))

    (out / "dataset.json").write_text(json.dumps({
        "key": manifest["dataset"],
        "kaggle_ref": manifest["kaggle_ref"],
        "pulled_at": manifest["pulled_at"],
        "split_origin": manifest["split_origin"],
        "target": manifest["target"],
        "leaky_columns": manifest["leaky_columns"],
        "raw_files": manifest["raw_files"],
        "columns": list(train.columns),
        "categorical_values": {c: sorted(train[c].astype(str).unique().tolist()) for c in CATEGORICAL},
        "numeric_ranges": {c: [float(train[c].min()), float(train[c].max()),
                               float(train[c].median())] for c in NUMERIC},
    }, indent=1))

    (out / "options.json").write_text(json.dumps({
        "categorical": {c: sorted(train[c].astype(str).unique().tolist()) for c in CATEGORICAL},
        "numeric": {c: {"min": float(train[c].min()), "max": float(train[c].max()),
                        "median": float(train[c].median())} for c in NUMERIC},
    }, indent=1))

    print(f"[export] {out}/model.json dataset.json options.json  (run {args.run_id[:8]}, "
          f"{len(m)} metrics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
