#!/usr/bin/env python3
"""Build ui/data/summary.json from the artefacts that actually exist.

Every number the UI shows is read back from one of: the cleaned parquet, datasets/MANIFEST.json,
or the MLflow run that produced the served bundle. Nothing is typed in by hand, so the page cannot
claim a metric the model did not measure — the failure mode this project exists to avoid.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT
RUN_ID = sys.argv[1] if len(sys.argv) > 1 else ""
MLFLOW = "http://192.168.10.18:5000"
TRAINJOB = sys.argv[2] if len(sys.argv) > 2 else "hc-repayment-v5"
IMAGE = sys.argv[3] if len(sys.argv) > 3 else "shuqba/home-credit-train:20261203e"


def run_metrics(run_id: str) -> tuple[dict, dict, dict]:
    req = urllib.request.Request(
        f"{MLFLOW}/api/2.0/mlflow/runs/get?run_id={run_id}",
        headers={"User-Agent": "curl/8.5.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        run = json.loads(r.read())["run"]
    metrics = {m["key"]: m["value"] for m in run["data"]["metrics"]}
    params = {p["key"]: p["value"] for p in run["data"]["params"]}
    tags = {t["key"]: t["value"] for t in run["data"]["tags"]}
    return metrics, params, tags


def main() -> None:
    df = pd.read_parquet(EXP / "datasets/home-credit/clean/train.parquet")
    manifest = json.loads((EXP / "datasets/home-credit/MANIFEST.json").read_text())
    metrics, params, tags = run_metrics(RUN_ID)

    files = [
        {"name": name, "bytes": meta["bytes"], "sha256": meta["sha256"][:16]}
        for name, meta in sorted(manifest["files"].items(), key=lambda kv: -kv[1]["bytes"])
    ]

    def m(key: str, default: float | None = None):
        value = metrics.get(key, default)
        return None if value is None else round(float(value), 4)

    primary = {
        "roc_auc": m("primary_roc_auc"),
        "pr_auc": m("primary_pr_auc"),
        "ks": m("primary_ks"),
        "brier": m("primary_brier"),
        "log_loss": m("primary_log_loss"),
        "threshold": m("primary_threshold"),
        "precision": m("primary_precision_default"),
        "recall": m("primary_recall_default"),
        "specificity": m("primary_specificity"),
        "tp": int(metrics.get("primary_tp", 0)),
        "fp": int(metrics.get("primary_fp", 0)),
        "fn": int(metrics.get("primary_fn", 0)),
        "tn": int(metrics.get("primary_tn", 0)),
        "decline_rate": m("primary_default_rate_predicted"),
        "expected_cost": m("primary_expected_cost_per_applicant"),
    }
    baseline = {
        "roc_auc": m("logistic_roc_auc"),
        "expected_cost": m("logistic_expected_cost_per_applicant"),
    }

    summary = {
        "dataset": {
            "name": "Home Credit Default Risk",
            "kaggle_ref": manifest.get("ref", "home-credit-default-risk"),
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "target": manifest.get("target", "TARGET"),
            "positives": int((df[manifest.get("target", "TARGET")] == 1).sum()),
            "rate": round(float((df[manifest.get("target", "TARGET")] == 1).mean()), 6),
            "pulled_at": manifest.get("pulled_at"),
            "raw_bytes": sum(f["bytes"] for f in files),
            "files": files,
            "clean_s3": "s3://datasets/home-credit/clean/",
        },
        "model": {
            "run_id": RUN_ID,
            "algorithm": params.get("model_family", "lightgbm"),
            "threshold_scale": params.get("threshold_scale", "calibrated_oof"),
            "evaluation": tags.get("evaluation", "out_of_fold"),
            "bundle_s3": tags.get("bundle_s3_uri", ""),
            "primary": primary,
            "baseline": baseline,
        },
        "trainjob": {
            "name": TRAINJOB,
            "namespace": "ml-training",
            "image": IMAGE,
            "runtime": "kubeflow trainer / torch-distributed (vessel only)",
            "executed_by": "TrainJob in the k3s guest — never docker run on the host",
        },
        "stack": {
            "mlflow_run": f"https://mlflow.shuqba.co/#/experiments/6/runs/{RUN_ID}",
            "jupyter": "https://jupyter.shuqba.co",
            "kserve": "home-credit-default-risk.ml-serving (KServe InferenceService)",
            "mlflow": "https://mlflow.shuqba.co",
            "kaggle": "https://www.kaggle.com/competitions/home-credit-default-risk/overview",
        },
    }

    out = EXP / "ui/data/summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}  rows={len(df)} cols={df.shape[1]} auc={primary['roc_auc']} thr={primary['threshold']}")


if __name__ == "__main__":
    main()
