"""Put this run's numbers next to the LightGBM baseline, and say what the comparison is worth.

The baseline figures are read from MLflow (experiment ``berka-credit``, run ``pd-loan-lgbm``)
rather than copied out of a README, so re-running the baseline moves this table.

The two evaluation protocols are **not** the same and the output says so explicitly:

* baseline: ``StratifiedGroupKFold`` over all 682 loans, metrics from out-of-fold scores;
* this POC: the single held-out third Kumo holds out (SPLIT == 2).

A like-for-like comparison would re-fit the baseline on Kumo's train split. That is a
deliberate TODO, not a claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import urllib.request

METRIC_KEYS = ("roc_auc", "pr_auc", "ks", "brier")


def mlflow_baseline(tracking_uri: str, experiment: str, run_name_prefix: str) -> dict:
    def post(path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            f"{tracking_uri.rstrip('/')}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    experiments = post(
        "/api/2.0/mlflow/experiments/search", {"max_results": 200}
    )["experiments"]
    found = [e for e in experiments if e["name"] == experiment]
    if not found:
        raise LookupError(f"MLflow has no experiment named {experiment!r}")

    runs = post(
        "/api/2.0/mlflow/runs/search",
        {"experiment_ids": [found[0]["experiment_id"]], "max_results": 200},
    )["runs"]
    matches = [
        r for r in runs if (r["info"].get("run_name") or "").startswith(run_name_prefix)
    ]
    if not matches:
        raise LookupError(f"no run starting {run_name_prefix!r} in {experiment!r}")

    run = max(matches, key=lambda r: r["info"]["start_time"])
    metrics = {m["key"]: float(m["value"]) for m in run["data"].get("metrics", [])}
    params = {p["key"]: p["value"] for p in run["data"].get("params", [])}

    baseline = {
        "source": "mlflow",
        "experiment": experiment,
        "run_id": run["info"]["run_id"],
        "run_name": run["info"].get("run_name"),
        "protocol": "StratifiedGroupKFold out-of-fold over all loans",
        "n": int(float(metrics.get("lgbm_n", 0))),
        "base_rate": round(metrics.get("lgbm_base_rate", float("nan")), 4),
        "threshold": metrics.get("lgbm_threshold"),
        "features": params.get("features"),
        "metrics": {
            "roc_auc": round(metrics.get("lgbm_roc_auc", float("nan")), 4),
            "pr_auc": round(metrics.get("lgbm_pr_auc", float("nan")), 4),
            "ks": round(metrics.get("lgbm_ks", float("nan")), 4),
            "brier": round(metrics.get("lgbm_brier", float("nan")), 4),
        },
        "logistic_roc_auc": round(metrics.get("logistic_roc_auc", float("nan")), 4),
    }
    return baseline


def main(kumo_metrics: Path, tracking_uri: str, experiment: str, run_prefix: str,
         out: Path, baseline_json: Path | None, summary: Path | None = None) -> dict:
    kumo = json.loads(kumo_metrics.read_text())
    if summary and summary.exists():
        aggregated = json.loads(summary.read_text())
        kumo = {
            **kumo,
            **{key: aggregated["metrics"][key]["mean"] for key in METRIC_KEYS},
            "spread": {key: aggregated["metrics"][key]["spread"] for key in METRIC_KEYS},
            "runs": aggregated["runs"],
        }
    if baseline_json and baseline_json.exists():
        baseline = json.loads(baseline_json.read_text())
    else:
        baseline = mlflow_baseline(tracking_uri, experiment, run_prefix)

    deltas = {
        key: round(kumo[key] - baseline["metrics"][key], 4)
        for key in METRIC_KEYS
        if key in kumo and key in baseline["metrics"]
    }

    comparison = {
        "kumo": {
            "protocol": "Kumo Engine single held-out third (SPLIT == 2)",
            "n": kumo["rows"],
            "positives": kumo["positives"],
            "base_rate": kumo["base_rate"],
            "features": "none hand-built (graph context)",
            "metrics": {k: kumo[k] for k in METRIC_KEYS},
        },
        "baseline": baseline,
        "delta_kumo_minus_baseline": deltas,
        "comparable": False,
        "why_not_comparable": (
            "Different evaluation protocols and different n: the baseline reports grouped-CV "
            "out-of-fold numbers over all loans, this run reports a single held-out third. "
            "Treat the deltas as directional only; a like-for-like test re-fits the baseline "
            "on Kumo's train split."
        ),
        "verdict": None,
    }
    auc_delta = deltas.get("roc_auc")
    spread = (kumo.get("spread") or {}).get("roc_auc")
    if auc_delta is not None:
        if spread is not None and spread >= abs(auc_delta):
            verdict = (
                f"inconclusive: the run-to-run ROC-AUC spread ({spread:.4f}) is wider than the "
                f"{auc_delta:+.4f} difference, so this sample cannot separate the two"
            )
        elif auc_delta > 0.02:
            verdict = "promising: beats the hand-featured baseline on ROC-AUC by more than 0.02"
        elif auc_delta > -0.02:
            verdict = "parity: within 0.02 ROC-AUC of a tuned, hand-featured model"
        else:
            verdict = "loses: more than 0.02 ROC-AUC below the hand-featured baseline"
        comparison["verdict"] = verdict

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kumo-metrics", type=Path, default=Path("runs/berka/metrics.json"))
    parser.add_argument("--tracking-uri", default="http://mlflow:5000")
    parser.add_argument("--experiment", default="berka-credit")
    parser.add_argument("--run-prefix", default="pd-loan")
    parser.add_argument("--baseline-json", type=Path, default=None,
                        help="use a cached baseline instead of querying MLflow")
    parser.add_argument("--summary", type=Path, default=None,
                        help="aggregated runs (src.aggregate) to compare the mean instead of one run")
    parser.add_argument("--out", type=Path, default=Path("runs/comparison.json"))
    args = parser.parse_args()
    main(args.kumo_metrics, args.tracking_uri, args.experiment, args.run_prefix,
         args.out, args.baseline_json, args.summary)
