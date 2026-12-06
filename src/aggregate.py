"""Aggregate repeated runs into one number with its spread.

At 83 held-out loans and 7 positives a single ROC-AUC moves by ~0.01 between runs on the
same data, which is the same size as the difference this POC is trying to measure. Reporting
one run's number would be dressing noise up as a result, so the runner is repeated and the
range is reported alongside the mean.

Usage: ``python -m src.aggregate runs/berka-s1 runs/berka-s2 runs/berka-s3 --out runs/summary.json``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("roc_auc", "pr_auc", "ks", "brier")


def main(run_dirs: list[Path], out: Path) -> dict:
    runs = []
    for directory in run_dirs:
        metrics_path = directory / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)
        runs.append(json.loads(metrics_path.read_text()))

    summary = {
        "runs": len(runs),
        "rows_per_run": [r["rows"] for r in runs],
        "positives_per_run": [r["positives"] for r in runs],
        "metrics": {},
        "cost_thresholds": [r.get("cost_threshold") for r in runs],
    }
    for key in KEYS:
        values = np.array([r[key] for r in runs], dtype=float)
        summary["metrics"][key] = {
            "mean": round(float(values.mean()), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
            "spread": round(float(values.max() - values.min()), 4),
            "values": [round(float(v), 4) for v in values],
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/summary.json"))
    args = parser.parse_args()
    main(args.runs, args.out)
