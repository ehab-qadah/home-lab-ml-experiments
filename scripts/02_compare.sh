#!/usr/bin/env bash
# Compare against the LightGBM baseline read from MLflow.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.compare --kumo-metrics runs/berka/metrics.json \
  --tracking-uri "${MLFLOW_TRACKING_URI:-http://mlflow:5000}" \
  --experiment berka-credit --run-prefix pd-loan \
  --out runs/comparison.json
