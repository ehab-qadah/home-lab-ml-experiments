#!/usr/bin/env bash
# Berka CSVs -> Parquet. Idempotent: re-runs overwrite data/berka_parquet.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${BERKA_RAW:-/opt/data/Herms_work_repo/home-lab-ml-experiments/experiments/03-berka-credit/datasets/berka/raw}"
python -m src.prepare --raw-dir "$RAW" --out-dir data/berka_parquet
