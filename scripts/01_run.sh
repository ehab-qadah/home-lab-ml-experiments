#!/usr/bin/env bash
# Train + score. Everything lands in runs/berka (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.run_kumo --parquet-dir data/berka_parquet --out runs/berka --scratch-dir scratch
