#!/usr/bin/env bash
# Pull the dataset and record the sha256 of every raw file in datasets/<key>/MANIFEST.json.
# Runs as root because the Kaggle token is 0600 on another uid; hands ownership back to 10000.
source "$(dirname "$0")/_common.sh"
ds="${1:-${DATASET}}"

docker run --rm -v "${HOST_DIR}:/app" -v "${KAGGLE_DIR}:/kaggle:ro" \
  -e KAGGLE_CONFIG_DIR=/kaggle -w /app "${IMAGE}" \
  python -m src.pull "${ds}"

docker run --rm -v "${HOST_DIR}:/app" alpine chown -R 10000:10000 /app/datasets
echo "[pull] datasets owned by uid 10000"
