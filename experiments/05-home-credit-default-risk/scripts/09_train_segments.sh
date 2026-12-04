#!/usr/bin/env bash
# Train the unsupervised segmentation, log to MLflow, publish the bundle to
# s3://models/home-credit-default-risk/<run_id>.
source "$(dirname "$0")/_common.sh"
extra=("$@")

docker run --rm --network ehabnet --user 10000:10000 \
  -v "${HOST_DIR}:/app" -w /app --env-file "${PLATFORM_ENV}" \
  -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  "${IMAGE}" python -m src.train_segments --config configs/segmentation.yaml "${extra[@]}"

docker run --rm -v "${HOST_DIR}:/app" alpine chown -R 10000:10000 /app/artifacts 2>/dev/null || true
