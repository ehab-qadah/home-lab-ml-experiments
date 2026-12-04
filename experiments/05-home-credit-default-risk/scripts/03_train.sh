#!/usr/bin/env bash
# Train, log to MLflow, and publish the serving bundle to s3://models/home-credit-default-risk/<run_id>.
# On ehabnet so `mlflow`/`seaweedfs` resolve; as uid 10000 so artifacts stay writable.
source "$(dirname "$0")/_common.sh"
take_lock
extra=("$@")

docker run --rm --network ehabnet --user 10000:10000 \
  -v "${HOST_DIR}:/app" -w /app --env-file "${PLATFORM_ENV}" \
  -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  "${IMAGE}" python -m src.train --config "${CONFIG}" "${extra[@]}"

docker run --rm -v "${HOST_DIR}:/app" alpine chown -R 10000:10000 /app/artifacts 2>/dev/null || true

# Publish the newest bundle so the predictor can fetch it by run id.
run_dir="$(ls -1t "${HOST_DIR}/artifacts" 2>/dev/null | head -1 || true)"
if [[ -n "${run_dir}" ]]; then
  docker run --rm --network ehabnet --user 10000:10000 \
    -v "${HOST_DIR}:/app" -w /app --env-file "${PLATFORM_ENV}" "${IMAGE}" \
    python -m src.publish --bundle-dir "artifacts/${run_dir}" --run-id "${run_dir}" \
    --dataset "${SERVICE}" --config "${CONFIG}"
fi
