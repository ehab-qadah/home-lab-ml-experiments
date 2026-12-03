#!/usr/bin/env bash
# The strong check: score the same rows locally from the bundle and remotely from the endpoint,
# then require the two to agree. Catches an inverted class order that a smoke test cannot.
# Usage: ./07_verify.sh <mlflow_run_id>
source "$(dirname "$0")/_common.sh"
run_id="${1:?usage: 07_verify.sh <mlflow_run_id>}"
host_hdr="${SERVICE}-${NAMESPACE:-ml-serving}.kserve.shuqba.co"
url="${GATEWAY:-http://192.168.10.121}"

# segmentation bundles live under artifacts/segments/, supervised ones under artifacts/
if [[ -d "artifacts/segments/${run_id}" ]]; then
  bundle="artifacts/segments/${run_id}"
else
  bundle="artifacts/${run_id}"
fi

docker run --rm -v "${HOST_DIR}:/app" -w /app --user 10000:10000 "${IMAGE}" \
  python -m src.verify --url "${url}" --host-header "${host_hdr}" --dataset "${DATASET}" \
  --name "${SERVICE}" --bundle "${bundle}" --rows "${ROWS:-200}"
