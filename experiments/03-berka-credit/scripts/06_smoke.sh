#!/usr/bin/env bash
# Ask the deployed model for predictions on real rows, through Envoy Gateway.
# Uses the gateway IP with a Host header so the test does not depend on MagicDNS.
source "$(dirname "$0")/_common.sh"
host_hdr="${SERVICE}-${NAMESPACE:-ml-serving}.kserve.shuqba.co"
url="${GATEWAY:-http://192.168.10.121}"

docker run --rm --network ehabnet -v "${HOST_DIR}:/data:ro" \
  --entrypoint python "${IMAGE}" /data/scripts/smoke.py --rows "${ROWS:-5}"
