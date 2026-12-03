#!/usr/bin/env bash
# Ask the deployed model for predictions on real rows, through Envoy Gateway.
# Uses the gateway IP with a Host header so the test does not depend on MagicDNS.
source "$(dirname "$0")/_common.sh"
host_hdr="${SERVICE}-${NAMESPACE:-ml-serving}.kserve.shuqba.co"
url="${GATEWAY:-http://192.168.10.121}"

# smoke_models.py reads ui/data/models.json (the same defaults the page pre-fills) and hits
# all five endpoints; the modules under models/transactions-fraud/src are not importable
# from the repo root, which is why the old `-m src.infer_client` call never worked.
docker run --rm --network ehabnet -v "${HOST_DIR}:/data:ro" \
  --entrypoint python "${IMAGE}" /data/scripts/smoke_models.py --gateway "${url}"
