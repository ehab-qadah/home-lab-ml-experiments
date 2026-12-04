#!/usr/bin/env bash
# Build + (re)start the UI container. The UI has no host ports: shuqba-edge reaches it by name.
source "$(dirname "$0")/_common.sh"

UI_IMAGE="${UI_IMAGE:-shuqba/home-credit-ui:latest}"
UI_NAME="${UI_NAME:-home-credit-ui}"   # Caddy's block proxies to this name

docker build -q -f "${EXPERIMENT_DIR}/ui/Dockerfile" -t "${UI_IMAGE}" "${EXPERIMENT_DIR}"
docker rm -f "${UI_NAME}" >/dev/null 2>&1 || true
docker run -d --name "${UI_NAME}" --network ehabnet --restart unless-stopped \
  --label com.shuqba.service="${UI_NAME}" \
  -e PREDICTOR_BASE="${PREDICTOR_BASE:-http://192.168.10.121}" \
  -e PREDICTOR_HOST="${PREDICTOR_HOST:-${SERVICE}-${NAMESPACE:-ml-serving}.kserve.shuqba.co}" \
  -e SERVICE_NAME="${SERVICE}" \
  "${UI_IMAGE}"

sleep 4
echo "[ui] local health: $(docker exec "${UI_NAME}" curl -s localhost:8080/healthz)"
echo "[ui] container ip: $(docker inspect "${UI_NAME}" --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}')"
