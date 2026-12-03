#!/usr/bin/env bash
# Render + apply the InferenceService and wait for Ready.
# Usage: ./05_deploy.sh
source "$(dirname "$0")/_common.sh"

python3 scripts/deploy.py --image "${IMAGE}" \
  --ssh-target "${VM}" --ssh-key "${VM_KEY}"
