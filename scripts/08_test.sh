#!/usr/bin/env bash
# Run the plumbing tests. These must pass before any model number is believed.
# Usage: ./08_test.sh
source "$(dirname "$0")/_common.sh"

docker run --rm -v "${HOST_DIR}:/app" -w /app --user 10000:10000 "${IMAGE}" \
  python -m pytest -q
