#!/usr/bin/env bash
# Clean + profile without training. Prints the cleaning report and the max feature correlation,
# which is the cheapest way to answer "is there anything here to learn?".
source "$(dirname "$0")/_common.sh"
ds="${1:-${DATASET}}"

docker run --rm -v "${HOST_DIR}:/app" -w /app --user 10000:10000 "${IMAGE}" \
  python -m src.report --dataset "${ds}"
