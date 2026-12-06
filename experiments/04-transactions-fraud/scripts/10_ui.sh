#!/usr/bin/env bash
# Publish this experiment's page to ml-hub. There is no UI container to build any more: the hub
# renders experiments/<slug>/ui/site.json, which lives in this repo, so publishing is a commit.
#
#   ./scripts/10_ui.sh          rebuild site.json from the artefacts
#   ./scripts/10_ui.sh --check  validate only (what CI runs)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
SLUG="$(basename "$(cd "$(dirname "$0")/.." && pwd)")"

if [[ "${1:-}" == "--check" ]]; then
  python3 "$ROOT/hub/sitecheck.py" "$ROOT/experiments/$SLUG/ui/site.json"
  exit 0
fi

python3 "$ROOT/hub/tools/build_sites.py" "$SLUG"
python3 "$ROOT/hub/sitecheck.py" "$ROOT/experiments/$SLUG/ui/site.json"
echo "[ui] $SLUG published — ml-hub rescans within 30s, no restart: https://ml.shuqba.co/$SLUG/"
