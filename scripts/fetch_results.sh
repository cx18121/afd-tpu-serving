#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config.sh"
REPO=$(cd "$(dirname "$0")/.." && pwd)

RUN_ID=${1:-}
if [ -z "$RUN_ID" ]; then
  RUN_ID=$(gcloud storage ls "$RUNS_URI/*/results/" 2>/dev/null \
    | sed -n 's#^.*/runs/\([^/]*\)/results/.*#\1#p' | sort -u | tail -1 || true)
  [ -n "$RUN_ID" ] || { echo "No runs with results under $RUNS_URI/" >&2; exit 1; }
fi
echo "Run $RUN_ID"
gcloud storage cat "$RUNS_URI/$RUN_ID/status.txt" 2>/dev/null | tail -3 || true

rm -rf "$REPO/results/colocated" "$REPO/results/afd" "$REPO/results/smoke"
mkdir -p "$REPO/results"
gcloud storage rsync -r "$RUNS_URI/$RUN_ID/results/" "$REPO/results/"
echo "$RUN_ID" > "$REPO/results/RUN_ID"
if ls -d "$REPO"/results/colocated/*/ "$REPO"/results/afd/*/ >/dev/null 2>&1; then
  python3 "$REPO/scripts/summarize.py" "$REPO/results"
  for d in "$REPO"/results/colocated/*/ "$REPO"/results/afd/*/; do
    [ -d "$d" ] && [ -f "$d/versions.txt" ] && python3 "$REPO/scripts/workload_card.py" "${d%/}" "$RUN_ID"
  done
fi
echo "Profile traces: $RUNS_URI/$RUN_ID/profile/   Logs: $RUNS_URI/$RUN_ID/logs/"
