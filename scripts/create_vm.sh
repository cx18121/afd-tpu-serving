#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config.sh"

usage() { echo "usage: $0 NAME ZONE CHIPS HOURS [--auto] [--spot]" >&2; exit 2; }
[ $# -ge 4 ] || usage
NAME=$1 ZONE=$2 CHIPS=$3 HOURS=$4
shift 4
AUTO="" SPOT=""
for opt in "$@"; do
  case "$opt" in
    --auto) AUTO=--auto ;;
    --spot) SPOT=--spot ;;
    *) usage ;;
  esac
done

case "$CHIPS" in
  1|4|8) FAMILY=v6e N=$CHIPS MACHINE_TYPE="ct6e-standard-${CHIPS}t" ;;
  v5p-4) FAMILY=v5p N=4 MACHINE_TYPE=ct5p-hightpu-4t ;;
  *) echo "CHIPS must be 1, 4, 8 (v6e) or v5p-4 (got $CHIPS)" >&2; exit 2 ;;
esac
if ! [[ "$HOURS" =~ ^[0-9]+$ ]] || [ "$HOURS" -lt 1 ] || [ "$HOURS" -gt 8 ]; then
  echo "HOURS must be a whole number from 1 to 8 (got $HOURS)" >&2
  exit 2
fi

if ! listing=$(gcloud compute instances list --project="$PROJECT" \
    --filter='status!=TERMINATED' --format='value(machineType.basename())'); then
  echo "Refusing: could not list instances to check the chip limits." >&2
  exit 1
fi
in_use=0
while read -r mt; do
  case "$FAMILY:$mt" in
    v6e:ct6e-standard-*t) n=${mt#ct6e-standard-}; in_use=$((in_use + ${n%t})) ;;
    v5p:ct5p-hightpu-4t) in_use=$((in_use + 4)) ;;
  esac
done <<< "$listing"
LIMIT=$([ "$FAMILY" = v5p ] && echo "$MAX_V5P_CHIPS" || echo "$MAX_V6E_CHIPS")
if [ $((in_use + N)) -gt "$LIMIT" ]; then
  echo "Refusing: $in_use $FAMILY chips already requested or running, +$N would exceed $LIMIT." >&2
  gcloud compute instances list --project="$PROJECT"
  exit 1
fi

AUTO_ARGS=()
if [ "$AUTO" = --auto ]; then
  case "$CHIPS" in
    8) default_steps="smoke tp8_ep dp2_tp4_ep" ;;
    4|v5p-4) default_steps="smoke tp4_ep" ;;
    1) default_steps="smoke" ;;
  esac
  STEPS=${AFD_STEPS:-$default_steps}
  RUN_ID="$(date +%Y%m%d-%H%M%S)-$NAME"
  RUN_URI="$RUNS_URI/$RUN_ID"
  DEADLINE_MIN=$((HOURS * 60 - 25))
  HERE=$(dirname "$0")
  snap=$(mktemp -d)
  write_config_snapshot "$snap/config.sh"
  gcloud storage cp "$snap/config.sh" "$HERE"/vm/*.sh "$HERE"/../afd/*.py "$RUN_URI/scripts/" --quiet
  gcloud storage cp -r "$HERE/../afd/plugin" "$RUN_URI/scripts/" --quiet
  rm -rf "$snap"
  AUTO_ARGS=(--metadata-from-file="startup-script=$HERE/vm/startup.sh"
    --metadata="afd-run-id=$RUN_ID,afd-run-uri=$RUN_URI,afd-steps=$STEPS,afd-deadline-min=$DEADLINE_MIN,afd-workdir=$VM_WORKDIR,afd-self-delete=${AFD_SELF_DELETE:-true}")
  echo "Auto mode: run $RUN_ID, steps '$STEPS', forced cleanup after ${DEADLINE_MIN} min"
fi

if [ "$SPOT" = --spot ]; then
  MODEL_ARGS=(--provisioning-model=SPOT)
  ASYNC=()
  MODEL_NAME=SPOT
else
  MODEL_ARGS=(--provisioning-model=FLEX_START --request-valid-for-duration=2h)
  ASYNC=(--async)
  MODEL_NAME=FLEX_START
fi

echo "Requesting $NAME: $MACHINE_TYPE in $ZONE, $MODEL_NAME, max run ${HOURS}h"
if ! out=$(gcloud compute instances create "$NAME" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --machine-type="$MACHINE_TYPE" \
  "${MODEL_ARGS[@]}" \
  --max-run-duration="${HOURS}h" \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --boot-disk-size="${DISK_GB}GB" \
  --scopes=cloud-platform \
  ${AUTO_ARGS[@]+"${AUTO_ARGS[@]}"} \
  ${ASYNC[@]+"${ASYNC[@]}"} 2>&1); then
  echo "$out" >&2
  case "$out" in *STOCKOUT*|*RESOURCE_POOL_EXHAUSTED*|*"does not have enough resources"*) exit 3 ;; esac
  exit 1
fi
echo "$out" | grep -v '^$' | tail -3

if [ "$AUTO" = --auto ]; then
  if [ "$SPOT" = --spot ]; then echo "Spot VM created. It runs and deletes itself; nothing else to do."
  else echo "Queued. The VM runs and deletes itself once it starts; nothing else to do."; fi
  echo "Request state: gcloud compute instances describe $NAME --zone=$ZONE --format='value(status)'"
  echo "Progress once running: gcloud storage cat $RUN_URI/status.txt"
  echo "Results when done: scripts/fetch_results.sh $RUN_ID"
  exit 0
fi

while true; do
  if ! status=$(gcloud compute instances describe "$NAME" --project="$PROJECT" --zone="$ZONE" \
      --format='value(status)' 2>&1); then
    case "$status" in *"was not found"*) status=GONE ;; *) status=UNKNOWN ;; esac
  fi
  echo "$(date +%T) $status"
  case "$status" in
    RUNNING) break ;;
    PENDING|PROVISIONING|STAGING|UNKNOWN|"") sleep 30 ;;
    *) echo "VM did not start (status $status)." >&2; exit 1 ;;
  esac
done

for _ in $(seq 1 20); do
  if gcloud compute ssh "$NAME" --project="$PROJECT" --zone="$ZONE" --command=true -- -o ConnectTimeout=10 >/dev/null 2>&1; then
    echo "$NAME is RUNNING and reachable over SSH."
    exit 0
  fi
  sleep 15
done
echo "$NAME is RUNNING but SSH is not answering yet; retry setup_vm.sh in a minute." >&2
