#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "$0")/config.sh"
HERE=$(cd "$(dirname "$0")" && pwd)

STEP=${1:?usage: vm_afd.sh afd_xfer}
W=$VM_WORKDIR
STATUS_FILE=$W/logs/$STEP.status
mkdir -p "$W/logs" "$W/results/$STEP"
echo RUNNING > "$STATUS_FILE"
trap 'echo FAILED > "$STATUS_FILE"' ERR
DEST=$RUNS_URI/$(vm_run_id)

case "$STEP" in
  afd_xfer)
    docker rm -f afd-test >/dev/null 2>&1 || true
    timeout 5400 docker run --rm --name afd-test \
      --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
      -v "$HERE/transfer_test.py:/afd/transfer_test.py:ro" \
      -v "$W/results/$STEP:/out" \
      -e PYTHONUNBUFFERED=1 \
      --entrypoint python3 "$IMAGE" \
      /afd/transfer_test.py --launch --platform tpu --out /out \
        --designs "${AFD_DESIGNS:-homo,hetero_ordered}" \
        --splits 4,2 --tokens 1,8,32,128 --timeout 300 \
      2>&1 | tee "$W/logs/$STEP.log"
    ;;
  afd_jax)
    timeout 2700 docker run --rm --name afd-test \
      --privileged --net=host -v /dev/shm:/dev/shm --shm-size 150gb \
      --ulimit nofile=1048576:1048576 \
      -v "$HERE/jax_role_test.py:/afd/jax_role_test.py:ro" \
      -v "$W/results/$STEP:/out" \
      -e PYTHONUNBUFFERED=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      --entrypoint python3 "$IMAGE" \
      /afd/jax_role_test.py --out /out --splits 4,2 --tokens 1,8,32,128 --work 40 \
      2>&1 | tee "$W/logs/$STEP.log"
    ;;
  *) echo "unknown AFD step $STEP" >&2; exit 2 ;;
esac

timeout 600 gcloud storage rsync -r "$W/results/" "$DEST/results/" --quiet || echo "WARN: upload failed"
timeout 600 gcloud storage rsync -r "$W/logs/" "$DEST/logs/" --quiet || true
echo DONE > "$STATUS_FILE"
