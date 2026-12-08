PROJECT="${PROJECT:-cs5470-fa26-team27}"
BUCKET="${BUCKET:-gs://cs5470-fa26-team27-data}"
BUCKET_PREFIX="${BUCKET_PREFIX:-colocated}"

IMAGE="${IMAGE:-vllm/vllm-torchtpu:v0.32.0@sha256:2c7a81cd62716779b1a4491e11c2758fa2e76196b40178260c85115e4ff7298e}"

MAX_V6E_CHIPS="${MAX_V6E_CHIPS:-8}"
MAX_V5P_CHIPS="${MAX_V5P_CHIPS:-8}"

DISK_GB="${DISK_GB:-300}"

KEEP_CACHE="${KEEP_CACHE:-false}"

REPEATS="${REPEATS:-2}"

PROFILE_CONCURRENCY="${PROFILE_CONCURRENCY:-16}"

SWEEP="${SWEEP:-1}"
GSM8K="${GSM8K:-1}"
SHAREGPT="${SHAREGPT:-0}"

PROFILE_PROMPTS="${PROFILE_PROMPTS:-}"

VM_WORKDIR="${VM_WORKDIR:-/opt/afd}"

RUNS_URI="$BUCKET/$BUCKET_PREFIX/runs"
CACHE_URI="$BUCKET/$BUCKET_PREFIX/cache"

write_config_snapshot() {
  {
    echo "# Snapshot of scripts/config.sh values, written $(date '+%F %T %Z')"
    for v in PROJECT BUCKET BUCKET_PREFIX IMAGE MAX_V6E_CHIPS MAX_V5P_CHIPS DISK_GB KEEP_CACHE REPEATS PROFILE_CONCURRENCY PROFILE_PROMPTS SWEEP GSM8K SHAREGPT VM_WORKDIR; do
      printf '%s=%q\n' "$v" "${!v}"
    done
    echo 'RUNS_URI="$BUCKET/$BUCKET_PREFIX/runs"'
    echo 'CACHE_URI="$BUCKET/$BUCKET_PREFIX/cache"'
    echo 'vm_run_id() { cat "$VM_WORKDIR/run_id"; }'
  } > "$1"
}

vm_run_id() { cat "$VM_WORKDIR/run_id"; }
