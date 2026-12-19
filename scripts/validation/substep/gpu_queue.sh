#!/usr/bin/env bash
# Task A5a item 4: the real-meteorology nights on the GPU, each hold under the shared lock,
# eager, at most 25 minutes (timeout inside the flock). Per night: hold 1 runs 128 sub-steps
# alone; hold 2 runs 32 and 64 together. Nights in the order fixed in
# dev/agent/progress/A5A-SUB.md. Queues no new hold after STOP_AFTER (UTC, HH:MM).
#   scripts/validation/substep/gpu_queue.sh OUT_DIR NIGHT [NIGHT ...]
#   scripts/validation/substep/gpu_queue.sh --hold OUT_DIR NIGHT COUNT [COUNT ...]  (one hold)
set -u
PY=/home/u6za/chxmr.u6za/code/glide/.venv/bin/python
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
CACHE=/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/met
LOCK=/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=2
unset GLIDE_COMPILE
if [[ $1 == --hold ]]; then
  OUT=$2; night=$3; shift 3
  echo "$(date -u +%FT%T) hold start: $night n=$*" >> "$OUT/gpu_holds.log"
  for c in "$@"; do
    $PY "$REPO/scripts/validation/substep/run_nights.py" "$OUT" --night "$night" \
      --n-substeps "$c" --hours 12 --device cuda --met-cache "$CACHE" \
      > "$OUT/run_${night//-/}_n$c.log" 2>&1 &
  done
  wait
  echo "$(date -u +%FT%T) hold end: $night n=$*" >> "$OUT/gpu_holds.log"
  exit 0
fi
OUT=$1; shift
STOP_AFTER=${STOP_AFTER:-02:30}
for night in "$@"; do
  for hold in 128 "32 64"; do
    if [[ $(date -u +%H:%M) > "$STOP_AFTER" && $(date -u +%H) < 12 ]]; then
      echo "$(date -u +%FT%T) stop: past $STOP_AFTER" >> "$OUT/gpu_holds.log"; exit 0
    fi
    echo "$(date -u +%FT%T) waiting for lock: $night n=$hold" >> "$OUT/gpu_holds.log"
    # shellcheck disable=SC2086
    flock "$LOCK" timeout -k 30 1470 "$0" --hold "$OUT" "$night" $hold
    echo "$(date -u +%FT%T) released (rc $?): $night n=$hold" >> "$OUT/gpu_holds.log"
  done
done
