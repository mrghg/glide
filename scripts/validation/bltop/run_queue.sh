#!/usr/bin/env bash
# BLTOP study queue: 4 workers x 2 threads (<= 8 threads), CPU only.
# Usage: run_queue.sh JOBFILE   (one argument line per job: SCRIPT ARGS...)
set -u
WT=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=/home/u6za/chxmr.u6za/code/glide/outputs/agents/BLTOP
PY=/home/u6za/chxmr.u6za/code/glide/.venv/bin/python
export PYTHONPATH="$WT/src" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$WT"
"$PY" -c "import lpdm; print('lpdm from', lpdm.__file__)"
xargs -P 4 -L 1 bash -c '"$0" scripts/validation/bltop/"$1" "${@:2}"' "$PY" <"$1" \
  >>"$OUT/logs/queue.log" 2>&1
