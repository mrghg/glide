#!/usr/bin/env bash
# The A5A-GRID GPU sweep: one run per GPU hold (flock on the shared lock, a 25-minute
# timeout inside it), in priority order. Usage: sweep.sh OUT_DIR LOG_DIR "variant:levels ..."
# A run is skipped if its record already exists. Each hold is appended to LOG_DIR/holds.log.
set -u
OUT=$1
LOG=$2
shift 2
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
PY=/home/u6za/chxmr.u6za/code/glide/.venv/bin/python
LOCK=/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock
mkdir -p "$OUT" "$LOG"
for job in "$@"; do
  variant=${job%%:*}
  levels=${job#*:}
  extra=()
  name=L$levels
  if [[ $levels == file=* ]]; then
    f=${levels#file=}
    name=L$(basename "$f" .json)
    extra=(--levels-file "$f" --grid-name "$(basename "$f" .json)")
  else
    extra=(--levels "$levels")
  fi
  tag=""; [[ $variant == ref40 ]] && tag=_ftref40; [[ $variant == const ]] && tag=_ftconst; [[ $variant == noconv ]] && tag=_noconv; [[ $variant == cellconv ]] && tag=_cellconv; [[ $variant == convfix ]] && tag=_convfix
  rec="$OUT/realmet_${name}_dt060_n032_p20000x16_h48_cuda_s42${tag}.json"
  if [[ -e $rec ]]; then echo "skip $rec"; continue; fi
  if [[ $(date -u +%H%M) > 2330 && $(date -u +%H%M) < 2400 ]]; then echo "past 23:30 UTC, stopping"; break; fi
  echo "$(date -u +%FT%TZ) waiting for lock: $variant $name" >> "$LOG/holds.log"
  flock "$LOCK" bash -c "
    echo \"\$(date -u +%FT%TZ) hold start: $variant $name\" >> '$LOG/holds.log'
    cd '$REPO' && PYTHONPATH='$REPO/src' OMP_NUM_THREADS=8 timeout -k 30 1500 \
      '$PY' scripts/validation/grid_sensitivity/run_grid.py '$OUT' --variant $variant ${extra[*]} \
      > '$LOG/run_${variant}_${name}.log' 2>&1
    rc=\$?
    echo \"\$(date -u +%FT%TZ) hold end: $variant $name rc=\$rc\" >> '$LOG/holds.log'
  "
done
echo "$(date -u +%FT%TZ) sweep done" >> "$LOG/holds.log"
