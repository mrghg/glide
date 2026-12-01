#!/bin/bash
# One run for the CPU/GPU parity check (cpu_gpu_parity.py): a config at a seed,
# from this checkout's src/ (asserted), on cpu or cuda.
#
#   cpu_gpu_parity_run.sh <config.yaml> <cpu|cuda> <seed> <out dir>
#
# Writes <out dir>/<device>-s<seed>/ and its .log; the config's release.seed is
# replaced by <seed> in a copy written beside the run. A CUDA run sources the main
# checkout's scripts/gpu_env.sh (GLIDE_ENV_ROOT), compiles (GLIDE_COMPILE=1) and logs
# recompilations; it does not take the GPU lock: wrap it in flock + timeout.
set -u
CFG=$(readlink -f "$1"); DEV=$2; S=$3; OUT=$(readlink -f "$4")
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ENV_ROOT=${GLIDE_ENV_ROOT:-$(dirname "$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)")}
PY=${GLIDE_PYTHON:-$ENV_ROOT/.venv/bin/python}
mkdir -p "$OUT"
run=$OUT/$DEV-s$S
sed "s/^\(  seed:\) .*/\1 $S/" "$CFG" > "$run.yaml"
grep -q "^  seed: $S$" "$run.yaml" || { echo "no release.seed line in $CFG" >&2; exit 2; }
cd "$ROOT" || exit 1
export PYTHONPATH=$ROOT/src OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
if [ "$DEV" = cpu ]; then
  export CUDA_VISIBLE_DEVICES=""
else
  # shellcheck disable=SC1091
  source "$ENV_ROOT/scripts/gpu_env.sh" || exit 1
  export GLIDE_COMPILE=1 TORCH_LOGS=recompiles
fi
echo "start $(date -Is) $DEV seed $S at $(git -C "$ROOT" rev-parse --short HEAD)"
/usr/bin/time -v "$PY" -c "
import sys, lpdm
assert lpdm.__file__.startswith('$ROOT/src'), lpdm.__file__
print('lpdm from', lpdm.__file__, flush=True)
from lpdm.main import main
main(sys.argv[1:])" --config "$run.yaml" --device "$DEV" --output-uri "$run" > "$run.log" 2>&1
rc=$?
echo "end $(date -Is) $DEV seed $S rc=$rc"
exit $rc
