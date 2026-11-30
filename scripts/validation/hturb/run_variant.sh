#!/bin/bash
# HTURB (decision 0035): one GLIDE run with or without the vertical-gradient
# correction of u', v' (the private HannaScheme._no_horizontal_gradient_correction).
#
#   run_variant.sh <src dir> <config> <out dir> <corrected|uncorrected> <cpu|cuda> [threads]
#
# Run from the main checkout (so the configs' relative data/ paths resolve). The
# source tree is put first on PYTHONPATH and checked. GPU runs must be wrapped in
# the agents' GPU lock by the caller. GLIDE_COMPILE is passed through unchanged.
set -uo pipefail
src=$1; cfg=$2; out=$3; variant=$4; device=$5; threads=${6:-8}
case $variant in
  corrected) flag=False ;;
  uncorrected) flag=True ;;
  *) echo "variant must be corrected or uncorrected" >&2; exit 2 ;;
esac
if [ "$device" = cpu ]; then export CUDA_VISIBLE_DEVICES=; fi
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads PYTHONPATH=$src
py=${GLIDE_PYTHON:-.venv/bin/python}
/usr/bin/time -v "$py" -c "
import runpy, sys, torch, lpdm
torch.set_num_threads($threads)
assert lpdm.__file__.startswith('$src'), lpdm.__file__
print('run_variant: lpdm from', lpdm.__file__)
from lpdm.turbulence.hanna import HannaScheme
HannaScheme._no_horizontal_gradient_correction = $flag
print('run_variant: _no_horizontal_gradient_correction =', $flag)
sys.argv = ['lpdm.main', '--config', '$cfg', '--device', '$device', '--output-uri', '$out']
runpy.run_module('lpdm.main', run_name='__main__')
" > "$out.log" 2>&1
rc=$?
echo "exit $rc" >> "$out.log"
exit $rc
