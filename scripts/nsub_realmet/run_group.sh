#!/bin/bash
# usage (wrap in the GPU flock): run_group.sh <worktree> <name>...
# NSUB_DIR overrides the output root (default outputs/agents/NSUB).
# Runs the named NSUB configs in parallel on CUDA, 6/n CPU threads each (<= 6 total).
WT=$1; shift
THR=$(( 6 / $# )); [ $THR -lt 1 ] && THR=1
N=${NSUB_DIR:-/home/u6za/chxmr.u6za/code/glide/outputs/agents/NSUB}
cd /home/u6za/chxmr.u6za/code/glide || exit 1
for name in "$@"; do
  OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR TORCHINDUCTOR_COMPILE_THREADS=$THR PYTHONPATH=$WT/src \
  /usr/bin/time -v /home/u6za/chxmr.u6za/code/glide/.venv/bin/python -c "import lpdm,sys; assert lpdm.__file__.startswith('$WT'), lpdm.__file__; print('LPDM_FROM', lpdm.__file__); sys.argv=['lpdm.main','--config','$N/configs/$name.yaml','--device','cuda','--output-uri','$N/runs/$name']; import runpy; runpy.run_module('lpdm.main', run_name='__main__')" > $N/runs/$name.log 2>&1 &
done
wait
