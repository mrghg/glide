#!/bin/bash
# run_gpu.sh <tag> [calmcount]   one eager CUDA run of configs/<tag>.yaml under the GPU lock,
# from the main checkout (relative data/ paths), with the worktree's src on PYTHONPATH.
set -uo pipefail
tag=$1; opt=${2:-}
G=/home/u6za/chxmr.u6za/code/glide
C=$G/outputs/agents/ROT/calm
SRC=$G/.claude/worktrees/agent-a50ae66533c2dd012/src
cd $G
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=$SRC
calm=-
[ "$opt" = calmcount ] && calm=$C/runs/$tag.calm.json
flock $G/outputs/agents/gpu.lock /usr/bin/time -v $G/.venv/bin/python \
  $G/.claude/worktrees/agent-a50ae66533c2dd012/scripts/agent/rot_calm/run_case.py $SRC $calm -- \
  --config $C/configs/$tag.yaml --device cuda --output-uri $C/runs/$tag \
  > $C/runs/$tag.log 2>&1
echo "exit $?" >> $C/runs/$tag.log
