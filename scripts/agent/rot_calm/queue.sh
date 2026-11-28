#!/bin/bash
# queue.sh <tag> ...   run each tag in turn (wind runs with the calm-count hook)
D=$(dirname "$0")
for t in "$@"; do
  case $t in *.wind.*) $D/run_gpu.sh $t calmcount;; *) $D/run_gpu.sh $t;; esac
  echo "$(date -u +%FT%T) $t $(tail -1 /home/u6za/chxmr.u6za/code/glide/outputs/agents/ROT/calm/runs/$t.log)"
done
