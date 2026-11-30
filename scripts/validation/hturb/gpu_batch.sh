#!/bin/bash
# HTURB: paired corrected/uncorrected runs of one config stem over seeds.
#
#   gpu_batch.sh <snapshot src> <outputs dir> <device> <config stem> <seeds...>
#
# Configs are <outputs dir>/configs/<stem>.s<seed>.yaml; runs go to
# <outputs dir>/runs/<stem>.<variant>.s<seed>. On cuda, call it under the agents'
# GPU lock (flock outputs/agents/gpu.lock), from the main checkout.
here=$(cd "$(dirname "$0")" && pwd)
src=$1; H=$2; device=$3; stem=$4; shift 4
threads=${HTURB_THREADS:-8}
[ "$device" = cuda ] && threads=4
failed=0
for s in "$@"; do
  for v in corrected uncorrected; do
    t0=$(date +%s)
    "$here/run_variant.sh" "$src" "$H/configs/$stem.s$s.yaml" "$H/runs/$stem.$v.s$s" "$v" "$device" "$threads"
    rc=$?
    echo "$(date -Is) $stem s$s $v $device rc=$rc $(($(date +%s) - t0)) s"
    [ "$rc" -eq 0 ] || failed=$((failed + 1))
  done
done
# Any failed run fails the batch, so a partial batch is never analysed as complete.
if [ "$failed" -gt 0 ]; then
  echo "$(date -Is) $stem: $failed run(s) failed" >&2
  exit 1
fi
