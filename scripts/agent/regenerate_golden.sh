#!/bin/bash
# Regenerate the golden fixtures and the benchmark baseline at this checkout's
# HEAD (docs/VALIDATION.md §8). Run from the repository root on the GPU node, with
# src/ committed (the manifests record the rev and whether src/ is dirty).
#
#   scripts/agent/regenerate_golden.sh [--overwrite] <out dir> <step>...
#
# Without --overwrite the make steps (cpu-smoke, cuda-smoke, ref) refuse to replace
# an existing fixture (make_golden.py's own check), so a stray run cannot clobber
# one. --overwrite replaces them; it is refused while tests/golden has uncommitted
# changes, so the fixtures being replaced are always recoverable from git.
#
# Steps, in the order they are usually run:
#   cpu-smoke         make tests/golden/smoke_mhd_single_release/cpu
#   cpu-smoke-check   rerun it and require bit identity (compare_golden.py)
#   cuda-smoke        make tests/golden/smoke_mhd_single_release/cuda
#   cuda-smoke-check  rerun it against the CUDA tolerance
#   ref               benchmark configs/ab_multisite_perf.yaml on CUDA (phase timers,
#                     GPU synchronised) and make the reference fixture from that run
#                     (manifest in tests/golden, data under <outputs>/golden)
#   ref-check         rerun the reference config against the new fixture
#
# Each run's output and log go under <out dir>. The committed fixtures are kept by
# git; before the reference data (outside git) are overwritten they are copied
# beside themselves as <dir>-superseded-<old rev> and the copy is verified
# (scripts/agent/golden_archive.sh); the step stops if that fails, and nothing is
# lost until the copy is deleted by hand. Back the reference data up to
# /projects/.../golden-fixtures yourself (see the PR that last regenerated them).
#
# `ref-check` reruns the benchmark (phase timers, here without GPU
# synchronisation; they do not change the output) and compares that run with the
# fixture, so it is also a second, unsynchronised benchmark run.
#
# CUDA steps take the shared GPU lock (GLIDE_GPU_LOCK, default
# <main checkout>/outputs/agents/gpu.lock) and are wrapped in `timeout`
# (GLIDE_GPU_TIMEOUT_S, default 1500 s per step; the ref step takes
# GLIDE_REF_GPU_TIMEOUT_S if set, since at 32 sub-steps it needs a longer agreed
# hold than the others). CPU steps use
# OMP_NUM_THREADS (default 8). The environment is the main checkout's
# scripts/gpu_env.sh (GLIDE_ENV_ROOT), and the model is always run from this
# checkout's src/ (golden_common.run_glide sets PYTHONPATH).
#
# Each CUDA step sources gpu_env.sh and sets GLIDE_COMPILE=1 in a subshell of its
# own, so nothing leaks into later steps; each CPU step runs with GLIDE_COMPILE=0
# and fails if its log shows torch.compile enabled. (Until FREEZE2 a CPU step
# after a CUDA step in one invocation inherited GLIDE_COMPILE=1 and ran compiled,
# which is not bit-identical to the eager CPU fixture.)
set -u
OVERWRITE=()
if [ "${1:-}" = "--overwrite" ]; then OVERWRITE=(--overwrite); shift; fi
[ $# -ge 2 ] || { echo "usage: $0 [--overwrite] <out dir> <step>..." >&2; exit 2; }
OUT=$(readlink -f "$1"); shift
ROOT=$(git rev-parse --show-toplevel)
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
ENV_ROOT=${GLIDE_ENV_ROOT:-$MAIN}
LOCK=${GLIDE_GPU_LOCK:-$MAIN/outputs/agents/gpu.lock}
GPU_TIMEOUT=${GLIDE_GPU_TIMEOUT_S:-1500}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
PY=${GLIDE_PYTHON:-$ENV_ROOT/.venv/bin/python}
SMOKE=configs/smoke_mhd_single_release.yaml
REF=configs/ab_multisite_perf.yaml
mkdir -p "$OUT"
cd "$ROOT" || exit 1

if ! git diff --quiet HEAD -- src; then
  echo "src/ has uncommitted changes; commit first (the manifests record the rev)" >&2
  exit 1
fi
if [ ${#OVERWRITE[@]} -gt 0 ] && [ -n "$(git status --porcelain -- tests/golden)" ]; then
  echo "--overwrite: tests/golden has uncommitted changes; commit or restore them first," >&2
  echo "so that the fixtures replaced here can be recovered from git" >&2
  exit 1
fi
"$PY" - <<EOF || exit 1
import os, sys
sys.path.insert(0, "$ROOT/src")
import lpdm
assert lpdm.__file__.startswith("$ROOT/src"), lpdm.__file__
EOF

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# keep_superseded: verified archive of the reference data before they are
# overwritten (copy to a temporary sibling, verify, rename; see the helper).
# shellcheck source=scripts/agent/golden_archive.sh
source "$ROOT/scripts/agent/golden_archive.sh"

refuse_existing() {  # <fixture dir>: stop before a run whose fixture would be refused
  if [ ${#OVERWRITE[@]} -eq 0 ] && [ -f "$1/manifest.json" ]; then
    echo "$1 exists; pass --overwrite to replace it" >&2
    exit 1
  fi
}

cuda_env() {  # call only inside a CUDA step's subshell: it changes the environment
  # shellcheck disable=SC1091
  source "$ENV_ROOT/scripts/gpu_env.sh" || exit 1
  export GLIDE_COMPILE=1
}

cpu() {  # run a CPU step's command eager (never compiled) and without a GPU
  CUDA_VISIBLE_DEVICES="" GLIDE_COMPILE=0 "$@"
}

check_uncompiled() {  # <run log>: a CPU step must have run eager
  if grep -q "torch.compile" "$1"; then
    echo "$(stamp) $1: the CPU run used torch.compile; CPU fixtures are eager" >&2
    return 1
  fi
}

gpu() {  # run a command under the GPU lock and the timeout (GPU_STEP_TIMEOUT if set)
  echo "$(stamp) waiting for $LOCK"
  flock "$LOCK" timeout -k 60 "${GPU_STEP_TIMEOUT:-$GPU_TIMEOUT}" "$@"
}

for step in "$@"; do
  echo "$(stamp) start $step at $(git rev-parse --short HEAD)"
  case $step in
    cpu-smoke)
      refuse_existing tests/golden/smoke_mhd_single_release/cpu
      cpu "$PY" scripts/agent/make_golden.py --config $SMOKE --device cpu \
        --run-dir "$OUT/smoke-cpu" "${OVERWRITE[@]}" \
        && check_uncompiled "$OUT/smoke-cpu.log" ;;
    cpu-smoke-check)
      (
        set -o pipefail
        cpu "$PY" scripts/agent/compare_golden.py \
          tests/golden/smoke_mhd_single_release/cpu --run-dir "$OUT/smoke-cpu-check" \
          --json "$OUT/smoke-cpu-check.json" | tee "$OUT/smoke-cpu-check.txt"
      ) && check_uncompiled "$OUT/smoke-cpu-check.log" ;;
    cuda-smoke)
      refuse_existing tests/golden/smoke_mhd_single_release/cuda
      (
        cuda_env
        gpu "$PY" scripts/agent/make_golden.py --config $SMOKE --device cuda \
          --run-dir "$OUT/smoke-cuda" "${OVERWRITE[@]}"
      ) ;;
    cuda-smoke-check)
      (
        set -o pipefail
        cuda_env
        gpu "$PY" scripts/agent/compare_golden.py tests/golden/smoke_mhd_single_release/cuda \
          --run-dir "$OUT/smoke-cuda-check" --json "$OUT/smoke-cuda-check.json" \
          | tee "$OUT/smoke-cuda-check.txt"
      ) ;;
    ref)
      refuse_existing tests/golden/ab_multisite_perf/cuda
      # Archive the reference data (outside git) before the 25-min run, and stop if
      # the archive cannot be made and verified: they are then the only copy.
      data_dir=${GLIDE_AGENT_OUTPUTS:-$MAIN/outputs}/golden/ab_multisite_perf/cuda
      keep_superseded "$data_dir" || { echo "$(stamp) archive failed; nothing overwritten" >&2; exit 1; }
      (
        cuda_env
        run_rev=$(git rev-parse HEAD)
        export GLIDE_PHASE_TIMERS_SYNC=1
        GPU_STEP_TIMEOUT=${GLIDE_REF_GPU_TIMEOUT_S:-$GPU_TIMEOUT} gpu "$PY" scripts/agent/benchmark.py --config $REF --device cuda --output "$OUT/ref" \
          --json "$OUT/ref.bench.json" > "$OUT/ref.bench.md" || { cat "$OUT/ref.bench.md"; exit 1; }
        cat "$OUT/ref.bench.md"
        unset GLIDE_PHASE_TIMERS_SYNC
        # Re-check right before the overwrite: the archive must still match the data.
        keep_superseded "$data_dir" || { echo "$(stamp) archive check failed; nothing overwritten" >&2; exit 1; }
        "$PY" scripts/agent/make_golden.py --config $REF --device cuda --large \
          --from-output "$OUT/ref" --run-rev "$run_rev" "${OVERWRITE[@]}"
      ) || exit 1 ;;
    ref-check)
      (
        set -o pipefail
        cuda_env
        # Phase timers without GPU synchronisation (cheaper), so the run fits the lock.
        gpu "$PY" scripts/agent/benchmark.py --config $REF --device cuda --output "$OUT/ref-check" \
          --json "$OUT/ref-check.bench.json" > "$OUT/ref-check.bench.md" \
          || { cat "$OUT/ref-check.bench.md"; exit 1; }
        cat "$OUT/ref-check.bench.md"
        "$PY" scripts/agent/compare_golden.py tests/golden/ab_multisite_perf/cuda \
          --output "$OUT/ref-check" --json "$OUT/ref-check.json" | tee "$OUT/ref-check.txt"
      ) ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
  esac
  rc=${PIPESTATUS[0]}
  echo "$(stamp) end $step rc=$rc"
  [ "$rc" -eq 0 ] || exit "$rc"
done
