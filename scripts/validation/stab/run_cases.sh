#!/bin/bash
# Task STAB: the hooked runs. Usage: bash run_cases.sh <worktree> <case> [<case> ...]
# Cases (all CPU, 2 threads each; three at a time keeps to 6 threads). Do not edit
# this file while a copy is running: bash reads it as it goes.
#   mhd_s42 mhd_s42_f1e4 mhd_s43 mhd_s43_f1e4  smoke config (MHD 10 m, January 2024, 1 day, 20,000)
#   jfj_s42 jfj_s42_f1e4 jfj_s43   CONV's Jungfraujoch July 2019 case (3 days), 10,000
#   multi_s42 multi_s42_f1e4 multi_s1042 multi_s1042_f1e4
#                                  configs/example_multisite_january.yaml trimmed to
#                                  4 releases every 6 h per site, 2,000 particles each,
#                                  2 days backward
set -euo pipefail
W=${1:?worktree}
shift
G=/home/u6za/chxmr.u6za/code/glide
O=$G/outputs/agents/STAB/runs
mkdir -p "$O"
export CUDA_VISIBLE_DEVICES= GLIDE_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=$W/src
cd "$G"
R="$W/scripts/validation/stab/run_hooked.py"
JFJ=$G/outputs/agents/CONV/pr/after/jfj/default.yaml
for c in "$@"; do
    case $c in
    mhd_s42) args=(configs/smoke_mhd_single_release.yaml "$O/$c") ;;
    mhd_s42_f1e4) args=(configs/smoke_mhd_single_release.yaml "$O/$c" --fix-f 1e-4) ;;
    mhd_s43) args=(configs/smoke_mhd_single_release.yaml "$O/$c" --set release.seed=43) ;;
    mhd_s43_f1e4) args=(configs/smoke_mhd_single_release.yaml "$O/$c" --fix-f 1e-4 --set release.seed=43) ;;
    jfj_s42) args=("$JFJ" "$O/$c" --set release.n_particles_per_release=10000) ;;
    jfj_s42_f1e4) args=("$JFJ" "$O/$c" --fix-f 1e-4 --set release.n_particles_per_release=10000) ;;
    jfj_s43) args=("$JFJ" "$O/$c" --set release.n_particles_per_release=10000 release.seed=43) ;;
    multi_s42 | multi_s42_f1e4 | multi_s1042 | multi_s1042_f1e4)
        args=(configs/example_multisite_january.yaml "$O/$c")
        [[ "$c" == *_f1e4 ]] && args+=(--fix-f 1e-4)
        seed=42
        [[ "$c" == multi_s1042* ]] && seed=1042
        args+=(--set release.seed=$seed release.n_releases=4 release.period_seconds=21600
            release.n_particles_per_release=2000 simulation.length_seconds=172800
            batch.max_releases_per_batch=12 memory.met_cache_max_hours=72) ;;
    *) echo "unknown case $c"; exit 1 ;;
    esac
    /usr/bin/time -v .venv/bin/python "$R" "${args[@]}" > "$O/$c.log" 2>&1
done
