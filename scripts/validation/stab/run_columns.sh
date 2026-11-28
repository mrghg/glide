#!/bin/bash
# Task STAB (1a): column regime census of the January 2024 and July 2019 stores.
# Usage: bash <worktree>/scripts/validation/stab/run_columns.sh <worktree>
set -euo pipefail
W=${1:?worktree}
G=/home/u6za/chxmr.u6za/code/glide
O=$G/outputs/agents/STAB/columns
mkdir -p "$O"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=$G/.venv/bin/python
S=$W/scripts/validation/stab/column_regimes.py
$PY "$S" $G/data/era5-arco/EUR_20190621-20190715_ERA5-ARCO.zarr "$O/jul2019_EUR.json" > "$O/jul2019_EUR.log" 2>&1
$PY "$S" $G/data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr "$O/jan2024_EURbox.json" \
    --box -30 40 32 72 > "$O/jan2024_EURbox.log" 2>&1
$PY "$S" $G/data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr "$O/jan2024_EUROPE.json" \
    > "$O/jan2024_EUROPE.log" 2>&1
