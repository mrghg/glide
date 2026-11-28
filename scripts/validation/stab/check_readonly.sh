#!/bin/bash
# Task STAB: confirm the hook is read-only. Two short smoke runs (2 h, 2,000
# particles), with and without the hook; the endpoints and footprints must match bit
# for bit. Usage: bash check_readonly.sh <worktree>
set -euo pipefail
W=${1:?worktree}
G=/home/u6za/chxmr.u6za/code/glide
O=$G/outputs/agents/STAB/readonly
mkdir -p "$O"
export CUDA_VISIBLE_DEVICES= GLIDE_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=$W/src
cd "$G"
SET="simulation.length_seconds=7200 release.n_particles_per_release=2000"
for mode in hook nohook; do
    extra=""
    [ "$mode" = nohook ] && extra="--no-hook"
    .venv/bin/python "$W/scripts/validation/stab/run_hooked.py" configs/smoke_mhd_single_release.yaml \
        "$O/$mode" --set $SET $extra > "$O/$mode.log" 2>&1
done
.venv/bin/python - "$O" <<'EOF'
import sys
import numpy as np, pandas as pd, xarray as xr
o = sys.argv[1]
a = pd.read_parquet(f"{o}/hook/endpoint_particles.parquet")
b = pd.read_parquet(f"{o}/nohook/endpoint_particles.parquet")
fa = xr.open_zarr(f"{o}/hook/footprints.zarr")["footprint"].values
fb = xr.open_zarr(f"{o}/nohook/footprints.zarr")["footprint"].values
print("endpoints identical:", a.equals(b), "footprints identical:", np.array_equal(fa, fb))
EOF
