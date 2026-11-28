"""Compare NSUB real-met runs: n_substeps 16 and 32 against 64, with seed noise.

Usage: python compare.py <runs_dir> <case> [seeds...]
Prints a markdown table block for the case.

Metrics (footprint summed over release; z_bin 0 is 0-40 m):
  z0      total 0-40 m footprint
  all     footprint summed over all z bins
  near    0-40 m footprint within +-3 cells of the release cell
  age k   0-40 m footprint in time_ago bin k
  L1      sum|f_a - f_b| / mean(sum f) of the 0-40 m map (spatial shape difference)
Relative change of n vs 64 is (X_n - X_64)/X_64 per seed, then the seed mean.
Seed noise is (X_64,s43 - X_64,s42)/mean of the two, i.e. the spread of two
independent 64-substep runs -- the same noise a single n-vs-64 pair carries.
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

runs, case = Path(sys.argv[1]), sys.argv[2]
seeds = [int(s) for s in sys.argv[3:]] or [42, 43]


def load(n, s):
    p = runs / f"{case}_n{n}_s{s}" / "footprints.zarr"
    if not p.exists():
        return None
    ds = xr.open_zarr(p)
    f = ds["footprint"].sum("release").values.astype(np.float64)  # (t, z, y, x)
    lat0, lon0 = float(ds["release_lat"].values[0]), float(ds["release_lon"].values[0])
    iy = int(np.abs(ds.latitude.values - lat0).argmin())
    ix = int(np.abs(ds.longitude.values - lon0).argmin())
    return f, iy, ix


def metrics(f, iy, ix):
    z0 = f[:, 0]
    m = {"z0": z0.sum(), "all": f.sum(),
         "near": z0[:, max(iy - 3, 0):iy + 4, max(ix - 3, 0):ix + 4].sum()}
    for k in range(f.shape[0]):
        m[f"age{k}"] = z0[k].sum()
    if f.shape[0] >= 8:
        m["age6+7"] = z0[6:8].sum()  # 18-24 h with 3 h bins
    m["_map"] = z0.sum(0)
    return m


M = {}
for n in (16, 32, 64):
    for s in seeds:
        r = load(n, s)
        if r is not None:
            M[(n, s)] = metrics(*r)
if not M:
    sys.exit(f"no runs for {case}")
keys = [k for k in next(iter(M.values())) if not k.startswith("_")]


def l1(a, b):
    return np.abs(a - b).sum() / (0.5 * (a.sum() + b.sum()))


print(f"### {case}  (runs present: {sorted(M)})\n")
print("| metric | 64 value (seed mean) | seed noise 64 s43 vs s42 | 16 vs 64 (per seed) | 16 vs 64 mean | 32 vs 64 (per seed) | 32 vs 64 mean |")
print("|---|---|---|---|---|---|---|")
for k in keys:
    v64 = [M[(64, s)][k] for s in seeds if (64, s) in M]
    noise = (v64[1] - v64[0]) / np.mean(v64) if len(v64) == 2 else np.nan
    row = [k, f"{np.mean(v64):.4g}", f"{100 * noise:+.2f}%"]
    for n in (16, 32):
        per = [(M[(n, s)][k] - M[(64, s)][k]) / M[(64, s)][k] for s in seeds if (n, s) in M and (64, s) in M]
        row += [" ".join(f"{100 * p:+.2f}%" for p in per), f"{100 * np.mean(per):+.2f}%" if per else "-"]
    print("| " + " | ".join(row) + " |")
# spatial L1 shape differences
print()
# seed spread at every n (s43 vs s42), a fuller look at the noise than 64 alone
print("| metric | seed spread n16 | seed spread n32 | seed spread n64 |")
print("|---|---|---|---|")
for k in keys:
    row = [k]
    for n in (16, 32, 64):
        a, b = M.get((n, 42)), M.get((n, 43))
        row.append(f"{100 * (b[k] - a[k]) / (0.5 * (a[k] + b[k])):+.2f}%" if a and b else "-")
    print("| " + " | ".join(row) + " |")
print()
# pooled over all paired seeds (when >= 3): mean +- s.e. of the per-seed relative
# change n vs 64, and the 64 seed-to-seed scatter (relative s.d. of single runs).
if len(seeds) >= 3:
    print(f"Pooled over seeds {seeds}:\n")
    print("| metric | 64 rel. s.d. (single run) | n | 16 vs 64 mean +- s.e. | n | 32 vs 64 mean +- s.e. |")
    print("|---|---|---|---|---|---|")
    for k in keys:
        v64 = np.array([M[(64, s)][k] for s in seeds if (64, s) in M])
        row = [k, f"{100 * v64.std(ddof=1) / v64.mean():.2f}%" if len(v64) > 1 else "-"]
        for n in (16, 32):
            d = np.array([(M[(n, s)][k] - M[(64, s)][k]) / M[(64, s)][k] for s in seeds if (n, s) in M and (64, s) in M])
            row += [str(len(d)), f"{100 * d.mean():+.2f}% +- {100 * d.std(ddof=1) / np.sqrt(len(d)):.2f}%" if len(d) > 1 else "-"]
        print("| " + " | ".join(row) + " |")
    print()
pairs = [("64 s42 vs 64 s43 (noise)", (64, 42), (64, 43))]
for n in (16, 32):
    for s in seeds:
        pairs.append((f"{n} vs 64, s{s}", (n, s), (64, s)))
for lab, a, b in pairs:
    if a in M and b in M:
        print(f"- L1(0-40 m map) {lab}: {l1(M[a]['_map'], M[b]['_map']):.3f}")
print()
