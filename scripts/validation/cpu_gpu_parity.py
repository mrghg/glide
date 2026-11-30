#!/usr/bin/env python
"""CPU/GPU parity of footprints over several seeds, judged against seed scatter.

The CPU (eager) and CUDA (compiled, static path) runs draw different random
numbers, so their footprints are different realisations of the same model and
cannot agree bit for bit. They should agree within particle noise. For each run
this computes a few scalar summaries of a single-release footprint; for each
summary it compares the CPU mean with the CUDA mean against the seed-to-seed
scatter on each device, and it compares the cell-wise difference between a CPU
and a CUDA run with that between two runs on the same device.

    python scripts/validation/cpu_gpu_parity.py --receptor -9.9046 53.3267 \
        --cpu <run dir>... --cuda <run dir>... [--json out.json]

Run directories hold `footprints.zarr`. Summaries (release 0, all age bins):
total (all layers), each layer's total, the receptor's cell in the lowest layer,
and the lowest layer's ring around it (the 3 x 3 block minus the cell).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import xarray as xr


def load(run: Path) -> xr.DataArray:
    fp = xr.open_zarr(run / "footprints.zarr")["footprint"]
    return fp.isel(release=0).sum("time_ago").load().astype(np.float64)


def summaries(fp: xr.DataArray, lon: float, lat: float) -> dict[str, float]:
    ix = int(np.abs(fp["longitude"].values - lon).argmin())
    iy = int(np.abs(fp["latitude"].values - lat).argmin())
    z0 = fp.isel(z_bin=0).values
    block = z0[iy - 1 : iy + 2, ix - 1 : ix + 2].sum()
    out = {"total": float(fp.sum())}
    for k in range(fp.sizes["z_bin"]):
        out[f"layer{k}"] = float(fp.isel(z_bin=k).sum())
    out["receptor_cell"] = float(z0[iy, ix])
    out["ring1"] = float(block - z0[iy, ix])
    return out


def l1(a: xr.DataArray, b: xr.DataArray, layer: int = 0) -> float:
    """Cell-wise sum |a - b| over the layer, relative to the mean of the two totals."""
    x, y = a.isel(z_bin=layer).values, b.isel(z_bin=layer).values
    return float(np.abs(x - y).sum() / (0.5 * (x.sum() + y.sum())))


def mean_sd(v: list[float]) -> tuple[float, float]:
    m = float(np.mean(v))
    return m, float(np.std(v, ddof=1)) if len(v) > 1 else math.nan


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--receptor", nargs=2, type=float, required=True, metavar=("LON", "LAT"))
    p.add_argument("--cpu", nargs="+", type=Path, required=True)
    p.add_argument("--cuda", nargs="+", type=Path, required=True)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)

    fps = {"cpu": [load(r) for r in args.cpu], "cuda": [load(r) for r in args.cuda]}
    s = {d: [summaries(f, *args.receptor) for f in v] for d, v in fps.items()}
    keys = list(s["cpu"][0])

    rows = []
    print("| summary | CPU mean ± s.d. | CUDA mean ± s.d. | CUDA − CPU | SE of difference | z |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for k in keys:
        mc, sc = mean_sd([r[k] for r in s["cpu"]])
        mg, sg = mean_sd([r[k] for r in s["cuda"]])
        rel = (mg - mc) / mc
        se = math.sqrt(sc**2 / len(s["cpu"]) + sg**2 / len(s["cuda"])) / mc
        z = rel / se if se > 0 else math.nan
        rows.append(
            {
                "summary": k,
                "cpu_mean": mc,
                "cpu_sd_rel": sc / mc,
                "cuda_mean": mg,
                "cuda_sd_rel": sg / mg,
                "cuda_minus_cpu_rel": rel,
                "se_rel": se,
                "z": z,
            }
        )
        print(
            f"| {k} | {mc:.6g} ± {100 * sc / mc:.2f}% | {mg:.6g} ± {100 * sg / mg:.2f}% "
            f"| {100 * rel:+.3f}% | {100 * se:.3f}% | {z:+.2f} |"
        )

    # Cell-wise L1 (lowest layer): across devices vs within a device.
    cross = [l1(a, b) for a, b in itertools.product(fps["cpu"], fps["cuda"])]
    within = [l1(a, b) for d in fps for a, b in itertools.combinations(fps[d], 2)]
    print()
    print("| lowest-layer cell-wise L1 (sum abs diff / total) | n pairs | mean | min | max |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, v in (("CPU vs CUDA (all pairs)", cross), ("same device, different seeds", within)):
        print(f"| {name} | {len(v)} | {np.mean(v):.4f} | {np.min(v):.4f} | {np.max(v):.4f} |")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "cpu_runs": [str(r) for r in args.cpu],
                    "cuda_runs": [str(r) for r in args.cuda],
                    "per_run": s,
                    "rows": rows,
                    "l1_cross": cross,
                    "l1_within": within,
                },
                indent=2,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
