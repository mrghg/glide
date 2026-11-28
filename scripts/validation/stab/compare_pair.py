"""Task STAB: footprint difference of paired runs against a seed-noise reference.

    .venv/bin/python scripts/validation/stab/compare_pair.py <ref run> <run> [<run> ...]

Footprints summed over releases and time. Per run against the reference: relative
change of each z bin's total; of the 0-40 m sum within 1 and 5 cells of the receptor
(near field); and the normalised L1 difference sum|B - A| / sum A of the 0-40 m layer
on the native grid and coarsened 4 x 4. Pass a different-seed run of the same
configuration to read the paired difference against sampling noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr


def load(d: str):
    ds = xr.open_zarr(Path(d) / "footprints.zarr")
    fp = ds["footprint"].values.astype(np.float64).sum(axis=(0, 1))  # [z, y, x]
    return fp, ds


def coarsen(a: np.ndarray, k: int) -> np.ndarray:
    ny, nx = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:ny, :nx].reshape(ny // k, k, nx // k, k).sum(axis=(1, 3))


def main() -> None:
    ref_dir, *others = sys.argv[1:]
    ref, ds = load(ref_dir)
    lon_e, lat_e = ds["longitude_edge"].values, ds["latitude_edge"].values
    rlon = float(np.atleast_1d(ds["release_lon"].values)[0])
    rlat = float(np.atleast_1d(ds["release_lat"].values)[0])
    ix = int(np.searchsorted(lon_e, rlon, side="right") - 1)
    iy = int(np.searchsorted(lat_e, rlat, side="right") - 1)
    if lat_e[0] > lat_e[-1]:
        iy = int(np.searchsorted(-lat_e, -rlat, side="right") - 1)
    print(f"reference {ref_dir}; receptor cell (iy, ix) = ({iy}, {ix})")
    print(f"   z-bin sums {np.array2string(ref.sum(axis=(1, 2)), precision=5)}")

    def near(a, r):
        return a[0, max(iy - r, 0) : iy + r + 1, max(ix - r, 0) : ix + r + 1].sum()

    for d in others:
        fp, _ = load(d)
        rel = fp.sum(axis=(1, 2)) / ref.sum(axis=(1, 2)) - 1.0
        l1 = np.abs(fp[0] - ref[0]).sum() / ref[0].sum()
        l1c = np.abs(coarsen(fp[0], 4) - coarsen(ref[0], 4)).sum() / ref[0].sum()
        print(f"{d}:")
        print(f"   z-bin total rel. change {np.array2string(rel, precision=4)}")
        print(
            f"   0-40 m near field rel. change: 3x3 {near(fp, 1) / near(ref, 1) - 1:+.4f}, "
            f"11x11 {near(fp, 5) / near(ref, 5) - 1:+.4f}"
        )
        print(f"   0-40 m normalised L1: native {l1:.4f}, 4x4-coarsened {l1c:.4f}")


if __name__ == "__main__":
    main()
