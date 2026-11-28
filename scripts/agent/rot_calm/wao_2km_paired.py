"""Per-replicate WAO1213 fine-grid 0-40 m totals within 2 km, wind vs grid (paired).

usage: wao_2km_paired.py <runs_dir>
"""

import sys

import numpy as np
import xarray as xr

R = sys.argv[1] + "/WAO1213.%s.f43/footprints.zarr"
out = {}
for fr in ("wind", "grid"):
    ds = xr.open_zarr(R % fr)
    f = ds.footprint.isel(z_bin=0).values.astype(float)
    la, lo = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    x = (lo - 1.12) * 111.32 * np.cos(np.deg2rad(52.95))
    y = (la - 52.95) * 110.54
    m = np.hypot(x, y) <= 2
    out[fr] = {
        k: f[:, a:b][..., m].sum(axis=(1, 2))
        for k, (a, b) in {"0-1": (0, 1), "1-2": (1, 2), "0-3": (0, 3)}.items()
    }
for k in out["wind"]:
    w, g = out["wind"][k], out["grid"][k]
    print(
        k,
        "wind",
        np.round(w / g.mean(), 4),
        "grid",
        np.round(g / g.mean(), 4),
        "paired %",
        np.round(100 * (w / g - 1), 3),
    )
