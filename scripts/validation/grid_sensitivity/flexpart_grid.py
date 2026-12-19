"""A vertical grid built the way FLEXPART builds its own (comparison only, task A5A-GRID).

    PYTHONPATH=src python scripts/validation/grid_sensitivity/flexpart_grid.py OUT_JSON

FLEXPART (``verttransform_mod.f90``, ``verttransform_init``) takes, once, the first
grid point of its met domain with surface pressure above 1000 hPa, scanning rows
from the southern edge and points from the western edge, and uses the heights of
the model levels above the surface at that column, at the first met time it reads,
as its height grid everywhere and at all times. FLEXPART integrates the heights
hypsometrically from T_v; here they are ERA5's own model-level geopotential at that
column, minus the surface geopotential, over g (the same heights GLIDE's reader
uses). The met box is A5's ``MET_DOMAIN`` and the time is the latest release hour
(2024-01-17 13 UTC), where a backward FLEXPART run would start. The grid is 0 m,
then every model level below the box top (15 km), then 15 km.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
import common  # noqa: E402
import run_realmet  # noqa: E402

G = 9.80665
STORE = common.REPO / "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
WHEN = "2024-01-17T13:00"


def main(argv: list[str] | None = None) -> int:
    import xarray as xr

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    dom = run_realmet.MET_DOMAIN
    ds = xr.open_zarr(STORE).sel(time=WHEN)
    lat = ds.latitude.values
    lon = ds.longitude.values
    lat_in = np.sort(lat[(lat >= dom["lat_bounds"][0]) & (lat <= dom["lat_bounds"][1])])
    lon_in = np.sort(lon[(lon >= dom["lon_bounds"][0]) & (lon <= dom["lon_bounds"][1])])
    sp = ds.surface_pressure.sel(latitude=lat_in, longitude=lon_in).values  # [lat asc, lon asc]
    hit = np.argwhere(sp > 100000.0)
    if hit.size == 0:
        raise RuntimeError("no point with surface pressure above 1000 hPa")
    j, i = hit[0]  # first row from the south, first point from the west
    la, lo = float(lat_in[j]), float(lon_in[i])
    col = ds.sel(latitude=la, longitude=lo)
    phi = col.geopotential.values.astype(np.float64)
    phis = float(col.geopotential_at_surface.values)
    h = np.sort((phi - phis) / G)
    top = dom["alt_max_m"]
    levels = [0.0, *[float(v) for v in h if 0.0 < v < top - 1.0], float(top)]
    args.out.write_text(json.dumps(levels))
    print(f"reference column lon {lo}, lat {la}, ps {float(sp[j, i]) / 100:.1f} hPa, "
          f"z_sfc {phis / G:.1f} m; {len(levels)} levels; first {levels[:6]}; "
          f"spacing at ~500 m {np.diff(levels)[np.searchsorted(levels, 500.0) - 1]:.0f} m, "
          f"~1.5 km {np.diff(levels)[np.searchsorted(levels, 1500.0) - 1]:.0f} m, "
          f"~5 km {np.diff(levels)[np.searchsorted(levels, 5000.0) - 1]:.0f} m")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
