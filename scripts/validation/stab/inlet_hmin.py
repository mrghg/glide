"""Task STAB (3): does a 50 m or a 100 m floor on h put the inlet on different sides of h?

    .venv/bin/python scripts/validation/stab/inlet_hmin.py <out.json> <config.yaml> [...]

For every site in the given multi-site configs and every hour of the configured
release period (from the start, n_releases x period, rounded out to whole hours), the
surface fields are bilinearly interpolated to the site from the hourly store (blh,
u*, sensible heat flux, surface pressure), and the inlet's height in the scheme,
max(alt_agl_m, z_ubl = 2 m), is compared with h = max(blh, 50) and h = max(blh, 100).
The two floors disagree when h50 < z <= h100. Counted by regime (h/L with the 100 m
floor; stable h/L > 1, neutral, unstable h/L < -1), with the number of hours with
blh < 100 m (the floor changes the column's profile for every particle near the
ground there, whatever the inlet height).
"""

from __future__ import annotations

import glob
import json
import sys

import numpy as np
import pandas as pd
import xarray as xr
import yaml

KARMAN, G, R_D, CP = 0.4, 9.80665, 287.05, 1005.0
Z_UBL = 2.0
ROOT = "/home/u6za/chxmr.u6za/code/glide"


def main() -> None:
    out_path, cfgs = sys.argv[1], sys.argv[2:]
    sites: dict[str, dict] = {}
    for c in cfgs:
        with open(c) as fh:
            cfg = yaml.safe_load(fh)
        rel = cfg["release"]
        t0 = pd.Timestamp(rel["start_time"])
        t0 = t0 if t0.tz is None else t0.tz_convert(None)
        t1 = t0 + pd.Timedelta(seconds=rel["n_releases"] * rel["period_seconds"])
        store = cfg["io"]["zarr_store"]
        for s in rel.get("sites", []):
            key = s["name"]
            if key in sites:
                sites[key]["t0"] = min(sites[key]["t0"], t0)
                sites[key]["t1"] = max(sites[key]["t1"], t1)
                sites[key]["configs"].append(c)
            else:
                sites[key] = dict(s, t0=t0, t1=t1, store=store, configs=[c])
    res = {}
    for name, s in sites.items():
        paths = sorted(glob.glob(f"{ROOT}/{s['store']}"))
        ds = (
            xr.open_mfdataset(paths, engine="zarr", combine="by_coords")
            if len(paths) > 1
            else (xr.open_zarr(paths[0]))
        )
        ds = ds.sel(time=slice(s["t0"], s["t1"] - pd.Timedelta(seconds=1)))
        ds = ds.sortby("latitude").sel(
            longitude=slice(s["lon"] - 1, s["lon"] + 1), latitude=slice(s["lat"] - 1, s["lat"] + 1)
        )
        pt = dict(longitude=s["lon"], latitude=s["lat"])
        acc = float(ds.attrs.get("glide_flux_accumulation_seconds", 3600))
        blh = ds["boundary_layer_height"].interp(**pt).values.astype(np.float64)
        ust = np.maximum(ds["friction_velocity"].interp(**pt).values.astype(np.float64), 1e-3)
        shf = -ds["surface_sensible_heat_flux"].interp(**pt).values.astype(np.float64) / acc
        sp = ds["surface_pressure"].interp(**pt).values.astype(np.float64)
        den = KARMAN * G * shf
        ok = np.abs(den) > 1e-10
        L = np.where(ok, -(ust**3) * (sp / R_D) * CP / np.where(ok, den, 1.0), np.inf)
        h50, h100 = np.maximum(blh, 50.0), np.maximum(blh, 100.0)
        hl = h100 / L
        reg = np.where(hl > 1, "stable", np.where(hl < -1, "unstable", "neutral"))
        z = max(float(s["alt_agl_m"]), Z_UBL)
        differ = (z > h50) & (z <= h100)
        r = {
            "lon": s["lon"],
            "lat": s["lat"],
            "inlet_agl_m": s["alt_agl_m"],
            "period": [str(ds.time.values[0]), str(ds.time.values[-1])],
            "n_hours": int(blh.size),
            "configs": s["configs"],
            "blh_min_m": float(blh.min()),
            "blh_median_m": float(np.median(blh)),
            "hours_blh_below_50": int((blh < 50).sum()),
            "hours_blh_below_100": int((blh < 100).sum()),
            "hours_inlet_above_h50_below_h100": int(differ.sum()),
            "by_regime": {},
        }
        for g in ("stable", "neutral", "unstable"):
            m = reg == g
            r["by_regime"][g] = {
                "hours": int(m.sum()),
                "blh_below_100": int((m & (blh < 100)).sum()),
                "inlet_sides_differ": int((m & differ).sum()),
            }
        res[name] = r
        print(name, json.dumps(r))
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
