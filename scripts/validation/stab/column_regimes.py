"""Task STAB (1a): how often real ERA5 columns sit near GLIDE's h/L thresholds.

    .venv/bin/python scripts/validation/stab/column_regimes.py <store.zarr> <out.json> \
        [--box lon0 lon1 lat0 lat1]

Reads only surface fields (blh, u*, sensible heat flux, surface pressure) of every
hour and grid column and diagnoses h/L exactly as ``HannaScheme.step`` does:
h = max(blh, h_min), u* >= 1e-3, H = -accumulated/period (W m-2, positive up),
L = -u*^3 (T rho) c_p / (kappa g H), with T rho = p_s / R_d (the temperature cancels
in the dry formula), L = +inf where |kappa g H| <= 1e-10. Neutral is -1 <= h/L <= 1.

Reports, for h_min = 50 m (default) and 100 m (validation, decision 0024):
regime fractions; the fraction of column-hours with ||h/L| - 1| <= 0.2 (and 0.1),
split by side; the same over "sea" and "land" (sea taken as surface geopotential
height within 2 m of 0, a crude proxy: there is no land-sea mask in the store).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import xarray as xr

KARMAN, G, R_D, CP = 0.4, 9.80665, 287.05, 1005.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("out")
    ap.add_argument("--box", nargs=4, type=float, default=None)
    ap.add_argument("--chunk", type=int, default=24)
    args = ap.parse_args()
    ds = xr.open_zarr(args.store)
    if args.box is not None:
        lo0, lo1, la0, la1 = args.box
        ds = ds.sel(longitude=slice(lo0, lo1), latitude=slice(la1, la0))
    acc = float(ds.attrs.get("glide_flux_accumulation_seconds", 3600))
    zs = ds["geopotential_at_surface"].isel(time=0).values / G
    sea = np.abs(zs) < 2.0
    masks = {"all": np.ones_like(sea), "sea": sea, "land": ~sea}
    hmins = (50.0, 100.0)
    keys = [
        "n",
        "stable",
        "neutral",
        "unstable",
        "near02_stable",
        "near02_unstable",
        "near01_stable",
        "near01_unstable",
        "h_below_100",
        "h_below_50",
    ]
    tot = {h: {m: dict.fromkeys(keys, 0) for m in masks} for h in hmins}
    nt = ds.sizes["time"]
    for t0 in range(0, nt, args.chunk):
        sl = slice(t0, min(t0 + args.chunk, nt))
        blh = ds["boundary_layer_height"].isel(time=sl).values.astype(np.float64)
        ust = np.maximum(ds["friction_velocity"].isel(time=sl).values.astype(np.float64), 1e-3)
        shf = -ds["surface_sensible_heat_flux"].isel(time=sl).values.astype(np.float64) / acc
        sp = ds["surface_pressure"].isel(time=sl).values.astype(np.float64)
        denom = KARMAN * G * shf
        num = -(ust**3) * (sp / R_D) * CP
        ok = np.abs(denom) > 1e-10
        L = np.where(ok, num / np.where(ok, denom, 1.0), np.inf)
        for hmin in hmins:
            h = np.maximum(blh, hmin)
            hl = h / L
            a = np.abs(hl)
            for m, mk in masks.items():
                mm = np.broadcast_to(mk, hl.shape)
                d = tot[hmin][m]
                d["n"] += int(mm.sum())
                d["stable"] += int((mm & (hl > 1)).sum())
                d["unstable"] += int((mm & (hl < -1)).sum())
                d["neutral"] += int((mm & (hl >= -1) & (hl <= 1)).sum())
                d["near02_stable"] += int((mm & (np.abs(a - 1) <= 0.2) & (hl > 0)).sum())
                d["near02_unstable"] += int((mm & (np.abs(a - 1) <= 0.2) & (hl < 0)).sum())
                d["near01_stable"] += int((mm & (np.abs(a - 1) <= 0.1) & (hl > 0)).sum())
                d["near01_unstable"] += int((mm & (np.abs(a - 1) <= 0.1) & (hl < 0)).sum())
                d["h_below_100"] += int((mm & (blh < 100)).sum())
                d["h_below_50"] += int((mm & (blh < 50)).sum())
        print(f"{t0}/{nt}", flush=True)
    out = {
        "store": args.store,
        "box": args.box,
        "n_time": nt,
        "time_range": [str(ds.time.values[0]), str(ds.time.values[-1])],
        "counts": {},
        "fractions": {},
    }
    for hmin in hmins:
        out["counts"][str(hmin)] = tot[hmin]
        out["fractions"][str(hmin)] = {
            m: {k: v / max(d["n"], 1) for k, v in d.items() if k != "n"}
            for m, d in tot[hmin].items()
        }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["fractions"], indent=1))


if __name__ == "__main__":
    main()
