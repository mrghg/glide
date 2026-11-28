"""Task STAB (4): how much could moisture move columns across the h/L thresholds?

    .venv/bin/python scripts/validation/stab/moisture_scenarios.py <store.zarr> <out.json> \
        [--box lon0 lon1 lat0 lat1]

The stores carry no latent heat flux, so this is a scenario calculation, not a
measurement. The virtual (buoyancy) heat flux is H_v = H + 0.61 c_p T LE / L_v
= H + a LE, with a = 0.61 c_p T / L_v ~ 0.07 (T = 280 K here). L, and so |h/L|,
scales as 1/H_v. Scenarios: (i) a Bowen ratio beta = H / LE applied where H > 0
(daytime / warm-surface columns), separately over sea and land (sea: |z_s| < 2 m);
(ii) a fixed evaporation LE over sea at every hour (including H <= 0 columns),
nothing over land. Reports the fraction of all column-hours whose regime changes
(h = max(blh, 50 m)).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import xarray as xr

KARMAN, G, R_D, CP, LV = 0.4, 9.80665, 287.05, 1005.0, 2.5e6
A = 0.61 * CP * 280.0 / LV


def regime(hl: np.ndarray) -> np.ndarray:
    return np.where(hl > 1, 0, np.where(hl < -1, 2, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("out")
    ap.add_argument("--box", nargs=4, type=float, default=None)
    args = ap.parse_args()
    ds = xr.open_zarr(args.store)
    if args.box is not None:
        lo0, lo1, la0, la1 = args.box
        ds = ds.sel(longitude=slice(lo0, lo1), latitude=slice(la1, la0))
    acc = float(ds.attrs.get("glide_flux_accumulation_seconds", 3600))
    sea = np.abs(ds["geopotential_at_surface"].isel(time=0).values / G) < 2.0
    scen = {
        "beta_sea0.1_land0.3": (0.1, 0.3, None),
        "beta_sea0.3_land1.0": (0.3, 1.0, None),
        "beta_sea0.5_land2.0": (0.5, 2.0, None),
        "LE_sea50_fixed": (None, None, 50.0),
        "LE_sea100_fixed": (None, None, 100.0),
    }
    keys = ["n", "changed", "N_to_U", "S_to_N", "S_to_U", "sea_changed", "land_changed"]
    tot = {s: dict.fromkeys(keys, 0) for s in scen}
    nt = ds.sizes["time"]
    for t0 in range(0, nt, 24):
        sl = slice(t0, min(t0 + 24, nt))
        blh = np.maximum(ds["boundary_layer_height"].isel(time=sl).values.astype(np.float64), 50.0)
        ust = np.maximum(ds["friction_velocity"].isel(time=sl).values.astype(np.float64), 1e-3)
        H = -ds["surface_sensible_heat_flux"].isel(time=sl).values.astype(np.float64) / acc
        sp = ds["surface_pressure"].isel(time=sl).values.astype(np.float64)
        num = -(ust**3) * (sp / R_D) * CP

        def hl_of(flux, blh=blh, num=num):
            den = KARMAN * G * flux
            ok = np.abs(den) > 1e-10
            return np.where(ok, blh / (num / np.where(ok, den, 1.0)), 0.0)

        r0 = regime(hl_of(H))
        seab = np.broadcast_to(sea, H.shape)
        for s, (bs, bl, le) in scen.items():
            if le is None:
                beta = np.where(seab, bs, bl)
                Hv = np.where(H > 0, H * (1.0 + A / beta), H)
            else:
                Hv = np.where(seab, H + A * le, H)
            r1 = regime(hl_of(Hv))
            d = tot[s]
            ch = r1 != r0
            d["n"] += int(H.size)
            d["changed"] += int(ch.sum())
            d["N_to_U"] += int(((r0 == 1) & (r1 == 2)).sum())
            d["S_to_N"] += int(((r0 == 0) & (r1 == 1)).sum())
            d["S_to_U"] += int(((r0 == 0) & (r1 == 2)).sum())
            d["sea_changed"] += int((ch & seab).sum())
            d["land_changed"] += int((ch & ~seab).sum())
        print(t0, flush=True)
    n_sea = int(sea.sum()) * nt
    n_land = int((~sea).sum()) * nt
    out = {"store": args.store, "box": args.box, "a": A, "counts": tot, "fractions": {}}
    for s, d in tot.items():
        out["fractions"][s] = {k: v / d["n"] for k, v in d.items() if k != "n"}
        out["fractions"][s]["sea_changed_of_sea"] = d["sea_changed"] / max(n_sea, 1)
        out["fractions"][s]["land_changed_of_land"] = d["land_changed"] / max(n_land, 1)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["fractions"], indent=1))


if __name__ == "__main__":
    main()
