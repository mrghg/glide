"""Scan the ERA5 EUROPE stores near candidate receptor sites for weak, turning winds
under stable or neutral conditions (ROT calm check, decision 0032 follow-up).

For each site and hour T (a candidate release time, backward run), over the 12 h
window [T-12 h, T] at the model level nearest the inlet height and the 9-cell
box around the site:
  - mean and min box-mean wind speed, the fraction of hours below 2 m/s;
  - the direction swing: the largest circular range of the hourly wind directions,
    and the cumulative absolute turning (sum of hourly direction changes);
  - the mean sensible heat flux (ERA5 J m-2 per hour, downward positive: > 0 is a
    stable surface layer) and the mean boundary-layer height.

usage: scan_calm.py <out_dir>   (reads data/era5-arco/EUROPE_* from the cwd)
"""

import sys
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

dask.config.set(scheduler="threads", num_workers=8)

SITES = {  # name: lon, lat, inlet m agl
    "MHD": (-9.9046, 53.3267, 10.0),
    "RGL": (-2.5400, 51.9970, 90.0),
    "TAC": (1.1387, 52.5176, 185.0),
    "HFD": (0.2300, 50.9770, 100.0),
    "BSD": (-1.1500, 54.3590, 248.0),
    "WAO": (1.1200, 52.9500, 10.0),
    "CBW": (4.9270, 51.9710, 200.0),
}
# Approximate heights (m agl) of ERA5 L137 model levels 137..128
LEVEL_Z = {
    137: 10,
    136: 31,
    135: 54,
    134: 79,
    133: 107,
    132: 137,
    131: 170,
    130: 205,
    129: 245,
    128: 288,
}


def level_for(z):
    return min(LEVEL_Z, key=lambda k: abs(LEVEL_Z[k] - z))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stores = sorted(Path("data/era5-arco").glob("EUROPE_*_ERA5-ARCO.zarr"))
    ds = xr.open_mfdataset([str(s) for s in stores], engine="zarr", combine="by_coords", chunks={})
    rows = []
    series = {}
    for name, (lon, lat, zin) in SITES.items():
        lev = level_for(zin)
        iy = int(np.abs(ds.latitude.values - lat).argmin())
        ix = int(np.abs(ds.longitude.values - lon).argmin())
        box = dict(latitude=slice(iy - 1, iy + 2), longitude=slice(ix - 1, ix + 2))
        sub = ds[["u_component_of_wind", "v_component_of_wind"]].sel(hybrid=float(lev)).isel(**box)
        u = sub.u_component_of_wind.mean(("latitude", "longitude"))
        v = sub.v_component_of_wind.mean(("latitude", "longitude"))
        sp_box = np.hypot(sub.u_component_of_wind, sub.v_component_of_wind).mean(
            ("latitude", "longitude")
        )
        sfc = ds[["surface_sensible_heat_flux", "boundary_layer_height", "friction_velocity"]].isel(
            latitude=iy, longitude=ix
        )
        u, v, sp_box, sfc = dask.compute(u, v, sp_box, sfc)
        df = pd.DataFrame(
            {
                "u": u.values,
                "v": v.values,
                "speed": np.hypot(u.values, v.values),
                "speed_cellmean": sp_box.values,
                "dir_to_deg": np.degrees(np.arctan2(v.values, u.values)) % 360,
                "sshf": sfc.surface_sensible_heat_flux.values,
                "blh": sfc.boundary_layer_height.values,
                "ustar": sfc.friction_velocity.values,
            },
            index=pd.DatetimeIndex(ds.time.values, name="time"),
        )
        df.to_csv(out / f"series_{name}.csv")
        series[name] = df
        th = np.radians(df.dir_to_deg.values)
        for k in range(12, len(df)):
            w = slice(k - 12, k + 1)
            spd = df.speed.values[w]
            d = np.degrees(np.angle(np.exp(1j * np.diff(th[w]))))  # signed hourly turns
            cum = np.abs(d).sum()
            net = abs(d.sum())
            # circular range: 360 - largest gap between sorted directions
            a = np.sort(np.degrees(th[w]) % 360)
            gaps = np.diff(np.concatenate([a, [a[0] + 360]]))
            crange = 360 - gaps.max()
            rows.append(
                {
                    "site": name,
                    "level": lev,
                    "release_time": df.index[k],
                    "mean_speed": spd.mean(),
                    "min_speed": spd.min(),
                    "frac_lt2": (spd < 2.0).mean(),
                    "frac_lt1": (spd < 1.0).mean(),
                    "speed_cellmean": df.speed_cellmean.values[w].mean(),
                    "dir_range_deg": crange,
                    "turn_cum_deg": cum,
                    "turn_net_deg": net,
                    "sshf_mean": df.sshf.values[w].mean(),
                    "blh_mean": df.blh.values[w].mean(),
                    "ustar_mean": df.ustar.values[w].mean(),
                }
            )
        print(name, "level", lev, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "windows.csv", index=False)
    # Candidates: weak (mean < 2.5 m/s, >= half the hours < 2 m/s), turning (range > 90°),
    # not convective (mean sshf >= -50 kJ/m2/h, i.e. at most weakly unstable)
    c = res[
        (res.mean_speed < 2.5)
        & (res.frac_lt2 >= 0.5)
        & (res.dir_range_deg > 90)
        & (res.sshf_mean > -5e4)
    ]
    c = c.sort_values(["mean_speed"])
    c.to_csv(out / "candidates.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(c.groupby("site").size())
        print(c.head(60).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
