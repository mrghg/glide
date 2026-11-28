"""Write the ROT calm-check configs: per case and frame, one multi-site run whose
sites are identical copies of the receptor (4 replicates per inlet), so each
replicate is an independent set of 20,000 particles sharing the met fetches.
Physics as configs/smoke_mhd_single_release.yaml (Hanna + meander + Emanuel);
24 h back, 24 one-hour age bins.

With `fine`, the output grid is a ~1 km box round the receptor (lon +-1.2 deg in 160
cells, lat +-0.8 deg in 160 cells) and the run is 12 h back with 12 one-hour bins, to
resolve the near-receptor structure that the 0.35 deg production grid averages away.
The output grid does not change trajectories (particles are killed only outside
met_domain).

usage: make_configs.py <out_dir> [global_seed=42] [fine]
"""

import sys
from pathlib import Path

import yaml

CASES = {
    # name: (release start, [(site, lon, lat, inlet_m), ...])
    "HFD0131": (
        "2024-01-31T04:00:00Z",
        [("HFD10", 0.2300, 50.9770, 10.0), ("HFD100", 0.2300, 50.9770, 100.0)],
    ),
    "WAO1213": ("2023-12-13T01:00:00Z", [("WAO10", 1.1200, 52.9500, 10.0)]),
    "BSD0130": (
        "2024-01-30T02:00:00Z",
        [("BSD10", -1.1500, 54.3590, 10.0), ("BSD248", -1.1500, 54.3590, 248.0)],
    ),
}
N_REP = 4


def config(case, frame, seed, fine=False):
    t0, sites = CASES[case]
    site_list = [
        {"name": f"{s}_r{r}", "lon": lon, "lat": lat, "alt_agl_m": z}
        for s, lon, lat, z in sites
        for r in range(N_REP)
    ]
    return {
        "io": {
            "zarr_store": "data/era5-arco/EUROPE_*_ERA5-ARCO.zarr",
            "output_uri": f"outputs/agents/ROT/calm/runs/{case}.{frame}.s{seed}",
        },
        "simulation": {
            "start_time": t0,
            "length_seconds": 86400,
            "dt_seconds": 60,
            "device": "auto",
        },
        "release": {
            "kind": "multi_point_periodic",
            "sites": site_list,
            "start_time": t0,
            "period_seconds": 3600,
            "n_releases": 1,
            "duration_seconds": 3600,
            "n_particles_per_release": 20000,
            "seed": seed,
        },
        "turbulence": {
            "scheme": "hanna_1982",
            "horizontal_frame": frame,
            "meander": {"enabled": True, "coefficient": 0.16},
        },
        "convection": {"scheme": "emanuel_reduced", "emanuel": {"closure_c": 0.03}},
        "output_grid": {
            "lon_bounds": [-98.076, 39.556],
            "lat_bounds": [10.612, 79.174],
            "n_x": 391,
            "n_y": 293,
            "z_edges_m": [0.0, 40.0, 1000.0, 5000.0],
            "n_time_bins": 24,
            "time_bin_seconds": 3600,
        },
        **(
            {
                "output_grid": {
                    "lon_bounds": [sites[0][1] - 1.2, sites[0][1] + 1.2],
                    "lat_bounds": [sites[0][2] - 0.8, sites[0][2] + 0.8],
                    "n_x": 160,
                    "n_y": 160,
                    "z_edges_m": [0.0, 40.0, 1000.0, 5000.0],
                    "n_time_bins": 12,
                    "time_bin_seconds": 3600,
                }
            }
            if fine
            else {}
        ),
        "met_domain": {
            "lon_bounds": [-98.0, 39.5],
            "lat_bounds": [10.75, 79.0],
            "alt_max_m": 15000.0,
        },
        "batch": {"max_releases_per_batch": len(site_list)},
        "memory": {
            "met_cache_max_hours": 2,
            "log_every_steps": 100,
            "gc_every_steps": 50,
            "guard_check_every_steps": 10,
            "guard_max_rss_gib": None,
            "guard_max_device_allocated_gib": None,
            "guard_max_device_reserved_gib": None,
        },
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    fine = len(sys.argv) > 3 and sys.argv[3] == "fine"
    out.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        for frame in ("grid", "wind"):
            p = out / f"{case}.{frame}.{'f' if fine else 's'}{seed}.yaml"
            c = config(case, frame, seed, fine)
            if fine:
                c["simulation"]["length_seconds"] = 43200
            p.write_text(yaml.safe_dump(c, sort_keys=False))
            print(p)
