"""One sweep point of the A5 convergence study on real meteorology.

    PYTHONPATH=src python scripts/validation/convergence/run_realmet.py OUT_DIR \
        [--levels N|ladder23] [--dt DT] [--n-substeps N] [--n-particles N] [--members K] \
        [--seed S] [--hours H] [--device cuda|cpu] [--family NAME] [--tag TAG] \
        [--met-cache DIR [--prefetch]]

The case (``CASE`` below) is on the January 2024 EUROPE ERA5 store, which is
development data: the 2019 case library is the validation set and is not
touched before the pre-registration (dev/agent/INSTRUCTIONS.md §4). Three
receptor-hours on 17 January 2024, each released as ``--members`` independent
releases of ``--n-particles`` particles (``kind: samples``; release seeds
``seed + index``), followed back ``--hours`` hours with the shipped physics
(Hanna with meander, Emanuel convection, dry-air weighting, trapezoid
counting):

- ``MHD``: Mace Head, 10 m, 13:00–14:00 UTC;
- ``TACd``: Tacolneston, 185 m, 13:00–14:00 UTC (daytime);
- ``TACn``: Tacolneston, 185 m, 06:00–07:00 UTC (a stable night: ERA5's
  boundary-layer height at the nearest grid point is 168 m at 06 UTC and 153 m
  at 07 UTC, 17 to 32 m below the inlet; it was 230 to 510 m in the twelve
  hours before).

The meteorology box is a part of the store (``MET_DOMAIN``), not all of it,
to keep the read short; a particle that leaves it stops, at every setting
alike. The settings swept are the vertical grid the meteorology is
interpolated onto (``--levels``: a count of stretched levels with a 10 m first
layer, or ``ladder23``, the 23-level ladder that was the default before task
A01), the outer step, the sub-step count and the particle count.

The observables are computed from the written ``footprints.zarr`` and saved
per member in ``OUT_DIR/<name>.json``; the store itself is deleted:

- the footprint by layer (0–40 m, 40–1,000 m, 1–5 km), summed over the grid;
- the 0–40 m footprint by distance ring from the receptor and by time-ago band;
- a concentration-like number: the 0–40 m footprint times a fixed synthetic
  emission map (``emission_map``: a uniform background and six Gaussian
  sources, analytic, no inventory data), in mole-fraction units by the
  documented conversion (docs/physics.md §7).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

M_AIR = 0.02897  # kg mol-1
EARTH_RADIUS_M = 6_371_000.0

STORE = "data/era5-arco/EUROPE_*_ERA5-ARCO.zarr"
MET_DOMAIN = {"lon_bounds": (-60.0, 30.0), "lat_bounds": (30.0, 75.0), "alt_max_m": 15000.0}
OUTPUT_GRID = {
    "lon_bounds": (-60.012, 30.088),
    "lat_bounds": (29.960, 75.122),
    "n_x": 256,
    "n_y": 193,
    "z_edges_m": (0.0, 40.0, 1000.0, 5000.0),
}
TIME_BIN_S = 10_800  # 3 h
CASE = {
    "MHD": {"lon": -9.9046, "lat": 53.3267, "z": 10.0, "start": "2024-01-17T13:00:00Z"},
    "TACd": {"lon": 1.1387, "lat": 52.5176, "z": 185.0, "start": "2024-01-17T13:00:00Z"},
    "TACn": {"lon": 1.1387, "lat": 52.5176, "z": 185.0, "start": "2024-01-17T06:00:00Z"},
}
RING_EDGES_KM = (0.0, 50.0, 200.0, 800.0, 1.0e9)
BAND_EDGES_H = (0.0, 3.0, 12.0, 24.0, 1.0e9)
# Synthetic sources: (lon, lat, strength relative to the background, radius km).
SOURCES = (
    (-0.1, 51.5, 20.0, 40.0),
    (2.35, 48.85, 20.0, 40.0),
    (5.5, 51.5, 15.0, 120.0),
    (-6.26, 53.35, 10.0, 30.0),
    (-2.24, 53.48, 15.0, 50.0),
    (9.2, 45.5, 15.0, 100.0),
)
BACKGROUND_MOL_M2_S = 1.0e-9


def haversine_km(lon0: float, lat0: float, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    p0, p1 = np.radians(lat0), np.radians(lat)
    a = (
        np.sin((p1 - p0) / 2) ** 2
        + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lon - lon0) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a)) / 1000.0


def emission_map(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The synthetic surface flux (mol m-2 s-1) at cell centres ``[lat, lon]``."""

    lon2, lat2 = np.meshgrid(lon, lat)
    e = np.ones_like(lon2)
    for s_lon, s_lat, strength, radius in SOURCES:
        d = haversine_km(s_lon, s_lat, lon2, lat2)
        e += strength * np.exp(-0.5 * (d / radius) ** 2)
    return BACKGROUND_MOL_M2_S * e


def build_config(args: argparse.Namespace, out: Path) -> dict:
    samples = []
    for site, s in CASE.items():
        for k in range(args.members):
            samples.append({"name": f"{site}_{k:02d}", "lon": s["lon"], "lat": s["lat"],
                            "start_time": s["start"], "duration_seconds": 3600,
                            "alt_min_agl_m": s["z"], "alt_max_agl_m": s["z"]})  # fmt: skip
    # Listed in time order (the night release first), as `kind: samples` asks.
    samples.sort(key=lambda s: s["start_time"])
    length_s = args.hours * 3600
    met = dict(MET_DOMAIN)
    if args.levels == "ladder23":
        from lpdm.vertical_grid import default_agl_levels

        met["vertical_levels"] = [float(v) for v in default_agl_levels(met["alt_max_m"])]
    else:
        met["vertical_levels"] = int(args.levels)
    return {
        "io": {"zarr_store": str(common.REPO / STORE), "output_uri": str(out)},
        "simulation": {
            "start_time": min(s["start"] for s in CASE.values()),
            "length_seconds": length_s,
            "dt_seconds": args.dt,
            "device": args.device,
        },
        "release": {
            "kind": "samples",
            "samples": samples,
            "n_particles_per_release": args.n_particles,
            "seed": args.seed,
        },  # fmt: skip
        "batch": {"max_releases_per_batch": len(samples)},
        "turbulence": {
            "scheme": "hanna_1982",
            "n_substeps": args.n_substeps,
            "meander": {"enabled": True, "coefficient": 0.16},
        },  # fmt: skip
        "convection": {"scheme": "emanuel_reduced"},
        "output_grid": {
            **OUTPUT_GRID,
            "n_time_bins": -(-length_s // TIME_BIN_S),
            "time_bin_seconds": TIME_BIN_S,
        },  # fmt: skip
        "met_domain": met,
        "memory": {
            "met_cache_max_hours": 4,
            "met_cache_on_host": True,
            "met_prefetch": True,
            "log_every_steps": 0,
            "gc_every_steps": 50,
            "guard_check_every_steps": 10,
            "guard_max_rss_gib": 40.0,
        },  # fmt: skip
    }


def install_met_cache(cache_dir: Path) -> dict:
    """Keep every met window the production reader returns on disk, and serve it from
    there the next time (this study only: nothing under ``src/`` changes).

    The sweeps repeat one read of 50–60 hourly windows per vertical grid many
    times, and that read takes longer than the transport. ``_run`` still builds
    its own ``ArcoEra5ZarrReader`` exactly as in production; only its
    ``fetch_hourly_window`` is wrapped. A window is keyed by its start time, the
    requested box, the reader's vertical grid and its channels, so runs that
    differ in any of them never share one. A window read back is the saved
    tensors, bit for bit (``--check-met-cache`` reruns compare a cached run with
    an uncached one). Returns the hit and miss counts, updated in place."""

    import hashlib

    import torch

    from lpdm.met_reader import ArcoEra5ZarrReader

    cache_dir.mkdir(parents=True, exist_ok=True)
    original = ArcoEra5ZarrReader.fetch_hourly_window
    stats = {"hits": 0, "misses": 0}

    def cached(self, request):
        levels = np.asarray(self.agl_levels_m, dtype="float64")
        ident = repr((request.spatial, tuple(self.channel_names), levels.tobytes().hex(),
                      str(request.time.end)))  # fmt: skip
        key = hashlib.sha256(ident.encode()).hexdigest()[:12]
        path = cache_dir / f"L{levels.size}_{request.time.start:%Y%m%dT%H%M}_{key}.pt"
        if path.exists():
            stats["hits"] += 1
            return torch.load(path, weights_only=False)
        stats["misses"] += 1
        window = original(self, request)
        tmp = path.with_suffix(f".tmp{id(window)}")
        torch.save(window, tmp)
        tmp.replace(path)
        return window

    ArcoEra5ZarrReader.fetch_hourly_window = cached
    return stats


def observables(store: Path) -> dict:
    """Per-release observables of a written footprint (module docstring)."""

    import xarray as xr

    ds = xr.open_zarr(store)
    fp = ds["footprint"]
    if fp.attrs["density_weighting"] != "dry_air" or "kg-1" not in fp.attrs["units"]:
        raise ValueError(f"expected a dry_air footprint in s m3 kg-1, got {fp.attrs}")
    f = fp.transpose("release", "time_ago", "z_bin", "latitude", "longitude").values.astype(
        np.float64
    )
    lon, lat = ds["longitude"].values, ds["latitude"].values
    k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
    h_sfc = float(ds["z_top_m"].values[k0])
    age0 = ds["time_ago_start_hours"].values
    bands = np.digitize(age0 + 1e-9, BAND_EDGES_H) - 1
    names = [str(n) for n in ds["site"].values]  # the sample names (release labels)
    emis = emission_map(lon, lat)
    out = {"names": names, "layers_s_m3_kg": f.sum(axis=(1, 3, 4)).tolist(),
           "z_edges_m": [float(ds["z_bottom_m"].values[0]), *map(float, ds["z_top_m"].values)],
           "ring_edges_km": list(RING_EDGES_KM), "band_edges_h": list(BAND_EDGES_H),
           "ring_band_s_m3_kg": [], "conc_mol_mol": [], "conc_by_band_mol_mol": []}  # fmt: skip
    n_ring, n_band = len(RING_EDGES_KM) - 1, len(BAND_EDGES_H) - 1
    lon2, lat2 = np.meshgrid(lon, lat)
    for r, name in enumerate(names):
        site = CASE[name.rsplit("_", 1)[0]]
        rings = np.digitize(haversine_km(site["lon"], site["lat"], lon2, lat2), RING_EDGES_KM) - 1
        sfc = f[r, :, k0]  # [time_ago, lat, lon]
        rb = np.zeros((n_ring, n_band))
        for i in range(n_ring):
            per_bin = sfc[:, rings == i].sum(axis=1)
            for j in range(n_band):
                rb[i, j] = per_bin[bands == j].sum()
        out["ring_band_s_m3_kg"].append(rb.tolist())
        conc_bin = (sfc * emis[None]).sum(axis=(1, 2)) * M_AIR / h_sfc
        out["conc_mol_mol"].append(float(conc_bin.sum()))
        out["conc_by_band_mol_mol"].append(
            [float(conc_bin[bands == j].sum()) for j in range(n_band)]
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--levels", default="40")
    ap.add_argument("--dt", type=int, default=common.DEFAULT_DT_S)
    ap.add_argument("--n-substeps", type=int, default=common.DEFAULT_N_SUBSTEPS)
    ap.add_argument("--n-particles", type=int, default=20_000)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hours", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--family", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--met-cache", type=Path, default=None,
                    help="directory of saved met windows (install_met_cache)")  # fmt: skip
    ap.add_argument(
        "--prefetch",
        action="store_true",
        help="only fill --met-cache: one member of 10 particles, CPU, no record",
    )
    args = ap.parse_args(argv)
    if args.prefetch:
        if args.met_cache is None:
            ap.error("--prefetch needs --met-cache")
        args.members, args.n_particles, args.device, args.tag = 1, 10, "cpu", "prefetch"
    logging.basicConfig(level=logging.WARNING)
    common.assert_worktree_lpdm()
    from lpdm.config import RunConfig
    from lpdm.main import _run

    name = (f"realmet_L{args.levels}_dt{args.dt:03d}_n{args.n_substeps:03d}_p{args.n_particles}"
            f"x{args.members}_h{args.hours}_{args.device}_s{args.seed}")  # fmt: skip
    if args.tag:
        name += f"_{args.tag}"
    run_dir = args.out / f"run_{name}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cfg = RunConfig.model_validate(build_config(args, run_dir))
    config = cfg.model_dump(mode="json")
    cache_stats = install_met_cache(args.met_cache) if args.met_cache else None
    t = time.perf_counter()
    meta = _run(cfg)
    wall = time.perf_counter() - t
    assert meta["runtime"]["status"] == "completed", meta["runtime"]
    if args.prefetch:
        print(f"{name}: prefetched in {wall:.0f} s, {cache_stats}", flush=True)
        shutil.rmtree(run_dir, ignore_errors=True)
        return 0
    settings = {"case": "realmet", "levels": args.levels,
                "n_levels": len(cfg.met_domain.resolve_agl_levels()),
                "dt_seconds": args.dt, "n_substeps": args.n_substeps,
                "substep_seconds": args.dt / args.n_substeps, "n_particles": args.n_particles,
                "members": args.members, "hours": args.hours, "family": args.family}  # fmt: skip
    full_meta = json.loads((run_dir / "run_metadata.json").read_text())
    rec = {
        "name": name,
        "settings": settings,
        "wall_seconds": wall,
        "observables": observables(run_dir / "footprints.zarr"),
        "substep_exceedance": common.exceedance_of(run_dir),
        "runtime": common.runtime_of(run_dir),
        "phase_timers": full_meta.get("runtime", {}).get("phase_timers"),
        "met_cache": cache_stats,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "provenance": common.provenance(
            config, seeds={"seed": args.seed, "release_seeds": "seed + release index"},
            device=args.device, settings=settings,
        ),
    }  # fmt: skip
    common.write_record(args.out / f"{name}.json", rec)
    if not args.keep_store:
        shutil.rmtree(run_dir, ignore_errors=True)
    obs = rec["observables"]
    for site in CASE:
        idx = [i for i, n in enumerate(obs["names"]) if n.startswith(site + "_")]
        sfc = np.array([obs["layers_s_m3_kg"][i][0] for i in idx])
        conc = np.array([obs["conc_mol_mol"][i] for i in idx]) * 1e9
        print(f"{name} {site}: 0-40 m {sfc.mean():.4g} ± {sfc.std(ddof=1) / np.sqrt(len(idx)):.2g}"
              f" s m3 kg-1; conc {conc.mean():.4f} ± {conc.std(ddof=1) / np.sqrt(len(idx)):.4f}"
              " ppb", flush=True)  # fmt: skip
    rt = rec["runtime"]
    print(f"{name}: wall {wall:.0f} s, steps {rt['steps']}, peak RSS "
          f"{(rt['peak_rss_bytes'] or 0) / 2**30:.1f} GiB, device "
          f"{(rt['peak_device_allocated_bytes'] or 0) / 2**30:.1f} GiB", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
