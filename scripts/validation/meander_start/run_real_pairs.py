"""Real-meteorology paired check of the meander start (task MEANDER).

    PYTHONPATH=src python scripts/validation/meander_start/run_real_pairs.py OUT_DIR \
        --seed S --start zero|stationary [--date 2024-01-15] [--hours 24] \
        [--n-particles N] [--members K] [--grid europe|fine] [--device cuda|cpu] [--keep-store]
    PYTHONPATH=src python scripts/validation/meander_start/run_real_pairs.py \
        --table|--summary DIR [DIR ...]
    PYTHONPATH=src python scripts/validation/meander_start/run_real_pairs.py \
        --cells DIR [DIR ...] [--block 1 3 9] [--min-share 0.005] [--list N]

One run is the smoke configuration (``configs/smoke_mhd_single_release.yaml``:
Hanna with the meander, Emanuel convection, the EUROPE output grid) with

- the meteorology restricted to the January 2024 EUROPE store;
- four releases of one hour on ``--date``: Mace Head (10 m) and Tacolneston
  (185 m; the site of ``configs/ab_multisite_perf.yaml``), each at 02:00 UTC
  (night) and 13:00 UTC (day), followed ``--hours`` backward;
- hourly time-ago bins, on the configuration's output grid or, with ``--grid
  fine``, on cells of about 2.7 × 2.8 km over the British Isles (use a separate
  OUT_DIR: the two are never pooled);
- the meander velocities started at zero (the default) or, with ``--start
  stationary``, from N(0, σ_m²) at each particle's first step (the option
  ``turbulence.meander.stationary_start``).

The two starts of a seed share the release positions and times, the release
velocities and the step noise (the stationary draws come from their own
generator), so their footprints are compared pairwise. Each run writes
``OUT_DIR/<date>_s<S>_<start>.json``: for every release, the 0–40 m footprint
summed over the cells of each Chebyshev ring around the receptor's cell, per
time-ago bin.

``--table`` prints, per release, the paired change (stationary − zero)/zero of
each ring's footprint summed over all time-ago bins, and of the first hourly
bins, with standard errors over the pairs: R = ΣS/ΣZ, s.e.
sqrt(var(S_i − R·Z_i)/n)/mean(Z). A pair is one release sample run with both
starts from one seed; ``--members K`` puts K independent samples of every
release in one run (release seeds seed + index, their own particles and noise),
which costs little more on a GPU than one. The last column is the relative
standard error of the zero-start value itself, for scale. ``--summary`` prints
one table per date instead (regions by releases, all time-ago bins summed) and
counts how many hourly cells lie beyond 2 and 3 standard errors.

Rings sum around the receptor, so they hide a change across the wind (cells
under the plume's axis against cells beside it). ``--cells`` reads the stores
that ``--keep-store`` left in each DIR and prints, per release, the paired
change of single output cells (0–40 m, all time-ago bins summed) that hold at
least ``--min-share`` of the release's footprint: its root mean square, the
root mean square of its standard errors, the part beyond that noise, and how
many cells lie beyond 2 and 3 standard errors. ``--block N`` sums N × N cells
first (9 on the fine grid is about the shipped grid's cell); ``--list N`` adds
the N cells with the largest share, with their place relative to the receptor.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "validation" / "reciprocity"))

import provenance  # noqa: E402

STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
SITES = {"MHD": (-9.9046, 53.3267, 10.0), "TAC": (1.1387, 52.5176, 185.0)}
RELEASE_HOURS = {"night": 2, "day": 13}
# Chebyshev distance (cells) from the receptor's cell: [first, last].
RINGS = {"receptor cell": (0, 0), "ring 1": (1, 1), "rings 2–3": (2, 3), "rings 4–10": (4, 10),
         "beyond 10": (11, 10**9), "total": (0, 10**9)}  # fmt: skip
STARTS = ("zero", "stationary")
# Output grids: the configuration's own (EUROPE, cells of 0.352° × 0.234°, about
# 23 × 26 km at the sites) and a fine one over the British Isles, cells of 0.04° ×
# 0.025° (about 2.7 × 2.8 km), to see the first kilometres at real σ_m.
GRIDS = {
    "europe": None,
    "fine": {"lon_bounds": [-14.0, 6.0], "lat_bounds": [49.0, 57.0], "n_x": 500, "n_y": 320},
}


def build_config(args: argparse.Namespace, out: Path):
    from lpdm.config import RunConfig

    base = RunConfig.from_yaml(REPO / "configs" / "smoke_mhd_single_release.yaml")
    cfg = base.model_dump(mode="json")
    day = datetime.fromisoformat(args.date).replace(tzinfo=UTC)
    samples = []
    hours_used = []
    for label, hour in sorted(RELEASE_HOURS.items(), key=lambda kv: kv[1]):
        for site, (lon, lat, alt) in SITES.items():
            if args.only and f"{site}_{label}" not in args.only:
                continue
            hours_used.append(hour)
            for m in range(args.members):
                samples.append({
                    "name": f"{site}_{label}" + (f"_m{m}" if args.members > 1 else ""),
                    "lon": lon, "lat": lat,
                    "start_time": (day + timedelta(hours=hour)).isoformat(),
                    "duration_seconds": 3600, "alt_min_agl_m": alt, "alt_max_agl_m": alt,
                })  # fmt: skip
    if not samples:
        raise SystemExit(f"--only {args.only}: no such release")
    first = day + timedelta(hours=min(hours_used))
    earliest_met = first - timedelta(hours=args.hours)
    if earliest_met < datetime(2024, 1, 1, 1, tzinfo=UTC):
        raise SystemExit("the run would need meteorology before January 2024")
    cfg["io"] = {"zarr_store": str(REPO / STORE), "output_uri": str(out)}
    cfg["simulation"] |= {
        "start_time": first.isoformat(),
        "length_seconds": args.hours * 3600,
        "device": args.device,
    }
    cfg["release"] = {
        "kind": "samples",
        "samples": samples,
        "n_particles_per_release": args.n_particles,
        "seed": args.seed,
    }
    cfg["batch"] = {"max_releases_per_batch": len(samples)}
    cfg["turbulence"]["meander"]["stationary_start"] = args.start == "stationary"
    cfg["output_grid"] |= {"n_time_bins": args.hours, "time_bin_seconds": 3600}
    cfg["output_grid"] |= GRIDS[args.grid] or {}
    cfg["memory"] |= {"met_cache_max_hours": 8, "log_every_steps": 500}
    return RunConfig.model_validate(cfg)


def ring_sums(store: Path) -> dict:
    """Per release: the 0–40 m footprint summed over each ring, per time-ago bin."""

    import xarray as xr

    ds = xr.open_zarr(store)
    fp = ds["footprint"]
    k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
    assert float(ds["z_top_m"].values[k0]) == 40.0
    layer = fp.isel(z_bin=k0).transpose("release", "time_ago", "latitude", "longitude")
    values = layer.values.astype(np.float64)
    lon_e, lat_e = ds["longitude_edge"].values, ds["latitude_edge"].values
    names = [str(n) for n in ds["site"].values]  # the samples' names
    out = {}
    for r in range(values.shape[0]):
        name = names[r]
        lon, lat, alt = SITES[name.split("_")[0]]
        assert abs(float(ds["release_lon"].values[r]) - lon) < 1e-9
        assert abs(float(ds["release_lat"].values[r]) - lat) < 1e-9
        assert float(ds["release_alt_agl_m"].values[r]) == alt
        i0 = int(np.searchsorted(lon_e, lon, side="right") - 1)
        j0 = int(np.searchsorted(np.sort(lat_e), lat, side="right") - 1)
        lat_idx = np.arange(values.shape[2])
        if lat_e[0] > lat_e[-1]:  # latitude stored north to south
            j0 = values.shape[2] - 1 - j0
        cheb = np.maximum(np.abs(lat_idx[:, None] - j0), np.abs(np.arange(values.shape[3]) - i0))
        out[name] = {
            "receptor_cell": [j0, i0],
            "rings": {
                ring: values[r][:, (cheb >= lo) & (cheb <= hi)].sum(axis=1).tolist()
                for ring, (lo, hi) in RINGS.items()
            },
        }
    out["_units"] = fp.attrs.get("units")
    return out


def run(args: argparse.Namespace) -> int:
    import lpdm
    from lpdm.main import _run

    assert Path(lpdm.__file__).resolve().is_relative_to(REPO), (lpdm.__file__, REPO)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    out = args.dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    members = f"x{args.members}" if args.members > 1 else ""
    name = f"{args.date}_s{args.seed}{members}_{args.start}"
    run_dir = out / f"run_{name}"
    cfg = build_config(args, run_dir)
    t0 = time.time()
    reused = args.reuse_store and (run_dir / "footprints.zarr").exists()
    if reused:  # tabulate a finished run again (its metadata must match this request)
        meta = json.loads((run_dir / "run_metadata.json").read_text())
        assert meta["runtime"]["rng_seed"] == args.seed, meta["runtime"]["rng_seed"]
        assert meta["runtime"]["device"] == args.device
    else:
        meta = _run(cfg)
    assert meta["runtime"]["status"] == "completed", meta["runtime"]
    rec = {
        "args": vars(args) | {"dirs": [str(d) for d in args.dirs]},
        "lpdm": lpdm.__file__,
        "provenance": provenance.provenance(
            lpdm.__file__,
            {
                "meander_start": args.start,
                "store": STORE,
                "base_config": "smoke_mhd_single_release",
            },
        ),
        "seconds": None if reused else time.time() - t0,
        "runtime": {k: meta["runtime"].get(k) for k in ("device", "steps", "rng_seed")},
        "releases": ring_sums(run_dir / "footprints.zarr"),
    }
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    if not args.keep_store:
        shutil.rmtree(run_dir, ignore_errors=True)
    print(name, "reused store" if reused else f"{rec['seconds']:.0f}s", flush=True)
    return 0


def paired_ratio(s: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """R − 1 and its standard error for R = Σs/Σz over pairs."""

    if not z.sum() > 0:
        return float("nan"), float("nan")
    r = s.sum() / z.sum()
    se = np.sqrt(np.var(s - r * z, ddof=1) / z.size) / z.mean()
    return float(r - 1.0), float(se)


def load_pairs(dirs: list[Path]) -> dict[str, dict]:
    """{date: {release: {ring: (zero [pair, bin], stationary [pair, bin])}, 'pairs': [...]}}.

    A pair is one release sample run with both starts from the same seed: a run of
    seed S with K members holds K independent samples of every release (release
    seeds S + index, their own particles and noise), named ``<release>_m<k>``."""

    recs: dict[tuple, dict] = {}
    for d in dirs:
        for p in sorted(d.glob("*_s*_*.json")):
            r = json.loads(p.read_text())
            a = r["args"]
            recs[(a["date"], int(a["seed"]), int(a.get("members", 1)), a["start"])] = r
    shapes = {
        (r["args"]["n_particles"], r["args"]["hours"], r["args"].get("grid", "europe"))
        for r in recs.values()
    }
    if len(shapes) > 1:
        raise ValueError(f"runs with different particle counts, lengths or grids mixed: {shapes}")
    out: dict[str, dict] = {}
    for date in sorted({k[0] for k in recs}):
        runs = sorted(
            (s, m) for (d, s, m, st) in recs
            if d == date and st == "zero" and (d, s, m, "stationary") in recs
        )  # fmt: skip
        stacks: dict[str, dict[str, tuple[list, list]]] = {}
        labels = []
        for s, m in runs:
            z, st = (recs[(date, s, m, x)]["releases"] for x in STARTS)
            for name in z:
                if name.startswith("_"):
                    continue
                base = name.rsplit("_m", 1)[0] if m > 1 else name
                if base.count("_") != 1:
                    raise ValueError(f"unexpected release name {name!r}")
                per_ring = stacks.setdefault(base, {ring: ([], []) for ring in RINGS})
                for ring in RINGS:
                    per_ring[ring][0].append(z[name]["rings"][ring])
                    per_ring[ring][1].append(st[name]["rings"][ring])
            labels.append(f"seed {s}" + (f" × {m} members" if m > 1 else ""))
        out[date] = {
            "pairs": labels,
            "n_particles": recs[(date, *runs[0], "zero")]["args"]["n_particles"],
            "grid": recs[(date, *runs[0], "zero")]["args"].get("grid", "europe"),
        }
        for base, per_ring in stacks.items():
            out[date][base] = {
                ring: (np.array(zs), np.array(ss)) for ring, (zs, ss) in per_ring.items()
            }
    return out


META = ("pairs", "n_particles", "grid")


def table(dirs: list[Path], n_bins: int = 6) -> str:
    lines = []
    for date, by_rel in load_pairs(dirs).items():
        first = next(v for k, v in by_rel.items() if k not in META)
        lines += [
            f"## {date}: {first['total'][0].shape[0]} pairs ({'; '.join(by_rel['pairs'])}), "
            f"{by_rel['n_particles']:,} particles per release sample, {by_rel['grid']} grid",
            "",
        ]
        for rel, rings in by_rel.items():
            if rel in META:
                continue
            total_z = rings["total"][0].sum(axis=1)
            lines += [
                f"### {rel}",
                "",
                "0–40 m footprint summed over all time-ago bins:",
                "",
                "| region | share of the total (zero start) | (stationary − zero)/zero, paired "
                "| zero start, relative s.e. of its mean over the pairs |",
                "|---|---|---|---|",
            ]
            for ring, (z, s) in rings.items():
                zt, st = z.sum(axis=1), s.sum(axis=1)
                d, se = paired_ratio(st, zt)
                own = zt.std(ddof=1) / np.sqrt(zt.size) / zt.mean() if zt.mean() > 0 else np.nan
                lines.append(
                    f"| {ring} | {zt.sum() / total_z.sum():.1%} | {d:+.2%} ± {se:.2%} | {own:.2%} |"
                )
            lines += [
                "",
                "By hourly time-ago bin (bin k: k to k + 1 h before the end of the release hour, "
                "so bin 0 is the release hour itself):",
                "",
                "| region | " + " | ".join(f"bin {k}" for k in range(n_bins)) + " |",
                "|---|" + "---|" * n_bins,
            ]
            for ring in ("receptor cell", "ring 1", "rings 2–3", "total"):
                z, s = rings[ring]
                cells = []
                for k in range(min(n_bins, z.shape[1])):
                    d, se = paired_ratio(s[:, k], z[:, k])
                    share = z[:, k].sum() / total_z.sum()
                    # A region and bin with under 0.2% of the footprint: too few particles.
                    cells.append("—" if share < 0.002 else f"{d:+.2%} ± {se:.2%} ({share:.1%})")
                lines.append(f"| {ring} | " + " | ".join(cells) + " |")
            lines.append("")
    lines.append(
        "In the time-bin tables the bracket is that region and bin's share of the release's "
        "total 0–40 m footprint (zero start); — where it is under 0.2%."
    )
    return "\n".join(lines)


def summary(dirs: list[Path], n_bins: int = 6) -> str:
    """One table per date: the paired change of each region, summed over all
    time-ago bins, for every release; then how the hourly cells of ``table``
    scatter about zero in units of their standard errors."""

    lines = []
    for date, by_rel in load_pairs(dirs).items():
        rels = [k for k in by_rel if k not in META]
        n_pairs = by_rel[rels[0]]["total"][0].shape[0]
        lines += [
            f"{date}: {n_pairs} pairs ({'; '.join(by_rel['pairs'])}), "
            f"{by_rel['n_particles']:,} particles per release sample, {by_rel['grid']} grid. "
            "(stationary − zero)/zero ± one standard error (share of the release's footprint):",
            "",
            "| region | " + " | ".join(rels) + " |",
            "|---|" + "---|" * len(rels),
        ]
        for ring in RINGS:
            cells = []
            for rel in rels:
                z, s = by_rel[rel][ring]
                d, se = paired_ratio(s.sum(axis=1), z.sum(axis=1))
                share = z.sum() / by_rel[rel]["total"][0].sum()
                cells.append(f"{d:+.2%} ± {se:.2%} ({share:.1%})")
            lines.append(f"| {ring} | " + " | ".join(cells) + " |")
        t_all, worst = [], (0.0, "")
        for rel in rels:
            total = by_rel[rel]["total"][0].sum()
            for ring in ("receptor cell", "ring 1", "rings 2–3", "total"):
                z, s = by_rel[rel][ring]
                for k in range(min(n_bins, z.shape[1])):
                    if z[:, k].sum() / total < 0.002:
                        continue
                    d, se = paired_ratio(s[:, k], z[:, k])
                    t_all.append(d / se)
                    if abs(d) > abs(worst[0]):
                        worst = (d, f"{rel}, {ring}, bin {k}: {d:+.2%} ± {se:.2%}")
        t = np.abs(np.array(t_all))
        # With n pairs the ratio's t statistic has about n − 1 degrees of freedom.
        by_chance = [2 * student_t.sf(x, n_pairs - 1) * t.size for x in (2, 3)]
        lines += [
            "",
            f"Hourly cells (receptor cell, ring 1, rings 2–3 and the total, time-ago bins 0–"
            f"{n_bins - 1}, cells with at least 0.2% of the footprint): {t.size} cells, "
            f"{int((t > 2).sum())} beyond 2 standard errors and {int((t > 3).sum())} beyond 3 "
            f"(about {by_chance[0]:.0f} and {by_chance[1]:.0f} expected with no effect, from "
            f"Student's t with {n_pairs - 1} degrees of freedom); largest change {worst[1]}.",
            "",
        ]
    return "\n".join(lines)


def _surface_all_ages(store: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Sample names, the 0–40 m footprint summed over time-ago bins [sample, lat, lon], and the
    cell centres (longitude, latitude)."""

    import xarray as xr

    ds = xr.open_zarr(store)
    k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
    assert float(ds["z_top_m"].values[k0]) == 40.0
    layer = ds["footprint"].isel(z_bin=k0).transpose("release", "time_ago", "latitude", "longitude")
    values = layer.values.astype(np.float64).sum(axis=1)
    return [str(n) for n in ds["site"].values], values, ds.longitude.values, ds.latitude.values


def cells(dirs: list[Path], blocks: list[int], min_share: float, n_list: int = 0) -> str:
    """Paired change of single output cells, from the stores kept by ``--keep-store``.

    ``n_list`` > 0 also lists, per release and for the first block size, that many cells in
    order of their share, with the cell centre's offset from the receptor.
    """

    lines = []
    for d in dirs:
        by_rel, lon_c, lat_c = _kept_pairs(d)
        n_pairs = {len(v) for v in by_rel.values()}
        assert len(n_pairs) == 1, n_pairs
        n = n_pairs.pop()
        if n < 3:
            raise SystemExit(f"{d}: {n} pair(s) with kept stores; at least 3 for a standard error")
        p2, p3 = (2 * student_t.sf(k, n - 1) for k in (2, 3))
        lines += [
            f"{d.name}: {n} pairs with kept stores. Cells holding at least {min_share:.1%} of "
            "the release's 0–40 m footprint (zero start, all ages); d = (stationary − zero)/zero "
            f"of one cell. With no effect, {p2:.0%} of cells would lie beyond 2 standard errors "
            f"and {p3:.0%} beyond 3 (Student's t, {n - 1} degrees of freedom).",
            "",
            "| release | cells summed | cells | their share | rms d | rms s.e. | rms d beyond "
            "noise | beyond 2 s.e. | beyond 3 s.e. | largest d ± s.e. (share) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        listing = []
        for rel, members in by_rel.items():
            z_all = np.stack([m[0] for m in members])
            s_all = np.stack([m[1] for m in members])
            for b in blocks:
                ny, nx = (z_all.shape[1] // b) * b, (z_all.shape[2] // b) * b
                z, s = (
                    a[:, :ny, :nx].reshape(n, ny // b, b, nx // b, b).sum(axis=(2, 4))
                    for a in (z_all, s_all)
                )
                share = z.sum(axis=0) / z.sum()
                keep = share >= min_share
                if not keep.any():
                    lines.append(f"| {rel} | {b} × {b} | 0 | — | — | — | — | — | — | — |")
                    continue
                zc, sc = z[:, keep], s[:, keep]
                ratio = sc.sum(axis=0) / zc.sum(axis=0)
                se = np.sqrt(np.var(sc - ratio * zc, axis=0, ddof=1) / n) / zc.mean(axis=0)
                dev = ratio - 1.0
                tval = np.abs(dev) / se
                beyond = np.sqrt(max(np.mean(dev**2) - np.mean(se**2), 0.0))
                k = int(np.argmax(np.abs(dev)))
                lines.append(
                    f"| {rel} | {b} × {b} | {keep.sum()} | {share[keep].sum():.0%} | "
                    f"{np.sqrt(np.mean(dev**2)):.2%} | {np.sqrt(np.mean(se**2)):.2%} | "
                    f"{beyond:.2%} | {int((tval > 2).sum())} | {int((tval > 3).sum())} | "
                    f"{dev[k]:+.2%} ± {se[k]:.2%} ({share[keep][k]:.1%}) |"
                )
                if n_list and b == blocks[0]:
                    lon0, lat0, _ = SITES[rel.split("_")[0]]
                    east = (lon_c[:nx].reshape(-1, b).mean(axis=1) - lon0) * 111.2
                    east = east * np.cos(np.radians(lat0))
                    north = (lat_c[:ny].reshape(-1, b).mean(axis=1) - lat0) * 111.2
                    jj, ii = np.nonzero(keep)
                    listing += [
                        "",
                        f"{rel}, {b} × {b}: the {min(n_list, keep.sum())} cells with the largest "
                        "share; centre from the receptor (km east, km north)",
                        "",
                        "| east | north | share | d ± s.e. |",
                        "|---|---|---|---|",
                    ]
                    for k in np.argsort(-share[keep])[:n_list]:
                        listing.append(
                            f"| {east[ii[k]]:+.0f} | {north[jj[k]]:+.0f} | {share[keep][k]:.1%} | "
                            f"{dev[k]:+.2%} ± {se[k]:.2%} |"
                        )
        lines += listing
        lines.append("")
    return "\n".join(lines)


# Production releases have 20,000 particles (`configs/smoke_mhd_single_release.yaml`).
PRODUCTION_PARTICLES = 20_000


def _kept_pairs(d: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """{release: [(zero, stationary) 0–40 m all-age footprints [lat, lon], one per member]}
    from the stores ``--keep-store`` left in ``d``; also returns the cell centres."""

    zero = sorted(d.glob("run_*_zero/footprints.zarr"))
    pairs = [(z, Path(str(z.parent)[: -len("zero")] + "stationary") / z.name) for z in zero]
    pairs = [(z, s) for z, s in pairs if s.exists()]
    if not pairs:
        raise SystemExit(f"no kept zero/stationary stores in {d} (run with --keep-store)")
    by_rel: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for z, s in pairs:
        names, zv, lon_c, lat_c = _surface_all_ages(z)
        names_s, sv, _, _ = _surface_all_ages(s)
        assert names == names_s and zv.shape == sv.shape, (z, s)
        for r, name in enumerate(names):
            by_rel.setdefault(name.rsplit("_m", 1)[0], []).append((zv[r], sv[r]))
    return by_rel, lon_c, lat_c


def emission_fields(lon_c: np.ndarray, lat_c: np.ndarray, receptor: tuple[float, float]) -> dict:
    """Weights [lat, lon] of the linear quantities an inversion would use, fixed before
    any result was seen (task MEANDERFIX): the domain total; the sum over a box around
    the British Isles; three smooth emission fields (a Gaussian of 100 km about London,
    a Gaussian of 50 km about the receptor, and exp of a Gaussian random field of
    100 km correlation length with a fixed seed)."""

    from scipy.ndimage import gaussian_filter

    lon2, lat2 = np.meshgrid(lon_c, lat_c)
    km_x = 111.2 * np.cos(np.radians(lat2))

    def gauss(lon0: float, lat0: float, scale_km: float) -> np.ndarray:
        dx = (lon2 - lon0) * km_x
        dy = (lat2 - lat0) * 111.2
        return np.exp(-0.5 * (dx**2 + dy**2) / scale_km**2)

    box = ((lon2 >= -11.0) & (lon2 <= 2.0) & (lat2 >= 49.5) & (lat2 <= 59.0)).astype(float)
    # Cells are about 25 km at the sites: 100 km is 4 cells.
    rng = np.random.default_rng(20241219)
    g = gaussian_filter(rng.standard_normal(lon2.shape), sigma=4.0, mode="wrap")
    g = (g - g.mean()) / g.std()
    return {
        "domain total": np.ones_like(lon2),
        "British Isles box": box,
        "Gaussian 100 km, London": gauss(-0.1, 51.5, 100.0),
        "Gaussian 50 km, receptor": gauss(receptor[0], receptor[1], 50.0),
        "random smooth field": np.exp(0.5 * g),
    }


def inversion(dirs: list[Path]) -> str:
    """Paired change of linear quantities an inversion would use (`emission_fields`),
    per date and release, from the kept stores, beside the particle noise of the
    zero-start quantity for one release of this run's particles and of a production
    release (20,000 particles)."""

    lines = [
        "d = (stationary − zero)/zero of the quantity, paired over the members, ± one "
        "standard error; noise = the members' relative standard deviation of the "
        "zero-start quantity (one release of n particles), and scaled to a production "
        f"release of {PRODUCTION_PARTICLES:,}; |d|/noise is for the production release.",
        "",
        "| date | release | quantity | d ± s.e. | noise (n) | noise (production) | |d|/noise |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in dirs:
        rec = sorted(d.glob("*_zero.json"))
        n_part = json.loads(rec[0].read_text())["args"]["n_particles"] if rec else None
        by_rel, lon_c, lat_c = _kept_pairs(d)
        for rel, members in by_rel.items():
            lon0, lat0, _ = SITES[rel.split("_")[0]]
            z_all = np.stack([m[0] for m in members])
            s_all = np.stack([m[1] for m in members])
            for qname, w in emission_fields(lon_c, lat_c, (lon0, lat0)).items():
                zq = (z_all * w).sum(axis=(1, 2))
                sq = (s_all * w).sum(axis=(1, 2))
                dd, se = paired_ratio(sq, zq)
                noise = zq.std(ddof=1) / zq.mean()
                prod = noise * np.sqrt(n_part / PRODUCTION_PARTICLES) if n_part else np.nan
                lines.append(
                    f"| {d.name} | {rel} | {qname} | {dd:+.3%} ± {se:.3%} | {noise:.2%} | "
                    f"{prod:.2%} | {abs(dd) / prod:.2f} |"
                )
    return "\n".join(lines)


def nights(dirs: list[Path], min_share: float = 0.005) -> str:
    """One row per date and release over several date directories (task MEANDERFIX):
    the receptor cell's paired change, single cells holding at least ``min_share``
    (rms d, the part beyond noise, how many beyond 3 s.e., the largest), and the
    largest |d| over the quantities of `emission_fields` with its ratio to the
    noise of a production release."""

    lines = [
        "| date | release | receptor cell d ± s.e. | cells | rms d | rms d beyond noise | "
        "beyond 3 s.e. | largest cell d ± s.e. | largest |d| of the inversion quantities "
        "(which) | its |d|/noise (production) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in dirs:
        rec = sorted(d.glob("*_zero.json"))
        n_part = json.loads(rec[0].read_text())["args"]["n_particles"]
        by_rel, lon_c, lat_c = _kept_pairs(d)
        for rel, members in by_rel.items():
            n = len(members)
            z = np.stack([m[0] for m in members])
            s_ = np.stack([m[1] for m in members])
            share = z.sum(axis=0) / z.sum()
            keep = share >= min_share
            zc, sc = z[:, keep], s_[:, keep]
            ratio = sc.sum(axis=0) / zc.sum(axis=0)
            se = np.sqrt(np.var(sc - ratio * zc, axis=0, ddof=1) / n) / zc.mean(axis=0)
            dev = ratio - 1.0
            beyond = np.sqrt(max(np.mean(dev**2) - np.mean(se**2), 0.0))
            k = int(np.argmax(np.abs(dev)))
            lon0, lat0, _ = SITES[rel.split("_")[0]]
            j0 = int(np.argmin(np.abs(lat_c - lat0)))
            i0 = int(np.argmin(np.abs(lon_c - lon0)))
            rc, rc_se = paired_ratio(s_[:, j0, i0], z[:, j0, i0])
            worst = (0.0, 0.0, "")
            for qname, w in emission_fields(lon_c, lat_c, (lon0, lat0)).items():
                zq, sq = (z * w).sum(axis=(1, 2)), (s_ * w).sum(axis=(1, 2))
                dq, _ = paired_ratio(sq, zq)
                prod = zq.std(ddof=1) / zq.mean() * np.sqrt(n_part / PRODUCTION_PARTICLES)
                if abs(dq) > abs(worst[0]):
                    worst = (dq, abs(dq) / prod, qname)
            lines.append(
                f"| {d.name} | {rel} | {rc:+.2%} ± {rc_se:.2%} | {keep.sum()} | "
                f"{np.sqrt(np.mean(dev**2)):.2%} | {beyond:.2%} | "
                f"{int((np.abs(dev) / se > 3).sum())} | {dev[k]:+.2%} ± {se[k]:.2%} | "
                f"{worst[0]:+.3%} ({worst[2]}) | {worst[1]:.2f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--summary", action="store_true", help="one compact table per date")
    ap.add_argument("--cells", action="store_true", help="single cells, from kept stores")
    ap.add_argument(
        "--inversion", action="store_true", help="regional sums and emission fields, kept stores"
    )
    ap.add_argument("--nights", action="store_true", help="one row per date and release")
    ap.add_argument("--block", type=int, nargs="+", default=[1], help="with --cells: N × N cells")
    ap.add_argument("--min-share", type=float, default=0.005, help="with --cells")
    ap.add_argument("--list", type=int, default=0, help="with --cells: list the N largest cells")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", choices=STARTS, default="zero")
    ap.add_argument("--date", default="2024-01-15")
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--n-particles", type=int, default=20_000)
    ap.add_argument(
        "--members",
        type=int,
        default=1,
        help="independent samples of every release in one run (release seeds seed + index)",
    )
    ap.add_argument("--grid", choices=sorted(GRIDS), default="europe")
    ap.add_argument(
        "--only",
        nargs="+",
        default=None,
        metavar="SITE_night|SITE_day",
        help="run these releases only (e.g. MHD_night); use a separate OUT_DIR",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument(
        "--reuse-store",
        action="store_true",
        help="do not run if OUT_DIR/run_<name>/footprints.zarr exists; write its JSON again",
    )
    args = ap.parse_args(argv)
    if args.nights:
        print(nights(args.dirs, args.min_share))
        return 0
    if args.inversion:
        print(inversion(args.dirs))
        return 0
    if args.cells:
        print(cells(args.dirs, args.block, args.min_share, args.list))
        return 0
    if args.table or args.summary:
        print(summary(args.dirs) if args.summary else table(args.dirs))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
