"""Real-meteorology paired check of the meander start (task MEANDER).

    PYTHONPATH=src python scripts/validation/meander_start/run_real_pairs.py OUT_DIR \
        --seed S --start zero|stationary [--date 2024-01-15] [--hours 24] \
        [--n-particles N] [--members K] [--grid europe|fine] [--device cuda|cpu] [--keep-store]
    PYTHONPATH=src python scripts/validation/meander_start/run_real_pairs.py \
        --table|--summary DIR [DIR ...]

One run is the smoke configuration (``configs/smoke_mhd_single_release.yaml``:
Hanna with the meander, Emanuel convection, the EUROPE output grid) with

- the meteorology restricted to the January 2024 EUROPE store;
- four releases of one hour on ``--date``: Mace Head (10 m) and Tacolneston
  (185 m; the site of ``configs/ab_multisite_perf.yaml``), each at 02:00 UTC
  (night) and 13:00 UTC (day), followed ``--hours`` backward;
- hourly time-ago bins, on the configuration's output grid or, with ``--grid
  fine``, on cells of about 2.7 × 2.8 km over the British Isles (use a separate
  OUT_DIR: the two are never pooled);
- the meander velocities started at zero (production) or, with ``--start
  stationary``, from N(0, σ_m²) at each particle's first step (the private
  ``HannaScheme._meander_stationary_start``; no configuration key).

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
    for label, hour in sorted(RELEASE_HOURS.items(), key=lambda kv: kv[1]):
        for site, (lon, lat, alt) in SITES.items():
            for m in range(args.members):
                samples.append({
                    "name": f"{site}_{label}" + (f"_m{m}" if args.members > 1 else ""),
                    "lon": lon, "lat": lat,
                    "start_time": (day + timedelta(hours=hour)).isoformat(),
                    "duration_seconds": 3600, "alt_min_agl_m": alt, "alt_max_agl_m": alt,
                })  # fmt: skip
    first = day + timedelta(hours=min(RELEASE_HOURS.values()))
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
    from lpdm.turbulence import HannaScheme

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
    assert not HannaScheme._meander_stationary_start
    HannaScheme._meander_stationary_start = args.start == "stationary"
    t0 = time.time()
    reused = args.reuse_store and (run_dir / "footprints.zarr").exists()
    if reused:  # tabulate a finished run again (its metadata must match this request)
        meta = json.loads((run_dir / "run_metadata.json").read_text())
        assert meta["runtime"]["rng_seed"] == args.seed, meta["runtime"]["rng_seed"]
        assert meta["runtime"]["device"] == args.device
    else:
        try:
            meta = _run(cfg)
        finally:
            HannaScheme._meander_stationary_start = False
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--summary", action="store_true", help="one compact table per date")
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
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument(
        "--reuse-store",
        action="store_true",
        help="do not run if OUT_DIR/run_<name>/footprints.zarr exists; write its JSON again",
    )
    args = ap.parse_args(argv)
    if args.table or args.summary:
        print(summary(args.dirs) if args.summary else table(args.dirs))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
