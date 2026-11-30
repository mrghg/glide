"""HTURB (decision 0035): paired footprint comparison, corrected against
uncorrected (the private A/B switch), same seed, against the seed-to-seed spread.

    python scripts/validation/hturb/compare_runs.py <runs dir> <stem> <seed> [<seed> ...]

Reads <runs dir>/<stem>.<corrected|uncorrected>.s<seed>/footprints.zarr and
endpoint_particles.parquet. Prints, per seed, the relative change of the footprint
total in each height layer and overall, and plume widths (footprint-weighted
principal-axis standard deviations, km, of the 0–40 m layer and of all layers;
the area holding half the footprint; the endpoints' spread). Then the mean and
standard deviation of the paired changes over seeds, and for scale the same
quantities between seeds with the correction (every pair of seeds).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr


def load(d: Path):
    g = zarr.open_group(str(d / "footprints.zarr"), mode="r")
    fp = np.asarray(g["footprint"][...], dtype=np.float64)
    fp = fp.reshape(-1, *fp.shape[-3:]).sum(axis=0)  # [z, y, x], summed over releases/bins
    lat = np.asarray(g["latitude"][...])
    lon = np.asarray(g["longitude"][...])
    zb = [f"{int(a)}-{int(b)} m" for a, b in zip(g["z_bottom_m"][...], g["z_top_m"][...])]
    ep = pd.read_parquet(d / "endpoint_particles.parquet")
    return fp, lat, lon, zb, ep


def widths(f2d, lat, lon):
    """Footprint-weighted principal-axis std (major, minor; km) and the area (km²)
    of the smallest set of cells holding half the footprint."""

    w = f2d / f2d.sum()
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    lat_c = (w * la).sum()
    lon_c = (w * lo).sum()
    x = (lo - lon_c) * 111.32 * np.cos(np.deg2rad(lat_c))
    y = (la - lat_c) * 110.54
    c = np.array([[(w * x * x).sum(), (w * x * y).sum()], [(w * x * y).sum(), (w * y * y).sum()]])
    ev = np.linalg.eigvalsh(c)
    cell = (
        np.abs(np.gradient(lat))[:, None]
        * 110.54
        * np.abs(np.gradient(lon))[None, :]
        * 111.32
        * np.cos(np.deg2rad(la))
    )
    order = np.argsort(-w.ravel())
    cum = np.cumsum(w.ravel()[order])
    a50 = cell.ravel()[order][: np.searchsorted(cum, 0.5) + 1].sum()
    return np.sqrt(ev[1]), np.sqrt(ev[0]), a50


def endpoint_spread(ep):
    lat_c = ep["lat"].mean()
    x = (ep["lon"] - ep["lon"].mean()) * 111.32 * np.cos(np.deg2rad(lat_c))
    y = (ep["lat"] - lat_c) * 110.54
    ev = np.linalg.eigvalsh(np.cov(np.vstack([x, y])))
    return np.sqrt(ev[1]), np.sqrt(ev[0])


def metrics(d: Path):
    fp, lat, lon, zb, ep = load(d)
    tot = fp.sum(axis=(1, 2))
    m = {f"fp {n}": t for n, t in zip(zb, tot)}
    m["fp total"] = tot.sum()
    for name, f2d in (("0-40 m", fp[0]), ("all z", fp.sum(axis=0))):
        major, minor, a50 = widths(f2d, lat, lon)
        m[f"major {name}"], m[f"minor {name}"], m[f"A50 {name}"] = major, minor, a50
    m["endpoint major"], m["endpoint minor"] = endpoint_spread(ep)
    return m, fp


def rel(a: dict, b: dict) -> dict:
    return {k: 100.0 * (a[k] - b[k]) / b[k] for k in a}


def main() -> None:
    root, stem, seeds = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    runs = {}
    for s in seeds:
        for v in ("corrected", "uncorrected"):
            d = root / f"{stem}.{v}.s{s}"
            if (d / "run_metadata.json").exists():
                runs[(v, s)] = metrics(d)
    # Every requested seed needs both variants; a partial set is an error, not a
    # smaller sample.
    missing = [
        f"{stem}.{v}.s{s}"
        for s in seeds
        for v in ("corrected", "uncorrected")
        if (v, s) not in runs
    ]
    if missing:
        sys.exit(f"compare_runs: missing run(s): {', '.join(missing)}")
    paired = {}
    print(f"== {stem}: corrected vs uncorrected, same seed (% change)")
    for s in seeds:
        if ("corrected", s) in runs and ("uncorrected", s) in runs:
            (a, fa), (b, fb) = runs[("corrected", s)], runs[("uncorrected", s)]
            r = rel(a, b)
            paired[s] = r
            l1 = np.abs(fa[0] - fb[0]).sum() / fb[0].sum()
            print(
                f"  s{s}: "
                + "  ".join(f"{k} {v:+.3f}" for k, v in r.items())
                + f"  | 0-40 m cell L1 {l1:.4f}"
            )
    spread = {}
    print(f"== {stem}: seed to seed, corrected (% change)")
    cs = [s for s in seeds if ("corrected", s) in runs]
    for s1, s2 in itertools.combinations(cs, 2):
        (a, fa), (b, fb) = runs[("corrected", s2)], runs[("corrected", s1)]
        r = rel(a, b)
        spread[(s1, s2)] = r
        l1 = np.abs(fa[0] - fb[0]).sum() / fb[0].sum()
        print(
            f"  s{s2} vs s{s1}: "
            + "  ".join(f"{k} {v:+.3f}" for k, v in r.items())
            + f"  | 0-40 m cell L1 {l1:.4f}"
        )
    if paired:
        keys = next(iter(paired.values())).keys()
        print(
            f"== {stem}: summary (% ; paired mean ± sd over {len(paired)} seeds; seed spread rms)"
        )
        for k in keys:
            p = np.array([paired[s][k] for s in paired])
            sp = np.array([spread[q][k] for q in spread]) if spread else np.array([np.nan])
            # Seed-to-seed differences of two runs: divide by √2 for one run's noise.
            print(
                f"  {k:16s} paired {p.mean():+7.3f} ± {p.std(ddof=1) if len(p) > 1 else 0:6.3f}"
                f"   seed-to-seed rms {np.sqrt(np.mean(sp**2)):6.3f} (one run ~{np.sqrt(np.mean(sp**2) / 2):6.3f})"
            )
    print("== absolute widths (km; A50 km²)")
    for (v, s), (m, _) in sorted(runs.items()):
        print(
            f"  {v:11s} s{s}: 0-40 m major {m['major 0-40 m']:7.1f} minor {m['minor 0-40 m']:7.1f} "
            f"A50 {m['A50 0-40 m']:9.0f} | all z major {m['major all z']:7.1f} minor "
            f"{m['minor all z']:7.1f} | endpoints major {m['endpoint major']:7.1f} minor "
            f"{m['endpoint minor']:7.1f}"
        )


if __name__ == "__main__":
    main()
