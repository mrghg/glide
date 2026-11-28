"""ROT calm check: footprint changes, horizontal_frame wind vs grid, by age bin, with
seed noise. Each run holds N replicates per receptor (identical sites named
<RECEPTOR>_r<k>); replicate k of `wind` and of `grid` share the seed (same release
draws and the same global RNG stream), so they are paired. Seed noise is the spread
between different replicates of `grid`.

usage: analyse.py <runs_dir> <case> [seed ...]   e.g. analyse.py runs HFD0131 42 43
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

RUNS = Path(sys.argv[1])
CASE = sys.argv[2]
SEEDS = [int(s) for s in sys.argv[3:]] or [42]
NEAR = 3  # cells each side of the receptor cell
BINS = [(k, k + 1) for k in range(12)] + [(0, 3), (0, 6), (0, 12), (12, 24), (0, 24)]


def load(frame):
    """{receptor: array [rep, age, y, x] of the 0-40 m footprint}, lat, lon, site lon/lat."""
    out, meta = {}, {}
    for seed in SEEDS:
        ds = xr.open_zarr(RUNS / f"{CASE}.{frame}.s{seed}" / "footprints.zarr")
        fp = ds.footprint.isel(z_bin=0).values.astype(np.float64)  # [rel, age, y, x]
        sites = [str(s) for s in ds.site.values]
        for i, s in enumerate(sites):
            rec = s.rsplit("_r", 1)[0]
            out.setdefault(rec, []).append(fp[i])
            meta[rec] = (float(ds.release_lon.values[i]), float(ds.release_lat.values[i]))
        lat, lon = ds.latitude.values, ds.longitude.values
    return {k: np.stack(v) for k, v in out.items()}, lat, lon, meta


def widths(f2d, lat, lon):
    """Footprint-weighted principal-axis standard deviations (km), major and minor."""
    if f2d.sum() <= 0:
        return np.nan, np.nan
    w = f2d / f2d.sum()
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    lat_c, lon_c = (w * la).sum(), (w * lo).sum()
    x = (lo - lon_c) * 111.32 * np.cos(np.deg2rad(lat_c))
    y = (la - lat_c) * 110.54
    c = np.array([[(w * x * x).sum(), (w * x * y).sum()], [(w * x * y).sum(), (w * y * y).sum()]])
    ev = np.linalg.eigvalsh(c)
    return np.sqrt(ev[1]), np.sqrt(ev[0])


def stat(W, G):
    """W, G: per-replicate scalars. Mean relative change of the replicate means, its
    z against the unpaired SE, the paired mean and SE, and the grid-vs-grid
    single-pair spread (rms of G_r/G_s - 1 over r != s)."""
    n = len(G)
    mg, mw = G.mean(), W.mean()
    rel = mw / mg - 1
    se = np.sqrt(W.var(ddof=1) / n + G.var(ddof=1) / n) / mg
    d = W / G - 1
    gg = [G[r] / G[s] - 1 for r, s in itertools.permutations(range(n), 2)]
    return (
        rel,
        rel / se if se > 0 else np.nan,
        d.mean(),
        d.std(ddof=1) / np.sqrt(n),
        np.sqrt(np.mean(np.square(gg))),
    )


def logratio_spread(A, B, thresh):
    m = (thresh < A) & (thresh < B)
    if m.sum() < 5:
        return np.nan, 0
    r = np.log(A[m] / B[m])
    return r.std(), int(m.sum())


def main():
    W, lat, lon, meta = load("wind")
    G, *_ = load("grid")
    print(
        f"case {CASE}, seeds {SEEDS}; 0-40 m footprint; near = {2 * NEAR + 1}x{2 * NEAR + 1}"
        " cells round the receptor cell; rel = mean(wind)/mean(grid) - 1 over replicates;"
        " z = rel / unpaired SE; paired = mean(W_r/G_r - 1) +- SE;"
        " gg = rms single-pair grid-vs-grid spread"
    )
    summary = {}
    for rec in W:
        w, g = W[rec], G[rec]
        nrep = w.shape[0]
        lo0, la0 = meta[rec]
        iy, ix = int(np.abs(lat - la0).argmin()), int(np.abs(lon - lo0).argmin())
        box = (
            slice(None),
            slice(None),
            slice(iy - NEAR, iy + NEAR + 1),
            slice(ix - NEAR, ix + NEAR + 1),
        )
        print(f"\n== {rec}: {nrep} replicates per frame, receptor cell ({iy}, {ix})")
        print(
            f"{'age h':>7} | {'total: rel %':>12} {'z':>6} {'paired %':>15} {'gg %':>6} |"
            f" {'near: rel %':>11} {'z':>6} {'paired %':>15} {'gg %':>6} | {'near/total g':>12}"
        )
        rows = {}
        for a, b in BINS:
            tw = w[:, a:b].sum(axis=(1, 2, 3))
            tg = g[:, a:b].sum(axis=(1, 2, 3))
            nw = w[box][:, a:b].sum(axis=(1, 2, 3))
            ng = g[box][:, a:b].sum(axis=(1, 2, 3))
            st, sn = stat(tw, tg), stat(nw, ng)
            rows[f"{a}-{b}"] = {"total": st, "near": sn}
            print(
                f"{a:>3}-{b:<3} | {100 * st[0]:+12.3f} {st[1]:+6.2f} "
                f"{100 * st[2]:+7.3f}+-{100 * st[3]:5.3f} {100 * st[4]:6.3f} | "
                f"{100 * sn[0]:+11.3f} {sn[1]:+6.2f} {100 * sn[2]:+7.3f}+-{100 * sn[3]:5.3f} "
                f"{100 * sn[4]:6.3f} | {ng.mean() / tg.mean():12.3f}"
            )
        print(
            "\ncell log-ratio spread (std of log over cells with both > 1e-3 of the"
            " replicate-mean max), per replicate: wind_r/grid_r (same seed) and grid_r/grid_s"
        )
        for a, b in [(0, 1), (0, 3), (0, 12), (0, 24)]:
            wr = w[:, a:b].sum(axis=1)
            gr = g[:, a:b].sum(axis=1)
            th = 1e-3 * gr.mean(axis=0).max()
            wg = [logratio_spread(wr[r], gr[r], th) for r in range(nrep)]
            gg = [
                logratio_spread(gr[r], gr[s], th) for r, s in itertools.combinations(range(nrep), 2)
            ]
            # mean log ratio (bias) over the near box, pooled replicates
            pw, pg = wr.sum(axis=0), gr.sum(axis=0)
            m = (pw > th) & (pg > th)
            bias = np.log(pw[m] / pg[m]).mean()
            print(
                f"  {a:>2}-{b:<2} h: wind/grid {np.mean([x[0] for x in wg]):.4f} "
                f"(n cells ~{int(np.mean([x[1] for x in wg]))}), grid/grid "
                f"{np.mean([x[0] for x in gg]):.4f}; pooled mean log(w/g) {bias:+.4f}"
            )
        print(
            "\nplume width (footprint-weighted principal-axis sd, km), pooled over replicates;"
            " per-replicate sd in brackets"
        )
        for a, b in [(0, 3), (0, 6), (0, 12), (0, 24)]:
            res = {}
            for name, arr in (("wind", w), ("grid", g)):
                per = np.array([widths(arr[r, a:b].sum(axis=0), lat, lon) for r in range(nrep)])
                pool = widths(arr[:, a:b].sum(axis=(0, 1)), lat, lon)
                res[name] = (pool, per.std(axis=0, ddof=1))
            (pw_, sw), (pg_, sg) = res["wind"], res["grid"]
            print(
                f"  {a:>2}-{b:<2} h: wind major {pw_[0]:7.1f} ({sw[0]:.1f}) minor {pw_[1]:6.1f}"
                f" ({sw[1]:.1f}) | grid major {pg_[0]:7.1f} ({sg[0]:.1f}) minor {pg_[1]:6.1f}"
                f" ({sg[1]:.1f}) | change major {100 * (pw_[0] / pg_[0] - 1):+.2f}% minor "
                f"{100 * (pw_[1] / pg_[1] - 1):+.2f}%"
            )
        summary[rec] = {
            k: {kk: [float(x) for x in vv] for kk, vv in v.items()} for k, v in rows.items()
        }
    # calm fallback counts (wind runs, calmcount hook): per hour back
    for seed in SEEDS:
        f = RUNS / f"{CASE}.wind.s{seed}.calm.json"
        if not f.exists():
            continue
        c = json.loads(f.read_text())
        a = np.array(c["per_call"])
        tot = c["total"]
        print(
            f"\ncalm fallback (|U| <= sigma_u), seed {seed}: {len(a)} steps; all "
            f"{100 * tot['calm'] / tot['n']:.3f}% of particle-steps; below 300 m "
            f"{100 * tot['calm_low'] / max(tot['n_low'], 1):.3f}%; |U| <= 2 sigma_u "
            f"{100 * tot['calm2'] / tot['n']:.3f}%"
        )
        print(
            "  hour back: % calm (all) | % below 300 m | % calm among those below 300 m |"
            " % |U|<=2sigma_u below 300 m"
        )
        for h in range(min(24, len(a) // 60)):
            s = a[60 * h : 60 * (h + 1)].sum(axis=0)
            print(
                f"  {h:>2}-{h + 1:<2}: {100 * s[1] / s[0]:7.3f} | {100 * s[2] / s[0]:6.1f} | "
                f"{100 * s[3] / max(s[2], 1):7.3f} | {100 * s[5] / max(s[2], 1):7.3f}"
            )
    (RUNS / f"{CASE}.summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
