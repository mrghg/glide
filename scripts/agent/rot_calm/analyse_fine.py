"""ROT calm check, fine-grid runs (~1 km cells round the receptor, 12 h, 1 h bins):
wind vs grid near the receptor, by age bin, against seed noise.

Per replicate r (wind_r and grid_r share the seed, so are paired), 0-40 m footprint:
  - totals within 2, 5, 10, 25 km of the receptor and over the whole box;
  - the most negative 5x5-cell (about 5 km) block change, (A - B) / B over the block
    with the largest deficit among blocks holding >= 0.5% of B's footprint, for wind_r
    vs grid_r and, as seed noise, grid_r vs grid_s (r != s);
  - the change in the 5x5-cell block at grid_r's densest block (a calm-point sink at
    the plume core reads negative; a narrower cross-wind plume reads positive);
  - the cell log-ratio spread (cells > 1e-3 of the max) for the same pairs;
  - plume width (footprint-weighted principal-axis sd, km).

usage: analyse_fine.py <runs_dir> <case> [seed=43]
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

RUNS = Path(sys.argv[1])
CASE = sys.argv[2]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 43
RADII = [2, 5, 10, 25]
BINS = [(k, k + 1) for k in range(12)] + [(0, 3), (0, 6), (0, 12)]


def load(frame):
    ds = xr.open_zarr(RUNS / f"{CASE}.{frame}.f{SEED}" / "footprints.zarr")
    fp = ds.footprint.isel(z_bin=0).values.astype(np.float64)  # [rel, age, y, x]
    out, meta = {}, {}
    for i, s in enumerate(str(x) for x in ds.site.values):
        rec = s.rsplit("_r", 1)[0]
        out.setdefault(rec, []).append(fp[i])
        meta[rec] = (float(ds.release_lon.values[i]), float(ds.release_lat.values[i]))
    return {k: np.stack(v) for k, v in out.items()}, ds.latitude.values, ds.longitude.values, meta


def widths(f2d, x, y):
    if f2d.sum() <= 0:
        return np.nan, np.nan
    w = f2d / f2d.sum()
    xc, yc = (w * x).sum(), (w * y).sum()
    dx, dy = x - xc, y - yc
    c = np.array(
        [[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]
    )
    ev = np.linalg.eigvalsh(c)
    return np.sqrt(ev[1]), np.sqrt(ev[0])


def worst_block(A, B):
    sa, sb = uniform_filter(A, 5, mode="constant"), uniform_filter(B, 5, mode="constant")
    ok = sb * 25 >= 0.005 * B.sum()
    if not ok.any():
        return np.nan
    return ((sa - sb) / np.where(ok, sb, 1.0))[ok].min()


def peak_block(A, B):
    """(A - B) / B over the 5x5-cell block centred on B's densest block."""
    sa, sb = uniform_filter(A, 5, mode="constant"), uniform_filter(B, 5, mode="constant")
    i = np.unravel_index(np.argmax(sb), sb.shape)
    return sa[i] / sb[i] - 1 if sb[i] > 0 else np.nan


def lr_spread(A, B):
    th = 1e-3 * max(A.max(), B.max())
    m = (th < A) & (th < B)
    return np.log(A[m] / B[m]).std() if m.sum() >= 5 else np.nan


def rel_stats(W, G):
    n = len(G)
    rel = W.mean() / G.mean() - 1
    se = np.sqrt(W.var(ddof=1) / n + G.var(ddof=1) / n) / G.mean()
    d = W / G - 1
    gg = np.sqrt(np.mean([(G[r] / G[s] - 1) ** 2 for r, s in itertools.permutations(range(n), 2)]))
    return rel, rel / se if se > 0 else np.nan, d.mean(), d.std(ddof=1) / np.sqrt(n), gg


def main():
    W, lat, lon, meta = load("wind")
    G, *_ = load("grid")
    print(
        f"case {CASE} fine grid, seed {SEED}; 0-40 m footprint. rel = mean(wind)/mean(grid)-1"
        " over replicates, z = rel/unpaired SE, paired = mean(W_r/G_r - 1) +- SE,"
        " gg = rms single-pair grid-vs-grid change"
    )
    for rec in W:
        w, g = W[rec], G[rec]
        n = w.shape[0]
        lo0, la0 = meta[rec]
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        x = (lo - lo0) * 111.32 * np.cos(np.deg2rad(la0))
        y = (la - la0) * 110.54
        r = np.hypot(x, y)
        print(
            f"\n== {rec}: {n} replicates per frame; cells "
            f"{abs(lon[1] - lon[0]) * 111.32 * np.cos(np.deg2rad(la0)):.2f} x "
            f"{abs(lat[1] - lat[0]) * 110.54:.2f} km"
        )
        hdr = " | ".join(f"<{rr:>2} km rel% (z) [gg%]" for rr in RADII)
        print(f"{'age h':>6} | {hdr} | box rel% (z) [gg%] | frac<5km g")
        for a, b in BINS:
            cols = []
            for rr in RADII + [1e9]:
                m = r <= rr
                tw = w[:, a:b][..., m].sum(axis=(1, 2))
                tg = g[:, a:b][..., m].sum(axis=(1, 2))
                s = rel_stats(tw, tg)
                cols.append(f"{100 * s[0]:+7.2f} ({s[1]:+5.1f}) [{100 * s[4]:5.2f}]")
            f5 = g[:, a:b][..., r <= 5].sum() / g[:, a:b].sum()
            print(f"{a:>2}-{b:<3} | " + " | ".join(cols) + f" | {f5:.3f}")
        print("\nworst 5x5-cell block change (%), per pair; cell log-ratio spread; plume width")
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 3), (0, 6), (0, 12)]:
            wr, gr = w[:, a:b].sum(axis=1), g[:, a:b].sum(axis=1)
            wb = [worst_block(wr[k], gr[k]) for k in range(n)]
            gb = [worst_block(gr[i], gr[j]) for i, j in itertools.permutations(range(n), 2)]
            wp = [peak_block(wr[k], gr[k]) for k in range(n)]
            gp = [peak_block(gr[i], gr[j]) for i, j in itertools.permutations(range(n), 2)]
            wl = [lr_spread(wr[k], gr[k]) for k in range(n)]
            gl = [lr_spread(gr[i], gr[j]) for i, j in itertools.combinations(range(n), 2)]
            ww = np.array([widths(wr[k], x, y) for k in range(n)])
            gw = np.array([widths(gr[k], x, y) for k in range(n)])
            print(
                f"  {a:>2}-{b:<2} h: block wind/grid mean {100 * np.mean(wb):+6.2f} "
                f"(min {100 * np.min(wb):+6.2f}), grid/grid mean {100 * np.mean(gb):+6.2f} "
                f"(min {100 * np.min(gb):+6.2f}) | peak block w/g {100 * np.mean(wp):+6.2f} "
                f"+- {100 * np.std(wp, ddof=1) / np.sqrt(n):.2f}, g/g rms "
                f"{100 * np.sqrt(np.mean(np.square(gp))):.2f} | log-ratio sd w/g {np.nanmean(wl):.3f} "
                f"g/g {np.nanmean(gl):.3f} | width major w {ww[:, 0].mean():.2f} "
                f"g {gw[:, 0].mean():.2f} (sd {gw[:, 0].std(ddof=1):.2f}) minor w "
                f"{ww[:, 1].mean():.2f} g {gw[:, 1].mean():.2f} (sd {gw[:, 1].std(ddof=1):.2f}) km"
            )


if __name__ == "__main__":
    main()
