"""Answers to the review of PR #118 (task RECIPGATE), from the stored runs.

Parts (``review_response.py ROOT OUT_JSON PART [...]``):

- ``k4``: the proposed gate at its own setting (seeds 0-3 pooled) for every
  pairing and case, every disjoint group of four, and the all-seed verdict;
- ``power``: what passes at four seeds: the total's relative standard error and
  the uniform total bias detected with 50% and 80% probability; the block χ²'s
  noncentrality for 50% and 80%;
- ``boot``: the bootstrap of the mixed design (each arm's particles resampled,
  the backward mean recentred on the forward) at k = 1 (seeds 4-7) and k = 4
  (seeds 0-3 pooled), generator seed 20261222 (not the first run's 12345);
- ``indep``: the split-half nulls with one case per regime (independent units)
  and the correlation of null z between cases of a regime;
- ``straddle``: distinct contributing particles per row group under the
  straddling fault and in the correct model;
- ``deficit``: the variance of the far-upwind ratio by arm, and the seeds needed
  to resolve 1% at 3 standard errors.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyse_gate as ag  # noqa: E402
import test_reciprocity as tr  # noqa: E402
import test_reciprocity_gate_v2 as g2  # noqa: E402

CASES = list(tr.CASES)


def _cp(x, n):
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return [int(x), int(n), round(float(lo), 5), round(float(hi), 5)]


def _seeds(root, case, b, f, mod=""):
    return [s for s in range(24) if ag.arms_for(root, case, b, f, s, mod)]


def part_k4(root):
    out = {}
    for label, (cases, b, f, *mods) in ag.PAIRINGS.items():
        mod = mods[0] if mods else ""
        for case in cases:
            seeds = _seeds(root, case, b, f, mod)
            if len(seeds) < 4:
                continue
            arms = {s: ag.arms_for(root, case, b, f, s, mod) for s in seeds}

            def verdict(grp, arms=arms):
                r = ag.valid(g2.gate(g2.block_arm([arms[s][0] for s in grp]),
                                     g2.block_arm([arms[s][1] for s in grp])))  # fmt: skip
                return r.summary()

            r03 = verdict(seeds[:4]) if seeds[:4] == [0, 1, 2, 3] else None
            groups = [verdict(seeds[i : i + 4]) for i in range(0, len(seeds) - 3, 4)]
            rall = verdict(seeds)
            out.setdefault(label, {})[case] = dict(
                seeds=len(seeds),
                s0_3=r03,
                groups_fail=[sum(g["verdict"] == "fail" for g in groups), len(groups)],
                all=rall,
            )
    return out


def part_power(root):
    out = {}
    zc = stats.norm.isf(g2.ALPHA_TOTAL / 2)
    for case in CASES:
        seeds = _seeds(root, case, "half_AV", "half_TF")
        se_rel, nb = [], []
        for i in range(0, len(seeds) - 3, 4):
            grp = seeds[i : i + 4]
            arms = [ag.arms_for(root, case, "half_AV", "half_TF", s) for s in grp]
            ba = g2.block_arm([a[0] for a in arms])
            fa = g2.block_arm([a[1] for a in arms])
            se_rel.append(math.sqrt((ba.cov + fa.cov).sum()) / fa.mean.sum())
            ok = (ba.n_contrib >= 50) & (fa.n_contrib >= 50)
            nb.append(int(ok.sum()))
        se = float(np.mean(se_rel))
        b = int(np.median(nb))
        if b < 1 or not math.isfinite(se):  # the bisection below would return a number
            raise SystemExit(f"power: {case} has {b} tested blocks, relative s.e. {se}")
        crit = stats.chi2.isf(g2.ALPHA_BLOCKS, b)

        def lam_for(p, crit=crit, b=b):
            lo, hi = 0.0, 500.0
            for _ in range(80):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if stats.ncx2.sf(crit, b, m) < p else (lo, m)
            return 0.5 * (lo + hi)

        out[case] = dict(
            se_total_rel_k4=se,
            total_bias_50=se * (zc + 0.0),
            total_bias_80=se * (zc + stats.norm.isf(0.2)),
            blocks=b,
            noncentrality_50=lam_for(0.5),
            noncentrality_80=lam_for(0.8),
            single_block_sigmas_80=math.sqrt(lam_for(0.8)),
        )
    return out


def _boot(barms, farms, n_rep, rng):
    """Bootstrap-t of the mixed design for pooled arms (lists, one per seed)."""

    yb = np.concatenate([g2._coarse_backward(a.fine) for a in barms], 0)
    rows = []
    for s in range(farms[0].fine.shape[0]):
        y = np.concatenate([a.fine[s] for a in farms], 0).astype(np.float64)
        rows.append(
            (g2._row_group(s), np.concatenate([y[:, :4], y[:, 4:].sum(1, keepdims=True)], 1))
        )
    base_b = g2.block_arm(barms)
    base_f = g2.block_arm(farms)
    res = []
    for _ in range(n_rep):
        ybs = yb[rng.integers(0, yb.shape[0], yb.shape[0])]
        mf = np.zeros(20)
        cf = np.zeros((20, 20))
        nf = np.zeros(20, dtype=np.int64)
        for g, y in rows:
            ys = y[rng.integers(0, y.shape[0], y.shape[0])]
            sl = slice(5 * g, 5 * g + 5)
            mf[sl] += ys.mean(0)
            cf[sl, sl] += np.cov(ys, rowvar=False) / ys.shape[0]
            nf[sl] += (ys > 0).sum(0)
        a1 = g2.BlockArm(ybs.mean(0) - base_b.mean + base_f.mean,
                         np.cov(ybs, rowvar=False) / ybs.shape[0], (ybs > 0).sum(0),
                         base_b.n_eff, base_b.c_max, 0.0)  # fmt: skip
        a2 = g2.BlockArm(mf, cf, nf, base_f.n_eff, base_f.c_max, 0.0)
        r = ag.valid(g2.gate(a1, a2))
        res.append((r.p_blocks, r.p_total, r.verdict == "fail"))
    return res


def part_boot(root, n1, n4):
    rng = np.random.default_rng(20261222)
    out = {}
    for case in CASES:
        arms = {s: ag.arms_for(root, case, "half_AV", "half_TF", s) for s in range(8)}
        r1 = []
        for s in (4, 5, 6, 7):
            r1 += _boot([arms[s][0]], [arms[s][1]], n1, rng)
        r4 = _boot([arms[s][0] for s in range(4)], [arms[s][1] for s in range(4)], n4, rng)
        for key, r in (("k1_s4_7", r1), ("k4_s0_3", r4)):
            pb = np.array([x[0] for x in r])
            pt = np.array([x[1] for x in r])
            fl = np.array([x[2] for x in r])
            out.setdefault(key, {})[case] = dict(
                n=len(r), blk05=_cp((pb < 0.05).sum(), len(r)), blk001=_cp((pb < 0.001).sum(), len(r)),
                tot05=_cp((pt < 0.05).sum(), len(r)), tot0005=_cp((pt < 0.0005).sum(), len(r)),
                gate_fail=_cp(fl.sum(), len(r)))  # fmt: skip
        print("boot", case, {k: out[k][case] for k in out}, flush=True)
    return out


def part_indep(root):
    out = {}
    z = {}
    for case in CASES:
        seeds = _seeds(root, case, "half_AV", "half_TF")
        for s in seeds:
            b, f = ag.arms_for(root, case, "half_AV", "half_TF", s)
            for kind, arm in (("bwd", b), ("fwd", f)):
                h = g2.split_halves(arm)
                r = ag.valid(g2.gate(g2.block_arm([h[0]]), g2.block_arm([h[1]])))
                z.setdefault((case, kind), {})[s] = (r.z_total, r.p_blocks, r.p_total)
    corr = {}
    for kind in ("bwd", "fwd"):
        for a, b in (("stable_surface", "stable_below_h"), ("stable_surface", "stable_above_h"),
                     ("stable_below_h", "stable_above_h"), ("convective_surface", "convective_above_h")):  # fmt: skip
            sa = sorted(set(z[(a, kind)]) & set(z[(b, kind)]))
            corr[f"{kind} {a}~{b}"] = float(np.corrcoef([z[(a, kind)][s][0] for s in sa],
                                                        [z[(b, kind)][s][0] for s in sa])[0, 1])  # fmt: skip
    out["z_correlation"] = corr
    one = {}
    for units in (
        ("convective_surface", "stable_surface"),
        ("convective_above_h", "stable_above_h"),
    ):
        vals = [v for c in units for kind in ("bwd", "fwd") for v in z[(c, kind)].values()]
        pb = np.array([v[1] for v in vals])
        pt = np.array([v[2] for v in vals])
        zz = {
            kind: np.array([v[0] for c in units for v in z[(c, kind)].values()])
            for kind in ("bwd", "fwd")
        }
        one[" + ".join(units)] = dict(
            n=len(vals), blk05=_cp((pb < 0.05).sum(), len(vals)), tot05=_cp((pt < 0.05).sum(), len(vals)),
            ks_blocks=float(stats.kstest(pb, "uniform").pvalue), ks_total=float(stats.kstest(pt, "uniform").pvalue),
            z_mean_bwd=[float(zz["bwd"].mean()), float(zz["bwd"].std(ddof=1) / math.sqrt(zz["bwd"].size))],
            z_mean_fwd=[float(zz["fwd"].mean()), float(zz["fwd"].std(ddof=1) / math.sqrt(zz["fwd"].size))],
        )  # fmt: skip
    out["one_case_per_regime_k1"] = one
    return out


def part_straddle(root):
    out = {}
    for label, b, f in (
        ("straddling", "half_AV_straddling", "half_TF_straddling"),
        ("correct", "half_AV", "half_TF"),
    ):
        rows = []
        for s in range(8):
            ba, fa = ag.arms_for(root, "convective_above_h", b, f, s)
            fb = ba.fine.astype(np.float64)  # [N, R, 6]
            nb = [int((fb[:, lo:hi].sum((1, 2)) > 0).sum()) for lo, hi in g2.BLOCK_ROWS[:3]]
            ff = fa.fine.astype(np.float64)  # [S, N, 6]
            nf = [
                int(sum((ff[r].sum(1) > 0).sum() for r in range(lo, hi)))
                for lo, hi in g2.BLOCK_ROWS[:3]
            ]
            mb = float(fb[:, :10].sum((1, 2)).mean())
            mf = float(ff[:10].sum(2).mean(1).sum())
            rows.append(dict(seed=s, bwd_distinct=nb, fwd_distinct=nf, bwd_mass_rows0_9=mb, fwd_mass_rows0_9=mf,
                             fwd_total=float(fa.mean.sum())))  # fmt: skip
        out[label] = rows
    return out


def part_deficit(root):
    """Rows 0-2, k = 10-12, stable surface, 2 h: per-seed variance of the ratio
    split into its backward and forward parts (delta method)."""

    vb, vf, r = [], [], []
    for s in range(24):
        b, f = ag.arms_for(root, "stable_surface", "half_AV", "half_TF", s)
        yb = b.fine.astype(np.float64)[:, 0:3, 4].sum(1)
        yf = f.fine.astype(np.float64)[0:3, :, 4]  # [3, N]
        mb, mf = yb.mean(), yf.mean(1).sum()
        vb.append(yb.var() / yb.size / mb**2)
        vf.append(sum(yf[i].var() / yf.shape[1] for i in range(3)) / mf**2)
        r.append(mb / mf - 1)
    vb, vf = float(np.mean(vb)), float(np.mean(vf))
    sd_seed = float(np.std(r, ddof=1))
    need = math.ceil((3 * sd_seed / 0.01) ** 2)
    return dict(rel_var_bwd=vb, rel_var_fwd=vf, share_bwd=vb / (vb + vf), sd_per_seed=sd_seed,
                sd_per_seed_delta=math.sqrt(vb + vf), seeds_for_1pct_at_3se=need,
                mean=float(np.mean(r)), se=sd_seed / math.sqrt(24))  # fmt: skip


def main():
    root, out_p, parts = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    for p in parts:
        if p == "boot":
            out[p] = part_boot(root, 500, 1000)
        else:
            out[p] = globals()[f"part_{p}"](root)
        out_p.write_text(json.dumps(out, indent=1, default=float) + "\n")
        print("done", p, flush=True)


if __name__ == "__main__":
    main()
