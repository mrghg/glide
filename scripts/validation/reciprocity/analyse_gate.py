"""Analysis of the proposed reciprocity gate's runs (task RECIPGATE).

    .venv/bin/python scripts/validation/reciprocity/analyse_gate.py ROOT OUT_JSON \
        [--null-records DIR] [--boot N] [--threads N]

ROOT holds ``run_gate.py``'s ``s<seed>/`` directories. For every pairing (a
backward configuration of a case against a forward one; ``PAIRINGS``) found in
ROOT this scores, per seed and pooled over k = 2, 4 and 8 disjoint seeds:

- the proposed gate (``test_reciprocity_gate_v2.gate``: block χ², total,
  presence, coverage; and the structured χ²(4));
- candidate (a), the present criterion as coded (``test_reciprocity.Result``),
  its cell selection taken from the next seed's run of the same pairing (an
  independent run of the same size: the test's rule without its separate
  selection runs);
- candidate (b1), the mean agreement fraction over k seeds against the exact
  nulls of ``--null-records`` (the A6TABLE null runs: mean and sd per case),
  one-sided at the proposed gate's level;

and for the correct-model pairing the exact nulls (each run split into two
independent halves: forward against forward, backward against backward; pooled
over k seeds as for the gate) and, with ``--boot``, a bootstrap of the mixed
design. It also writes the stable surface receptor's far-upwind low-row ratios
(task item 5). Writes OUT_JSON. ``analyse_gate.py --tables OUT_JSON`` prints the
markdown tables of docs/validation/reciprocity-gate.md from it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity as tr  # noqa: E402
import test_reciprocity_gate_v2 as g2  # noqa: E402

CASE_REGIME = {n: c.regime for n, c in tr.CASES.items()}
ALL = list(tr.CASES)

# label: (cases, backward config, forward config[, case modifier of run_gate.py])
PAIRINGS: dict[str, tuple] = {
    "correct (half, AV:TF)": (ALL, "half_AV", "half_TF"),
    "today (full, AV:AV)": (ALL, "full_AV", "full_AV"),
    "half kick, AV:AV": (ALL, "half_AV", "half_AV"),
    "half kick, SYM:SYM": (ALL, "half_SYM", "half_SYM"),
    "full kick, AV:TF": (ALL, "full_AV", "full_TF"),
    "signflip": (["convective_surface"], "half_AV_signflip", "half_TF"),
    "nointerface": (["convective_above_h"], "half_AV_nointerface", "half_TF_nointerface"),
    "straddling": (["convective_above_h"], "half_AV_straddling", "half_TF_straddling"),
    "valve 0.2": (["convective_above_h"], "half_AV_valve0.2", "half_TF_valve0.2"),
    "valve 0.05": (["convective_above_h"], "half_AV_valve0.05", "half_TF_valve0.05"),
    "drift +1%": (["convective_surface", "stable_surface"], "half_AV_drift0.01", "half_TF"),
    "drift +2%": (["convective_surface", "stable_surface"], "half_AV_drift0.02", "half_TF"),
    "drift +5%": (["convective_surface", "stable_surface"], "half_AV_drift0.05", "half_TF"),
    "count +half step": (["convective_surface", "stable_surface"], "half_AV_count", "half_TF"),
    "straddling, full kick": (["convective_above_h"], "full_AV_straddling", "full_TF_straddling"),
    "correct, 64 sub-steps": (["stable_surface", "stable_above_h"], "half_AV", "half_TF", "@n64"),
    "correct, 30 s × 16": (["stable_surface", "stable_above_h"], "half_AV", "half_TF", "@dt30@n16"),
    "correct, 4 h": (["stable_surface"], "half_AV", "half_TF", "@h4"),
}
CORRECT = "correct (half, AV:TF)"
ALPHA = g2.ALPHA_CASE


def load(root: Path, seed: int, kind: str, name: str, cfg: str, rr: int | None = None):
    stem = f"{kind}_{name}_{cfg}" + ("" if rr is None else f"_r{rr}")
    p = root / f"s{seed}" / f"{stem}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    arm = g2.Arm(str(z["kind"]), z["fine"], z["mean"], z["count"], z["dev"], float(z["c_max"]))
    bad = g2.arm_problems(arm)
    if bad:
        raise SystemExit(f"{p}: {'; '.join(bad)}")
    return arm


def valid(r: g2.GateResult) -> g2.GateResult:
    """``r``, or stop: an invalid comparison must not enter a count or a mean, where
    "not a failure" would read as a pass."""

    if r.verdict == "invalid":
        raise SystemExit(f"invalid comparison: {'; '.join(r.problems)}")
    return r


def arms_for(root: Path, case: str, bcfg: str, fcfg: str, seed: int, mod: str = ""):
    c = tr.CASES[case]
    b = load(root, seed, "bwd", case + mod, bcfg)
    f = load(root, seed, "fwd", c.regime + mod, fcfg, c.receptor_row)
    return (b, f) if b is not None and f is not None else None


def present_criterion(case: str, b: g2.Arm, f: g2.Arm, bsel: g2.Arm, fsel: g2.Arm) -> dict:
    """Candidate (a): the present criterion and coverage verdict as coded, the
    selection from an independent run (``bsel``, ``fsel``)."""

    tb = bsel.count >= 50
    tf = fsel.count >= 50
    tested = tb & tf
    dev = b.dev.astype(np.float64) - f.dev.astype(np.float64)
    lo, hi = np.percentile(dev, [2.5, 97.5], axis=0)
    s_lo, s_hi = np.percentile(dev[:, tested].sum(axis=1), [2.5, 97.5])
    res = tr.Result(tr.CASES[case], b.mean, f.mean, tested, lo, hi, float(s_lo), float(s_hi),
                    dev.shape[0], tb, tf)  # fmt: skip
    # Candidate (d): the same scoring, with the coverage verdict made symmetric.
    # The forward sensitivity on the forward-selected cells that the backward rule
    # leaves untested, and the mass of either direction on cells neither rule
    # selects, count against coverage as the backward sensitivity lost to the
    # forward rule does: any of them above MAX_EXCLUDED_SENSITIVITY makes a
    # passing comparison "insufficient" (it cannot turn a fail into a pass).
    fwd_lost = (
        float(f.mean[tf & ~tb].sum() / f.mean[tf].sum()) if f.mean[tf].sum() > 0 else float("nan")
    )
    neither = ~(tb | tf)
    b_neither = float(b.mean[neither].sum() / b.mean.sum())
    f_neither = float(f.mean[neither].sum() / f.mean.sum())
    lost = np.array([res.excluded_fraction, fwd_lost, b_neither, f_neither])
    d_verdict = res.verdict
    # Not "any > cap": an undefined (NaN) share is not adequate coverage.
    if d_verdict == "pass" and not (lost <= tr.MAX_EXCLUDED_SENSITIVITY).all():
        d_verdict = "insufficient"
    return dict(verdict=res.verdict, frac_agree=res.frac_agree, sum_ratio=res.sum_ratio,
                sum_ok=bool(res.sum_ok), n_tested=res.n_tested,
                excluded=res.excluded_fraction, fwd_lost=fwd_lost, b_neither=b_neither,
                f_neither=f_neither, d_verdict=d_verdict)  # fmt: skip


def null_reference(null_dir: Path | None) -> dict[str, tuple[float, float, int]]:
    """Per case: mean, sd and count of the agreement fraction of the A6TABLE exact
    nulls (forward and backward pooled)."""

    out: dict[str, tuple[float, float, int]] = {}
    if null_dir is None:
        return out
    for case in ALL:
        v = [json.loads(p.read_text())["frac_agree"]
             for p in sorted(null_dir.glob(f"null_*_{case}_n32*.json"))]  # fmt: skip
        if not np.isfinite(v).all():
            raise SystemExit(f"non-finite agreement fraction in the null records of {case}")
        if len(v) > 1:
            out[case] = (float(np.mean(v)), float(np.std(v, ddof=1)), len(v))
    return out


def groups(seeds: list[int], k: int) -> list[list[int]]:
    return [seeds[i : i + k] for i in range(0, len(seeds) - k + 1, k)]


def boot_null(b: g2.Arm, f: g2.Arm, n_rep: int, rng: np.random.Generator) -> list[dict]:
    """A bootstrap of the mixed design: each arm's particles resampled, the
    difference recentred on the run's own (so the truth is exact reciprocity),
    and the gate's block χ² and total recomputed with the resample's covariance."""

    yb = g2._coarse_backward(b.fine)
    rows = []
    for s in range(f.fine.shape[0]):
        y = f.fine[s].astype(np.float64)
        rows.append(
            (g2._row_group(s), np.concatenate([y[:, :4], y[:, 4:].sum(1, keepdims=True)], 1))
        )
    out = []
    base_b = g2.block_arm([b])
    base_f = g2.block_arm([f])
    for _ in range(n_rep):
        ib = rng.integers(0, yb.shape[0], yb.shape[0])
        ybs = yb[ib]
        mb = ybs.mean(0)
        cb = np.cov(ybs, rowvar=False) / ybs.shape[0]
        mf = np.zeros(20)
        cf = np.zeros((20, 20))
        nf = np.zeros(20, dtype=np.int64)
        for g, y in rows:
            ys = y[rng.integers(0, y.shape[0], y.shape[0])]
            sl = slice(5 * g, 5 * g + 5)
            mf[sl] += ys.mean(0)
            cf[sl, sl] += np.cov(ys, rowvar=False) / ys.shape[0]
            nf[sl] += (ys > 0).sum(0)
        a1 = g2.BlockArm(mb - base_b.mean + base_f.mean, cb, (ybs > 0).sum(0), base_b.n_eff,
                         base_b.c_max, 0.0)  # fmt: skip
        a2 = g2.BlockArm(mf, cf, nf, base_f.n_eff, base_f.c_max, 0.0)
        r = valid(g2.gate(a1, a2))
        out.append(dict(p_blocks=r.p_blocks, p_total=r.p_total, p_structured=r.p_structured))
    return out


def deficit(root: Path, seeds: list[int], mod: str = "") -> dict:
    """Stable surface receptor, correct pairing: backward over forward − 1 by row
    (0, 1, 2 and 0-2) and fine column group, per seed, over all cells (no
    selection), with the seed-to-seed mean ± s.e. and the pooled ratio with its
    particle-noise s.e."""

    per = []
    for s in seeds:
        ab = arms_for(root, "stable_surface", "half_AV", "half_TF", s, mod)
        if ab is None:
            continue
        b, f = ab
        bm = b.fine.astype(np.float64).mean(0)  # [R, 6]
        bv = b.fine.astype(np.float64).var(0) / b.fine.shape[0]
        fm = f.fine.astype(np.float64).mean(1)  # [S, 6]
        fv = f.fine.astype(np.float64).var(1) / f.fine.shape[1]
        per.append((s, bm, bv, fm, fv))
    out: dict = {"seeds": [p[0] for p in per], "mod": mod}
    if not per:
        return out
    # Rows 0-2 at k = 10-12 two more ways: on the cells the present rule would test
    # (>= 50 particles in the next seed's runs, both directions), as the earlier
    # tables; and on half the particles (a ratio or selection artefact would
    # depend on N).
    k0 = -tr.CASES["stable_surface"].k_min
    cols = [k + k0 for k in (10, 11, 12)]
    tested_r, half_r, full_r = [], [], []
    seeds_ok = out["seeds"]
    for i, s in enumerate(seeds_ok):
        b, f = arms_for(root, "stable_surface", "half_AV", "half_TF", s, mod)
        b2, f2 = arms_for(root, "stable_surface", "half_AV", "half_TF",
                          seeds_ok[(i + 1) % len(seeds_ok)], mod)  # fmt: skip
        t = (b2.count >= 50) & (f2.count >= 50)
        t3 = t[0:3][:, cols]
        if not t3.any():
            raise SystemExit(f"deficit{mod}: no tested cell at seed {s}")
        tested_r.append(b.mean[0:3][:, cols][t3].sum() / f.mean[0:3][:, cols][t3].sum() - 1)
        fb = b.fine.astype(np.float64)[:, 0:3, 4].sum(1)
        ff = f.fine.astype(np.float64)[0:3, :, 4].sum(0)
        full_r.append(fb.mean() / ff.mean() - 1)
        half_r.append(
            0.5 * (fb[0::2].mean() / ff[0::2].mean() + fb[1::2].mean() / ff[1::2].mean()) - 1
        )
    for key, v in (("rows0-2 k10-12 tested cells", tested_r), ("rows0-2 k10-12 full N", full_r),
                   ("rows0-2 k10-12 half N", half_r)):  # fmt: skip
        v = np.array(v)
        if not np.isfinite(v).all():
            raise SystemExit(f"deficit{mod}: non-finite ratio, {key}")
        out[key] = dict(per_seed=[round(x, 4) for x in v], mean=float(v.mean()),
                        se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float("nan"))  # fmt: skip
    d = np.array(half_r) - np.array(full_r)
    out["half minus full N"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(d.size))
                                    if d.size > 1 else float("nan"))  # fmt: skip
    labels = ["k-2..0", "k1-2", "k3-5", "k6-9", "k10-12", "k13-20"]
    for rows, rl in (([0], "row0"), ([1], "row1"), ([2], "row2"), ([0, 1, 2], "rows0-2"),
                     ([3, 4, 5, 6], "rows3-6"), ([7, 8, 9], "rows7-9")):  # fmt: skip
        for j, cl in enumerate(labels):
            r = np.array([p[1][rows, j].sum() / p[3][rows, j].sum() for p in per])
            b_all = sum(p[1][rows, j].sum() for p in per)
            f_all = sum(p[3][rows, j].sum() for p in per)
            vb = sum(p[2][rows, j].sum() for p in per)  # rows' covariance ignored (small)
            vf = sum(p[4][rows, j].sum() for p in per)
            pooled = b_all / f_all
            se_pooled = pooled * math.sqrt(vb / b_all**2 + vf / f_all**2)
            out[f"{rl} {cl}"] = dict(
                per_seed=[round(x - 1, 4) for x in r], mean=float(r.mean() - 1),
                se=float(r.std(ddof=1) / math.sqrt(r.size)) if r.size > 1 else float("nan"),
                pooled=float(pooled - 1), se_pooled_noise=float(se_pooled),
            )  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) == 3 and sys.argv[1] == "--tables":
        tables(Path(sys.argv[2]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--null-records", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--max-seed", type=int, default=99)
    a = ap.parse_args(argv)
    ref = null_reference(a.null_records)
    result: dict = {"alpha_case": ALPHA, "null_reference": ref, "pairings": {}}
    for label, (cases, bcfg, fcfg, *mods) in PAIRINGS.items():
        mod = mods[0] if mods else ""
        for case in cases:
            seeds = [s for s in range(a.max_seed + 1) if arms_for(a.root, case, bcfg, fcfg, s, mod)]
            if not seeds:
                continue
            arms = {s: arms_for(a.root, case, bcfg, fcfg, s, mod) for s in seeds}
            rec: dict = {"seeds": seeds, "k": {}}
            # (a): selection from the next seed of the same pairing.
            pc = {}
            if len(seeds) > 1:
                for i, s in enumerate(seeds):
                    nxt = seeds[(i + 1) % len(seeds)]
                    pc[s] = present_criterion(case, *arms[s], *arms[nxt])  # same N and steps
            rec["present"] = pc
            for k in sorted({1, 2, 4, 8, len(seeds)}):
                gs = groups(seeds, k)
                if not gs:
                    continue
                rows = []
                for grp in gs:
                    ba = g2.block_arm([arms[s][0] for s in grp])
                    fa = g2.block_arm([arms[s][1] for s in grp])
                    r = valid(g2.gate(ba, fa)).summary()
                    if pc:
                        fr = [pc[s]["frac_agree"] for s in grp]
                        r["mean_agree"] = float(np.mean(fr))
                        if case in ref:
                            mu, sd, _ = ref[case]
                            zc = stats.norm.isf(ALPHA)
                            # "not >=", so an undefined agreement counts as a failure
                            r["b1_fail"] = not bool(np.mean(fr) >= mu - zc * sd / math.sqrt(k))
                    r["seeds"] = grp
                    rows.append(r)
                rec["k"][k] = rows
            if label == CORRECT:
                nulls = {}
                for k in (1, 2, 4, 8):
                    gs = groups(seeds, k)
                    nk = []
                    for grp in gs:
                        for kind, idx in (("fwd", 1), ("bwd", 0)):
                            halves = [g2.split_halves(arms[s][idx]) for s in grp]
                            r = valid(g2.gate(g2.block_arm([h[0] for h in halves]),
                                              g2.block_arm([h[1] for h in halves])))  # fmt: skip
                            nk.append(dict(kind=kind, seeds=grp, **r.summary()))
                    nulls[k] = nk
                rec["nulls"] = nulls
                if a.boot:
                    rng = np.random.default_rng(12345)
                    rec["boot"] = {s: boot_null(*arms[s], a.boot, rng) for s in seeds[:4]}
            result["pairings"].setdefault(label, {})[case] = rec
            v1 = [r["verdict"] for r in rec["k"][1]]
            print(f"{label:24s} {case:20s} seeds {len(seeds):2d}  k=1 fail {v1.count('fail')}"
                  f" insuff {v1.count('insufficient')}  present fail "
                  f"{sum(p['verdict'] == 'fail' for p in pc.values())}"
                  f" insuff {sum(p['verdict'] == 'insufficient' for p in pc.values())}", flush=True)  # fmt: skip
    seeds_all = list(range(a.max_seed + 1))
    result["deficit"] = {
        m or "base": deficit(a.root, seeds_all, m) for m in ("", "@n64", "@dt30@n16", "@h4")
    }
    a.out.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print("wrote", a.out)
    return 0


# ---------------------------------------------------------------------------
# tables from the JSON (``--tables OUT_JSON``)
# ---------------------------------------------------------------------------


def _cp(x: int, n: int) -> str:
    """x of n with its 95% Clopper-Pearson interval."""

    if n == 0:
        return "—"
    lo = stats.beta.ppf(0.025, x, n - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return f"{x}/{n} ({lo:.2f}–{hi:.2f})"


def derived_power(rec: dict, k: int) -> float:
    """Power of the proposed gate at k pooled seeds, derived from all the seeds
    run (plug-in, so it is noisy for effects near zero): the block χ²'s
    noncentrality per seed from the comparison pooled over every seed
    ((T² − B)/K, scaling with k), the total's mean z per seed from the same
    comparison (z/√K, scaling with √k), and the presence test's rate at k = 1;
    the union of the three tests at their Bonferroni levels."""

    rows1 = rec["k"].get("1", [])
    if not rows1:
        return float("nan")
    kmax = str(max(int(x) for x in rec["k"]))
    pooled = rec["k"][kmax]
    big = len(pooled[0]["seeds"])
    b = int(np.median([r["n_blocks"] for r in pooled]))
    lam = max(0.0, float(np.mean([r["t2"] for r in pooled])) - b) / big
    crit = stats.chi2.isf(g2.ALPHA_BLOCKS, b)
    p_blocks = float(stats.ncx2.sf(crit, b, k * lam)) if lam > 0 else g2.ALPHA_BLOCKS
    z = float(np.mean([r["z_total"] for r in pooled])) / math.sqrt(big) * math.sqrt(k)
    if b < 1 or not (math.isfinite(z) and all(math.isfinite(r["t2"]) for r in pooled)):
        return float("nan")  # max(0.0, NaN) above is 0.0: do not report it as no power
    zc = stats.norm.isf(g2.ALPHA_TOTAL / 2)
    p_total = float(stats.norm.sf(zc - z) + stats.norm.cdf(-zc - z))
    p_pres = float(np.mean([r["p_presence"] < g2.ALPHA_PRESENCE for r in rows1]))
    return 1.0 - (1.0 - p_blocks) * (1.0 - p_total) * (1.0 - p_pres)


def seeds_needed(rec: dict, power: float = 0.8) -> str:
    """The smallest k (up to 256) at which ``derived_power`` reaches ``power``."""

    for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        if derived_power(rec, k) >= power:
            return str(k)
    return "> 256"


def tables(path: Path) -> None:
    d = json.loads(path.read_text())
    P = d["pairings"]
    rows_all = [r for cs in P.values() for rec in cs.values()
                for part in ("k", "nulls") for rs in rec.get(part, {}).values() for r in rs]  # fmt: skip
    n_bad = sum(r["verdict"] not in ("pass", "fail", "insufficient") for r in rows_all)
    if n_bad:
        raise SystemExit(f"{n_bad} invalid comparisons in {path}")
    print("## Null calibration of the proposed statistic (split-half exact nulls)\n")
    print("| Case | k | Runs (fwd + bwd) | Block χ²: p < 0.05 | Total: p < 0.05 | Structured: p < 0.05 "
          "| Gate fails (α 0.2%) | KS p (block χ², total) |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    pooled: dict[int, dict[str, list]] = {}
    for case, rec in P.get(CORRECT, {}).items():
        for k, rows in rec.get("nulls", {}).items():
            pb = np.array([r["p_blocks"] for r in rows])
            pt = np.array([r["p_total"] for r in rows])
            ps = np.array([r["p_structured"] for r in rows])
            if not all(np.isfinite(p).all() for p in (pb, pt, ps)):
                raise SystemExit(f"undetermined p-value in the nulls of {case}, k = {k}")
            fails = sum(r["verdict"] == "fail" for r in rows)
            pool = pooled.setdefault(int(k), {"pb": [], "pt": [], "ps": [], "f": 0, "n": 0})
            pool["pb"] += list(pb)
            pool["pt"] += list(pt)
            pool["ps"] += list(ps)
            pool["f"] += fails
            pool["n"] += len(rows)
            ks = (stats.kstest(pb, "uniform").pvalue, stats.kstest(pt, "uniform").pvalue)
            print(f"| {case} | {k} | {len(rows)} | {_cp(int((pb < 0.05).sum()), len(rows))} | "
                  f"{_cp(int((pt < 0.05).sum()), len(rows))} | {_cp(int((ps < 0.05).sum()), len(rows))} | "
                  f"{_cp(fails, len(rows))} | {ks[0]:.2f}, {ks[1]:.2f} |")  # fmt: skip
    for k, pool in sorted(pooled.items()):
        pb, pt, ps = (np.array(pool[x]) for x in ("pb", "pt", "ps"))
        ks = (stats.kstest(pb, "uniform").pvalue, stats.kstest(pt, "uniform").pvalue)
        print(f"| **all five** | {k} | {pool['n']} | {_cp(int((pb < 0.05).sum()), pool['n'])} | "
              f"{_cp(int((pt < 0.05).sum()), pool['n'])} | {_cp(int((ps < 0.05).sum()), pool['n'])} | "
              f"{_cp(pool['f'], pool['n'])} | {ks[0]:.2f}, {ks[1]:.2f} |")  # fmt: skip
    print("\n## Bootstrap null of the mixed design (backward against forward, 4 seeds per case)\n")
    print("| Case | Replicates | Block χ²: p < 0.05 | p < 0.001 | Total: p < 0.05 | p < 0.0005 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for case, rec in P.get(CORRECT, {}).items():
        if "boot" not in rec:
            continue
        rows = [r for v in rec["boot"].values() for r in v]
        pb = np.array([r["p_blocks"] for r in rows])
        pt = np.array([r["p_total"] for r in rows])
        n = len(rows)
        print(f"| {case} | {n} | {_cp(int((pb < 0.05).sum()), n)} | {_cp(int((pb < 0.001).sum()), n)} | "
              f"{_cp(int((pt < 0.05).sum()), n)} | {_cp(int((pt < 0.0005).sum()), n)} |")  # fmt: skip
    print("\n## Verdicts by pairing, case and candidate\n")
    print("| Pairing | Case | Seeds | (a) present criterion, k = 1: fail / insufficient | (d) symmetric coverage, k = 1: not pass | (b1) mean agreement, k = 1, 2, 4, 8 | "
          "(b2) proposed gate, k = 1 | k = 2 | k = 4 | k = 8 | derived power k = 2, 4, 8; seeds for 80% | (b3) structured p < 0.002, k = 1 |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for label, cases in P.items():
        for case, rec in cases.items():
            pc = rec["present"]
            n1 = len(pc)
            a_fail = sum(p["verdict"] == "fail" for p in pc.values())
            a_ins = sum(p["verdict"] == "insufficient" for p in pc.values())
            d_np = sum(p.get("d_verdict", p["verdict"]) != "pass" for p in pc.values())
            b1 = []
            cells = []
            for k in ("1", "2", "4", "8"):
                rows = rec["k"].get(k, [])
                b1.append(
                    f"{sum(r.get('b1_fail', False) for r in rows)}/{len(rows)}" if rows else "—"
                )
                cells.append(
                    _cp(sum(r["verdict"] == "fail" for r in rows), len(rows)) if rows else "—"
                )
            r1 = rec["k"].get("1", [])
            ps1 = [r["p_structured"] for r in r1 if math.isfinite(r["p_structured"])]
            st = f"{sum(p < ALPHA for p in ps1)}/{len(ps1)}" if ps1 else "n/a"
            dp = ", ".join(f"{derived_power(rec, k):.2f}" for k in (2, 4, 8))
            dp += f"; 80% at k = {seeds_needed(rec)}"
            print(f"| {label} | {case} | {len(rec['seeds'])} | {a_fail} / {a_ins} of {n1} | {d_np}/{n1} | {' · '.join(b1)} | "
                  f"{' | '.join(cells)} | {dp} | {st} |")  # fmt: skip
    print("\n## Values pooled over all seeds (the proposed gate's statistics)\n")
    print("| Pairing | Case | Seeds pooled | T² / blocks (null 95% range) | p blocks | total b/f (± 1.96 s.e. null range) | z total | p presence | verdict | mean agreement (a) |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for label, cases in P.items():
        for case, rec in cases.items():
            k = str(max(int(x) for x in rec["k"]))
            r = rec["k"][k][0]
            lo, hi = stats.chi2.ppf([0.025, 0.975], r["n_blocks"])
            se = abs(r["total_ratio"] - 1) / abs(r["z_total"]) if r["z_total"] else float("nan")
            ma = (
                np.mean([p["frac_agree"] for p in rec["present"].values()])
                if rec["present"]
                else float("nan")
            )
            print(f"| {label} | {case} | {k} | {r['t2']:.1f} / {r['n_blocks']} ({lo:.0f}–{hi:.0f}) | {r['p_blocks']:.2g} | "
                  f"{r['total_ratio']:.4f} (±{1.96 * se:.4f}) | {r['z_total']:+.2f} | {r['p_presence']:.2g} | {r['verdict']} | {ma:.3f} |")  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
