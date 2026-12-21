"""Task SECHECK: do the member-based standard errors of the real-meteorology studies predict
the scatter between seeds? Analysis of saved run records only (no runs).

    python scripts/validation/standard_errors/analyse.py [--out outputs/agents/SECHECK]

Inputs (records of ``scripts/validation/substep/run_nights.py``; read only):
- the seed-42 arm: ``outputs/agents/A5A-SUB/item4`` (production), ``.../A5A-SUB/review/item4``
  (17 Jan production; 19 Jan half kick), ``outputs/agents/HALFKICK/item4`` (half kick, every
  night, and seed 43 on 19 Jan);
- the new seeds: ``outputs/agents/SECHECK/records`` (``run_seeds.py``).

The observable is each site's 0-40 m footprint; the statistic is the 32-vs-128 ratio
``mean F(32) / mean F(128) − 1`` with the member-paired SE of ``grading.paired_ratio`` (the
studies' own estimator). Sections of the output (``analysis.md``, ``analysis.json``):

1. Per case (night x site x scheme), the ratio at every seed with its member SE.
2. The variance-ratio test: ``Q_c = Σ_s (e_cs − ê_c)² / σ_cs²`` against χ²(R_c − 1), pooled
   and by class; the inflation λ (true seed sd / member SE) with a 95% interval from the χ²
   quantiles and from a Monte Carlo null that also draws each σ² with 15 dof.
3. Cross-case correlation: member k of two cases run with the same seed and layout (different
   nights) against member k of the other; the correlation of the members' influence values on
   the ratio (``(a_k − R·b_k) / mean b``, whose sd/√n is the paired SE); the same for cases at
   different seeds (control).
4. What the cross-case correlation does to pooled statements: the SE of an equally weighted mean
   of K cases with mean pairwise correlation ρ is ``SE_indep·sqrt(1 + (K − 1)ρ)``; the joint
   jackknife over the member index, with the z range its own 15 dof allow.
5. The 64-sub-step offset: seed 42, the new seeds, seed 42 against the new seeds on the same
   night, and task HKLOOSE's independent half-kick seeds (``F(64)/F(32) − 1``).
6. The vertical-grid replicates. 7. Every within-case statement of this week's pages under the
   primary λ̂ and its upper bound. 8. Tacolneston 185 m, the reading pre-stated after the review.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "convergence"))
import grading  # noqa: E402

# The main checkout (where the shared ``outputs/agents`` records live), from any worktree: the
# parent of the repository's common git directory.
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                           cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()).parent  # fmt: skip
AG = MAIN / "outputs" / "agents"
SOURCES = {
    "A5A-SUB": AG / "A5A-SUB" / "item4",
    "A5A-SUB review": AG / "A5A-SUB" / "review" / "item4",
    "HALFKICK": AG / "HALFKICK" / "item4",
    "SECHECK": AG / "SECHECK" / "records",
    "SECHECK hk": AG / "SECHECK" / "records_hk",
}
NAME = re.compile(
    r"realmet_L40_dt060_n(?P<n>\d{3})_p20000x16_h12_cuda_s(?P<seed>\d+)_(?P<kind>night|day)"
    r"(?P<night>\d{8})(?P<h12>h12)?(?P<hk>hk)?(?P<rest>.*)\.json$"
)
SITES = ("TAC185", "TAC10", "MHD10")
A5_SOURCES = (AG / "A5" / "records" / "realmet", AG / "A5" / "review" / "rerun")
A5_NIGHT = "20240117A5"  # A5's batch: TACn (185 m, 06 UTC), TACd (185 m, 13 UTC), MHD (13 UTC)
STABLE_MHD = {"20240102", "20240125"}  # MHD h/L > 1 at 06 UTC (nights_table.md); else not stable
MEMBER_DOF = 15
PRESTATED = ("20240119", "20240129")  # the nights of the plan that ran (4 and 17 Jan did not)
PRIMARY = "production, pre-stated nights (19 and 29 Jan; primary)"


def load_members(path: Path, layer: int = 0) -> dict[str, np.ndarray]:
    o = json.loads(path.read_text())["observables"]
    out: dict[str, list] = defaultdict(list)
    for i, nm in enumerate(o["names"]):
        out[nm.rsplit("_", 1)[0]].append(o["layers_s_m3_kg"][i][layer])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def find_records() -> dict[tuple, Path]:
    """{(scheme, night, seed, n): path}; scheme 'prod' or 'hk'. Duplicates (the same run in two
    places, e.g. plugin and option half kick at seed 42, which are bit-identical) keep the
    first source in SOURCES order."""

    recs: dict[tuple, Path] = {}
    for _, d in SOURCES.items():
        for p in sorted(glob.glob(str(d / "*.json"))):
            m = NAME.search(Path(p).name)
            if not m or m["rest"] not in ("", f"_s{m['seed']}"):
                continue  # switch runs (free_interface) and other variants are not replicates
            night = m["night"] + ("d" if m["kind"] == "day" else "")  # day cases: 13 UTC
            key = ("hk" if m["hk"] else "prod", night, int(m["seed"]), int(m["n"]))
            recs.setdefault(key, Path(p))
    # A5's 17 Jan sub-step runs (sites MHD and TACd at 13 UTC, TACn at 06 UTC; one batch) and
    # the A5 review's reruns of them at seeds 1042 and 2042: a case group of their own.
    for d in A5_SOURCES:
        for p in sorted(glob.glob(str(d / "realmet_L40_dt060_n*_p20000x16_h12_cuda_s*.json"))):
            m = re.search(r"_n(\d{3})_p20000x16_h12_cuda_s(\d+)\.json$", p)
            if m:
                recs.setdefault(("prod", A5_NIGHT, int(m[2]), int(m[1])), Path(p))
    return recs


def influence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-member influence on ``mean a / mean b − 1``: its sd/√n is the paired SE."""

    r = a.mean() / b.mean()
    return (a - r * b) / b.mean()


def ratios(recs: dict[tuple, Path], n_a: int = 32, n_b: int = 128) -> dict[tuple, dict]:
    """{(scheme, night, site): {seed: {rel, se, corr, infl}}} for every seed with both counts."""

    out: dict[tuple, dict] = defaultdict(dict)
    for (scheme, night, seed, n), p in sorted(recs.items()):
        if n != n_a or (scheme, night, seed, n_b) not in recs:
            continue
        fa, fb = load_members(p), load_members(recs[(scheme, night, seed, n_b)])
        for site in sorted(fa):
            r = grading.paired_ratio(fa[site], fb[site])
            r["infl"] = influence(fa[site], fb[site])
            r["source"] = str(p.parent.relative_to(AG))
            out[(scheme, night, site)][seed] = r
    return out


def case_class(scheme: str, night: str, site: str) -> dict[str, str]:
    if night.endswith("d"):  # the 13 UTC (day) cases
        return {"site": site, "regime": "other", "scheme": scheme}
    stable = site in ("TAC185", "TAC10", "TACn") or night in STABLE_MHD
    return {"site": site, "regime": "stable" if stable else "other", "scheme": scheme}


def seed_test(table: dict[tuple, dict], select=lambda key: True, seeds=None, rho=None) -> dict:
    """Pooled variance-ratio test over the cases with two or more seeds. ``rho`` ({site: ρ},
    default ``RHO_SEED42``) sets the correlated null's seed-42 correlation."""

    q, dof, rows = 0.0, 0, []
    for key, by_seed in sorted(table.items()):
        if not select(key):
            continue
        ss = sorted(s for s in by_seed if seeds is None or s in seeds)
        if len(ss) < 2:
            continue
        e = np.array([by_seed[s]["rel"] for s in ss])
        se = np.array([by_seed[s]["se"] for s in ss])
        w = 1 / se**2
        mean = float((w * e).sum() / w.sum())
        qc = float((w * (e - mean) ** 2).sum())
        q += qc
        dof += len(ss) - 1
        rows.append({"case": key, "seeds": ss, "Q": qc, "dof": len(ss) - 1, "mean": mean,
                     "z": ((e - mean) / se).tolist()})  # fmt: skip
    if dof == 0:
        return {"dof": 0}
    lam2 = q / dof
    lo, hi = stats.chi2.ppf([0.025, 0.975], dof)
    p_upper = float(1 - stats.chi2.cdf(q, dof))
    return {"Q": q, "dof": dof, "lambda2": lam2, "lambda": math.sqrt(lam2),
            "lambda_ci": [math.sqrt(q / hi), math.sqrt(q / lo)],
            "p_inflated": p_upper, "mc": mc_interval(rows),
            "mc_corr": mc_interval(rows, rho=RHO_SEED42 if rho is None else rho),
            "cases": rows}  # fmt: skip


# Correlation of the 32-vs-128 errors of two nights run at seed 42 (influence vectors, production,
# `analysis.md` §3, rounded): the seed-42 entries of different cases are not independent.
RHO_SEED42 = {"TAC185": 0.4, "TACn": 0.4, "TAC10": 0.3, "MHD10": 0.35, "MHD": 0.35, "TACd": 0.35}


def mc_interval(rows: list[dict], n_sim: int = 20000, seed: int = 0, rho=None) -> dict:
    """The null of Q when each σ² is itself an estimate with 15 dof: simulate e ~ N(0, σ²) and
    σ̂² ~ σ²·χ²(15)/15; give the null's 2.5/50/97.5% points of ΣQ/Σdof and the λ interval
    obtained by inverting it (scale family in λ²). With ``rho`` ({site: ρ}) the seed-42 entries
    of all cases of one site share a common normal with correlation ρ (section 3)."""

    rng = np.random.default_rng(seed)
    total = np.zeros(n_sim)
    dof = 0
    common = {site: rng.standard_normal(n_sim) for site in (rho or {})}
    for r in rows:
        k = r["dof"] + 1
        e = rng.standard_normal((n_sim, k))
        site = r["case"][2]
        if rho and site in rho and 42 in r["seeds"]:
            j = r["seeds"].index(42)
            e[:, j] = math.sqrt(rho[site]) * common[site] + math.sqrt(1 - rho[site]) * e[:, j]
        s2 = rng.chisquare(MEMBER_DOF, (n_sim, k)) / MEMBER_DOF
        w = 1 / s2
        mean = (w * e).sum(1, keepdims=True) / w.sum(1, keepdims=True)
        total += (w * (e - mean) ** 2).sum(1)
        dof += r["dof"]
    ratio = total / dof
    q_obs = sum(r["Q"] for r in rows) / dof
    lo, med, hi = np.quantile(ratio, [0.025, 0.5, 0.975])
    return {"null_q": [float(lo), float(med), float(hi)],
            "lambda_ci": [math.sqrt(q_obs / hi), math.sqrt(q_obs / lo)],
            "p_inflated": float((ratio >= q_obs).mean()),
            # power of the one-sided 5% test if the true inflation is λ = 2 (ΣQ scales by λ²)
            "power_lam2": float((4 * ratio >= np.quantile(ratio, 0.95)).mean())}  # fmt: skip


def means(recs: dict[tuple, Path]) -> dict[tuple, dict]:
    """{(scheme, night, site, n): {seed: {rel, se}}}: each run's mean at one count, as a
    relative deviation from the first seed's mean, with its member SE (sd/√16 over the mean).
    The test of the plain member SE of a run mean (no ratio)."""

    out: dict[tuple, dict] = defaultdict(dict)
    for (scheme, night, seed, n), p in sorted(recs.items()):
        f = load_members(p)
        for site, v in f.items():
            out[(scheme, night, site, n)][seed] = {"mean": float(v.mean()),
                                                   "sd": float(v.std(ddof=1)), "k": v.size}  # fmt: skip
    table: dict[tuple, dict] = {}
    for key, by_seed in out.items():
        if len(by_seed) < 2:
            continue
        ref = by_seed[min(by_seed)]["mean"]
        table[key] = {s: {"rel": r["mean"] / ref - 1, "se": r["sd"] / math.sqrt(r["k"]) / ref,
                          "source": ""} for s, r in by_seed.items()}  # fmt: skip
    return table


def cross_case(recs: dict[tuple, Path]) -> dict:
    """Member correlation between nights at one seed and count (and between nights at
    different seeds, control); and the influence correlation of the 32-vs-128 ratio."""

    by = defaultdict(dict)  # (scheme, seed, n) -> {night: members}
    for (scheme, night, seed, n), p in recs.items():
        by[(scheme, seed, n)][night] = p
    out = {"same_seed": defaultdict(list), "different_seed": defaultdict(list)}
    cache: dict[Path, dict] = {}

    def mem(p):
        if p not in cache:
            cache[p] = load_members(p)
        return cache[p]

    for (scheme, _seed, n), nights in by.items():
        for a, b in itertools.combinations(sorted(nights), 2):
            fa, fb = mem(nights[a]), mem(nights[b])
            for site in sorted(set(fa) & set(fb)):
                out["same_seed"][(scheme, site, n)].append(np.corrcoef(fa[site], fb[site])[0, 1])
    keys = sorted(by)
    for k1, k2 in itertools.combinations(keys, 2):
        if k1[0] != k2[0] or k1[2] != k2[2] or k1[1] == k2[1]:
            continue
        for a in by[k1]:
            for b in by[k2]:
                if a == b:
                    continue
                fa, fb = mem(by[k1][a]), mem(by[k2][b])
                for site in sorted(set(fa) & set(fb)):
                    out["different_seed"][(k1[0], site, k1[2])].append(
                        np.corrcoef(fa[site], fb[site])[0, 1]
                    )
    return out


def influence_corr(table: dict[tuple, dict]) -> dict:
    """Correlation of the 32-vs-128 influence vectors between cases (same scheme and site,
    different nights), at the same seed and at different seeds."""

    same, diff = defaultdict(list), defaultdict(list)
    groups = defaultdict(list)
    for (scheme, night, site), by_seed in table.items():
        for seed, r in by_seed.items():
            groups[(scheme, site)].append((night, seed, r["infl"]))
    for key, items in groups.items():
        for (n1, s1, i1), (n2, s2, i2) in itertools.combinations(items, 2):
            if n1 == n2:
                continue
            (same if s1 == s2 else diff)[key].append(float(np.corrcoef(i1, i2)[0, 1]))
    return {"same_seed": same, "different_seed": diff}


def summarise_corr(d: dict) -> list[dict]:
    rows = []
    for key, v in sorted(d.items()):
        v = np.asarray(v)
        rows.append({"key": key, "pairs": int(v.size), "mean_r": float(v.mean()),
                     "se_mean": float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else None})  # fmt: skip
    return rows


def pooled_inflation(k: int, rho: float) -> float:
    return math.sqrt(1 + (k - 1) * rho)


def pooled(table: dict[tuple, dict], select=lambda key: True) -> dict:
    """Inverse-variance mean of the ratio over the selected (case, seed) entries, with two SEs:
    ``se_indep`` = 1/sqrt(Σw) (cases independent, as the studies pooled), and ``se_member``,
    which keeps the members as the unit across cases: entries that share a seed share their
    random numbers member by member, so their weighted influence vectors are summed member by
    member before the variance is taken; groups of different seeds add as independent."""

    items = [(key, seed, r) for key, by_seed in sorted(table.items()) if select(key)
             for seed, r in by_seed.items()]  # fmt: skip
    if not items:
        return {}
    w = np.array([1 / r["se"] ** 2 for _, _, r in items])
    e = np.array([r["rel"] for _, _, r in items])
    big_w = w.sum()
    mean = float((w * e).sum() / big_w)
    by_seed: dict[int, np.ndarray] = {}
    for (_, seed, r), wi in zip(items, w, strict=True):
        by_seed[seed] = by_seed.get(seed, 0) + wi * r["infl"] / big_w
    var = sum(float(d.var(ddof=1) / d.size) for d in by_seed.values())
    chi2 = float((w * (e - mean) ** 2).sum())
    return {"mean": mean, "se_indep": float(1 / math.sqrt(big_w)), "se_member": math.sqrt(var),
            "entries": len(items), "seeds": sorted(by_seed), "chi2_about_mean": chi2}  # fmt: skip


def jackknife(fn, k: int = 16) -> tuple[float, float]:
    """``fn(sel)`` with all members, and its leave-one-member-out jackknife SE."""

    full = fn(np.ones(k, bool))
    loo = np.array([fn(np.arange(k) != i) for i in range(k)])
    return float(full), float(math.sqrt((k - 1) / k * ((loo - loo.mean()) ** 2).sum()))


def pooled_order(recs: dict[tuple, Path]) -> dict:
    """A5A-SUB's pooled order statistic R = (e32 − e128)/(e64 − e128) over the TAC rows with
    jackknife SE < 5 (`scripts/validation/substep/order_pool.py`), production, seed 42: the
    study's SE (rows independent: 1/sqrt(Σw)) against the joint jackknife, which deletes
    member k from every run of every row at once (member k shares its random numbers across
    the nights of one seed)."""

    rows = []
    for night in sorted({k[1] for k in recs if k[0] == "prod"}):
        fs = {n: recs.get(("prod", night, 42, n)) for n in (32, 64, 128)}
        if any(v is None for v in fs.values()):
            continue
        f = {n: load_members(p) for n, p in fs.items()}
        for site in sorted(f[32]):
            if site not in ("TAC185", "TAC10", "TACn"):
                continue

            def r_of(sel, f=f, site=site):
                m = {n: f[n][site][sel].mean() for n in f}
                return (m[32] / m[128] - 1) / (m[64] / m[128] - 1)

            r, se = jackknife(r_of)
            if se < 5:
                rows.append((night, site, r, se, r_of))
    w = np.array([1 / se**2 for *_, se, _ in rows])
    w = w / w.sum()

    def pooled(sel):
        return float(sum(wi * fn(sel) for wi, (*_, fn) in zip(w, rows, strict=True)))

    m, se_joint = jackknife(pooled)
    se_indep = float(1 / math.sqrt(sum(1 / se**2 for *_, se, _ in rows)))
    return {"rows": [(n, s, r, se) for n, s, r, se, _ in rows], "R": m, "se_indep": se_indep,
            "se_joint": se_joint}  # fmt: skip


def hk_pooled_claims(recs: dict[tuple, Path]) -> dict:
    """HALFKICK's pooled real-meteorology statements, recomputed: per site and count, the
    inverse-variance mean over the option-on cases at seed 42 of ``F(n)/F(128) − 1`` (jackknife
    SE per case, as `analysis.py realmet`), and over the six nights of TAC 185 m minus TAC 10 m
    at 32 (H0 of its item 3). SE as the study (cases independent) and with the joint jackknife
    (member k deleted from every run at once)."""

    cases = sorted({k[1] for k in recs if k[0] == "hk" and k[2] == 42})
    f = {}
    for night in cases:
        got = {n: recs.get(("hk", night, 42, n)) for n in (8, 16, 32, 64, 128)}
        if all(got.values()):
            f[night] = {n: load_members(p) for n, p in got.items()}

    def stat(night, site, n, sel):
        g = f[night]
        return g[n][site][sel].mean() / g[128][site][sel].mean() - 1

    out = {}
    for n in (8, 16, 32, 64):
        for site in SITES:
            per = [
                (nt, *jackknife(lambda sel, nt=nt, s=site, c=n: stat(nt, s, c, sel))) for nt in f
            ]
            w = np.array([1 / se**2 for *_, se in per])
            w = w / w.sum()

            def pooled(sel, per=per, w=w, site=site, n=n):
                return sum(wi * stat(nt, site, n, sel) for wi, (nt, *_) in zip(w, per, strict=True))

            m, se_joint = jackknife(pooled)
            se_ind = 1 / math.sqrt(sum(1 / se**2 for *_, se in per))
            out[f"{site} {n} vs 128"] = {"mean": m, "se_indep": se_ind, "se_joint": se_joint,
                                         "cases": len(per)}  # fmt: skip
    nights = [nt for nt in f if not nt.endswith("d")]

    def diff(nt, sel):
        return stat(nt, "TAC185", 32, sel) - stat(nt, "TAC10", 32, sel)

    per = [(nt, *jackknife(lambda sel, nt=nt: diff(nt, sel))) for nt in nights]
    w = np.array([1 / se**2 for *_, se in per])
    w = w / w.sum()
    m, se_joint = jackknife(lambda sel: sum(wi * diff(nt, sel) for wi, (nt, *_) in
                                            zip(w, per, strict=True)))  # fmt: skip
    out["TAC185 − TAC10 at 32, nights"] = {"mean": m, "cases": len(per), "se_joint": se_joint,
                                           "se_indep": 1 / math.sqrt(sum(1 / se**2 for *_, se in per))}  # fmt: skip
    return out


def offset64(recs: dict[tuple, Path]) -> dict:
    """The 64-sub-step offset: δ = F(64) / [F(128) + (F(32) − F(128))/3] − 1, the 64 run against
    the first-order (error ∝ Δ) line through the 32 and 128 runs of the same seed; 0 for a
    first-order error with no offset, whatever its size. Per (scheme, night, site, seed) with its
    jackknife SE; pooled (inverse variance) per (scheme, site) over the seed-42 cases with the
    joint jackknife (they share member streams) and over the new-seed cases (independent)."""

    per: dict[tuple, dict] = {}
    fns: dict[tuple, object] = {}
    for (scheme, night, seed, n), _ in sorted(recs.items()):
        if n != 64 or not all((scheme, night, seed, c) in recs for c in (32, 128)):
            continue
        f = {c: load_members(recs[(scheme, night, seed, c)]) for c in (32, 64, 128)}
        for site in sorted(f[64]):

            def d(sel, f=f, site=site):
                a, b, c = (f[k][site][sel].mean() for k in (32, 64, 128))
                return b / (c + (a - c) / 3) - 1

            m, se = jackknife(d)
            per[(scheme, night, site, seed)] = {"rel": m, "se": se}
            fns[(scheme, night, site, seed)] = d
    pooled_out = {}
    for scheme in ("prod", "hk"):
        for site in ("TAC185", "TAC10", "MHD10", "TACn"):
            for label, pick in (
                ("seed 42", lambda s: s == 42),
                ("new seeds", lambda s: s >= 100_000),
            ):
                keys = [k for k in per if k[0] == scheme and k[2] == site and pick(k[3])]
                if not keys:
                    continue
                w = np.array([1 / per[k]["se"] ** 2 for k in keys])
                wn = w / w.sum()
                mean = float(sum(wi * per[k]["rel"] for wi, k in zip(wn, keys, strict=True)))
                if label == "seed 42":
                    _, se = jackknife(lambda sel, keys=keys, wn=wn: sum(
                        wi * fns[k](sel) for wi, k in zip(wn, keys, strict=True)))  # fmt: skip
                else:
                    se = float(1 / math.sqrt(w.sum()))
                pooled_out[f"{scheme} {site} {label}"] = {
                    "mean": mean, "se": se, "cases": len(keys),
                    "se_indep": float(1 / math.sqrt(w.sum())),
                    "z": [per[k]["rel"] / per[k]["se"] for k in keys]}  # fmt: skip
    # Like for like: on each night with new seeds, seed 42 against the pool of the new seeds.
    same_night = {}
    for scheme, night, site, seed in sorted(per):
        if seed != 42 or scheme != "prod":
            continue
        news = [per[k] for k in per if k[:3] == (scheme, night, site) and k[3] >= 100_000]
        if not news:
            continue
        w = np.array([1 / r["se"] ** 2 for r in news])
        m_new = float(sum(wi * r["rel"] for wi, r in zip(w, news, strict=True)) / w.sum())
        se_new = float(1 / math.sqrt(w.sum()))
        e42 = per[(scheme, night, site, 42)]
        d = e42["rel"] - m_new
        se_d = math.sqrt(e42["se"] ** 2 + se_new**2)
        same_night[f"{night} {site}"] = {"seed42": e42, "new": {"rel": m_new, "se": se_new},
                                         "diff": {"rel": d, "se": se_d}, "n_new": len(news)}  # fmt: skip
    return {"per_case": per, "pooled": pooled_out, "same_night": same_night}


HKLOOSE = AG / "HKLOOSE" / "a1"


def hkloose(recs: dict[tuple, Path]) -> dict:
    """The 64-sub-step offset from task HKLOOSE's independent half-kick seeds (19 and 29 Jan, 32
    and 64 sub-steps only): d = F(64)/F(32) − 1, member-paired (``grading.paired_ratio``), per
    seed and pooled (inverse variance; the seeds are independent), against the same statistic at
    seed 43 (HALFKICK, 19 Jan) and at seed 42 (HALFKICK; joint jackknife over its cases)."""

    def d_of(f32, f64, site):
        return lambda sel: f64[site][sel].mean() / f32[site][sel].mean() - 1

    per: dict[str, dict] = {}
    for p32 in sorted(
        HKLOOSE.glob("realmet_L40_dt060_n032_p20000x16_h12_cuda_s*_night*hk_s*.json")
    ):
        p64 = Path(str(p32).replace("_n032_", "_n064_"))
        if not p64.exists():
            continue
        m = re.search(r"_s(\d+)_night(\d{8})hk", p32.name)
        f32, f64 = load_members(p32), load_members(p64)
        for site in f32:
            r = grading.paired_ratio(f64[site], f32[site])
            per[f"{site} {m[2]} s{m[1]}"] = {"rel": r["rel"], "se": r["se"], "site": site,
                                             "night": m[2], "seed": int(m[1])}  # fmt: skip
    out: dict[str, dict] = {"per_seed": per, "pooled": {}}
    for site in SITES:
        rows = [r for r in per.values() if r["site"] == site]
        if rows:
            w = np.array([1 / r["se"] ** 2 for r in rows])
            out["pooled"][f"{site} HKLOOSE seeds"] = {
                "rel": float(sum(wi * r["rel"] for wi, r in zip(w, rows, strict=True)) / w.sum()),
                "se": float(1 / math.sqrt(w.sum())), "cases": len(rows)}  # fmt: skip
        for seed, label in ((43, "seed 43"), (42, "seed 42")):
            keys = sorted(k for k in recs if k[0] == "hk" and k[2] == seed and k[3] == 32
                          and ("hk", k[1], seed, 64) in recs)  # fmt: skip
            if not keys:
                continue
            fns, ses = [], []
            for k in keys:
                f32, f64 = load_members(recs[k]), load_members(recs[("hk", k[1], seed, 64)])
                fn = d_of(f32, f64, site)
                fns.append(fn)
                ses.append(jackknife(fn)[1])
                if seed == 42 and k[1] in {r["night"] for r in rows}:
                    v, se = jackknife(fn)
                    out["pooled"][f"{site} seed 42, {k[1]}"] = {"rel": v, "se": se, "cases": 1}
            w = np.array([1 / se**2 for se in ses])
            w = w / w.sum()
            v, se = jackknife(lambda sel, fns=fns, w=w: sum(wi * fn(sel) for wi, fn in
                                                             zip(w, fns, strict=True)))  # fmt: skip
            out["pooled"][f"{site} {label}" + (f", {len(keys)} cases (joint jackknife)"
                                                 if seed == 42 else "")] = {
                "rel": v, "se": se, "cases": len(keys)}  # fmt: skip
        a, b = out["pooled"].get(f"{site} HKLOOSE seeds"), out["pooled"].get(f"{site} seed 43")
        if a and b:  # seed 43 shares only release times with 42 (no measurable correlation)
            w = np.array([1 / a["se"] ** 2, 1 / b["se"] ** 2])
            out["pooled"][f"{site} HKLOOSE seeds and seed 43"] = {
                "rel": float((w * [a["rel"], b["rel"]]).sum() / w.sum()),
                "se": float(1 / math.sqrt(w.sum())), "cases": a["cases"] + 1}  # fmt: skip
    return out


def tac185(table: dict[tuple, dict], nights=("20240119", "20240129")) -> dict:
    """Tacolneston 185 m, the reading pre-stated in the progress file (20 Dec, 00:10 UTC):
    λ̂ over the new seeds only (seed 42 left out), and d42 = seed 42's entry minus the new-seed
    mean of its night, averaged over the nights, with the seed-42 errors of the two nights
    correlated at their measured influence correlation. Also the test with all seeds on these
    nights under the correlated null at that correlation and at ρ = 1 (one shared draw)."""

    pick = lambda k: k[0] == "prod" and k[2] == "TAC185" and k[1] in nights  # noqa: E731
    keys = [k for k in sorted(table) if pick(k)]
    new = {s for k in keys for s in table[k] if s >= 100_000}
    infl = [table[k][42]["infl"] for k in keys if 42 in table[k]]
    r = float(np.corrcoef(infl[0], infl[1])[0, 1]) if len(infl) == 2 else 0.0
    ds, vs, s42 = [], [], []
    per_night = {}
    for k in keys:
        if 42 not in table[k]:
            continue
        news = [table[k][s] for s in sorted(table[k]) if s >= 100_000]
        w = np.array([1 / x["se"] ** 2 for x in news])
        m_new = float(sum(wi * x["rel"] for wi, x in zip(w, news, strict=True)) / w.sum())
        e42 = table[k][42]
        ds.append(e42["rel"] - m_new)
        vs.append(1 / w.sum())
        s42.append(e42["se"])
        per_night[k[1]] = {"seed42": e42["rel"], "se42": e42["se"], "new_mean": m_new,
                           "new_se": float(1 / math.sqrt(w.sum())), "n_new": len(news),
                           "new": {s: (table[k][s]["rel"], table[k][s]["se"])
                                   for s in sorted(table[k]) if s >= 100_000}}  # fmt: skip
    n = len(ds)
    var = (sum(vs) + sum(x**2 for x in s42)) / n**2
    if n == 2:
        var += 2 * r * s42[0] * s42[1] / 4
    d42 = {"rel": float(np.mean(ds)), "se": math.sqrt(var)}
    return {"r_seed42": r, "per_night": per_night, "d42": d42,
            "new_only": seed_test(table, pick, seeds=new),
            "all_pair_r": seed_test(table, pick, rho={"TAC185": max(r, 0.0)}),
            "all_rho1": seed_test(table, pick, rho={"TAC185": 1.0})}  # fmt: skip


def jk_range(value: float, se: float, dof: int = MEMBER_DOF) -> dict:
    """The joint-jackknife SE is itself an estimate with ``dof`` (16 members: 15): the 95% range
    of z that its own uncertainty allows, and the two-sided P of the value from t(dof)."""

    lo, hi = stats.chi2.ppf([0.025, 0.975], dof)
    z = value / se
    return {"z": z, "z_lo": z * math.sqrt(lo / dof), "z_hi": z * math.sqrt(hi / dof),
            "p_t": float(2 * stats.t.sf(abs(z), dof))}  # fmt: skip


def fmt_pct(r: dict) -> str:
    return f"{100 * r['rel']:+.2f}% ± {100 * r['se']:.2f}%"


# This week's within-case statements (value, member SE, in %; where stated). Each is one case run
# at one seed, so its SE scales by the within-case inflation λ.
CLAIMS = (
    ("A5 (#98)", "stable night 17 Jan TAC 185 m 06 UTC, 32 vs 128 sub-steps, 0-40 m", 3.41, 0.35),
    ("A5A-SUB (#103)", "19 Jan TAC 185 m, 32 vs 128, production", 2.49, 0.12),
    ("A5A-SUB (#103)", "185 m residual with the half kick, 17 Jan, 32 vs 128", 0.42, 0.18),
    ("A5A-SUB (#103)", "185 m residual with the half kick, 19 Jan, 32 vs 128", 0.30, 0.10),
    ("A5A-GRID (#102)", "Mace Head 13 UTC, 40 vs 240 levels, production", 1.04, 0.05),
    ("A5A-GRID (#102)", "Tacolneston 13 UTC, 40 vs 240, production", 0.67, 0.05),
    ("A5A-GRID (#102)", "Tacolneston 06 UTC, 40 vs 240, production", 0.23, 0.12),
    ("A5A-GRID (#102)", "Tacolneston 06 UTC concentration, 40 vs 240, production", -0.24, 0.10),
    ("A5A-GRID (#102)", "Tacolneston 13 UTC, 40 vs 240, convection off", 0.24, 0.04),
    ("A5A-GRID (#102)", "Tacolneston 06 UTC, 40 vs 240, convection off", 0.38, 0.08),
    ("A5A-GRID (#102)", "Tacolneston 06 UTC, 160 vs 240, placement only", -0.20, 0.07),
    ("A5A-GRID (#102)", "Mace Head 13 UTC, 160 vs 240, placement only", 0.20, 0.07),
    ("CONVFIX (#107)", "option vs production, Mace Head, 40 levels", -4.79, 0.04),
    ("CONVFIX (#107)", "option vs production, Tacolneston 06 UTC, 40 levels", -1.61, 0.03),
    ("CONVFIX (#107)", "option on, Mace Head, 40 vs 240", -1.23, 0.07),
    ("CONVFIX (#107)", "option on, Tacolneston 06 UTC, 40 vs 240", -0.39, 0.11),
    ("CONVFIX (#107)", "option on, Tacolneston 06 UTC, 160 vs 240", -0.15, 0.07),
    ("CONVFIX (#107)", "option on, 19 Jan Mace Head, 40 vs 240", 0.70, 0.19),
    ("CONVFIX (#107)", "convection off, 19 Jan Mace Head, 40 vs 240", 0.18, 0.17),
    # Added after the review of PR #110: every other within-case particle-run entry with
    # 2 <= |z| < 4.5 as stated in the tables and "more measured pairs" of substep-error.md and
    # grid-sensitivity.md on main (e14c6f2). Not included: offline probes (no members), the
    # idealised moving-h night (4 members), pooled statements (section 4), diagnostics.
    ("A5A-SUB (#103)", "19 Jan MHD 10 m (convective), 32 vs 128, production", -0.52, 0.14),
    ("A5A-SUB (#103)", "4 Jan MHD 10 m (convective), 32 vs 128, production", -0.46, 0.13),
    ("A5A-SUB (#103)", "2 Jan MHD 10 m (stable), 32 vs 128, production", 0.26, 0.12),
    ("HALFKICK (#105)", "17 Jan TAC 185 m, half kick, 8 vs 128", 0.97, 0.24),
    ("HALFKICK (#105)", "17 Jan TAC 185 m, half kick, 16 vs 128", 0.73, 0.27),
    ("HALFKICK (#105)", "29 Jan TAC 185 m, half kick, 32 vs 128", 0.27, 0.11),
    ("HALFKICK (#105)", "19 Jan TAC 185 m, half kick, interface rule off, 32 vs 128", 0.35, 0.08),
    (
        "HALFKICK (#105)",
        "19 Jan TAC 185 m, half kick, seed 42 against seed 43 (32 vs 128)",
        -0.56,
        0.16,
    ),
    ("A5A-GRID (#102)", "TACn, 40 vs 240, variant (a) closure", 0.31, 0.12),
    ("A5A-GRID (#102)", "TACn, 40 vs 240, variant (b) constant K", 0.38, 0.09),
    (
        "A5A-GRID (#102)",
        "closure effect at 40 levels, Mace Head (variant (b) minus production)",
        0.11,
        0.04,
    ),
    ("A5A-GRID (#102)", "variant (b) minus production, TACn concentration, 40 vs 240", 0.29, 0.09),
    ("A5A-GRID (#102)", "convection off, Mace Head 1-5 km, 40 vs 240", 0.19, 0.08),
    ("A5A-GRID (#102)", "convection off, TACn concentration, 40 vs 240", 0.18, 0.08),
    ("A5A-GRID (#102)", "convection off against production at 240 levels, TACd", 0.30, 0.09),
    ("A5A-GRID (#102)", "convection off against production at 40 levels, TACn", -0.59, 0.18),
    ("A5A-GRID (#102)", "convection off against production at 240 levels, TACn", -0.74, 0.24),
    ("A5A-GRID (#102)", "placement only, TACn, 40 vs 240", -0.42, 0.10),
    ("A5A-GRID (#102)", "placement only, TACn concentration, 40 vs 240", -0.44, 0.10),
    ("A5A-GRID (#102)", "placement only, TACn, 40 vs 160", -0.22, 0.10),
    ("A5A-GRID (#102)", "placement only, Tacolneston 13 UTC, 160 vs 240", 0.10, 0.05),
    ("A5A-GRID (#102)", "FLEXPART-style grid vs 40, TACn", 0.16, 0.07),
    ("A5A-GRID (#102)", "FLEXPART-style grid vs 160, TACn", 0.39, 0.09),
    ("A5A-GRID (#102)", "FLEXPART-style grid vs 240, TACn", 0.39, 0.12),
    ("A5A-GRID (#102)", "FLEXPART-style grid vs 40, TACd", -0.16, 0.06),
    ("A5A-GRID (#102)", "FLEXPART-style grid vs 80, TACd", 0.16, 0.04),
    ("A5A-GRID (#102)", "FLEXPART-style grid vs 80, Mace Head", -0.13, 0.04),
    ("CONVFIX (#107)", "option on, Mace Head, 160 vs 240", 0.24, 0.06),
    ("CONVFIX (#107)", "option on, Tacolneston 13 UTC, 160 vs 240", 0.13, 0.05),
    ("CONVFIX (#107)", "option on, 19 Jan Tacolneston 13 UTC, 40 vs 240", -0.53, 0.14),
)


def below_two(lam_hi: float) -> list[tuple]:
    """The CLAIMS entries that are 2σ results as stated (|z| >= 2) but not at λ = lam_hi."""

    return [c for c in CLAIMS if abs(c[2] / c[3]) >= 2 and abs(c[2] / c[3]) / lam_hi < 2]


def claims_table(lam: float, lam_hi: float) -> list[str]:
    rows = ["| study | statement | value ± SE as stated | z (recomputed) | z at λ̂ = "
            f"{lam:.2f} | z at λ = {lam_hi:.2f} (95% upper) | 2σ as stated, not at the upper "
            "bound |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for study, what, v, se in CLAIMS:
        z = v / se
        flag = "yes" if abs(z) >= 2 and abs(z) / lam_hi < 2 else ""
        rows.append(f"| {study} | {what} | {v:+.2f}% ± {se:.2f}% | {z:+.1f} | {z / lam:+.1f} | "
                    f"{z / lam_hi:+.1f} | {flag} |")  # fmt: skip
    return rows


def grid_block() -> dict:
    """40 against 240 levels in A5's case at the new seeds (``run_seeds.py`` ``a5:`` jobs)."""

    d = SOURCES["SECHECK"]
    runs = defaultdict(dict)
    for p in sorted(d.glob("realmet_L*_dt060_n032_p20000x16_h12_cuda_s*_a5dev.json")):
        m = re.search(r"realmet_L(\d+)_.*_s(\d+)_a5dev", p.name)
        runs[int(m[2])][int(m[1])] = p
    table: dict[str, dict] = defaultdict(dict)
    for seed, by_l in runs.items():
        if 40 in by_l and 240 in by_l:
            a, b = load_members(by_l[40]), load_members(by_l[240])
            for site in a:
                r = grading.paired_ratio(a[site], b[site])
                r["infl"] = influence(a[site], b[site])
                r["source"] = "SECHECK"
                table[site][seed] = r
    if not table:
        return {}
    return {"table": table, "table_keyed": {("grid", "17 Jan A5", s): v for s, v in table.items()}}


def render(res: dict) -> str:
    L = ["# SECHECK analysis (generated by scripts/validation/standard_errors/analyse.py)", ""]
    L += ["## 1. The 32-vs-128 ratio of the 0-40 m footprint by case and seed", "",
          "| scheme | night | site | seed: ratio ± member SE (source) |", "|---|---|---|---|"]  # fmt: skip
    for key, by_seed in sorted(res["table"].items()):
        cells = "; ".join(f"{s}: {fmt_pct(r)} ({r['source'].split('/')[0]})"
                          for s, r in sorted(by_seed.items()))  # fmt: skip
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {cells} |")
    L += ["", "## 2. Variance-ratio test (seed scatter against member SE)", "",
          "| selection | cases | dof | ΣQ | λ̂ = sqrt(ΣQ/dof) | 95% CI (χ²) | 95% CI (MC, σ̂ with 15 dof) "
          "| 95% CI (MC, seed-42 entries correlated) | P(Q ≥ obs) χ² / MC / MC corr. |",
          "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, t in res["tests"].items():
        if not t.get("dof"):
            L.append(f"| {name} | 0 | 0 | — | — | — | — | — | — |")
            continue
        L.append(f"| {name} | {len(t['cases'])} | {t['dof']} | {t['Q']:.1f} | {t['lambda']:.2f} | "
                 f"{t['lambda_ci'][0]:.2f}–{t['lambda_ci'][1]:.2f} | "
                 f"{t['mc']['lambda_ci'][0]:.2f}–{t['mc']['lambda_ci'][1]:.2f} | "
                 f"{t['mc_corr']['lambda_ci'][0]:.2f}–{t['mc_corr']['lambda_ci'][1]:.2f} | "
                 f"{t['p_inflated']:.3f} / {t['mc']['p_inflated']:.3f} / "
                 f"{t['mc_corr']['p_inflated']:.3f} |")  # fmt: skip
    t = res["tests"].get("all cases, all seeds", {})
    if t.get("dof"):
        L += ["", "Per case (all seeds): Q, dof, z of each seed about the case mean:", ""]
        for r in t["cases"]:
            zs = " ".join(f"{s}:{z:+.1f}" for s, z in zip(r["seeds"], r["z"], strict=True))
            L.append(f"- {r['case']}: Q {r['Q']:.2f} on {r['dof']}; {zs}")
    L += ["", "## 3. Cross-case correlation", "",
          "Member k of night A against member k of night B (same scheme, site and count).", "",
          "| seeds | scheme | site | n | pairs | mean r ± se |", "|---|---|---|---|---|---|"]  # fmt: skip
    for label in ("same_seed", "different_seed"):
        for row in res["cross_members"][label]:
            se = f"{row['se_mean']:.3f}" if row["se_mean"] is not None else "—"
            L.append(f"| {label} | {row['key'][0]} | {row['key'][1]} | {row['key'][2]} | "
                     f"{row['pairs']} | {row['mean_r']:+.3f} ± {se} |")  # fmt: skip
    L += ["", "Influence vectors of the 32-vs-128 ratio, between nights:", "",
          "| seeds | scheme | site | pairs | mean r ± se |", "|---|---|---|---|---|"]  # fmt: skip
    for label in ("same_seed", "different_seed"):
        for row in res["cross_influence"][label]:
            se = f"{row['se_mean']:.3f}" if row["se_mean"] is not None else "—"
            L.append(f"| {label} | {row['key'][0]} | {row['key'][1]} | {row['pairs']} | "
                     f"{row['mean_r']:+.3f} ± {se} |")  # fmt: skip
    L += ["", "## 4. Pooled statements over nights run at one seed", "",
          "SE as the studies formed it (cases independent) and with the joint jackknife (member k "
          "deleted from every run at once).", "",
          "| statement | cases | value | SE (indep) | z | SE (joint) | ratio | z | z range "
          "(SE with 15 dof, 95%) | P (t15, two-sided) |",
          "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, v in res["hk_pooled"].items():
        j = jk_range(v["mean"], v["se_joint"])
        L.append(f"| half kick, {k} | {v['cases']} | {100 * v['mean']:+.3f}% | "
                 f"{100 * v['se_indep']:.3f}% | {v['mean'] / v['se_indep']:+.1f} | "
                 f"{100 * v['se_joint']:.3f}% | {v['se_joint'] / v['se_indep']:.2f} | "
                 f"{j['z']:+.1f} | {j['z_lo']:+.1f} to {j['z_hi']:+.1f} | {j['p_t']:.3f} |")  # fmt: skip
    po = res["pooled_order"]
    L.append(f"| production, order R = (e32 − e128)/(e64 − e128), TAC rows | {len(po['rows'])} | "
             f"{po['R']:.2f} | {po['se_indep']:.2f} | — | {po['se_joint']:.2f} | "
             f"{po['se_joint'] / po['se_indep']:.2f} | — | — | — |")  # fmt: skip
    L += ["", "## 5. The 64-sub-step offset", "",
          "δ = F(64) / [F(128) + (F(32) − F(128))/3] − 1 (0 for a first-order error); pooled "
          "inverse-variance. Seed 42: joint jackknife (shared streams); new seeds: independent.",
          "", "| scheme, site, seeds | cases | δ ± SE | z | per-case z |", "|---|---|---|---|---|"]  # fmt: skip
    for k, v in res["offset64"]["pooled"].items():
        zs = " ".join(f"{z:+.1f}" for z in v["z"])
        L.append(f"| {k} | {v['cases']} | {100 * v['mean']:+.3f}% ± {100 * v['se']:.3f}% | "
                 f"{v['mean'] / v['se']:+.1f} | {zs} |")  # fmt: skip
    L += ["", "Same night, like for like: production seed 42 against the pool of the new seeds "
          "(independent):", "", "| night, site | seed 42 | new seeds (n) | seed 42 − new | z |",
          "|---|---|---|---|---|"]  # fmt: skip
    for k, v in res["offset64"]["same_night"].items():
        L.append(f"| {k} | {fmt_pct(v['seed42'])} | {fmt_pct(v['new'])} ({v['n_new']}) | "
                 f"{fmt_pct(v['diff'])} | {v['diff']['rel'] / v['diff']['se']:+.1f} |")  # fmt: skip
    hl = res.get("hkloose", {})
    if hl.get("per_seed"):
        L += ["", "Task HKLOOSE's independent half-kick seeds (records `outputs/agents/HKLOOSE/a1`, "
              "32 and 64 only): d = F(64)/F(32) − 1, member-paired; against seed 43 and seed 42 "
              "(HALFKICK records). Relies on 32 ≈ 128 with the half kick.", "",
              "| site, runs | cases | d ± SE | z |", "|---|---|---|---|"]  # fmt: skip
        for k, v in hl["per_seed"].items():
            L.append(f"| {k} | 1 | {fmt_pct(v)} | {v['rel'] / v['se']:+.1f} |")
        for k, v in hl["pooled"].items():
            L.append(f"| {k} | {v['cases']} | {fmt_pct(v)} | {v['rel'] / v['se']:+.1f} |")
    if res.get("grid"):
        L += ["", "## 6. Vertical grid, 40 against 240 levels (A5's case, 12 h, 32 sub-steps)", "",
              "| site | seed: ratio ± member SE (pair r) |", "|---|---|"]  # fmt: skip
        for site, by_seed in sorted(res["grid"]["table"].items()):
            cells = "; ".join(f"{sd}: {fmt_pct(r)} (r {r['corr']:.2f})"
                              for sd, r in sorted(by_seed.items()))  # fmt: skip
            L.append(f"| {site} | {cells} |")
    t = res["tests"].get(PRIMARY, {})
    if t.get("dof"):
        hi = t["mc"]["lambda_ci"][1]
        L += ["", "## 7. Within-case statements under the primary estimate of λ", "",
              "(z recomputed from the rounded value and SE; λ̂ floored at 1; the grid and option "
              "entries take the sub-step λ by extrapolation.)", ""]  # fmt: skip
        L += claims_table(max(t["lambda"], 1.0), hi)
        L += ["", f"{len(below_two(hi))} entries are 2σ results as stated but not at λ = {hi:.2f}."]
    tc = res.get("tac185")
    if tc:
        L += ["", "## 8. Tacolneston 185 m (the reading pre-stated on 20 Dec, 00:10 UTC)", "",
              f"Seed-42 influence correlation between the two nights: r = {tc['r_seed42']:.2f}.", ""]  # fmt: skip
        for night, v in tc["per_night"].items():
            news = "; ".join(
                f"{sd}: {100 * a:+.2f}% ± {100 * b:.2f}%" for sd, (a, b) in v["new"].items()
            )
            off = v["seed42"] - v["new_mean"]
            se_off = math.sqrt(v["se42"] ** 2 + v["new_se"] ** 2)
            L.append(f"- {night}: seed 42 {100 * v['seed42']:+.2f}% ± {100 * v['se42']:.2f}%; new "
                     f"seeds ({v['n_new']}) {news}; new-seed mean {100 * v['new_mean']:+.2f}% ± "
                     f"{100 * v['new_se']:.2f}%; seed 42 − new mean {100 * off:+.2f}% ± "
                     f"{100 * se_off:.2f}% (z {off / se_off:+.1f})")  # fmt: skip
        d = tc["d42"]
        L.append(
            f"- d42 (seed 42 minus the new-seed mean, averaged over the nights): "
            f"{100 * d['rel']:+.2f}% ± {100 * d['se']:.2f}% (z {d['rel'] / d['se']:+.1f})"
        )
        for name, key in (("new seeds only", "new_only"),
                          ("all seeds, correlated null at the pair's r", "all_pair_r"),
                          ("all seeds, seed-42 entries one draw (ρ = 1)", "all_rho1")):  # fmt: skip
            x = tc[key]
            if x.get("dof"):
                mc = x["mc_corr"] if key != "new_only" else x["mc"]
                L.append(f"- {name}: dof {x['dof']}, λ̂ {x['lambda']:.2f}, MC 95% "
                         f"{mc['lambda_ci'][0]:.2f}–{mc['lambda_ci'][1]:.2f}, P {mc['p_inflated']:.3f}, "
                         f"power at λ = 2 {mc['power_lam2']:.2f}")  # fmt: skip
    return "\n".join(L) + "\n"


def build() -> dict:
    recs = find_records()
    table = ratios(recs)
    new = {s for key in table for s in table[key] if s >= 100_000}
    tests = {
        "production, pre-stated nights (19 and 29 Jan; primary)": seed_test(
            table, lambda k: k[0] == "prod" and k[1] in PRESTATED
        ),
        "production, TAC 185 m, pre-stated nights": seed_test(
            table, lambda k: k[0] == "prod" and k[1] in PRESTATED and k[2] == "TAC185"
        ),
        "all cases, all seeds": seed_test(table),
        "production, with A5's 17 Jan batch (added after the plan)": seed_test(
            table, lambda k: k[0] == "prod"
        ),
        "production, TAC 185 m (and A5's TACn)": seed_test(
            table, lambda k: k[0] == "prod" and k[2] in ("TAC185", "TACn")
        ),
        "production, TAC 10 m": seed_test(table, lambda k: k[0] == "prod" and k[2] == "TAC10"),
        "production, MHD 10 m (and A5's MHD, TACd)": seed_test(
            table, lambda k: k[0] == "prod" and k[2] in ("MHD10", "MHD", "TACd")
        ),
        "production, seed 42 left out (new seeds and 1042)": seed_test(
            table, lambda k: k[0] == "prod", seeds=new | {1042}
        ),
        "half kick, all seeds": seed_test(table, lambda k: k[0] == "hk"),
        "TAC 185 m": seed_test(table, lambda k: k[2] in ("TAC185", "TACn")),
        "TAC 10 m": seed_test(table, lambda k: k[2] == "TAC10"),
        "MHD 10 m (and A5's MHD, TACd at 13 UTC)": seed_test(
            table, lambda k: k[2] in ("MHD10", "MHD", "TACd")
        ),
        "stable": seed_test(table, lambda k: case_class(*k)["regime"] == "stable"),
        "other (not stable)": seed_test(table, lambda k: case_class(*k)["regime"] == "other"),
        "new seeds only (independent across cases)": seed_test(table, seeds=new),
        "new seeds only, TAC 185 m": seed_test(table, lambda k: k[2] == "TAC185", seeds=new),
        "new seeds only, TAC 10 m": seed_test(table, lambda k: k[2] == "TAC10", seeds=new),
        "new seeds only, MHD 10 m": seed_test(table, lambda k: k[2] == "MHD10", seeds=new),
        "all, without the selected entry (half kick 19 Jan)": seed_test(
            table, lambda k: k[:2] != ("hk", "20240119")
        ),
    }
    mt = means(recs)
    tests["run means at one count (all)"] = seed_test(mt)
    tests["run means at one count, TAC 185 m"] = seed_test(mt, lambda k: k[2] in ("TAC185", "TACn"))
    tests["run means at one count, TAC 10 m"] = seed_test(mt, lambda k: k[2] == "TAC10")
    tests["run means at one count, new seeds only"] = seed_test(mt, seeds=new)
    grid = grid_block()
    if grid:
        tests["vertical grid 40 vs 240 (new seeds)"] = seed_test(grid["table_keyed"])
    cm = cross_case(recs)
    ci = influence_corr(table)
    return {"records": {"/".join(map(str, k)): str(v) for k, v in sorted(recs.items())},
            "table": table, "tests": tests,
            "cross_members": {k: summarise_corr(v) for k, v in cm.items()},
            "cross_influence": {k: summarise_corr(v) for k, v in ci.items()},
            "hk_pooled": hk_pooled_claims(recs), "pooled_order": pooled_order(recs),
            "offset64": offset64(recs), "grid": grid, "hkloose": hkloose(recs),
            "tac185": tac185(table)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=AG / "SECHECK")
    a = ap.parse_args(argv)
    res = build()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "analysis.md").write_text(render(res))

    def clean(o):
        if isinstance(o, dict):
            return {"/".join(map(str, k)) if isinstance(k, tuple) else str(k): clean(v)
                    for k, v in o.items()}  # fmt: skip
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    (a.out / "analysis.json").write_text(json.dumps(clean(res), indent=1, default=float) + "\n")
    print(render(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
