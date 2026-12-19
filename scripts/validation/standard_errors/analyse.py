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
   of K cases with mean pairwise correlation ρ is ``SE_indep·sqrt(1 + (K − 1)ρ)``.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "convergence"))
import grading  # noqa: E402

MAIN = Path("/home/u6za/chxmr.u6za/code/glide")
AG = MAIN / "outputs" / "agents"
SOURCES = {
    "A5A-SUB": AG / "A5A-SUB" / "item4",
    "A5A-SUB review": AG / "A5A-SUB" / "review" / "item4",
    "HALFKICK": AG / "HALFKICK" / "item4",
    "SECHECK": AG / "SECHECK" / "records",
    "SECHECK hk": AG / "SECHECK" / "records_hk",
}
NAME = re.compile(
    r"realmet_L40_dt060_n(?P<n>\d{3})_p20000x16_h12_cuda_s(?P<seed>\d+)_night(?P<night>\d{8})"
    r"(?P<hk>hk)?(?P<rest>.*)\.json$"
)
SITES = ("TAC185", "TAC10", "MHD10")
STABLE_MHD = {"20240102", "20240125"}  # MHD h/L > 1 at 06 UTC (nights_table.md); else not stable
MEMBER_DOF = 15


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
            key = ("hk" if m["hk"] else "prod", m["night"], int(m["seed"]), int(m["n"]))
            recs.setdefault(key, Path(p))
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
        for site in SITES:
            r = grading.paired_ratio(fa[site], fb[site])
            r["infl"] = influence(fa[site], fb[site])
            r["source"] = str(p.parent.relative_to(AG))
            out[(scheme, night, site)][seed] = r
    return out


def case_class(scheme: str, night: str, site: str) -> dict[str, str]:
    stable = site.startswith("TAC") or night in STABLE_MHD
    return {"site": site, "regime": "stable" if stable else "other", "scheme": scheme}


def seed_test(table: dict[tuple, dict], select=lambda key: True, seeds=None) -> dict:
    """Pooled variance-ratio test over the cases with two or more seeds."""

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
            "p_inflated": p_upper, "mc": mc_interval(rows), "cases": rows}  # fmt: skip


def mc_interval(rows: list[dict], n_sim: int = 20000, seed: int = 0) -> dict:
    """The null of Q when each σ² is itself an estimate with 15 dof: simulate e ~ N(0, σ²) and
    σ̂² ~ σ²·χ²(15)/15 with the cases' own σ ratios; give the null's 2.5/50/97.5% points of
    ΣQ/Σdof and the λ interval obtained by inverting it (scale family in λ²)."""

    rng = np.random.default_rng(seed)
    total = np.zeros(n_sim)
    dof = 0
    for r in rows:
        k = r["dof"] + 1
        e = rng.standard_normal((n_sim, k))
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
            "p_inflated": float((ratio >= q_obs).mean())}  # fmt: skip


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
            for site in SITES:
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
                for site in SITES:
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


def fmt_pct(r: dict) -> str:
    return f"{100 * r['rel']:+.2f}% ± {100 * r['se']:.2f}%"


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
          "| P(Q ≥ obs) χ² / MC |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, t in res["tests"].items():
        if not t.get("dof"):
            L.append(f"| {name} | 0 | 0 | — | — | — | — | — |")
            continue
        L.append(f"| {name} | {len(t['cases'])} | {t['dof']} | {t['Q']:.1f} | {t['lambda']:.2f} | "
                 f"{t['lambda_ci'][0]:.2f}–{t['lambda_ci'][1]:.2f} | "
                 f"{t['mc']['lambda_ci'][0]:.2f}–{t['mc']['lambda_ci'][1]:.2f} | "
                 f"{t['p_inflated']:.3f} / {t['mc']['p_inflated']:.3f} |")  # fmt: skip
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
    return "\n".join(L) + "\n"


def build() -> dict:
    recs = find_records()
    table = ratios(recs)
    new = {s for key in table for s in table[key] if s >= 100_000}
    tests = {
        "all cases, all seeds": seed_test(table),
        "production, all seeds": seed_test(table, lambda k: k[0] == "prod"),
        "half kick, all seeds": seed_test(table, lambda k: k[0] == "hk"),
        "TAC 185 m": seed_test(table, lambda k: k[2] == "TAC185"),
        "TAC 10 m": seed_test(table, lambda k: k[2] == "TAC10"),
        "MHD 10 m": seed_test(table, lambda k: k[2] == "MHD10"),
        "stable": seed_test(table, lambda k: case_class(*k)["regime"] == "stable"),
        "other (not stable)": seed_test(table, lambda k: case_class(*k)["regime"] == "other"),
        "new seeds only (independent across cases)": seed_test(table, seeds=new),
    }
    cm = cross_case(recs)
    ci = influence_corr(table)
    return {"records": {"/".join(map(str, k)): str(v) for k, v in sorted(recs.items())},
            "table": table, "tests": tests,
            "cross_members": {k: summarise_corr(v) for k, v in cm.items()},
            "cross_influence": {k: summarise_corr(v) for k, v in ci.items()}}  # fmt: skip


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
