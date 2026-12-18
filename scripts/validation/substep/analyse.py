"""Tables of task A5a items 1-3 from the column harness's records.

    python scripts/validation/substep/analyse.py RECORD_DIR PARTICLE_DIR [--prefix night_b]
        [--ref 256] [--forward night_f] [--target 0]

For every family ``<prefix>_n<count>_c<chunk>`` (backward runs with coupled noise; chunks
are independent sets of particles, and within a chunk the counts share one Brownian path),
it prints the target-layer residence at each count and the paired difference from the
reference count, particle by particle (standard errors from the per-particle differences,
pooled over chunks), the same for each snapshot (3/6/9/12 h back), and fits
``d(Δ) = c·(Δ^p − Δ_ref^p)`` to the paired differences with their full covariance
(generalised least squares; the uncertainty of p from the curvature, and a bootstrap over
particles). With ``--forward`` it puts the backward snapshots beside the forward reference
``V_S·E_f[1{X(t_r) in R}/ρ]`` (V_R·E_b[1{X(t_s) in S}/ρ] for the backward).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DT = 60.0


def load_family(rec_dir: Path, part_dir: Path, prefix: str) -> dict[int, dict[int, dict]]:
    """{count: {chunk: per-particle arrays}} for the records named ``prefix_nXXX_cK``."""

    out: dict[int, dict[int, dict]] = defaultdict(dict)
    pat = re.compile(rf"^{re.escape(prefix)}_n(\d+)_c(\d+)$")
    for f in sorted(rec_dir.glob(f"{prefix}_n*_c*.json")):
        m = pat.match(f.stem)
        if not m:
            continue
        p = part_dir / f"{f.stem}.pt"
        if not p.exists():
            continue
        d = torch.load(p)
        d["summary"] = json.loads(f.read_text())
        out[int(m.group(1))][int(m.group(2))] = d
    return dict(out)


def stack(fam: dict, n: int, key, chunks: list[int]) -> np.ndarray:
    """One per-particle quantity at count n, chunks concatenated in order."""

    parts = []
    for c in chunks:
        d = fam[n][c]
        v = key(d) if callable(key) else d[key]
        parts.append(np.asarray(v, dtype=np.float64))
    return np.concatenate(parts)


def mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))


def fit_order(dts: np.ndarray, d: np.ndarray, cov: np.ndarray, dt_ref: float) -> dict:
    """GLS fit of d = c·(dt^p − dt_ref^p): profile c analytically on a grid of p."""

    w = np.linalg.inv(cov)
    ps = np.linspace(0.2, 3.0, 2801)
    chi = np.empty_like(ps)
    cs = np.empty_like(ps)
    for i, p in enumerate(ps):
        x = dts**p - dt_ref**p
        c = (x @ w @ d) / (x @ w @ x)
        r = d - c * x
        chi[i] = r @ w @ r
        cs[i] = c
    i0 = int(np.argmin(chi))
    ok = ps[chi <= chi[i0] + 1.0]
    return {"p": float(ps[i0]), "p_lo": float(ok.min()), "p_hi": float(ok.max()),
            "c": float(cs[i0]), "chi2": float(chi[i0]), "dof": int(d.size - 2)}  # fmt: skip


def family_table(fam: dict, ref: int, key, label: str, n_boot: int = 0, quiet=False) -> dict:
    counts = sorted(fam)
    chunks = sorted(set.intersection(*(set(fam[n]) for n in counts)))
    x = {n: stack(fam, n, key, chunks) for n in counts}
    xr = x[ref]
    mref = xr.mean()
    rows = []
    diffs = []
    for n in counts:
        m, se = mean_se(x[n])
        row = {"n": n, "substep_s": DT / n, "mean": m, "se": se, "N": int(x[n].size)}
        if n != ref:
            dd = x[n] - xr
            dm, dse = mean_se(dd)
            row.update(rel=dm / mref, rel_se=dse / mref,
                       r=float(np.corrcoef(x[n], xr)[0, 1]))  # fmt: skip
            diffs.append(n)
        rows.append(row)
    fit = None
    if len(diffs) >= 3:
        D = np.stack([(x[n] - xr) / mref for n in diffs])  # [k, N]
        d = D.mean(1)
        cov = np.cov(D) / D.shape[1]
        dts = np.array([DT / n for n in diffs])
        fit = fit_order(dts, d, cov, DT / ref)
        rng = np.random.default_rng(0)
        bp = []
        for _ in range(n_boot):
            idx = rng.integers(0, D.shape[1], D.shape[1])
            Db = D[:, idx]
            bp.append(fit_order(dts, Db.mean(1), np.cov(Db) / Db.shape[1], DT / ref)["p"])
        fit["p_boot_sd"] = float(np.std(bp, ddof=1)) if len(bp) > 1 else float("nan")
    if not quiet:
        print(f"\n{label} (reference {ref} sub-steps; chunks {chunks}; paired by particle)")
        print("| sub-steps | sub-step (s) | mean | against reference, paired | r |")
        print("|---|---|---|---|---|")
        for r in rows:
            rel = (f"{100 * r['rel']:+.2f}% ± {100 * r['rel_se']:.2f}%" if "rel" in r
                   else "reference")  # fmt: skip
            print(f"| {r['n']} | {r['substep_s']:.4g} | {r['mean']:.5g} ± {r['se']:.2g} | {rel} | "
                  f"{r.get('r', float('nan')):+.2f} |")  # fmt: skip
        if fit:
            print(f"fit d = c(Δ^p − Δref^p): p = {fit['p']:.2f} (Δχ²=1: {fit['p_lo']:.2f}–"
                  f"{fit['p_hi']:.2f}; bootstrap sd {fit['p_boot_sd']:.2f}), c = {fit['c']:.4g}, "
                  f"χ² {fit['chi2']:.1f} on {fit['dof']} dof")  # fmt: skip
    return {"label": label, "ref": ref, "chunks": chunks, "rows": rows, "fit": fit}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("--prefix", default="night_b")
    ap.add_argument("--ref", type=int, default=256)
    ap.add_argument("--forward", default="")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples, main table")
    a = ap.parse_args()
    fam = load_family(a.records, a.particles, a.prefix)
    if not fam:
        raise SystemExit("no records")
    any_rec = next(iter(next(iter(fam.values())).values()))
    spec = any_rec["summary"]["spec"]
    vr = spec["z_hi"] - spec["z_lo"]
    vs = spec["target_hi"] - spec["target_lo"]
    out = {"prefix": a.prefix, "tables": []}
    out["tables"].append(family_table(
        fam, a.ref, lambda d: d["res_target_age"].double().sum(1).numpy(),
        f"{a.prefix}: residence in {spec['target_lo']:g}-{spec['target_hi']:g} m over "
        f"{spec['hours']:g} h (s m3 kg-1)", n_boot=a.boot))  # fmt: skip
    n_age = any_rec["res_target_age"].shape[1]
    for lo, hi in ((0, 3), (3, 6), (6, 9), (9, n_age)):
        out["tables"].append(family_table(
            fam, a.ref, lambda d, lo=lo, hi=hi: d["res_target_age"][:, lo:hi].double().sum(1).numpy(),
            f"{a.prefix}: residence in the target layer, ages {lo}-{hi} h"))  # fmt: skip
    for j, (zl, zh) in enumerate(zip(any_rec["summary"]["z_edges"][:-1],
                                     any_rec["summary"]["z_edges"][1:], strict=True)):  # fmt: skip
        if zl >= 1000:
            break
        out["tables"].append(family_table(
            fam, a.ref, lambda d, j=j: d["res_layer"][:, j].double().numpy(),
            f"{a.prefix}: residence in layer {zl:g}-{zh:g} m", quiet=True))  # fmt: skip
    print(f"\n{a.prefix}: residence by layer, against the reference (paired)")
    print("| layer (m) | " + " | ".join(f"n={r['n']}" for r in out["tables"][-1]["rows"]) + " |")
    for t in out["tables"][5:]:
        print(f"| {t['label'].split('layer ')[1]} | " + " | ".join(
            (f"{100 * r['rel']:+.2f}±{100 * r['rel_se']:.2f}%" if "rel" in r else
             f"{r['mean']:.4g}") for r in t["rows"]) + " |")  # fmt: skip
    for h in sorted(any_rec["snap"]):
        out["tables"].append(family_table(
            fam, a.ref, lambda d, h=h: d["snap"][h].double().numpy() * vr,
            f"{a.prefix}: snapshot {h:g} h back, V_R·1{{z in S}}/ρ (m4 kg-1)"))  # fmt: skip
    if a.forward:
        print(f"\nbackward snapshot against the forward reference ({a.forward}_ts<hh>_n<count>)")
        print("| hours back | backward n | backward | forward n | forward | (B − F)/F |")
        print("|---|---|---|---|---|---|")
        t_r = spec["t_end_hour"] if spec["t_end_hour"] is not None else 12.0
        for h in sorted(any_rec["snap"]):
            ts = int(round(t_r - h))
            fwd = {}
            for f in sorted(a.records.glob(f"{a.forward}_ts{ts:02d}_n*_c*.json")):
                n = int(re.search(r"_n(\d+)_c", f.stem).group(1))
                p = a.particles / f"{f.stem}.pt"
                if p.exists():
                    fwd.setdefault(n, []).append(torch.load(p)["snap_end"].double().numpy() * vs)
            for n_b in sorted(fam):
                xb = stack(fam, n_b, lambda d, h=h: d["snap"][h].double().numpy() * vr,
                           sorted(fam[n_b]))  # fmt: skip
                mb, sb = mean_se(xb)
                for n_f, parts in sorted(fwd.items()):
                    xf = np.concatenate(parts)
                    mf, sf = mean_se(xf)
                    rel = mb / mf - 1
                    rse = (mb / mf) * math.sqrt((sb / mb) ** 2 + (sf / mf) ** 2)
                    print(f"| {h:g} | {n_b} | {mb:.4g} ± {sb:.2g} | {n_f} | {mf:.4g} ± {sf:.2g} "
                          f"(N={xf.size}) | {100 * rel:+.2f}% ± {100 * rse:.2f}% |")  # fmt: skip
                    out.setdefault("forward", []).append(
                        {"hours_back": h, "n_back": n_b, "back": [mb, sb], "n_fwd": n_f,
                         "fwd": [mf, sf], "N_fwd": int(xf.size), "rel": rel, "rel_se": rse})  # fmt: skip
        # Pooled over snapshot times, inverse-variance weights. The forward runs are
        # independent; the backward snapshots come from the same particles, whose
        # correlation between times is not included (the SE is a lower bound).
        pairs = sorted({(r["n_back"], r["n_fwd"]) for r in out.get("forward", [])})
        for nb, nf in pairs:
            rs = [r for r in out["forward"] if r["n_back"] == nb and r["n_fwd"] == nf]
            w = np.array([1 / r["rel_se"] ** 2 for r in rs])
            m = float(np.sum(w * np.array([r["rel"] for r in rs])) / w.sum())
            print(f"pooled over {len(rs)} snapshot times: backward {nb} against forward {nf}: "
                  f"{100 * m:+.2f}% ± {100 / math.sqrt(w.sum()):.2f}%")  # fmt: skip
            out.setdefault("forward_pooled", []).append(
                {"n_back": nb, "n_fwd": nf, "rel": m, "rel_se": 1 / math.sqrt(w.sum())}
            )
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
