"""The tables of the turbulence sub-step error study (tasks A5A-SUB and HALFKICK).

One file for every table of the study; the runs are made by ``runner.py`` beside it. The
mechanism, the evidence and the results are in ``docs/validation/substep-error.md``.

    PYTHONPATH=src python scripts/validation/substep/analysis.py <subcommand> ...

Records: the summary JSON of each run in RECORD_DIR (``outputs/agents/<task>/<item>/``) and,
for the column harness, its per-particle arrays (``<name>.pt``) in PARTICLE_DIR. Tables are
printed as Markdown to stdout; nothing is written unless a subcommand says so.

Subcommands
- ``analyse RECORD_DIR PARTICLE_DIR [--prefix night_b] [--ref 256] [--forward PREFIX]
  [--boot 200] [--json PATH]``: for a coupled family ``<prefix>_n<count>_c<chunk>``, the
  target-layer residence at each count against the reference count, paired by particle
  (total, by age band, by layer, by snapshot), and a GLS fit of the order p with a bootstrap
  over particles (seeded: ``default_rng(0)``; ``--boot 0`` gives a NaN bootstrap sd). With
  ``--forward`` the backward snapshots beside the forward reference
  ``<forward>_ts<hh>_n<count>_c<k>``, and their pooled ratio. ``--json`` writes every table.
- ``diagnose RECORD_DIR PARTICLE_DIR PREFIX COARSE FINE``: which particles carry the paired
  COARSE − FINE difference of the target residence (by the age first in the boundary layer,
  by the fraction of the residence in it, by age band).
- ``mechanism [--column fixed:<h>,<u*>,<H>] [--dt 60] [--counts 32 128]``: the derived
  well-mixed bias by layer (from σ_w and T_Lw of the scheme; no records read).
- ``nights-table RECORD_DIR [A5_RECORD_DIR] [--json PATH]``: the item-4 table, 32 and 64
  against 128 sub-steps per real night and site (A5's ``grading.paired_ratio``); writes the
  rows to ``--json`` (default ``RECORD_DIR/nights_table.json``, as the old script did).
  ERA5 h, u* and h/L at 06 UTC come from the hard-coded ``MET`` CSV
  (``outputs/agents/A5A-SUB/met/surface_series.csv`` of the main checkout).
- ``order-pool ITEM4_DIR [A5_RECORD_DIR]``: R = (e32 − e128)/(e64 − e128) per night and site,
  jackknife SE, implied p, pooled over the TAC rows with SE < 5.
- ``paired-hk PROD_32.json PROD_128.json HK_32.json HK_128.json``: production against the
  half kick on one real night, paired by member (jackknife SEs).
- ``steady-recip RECORD_DIR PREFIX [PREFIX ...]``: steady-column reciprocity, backward V_R·b
  against forward V_S·f per count, from the summary JSON only.
- ``switches RECORD_DIR PARTICLE_DIR [--json PATH]``: the item-2 attribution table, the
  sub-step error with one thing switched at a time, and each switch against production.
- ``wm RECORD_DIR PARTICLE_DIR PREFIX [--ref 128]``: the closed-column well-mixed check,
  weighted residence per metre by layer over the column mean (1 = well mixed), and the
  paired difference from the reference count.

HALFKICK's subcommands (19 Dec 2026):
- ``realmet RECORD_DIR TAG [TAG ...] [--counts 8 16 32 64] [--ref 128] [--json PATH]``: real
  meteorology, each count against the reference, member-paired (jackknife), the TAC 185 m minus
  10 m difference, wall times, and the tolerance each count would meet (max |e| + 2 SE).
- ``realmet-switch RECORD_DIR TAG SWITCH_TAG [--coarse 32] [--ref 128]``: a diagnostic
  switch's change to the coarse-vs-fine error, member-paired.
- ``interface RECORD_DIR [--counts 8 16 32]``: decision 0028's open interface harness,
  production against ``drift_displacement: half``, with the criterion stated before the runs.
- ``gate-values JSONL [JSONL ...]``: the near-surface and sigma-floor gate values by count,
  option and seed (``runner.py gate-values`` records), with the option's loop counts.
- ``transient RECORD_DIR PARTICLE_DIR CASE [--ref 256]``: the spread of a release (mean and
  sd of height, fraction below 40 m) at each snapshot age, each count against the reference,
  option off and on, paired by particle.
- ``recip-coupled RECORD_DIR PARTICLE_DIR [VARIANT ...]``: the steady reciprocity column with
  32 and 128 coupled, paired 32/128 − 1 per direction and variant (interface rule on, off).
- closed columns and reciprocity use ``wm``, ``analyse`` and ``steady-recip``.

Old commands (A5A-SUB, 18-19 Dec 2026, run from ``scripts/validation/substep/``) and their
replacements; arguments, defaults and output are unchanged:
- ``python analyse.py DIR PDIR --prefix night_b --ref 256 --forward night_f --boot 200
  --json X`` → ``python analysis.py analyse DIR PDIR --prefix night_b --ref 256 --forward
  night_f --boot 200 --json X`` (likewise ``--prefix steady_b --ref 128 --boot 0``);
- ``python diagnose.py DIR PDIR night_b 32 256`` → ``python analysis.py diagnose DIR PDIR
  night_b 32 256``;
- ``python mechanism.py --column fixed:376.6,0.515,-51.4`` → ``python analysis.py mechanism
  --column fixed:376.6,0.515,-51.4``;
- ``python nights_table.py DIR [A5_DIR]`` → ``python analysis.py nights-table DIR [A5_DIR]``
  (new optional ``--json PATH``; without it the JSON goes to ``DIR/nights_table.json`` as
  before);
- ``python order_pool.py DIR [A5_DIR]`` → ``python analysis.py order-pool DIR [A5_DIR]``;
- ``python paired_hk.py P32 P128 H32 H128`` → ``python analysis.py paired-hk P32 P128 H32
  H128``;
- ``python steady_recip.py DIR steady [steadyhk ...]`` → ``python analysis.py steady-recip DIR
  steady [steadyhk ...]``;
- ``python switches.py DIR PDIR [--json X]`` → ``python analysis.py switches DIR PDIR
  [--json X]``;
- ``python wm.py DIR PDIR PREFIX [--ref 128]`` → ``python analysis.py wm DIR PDIR PREFIX
  [--ref 128]``.
The column harness's names (``RunSpec``, ``column_of``, ...) come from ``runner.py`` (they
were in ``column.py``). To add a subcommand: write ``cmd_<name>(argv) -> int`` and add it to
``SUBCOMMANDS`` in ``main``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DT = 60.0


# ---------------------------------------------------------------------------
# column-harness records (shared)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# analyse (was analyse.py)
# ---------------------------------------------------------------------------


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


def cmd_analyse(argv: list[str]) -> int:
    """Tables of task A5a items 1-3 from the column harness's records.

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

    ap = argparse.ArgumentParser(prog="analysis.py analyse")
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("--prefix", default="night_b")
    ap.add_argument("--ref", type=int, default=256)
    ap.add_argument("--forward", default="")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples, main table")
    a = ap.parse_args(argv)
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


# ---------------------------------------------------------------------------
# diagnose (was diagnose.py)
# ---------------------------------------------------------------------------


def diagnose_table(
    title: str, groups: list[tuple[str, np.ndarray]], d: np.ndarray, total: float
) -> None:
    print(f"\n{title}")
    print("| group | particles | difference / fine total | SE |")
    print("|---|---|---|---|")
    n = d.size
    for name, m in groups:
        dm = np.where(m, d, 0.0)
        mean = dm.mean() / total
        se = dm.std(ddof=1) / math.sqrt(n) / total
        print(f"| {name} | {m.mean():.3f} | {100 * mean:+.2f}% | {100 * se:.2f}% |")
    print(f"| all | 1.000 | {100 * d.mean() / total:+.2f}% | "
          f"{100 * d.std(ddof=1) / math.sqrt(n) / total:.2f}% |")  # fmt: skip


def cmd_diagnose(argv: list[str]) -> int:
    """Which particles carry the difference between two sub-step counts (task A5a item 2).

    For a coupled family (``PREFIX_n<count>_c<chunk>``) the coarse and the fine run share each
    particle's Brownian path, so the per-particle difference of the target-layer residence can
    be attributed to groups of particles: by the age at which the particle (in the fine run) is
    first inside the boundary layer, by the fraction of its residence spent inside it, and by
    the age band in which the residence is counted. Each row gives the group's share of the
    particles, its paired difference relative to the fine run's total target residence, and the
    standard error (independent particles).
    """

    ap = argparse.ArgumentParser(prog="analysis.py diagnose")
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("coarse", type=int)
    ap.add_argument("fine", type=int)
    a = ap.parse_args(argv)
    fam = load_family(a.records, a.particles, a.prefix)
    chunks = sorted(set(fam[a.coarse]) & set(fam[a.fine]))

    def get(n, key):
        return stack(fam, n, key, chunks)

    xc = get(a.coarse, lambda d: d["res_target_age"].double().sum(1).numpy())
    xf = get(a.fine, lambda d: d["res_target_age"].double().sum(1).numpy())
    d = xc - xf
    total = xf.mean()
    fb = get(a.fine, lambda d: d["first_bl_age"].double().numpy())
    bl = get(a.fine, lambda d: d["res_bl"].double().numpy())
    ft = get(a.fine, lambda d: d["res_ft"].double().numpy())
    frac_bl = bl / (bl + ft)
    print(f"{a.prefix}: {a.coarse} against {a.fine} sub-steps, chunks {chunks}, "
          f"N = {d.size}; fine total {total:.5g}")  # fmt: skip
    edges = [0, 0.25, 0.5, 1, 2, 3, 6, 12.01]
    groups = [(f"first in BL at {lo:g}-{hi:g} h", (fb >= lo) & (fb < hi))
              for lo, hi in zip(edges[:-1], edges[1:], strict=True)]  # fmt: skip
    groups.append(("never in BL", np.isnan(fb)))
    diagnose_table("By the age at which the particle is first inside the boundary layer (fine run)",
                   groups, d, total)  # fmt: skip
    q = [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001]
    groups = [(f"BL fraction {lo:g}-{min(hi, 1):g}", (frac_bl >= lo) & (frac_bl < hi))
              for lo, hi in zip(q[:-1], q[1:], strict=True)]  # fmt: skip
    diagnose_table("By the fraction of the particle's residence inside the boundary layer (fine run)",
                   groups, d, total)  # fmt: skip
    ac = get(a.coarse, lambda d: d["res_target_age"].double().numpy())
    af = get(a.fine, lambda d: d["res_target_age"].double().numpy())
    print("\nBy age band of the counted residence (all particles)")
    print("| age (h) | fine | difference / fine band | SE | difference / fine total |")
    print("|---|---|---|---|---|")
    for j in range(ac.shape[1]):
        dj = ac[:, j] - af[:, j]
        mf = af[:, j].mean()
        if mf <= 0:
            continue
        print(f"| {j}-{j + 1} | {mf:.4g} | {100 * dj.mean() / mf:+.2f}% | "
              f"{100 * dj.std(ddof=1) / math.sqrt(dj.size) / mf:.2f}% | "
              f"{100 * dj.mean() / total:+.2f}% |")  # fmt: skip
    return 0


# ---------------------------------------------------------------------------
# mechanism (was mechanism.py)
# ---------------------------------------------------------------------------

EDGES = (0.0, 10.0, 20.0, 40.0, 80.0, 120.0, 160.0, 200.0, 300.0, 400.0, 600.0, 1000.0)


def profile(h: float, ustar: float, shf: float, t_s: float = 273.7, sp: float = 101325.0,
            lat: float = 52.5, n: int = 20001):  # fmt: skip
    from lpdm.turbulence import hanna as H

    z = torch.linspace(2.0, h, n, dtype=torch.float64)
    f = lambda v: torch.full_like(z, v)  # noqa: E731
    L = H.obukhov_length(f(ustar), f(shf), f(t_s), f(sp))
    ws = H.convective_velocity(f(h), f(shf), f(t_s), f(sp))
    out = H.in_bl_sigma_TL(z, f(h), f(ustar), ws, f(h) / L, f(lat))
    sw = out[2].clamp(min=H.SIGMA_MIN_M_S)
    tlw = out[5].clamp(min=30.0)
    return z.numpy(), (sw**2).numpy(), tlw.numpy(), float(h / L[0])


def bias(z, s2, tlw, dt_sub):
    g = np.gradient(np.log(s2), z) * dt_sub / (2.0 * tlw)
    lnp = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(z))])
    p = np.exp(lnp)
    return p / np.trapezoid(p, z) * (z[-1] - z[0])


def cmd_mechanism(argv: list[str]) -> int:
    """The derived sub-step bias of the well-mixed state in a closed column, by layer.

    The sub-step adds the drift kick Δ·D to w' and moves the particle with the new w', so the
    drift's displacement in one sub-step is D·Δ² where the exact one is D·Δ²/2. In the
    well-mixed state (E[1 + w'²/σ_w²] = 2) the excess acts as a mean velocity
    v_s = (Δ/2)·∂σ_w²/∂z. Zero net flux with K = σ_w²·T_Lw gives
    ∂ ln p/∂z = (Δ / 2T_Lw)·∂ ln σ_w²/∂z (the density part of the drift is left out). This
    prints the layer means of p/mean(p) over [0, h] for two sub-step lengths and their
    difference, in the layers of ``wm`` (the output still says "wm.py layers"), to set beside
    its measured paired column. σ_w and T_Lw are the scheme's own regime functions with the
    FLEXPART T_Lw floor (30 s). Derived, not measured.
    """

    ap = argparse.ArgumentParser(prog="analysis.py mechanism")
    ap.add_argument("--column", default="fixed:376.6,0.515,-51.4",
                    help="fixed:<h>,<u*>,<H W/m2 upward> (the 00 UTC TAC column by default)")  # fmt: skip
    ap.add_argument("--dt", type=float, default=60.0)
    ap.add_argument("--counts", type=int, nargs=2, default=(32, 128))
    a = ap.parse_args(argv)
    h, us, shf = (float(x) for x in a.column.split(":")[1].split(","))
    z, s2, tlw, hl = profile(h, us, shf)
    pc, pf = (bias(z, s2, tlw, a.dt / n) for n in a.counts)
    print(f"{a.column}: h/L = {hl:.3g}; derived well-mixed ratio by layer (wm.py layers)")
    print(f"| layer (m) | n={a.counts[0]} | n={a.counts[1]} | difference |")
    print("|---|---|---|---|")
    edges = [e for e in EDGES if e < h] + [h]
    rows = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:], strict=False)] + [(0.0, 40.0)]
    for lo, hi in rows:
        m = (z >= max(lo, z[0])) & (z <= hi)
        c, f = pc[m].mean(), pf[m].mean()
        lab = f"{lo:g}-{hi:g}" + (" (pooled)" if (lo, hi) == (0.0, 40.0) else "")
        print(f"| {lab} | {c:.4f} | {f:.4f} | {c - f:+.4f} |")
    return 0


# ---------------------------------------------------------------------------
# nights-table (was nights_table.py)
# ---------------------------------------------------------------------------

MET = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/A5A-SUB/met/surface_series.csv")
GRID = {"TAC185": "TAC", "TAC10": "TAC", "MHD10": "MHD", "TACn": "TAC"}


def met_at(night: str, site: str) -> dict:
    t = f"{night[:4]}-{night[4:6]}-{night[6:]}T06:00"
    for r in csv.DictReader(MET.open()):
        if r["time"] == t and r["site"] == GRID[site]:
            h, us, raw = float(r["blh"]), float(r["ustar"]), float(r["shf"])
            H = -raw / 3600.0
            L = -(max(us, 1e-3) ** 3) * 275 * 1.27 * 1005 / (0.4 * 9.80665 * H) if H else math.inf
            return {"blh": h, "ustar": us, "H": H, "hL": max(h, 50.0) / L}
    return {}


def per_site(rec: dict) -> dict[str, dict[str, np.ndarray]]:
    obs = rec["observables"]
    out = defaultdict(lambda: {"sfc": [], "conc": []})
    for i, name in enumerate(obs["names"]):
        site = name.rsplit("_", 1)[0]
        out[site]["sfc"].append(obs["layers_s_m3_kg"][i][0])
        out[site]["conc"].append(obs["conc_mol_mol"][i])
    return {s: {k: np.asarray(v) for k, v in d.items()} for s, d in out.items()}


def cmd_nights_table(argv: list[str]) -> int:
    """The item-4 frequency table: 32 and 64 against 128 sub-steps on each night and site.

    Reads the real-night records (``realmet_L40_dt060_n<count>_..._night<YYYYMMDD>.json``)
    (and ``..._night<YYYYMMDD>hk.json``, the half-kick diagnostic, listed as its own night)
    and prints, per night and site, the 0-40 m footprint and the concentration-like number at
    128 sub-steps and the relative differences at 32 and 64, with A5's estimator
    (``grading.paired_ratio``: matched members, SE of mean(a − R·b)/mean(b); 16 members, the
    counts do not share a noise stream) and the 95% interval from Student's t with n − 1 dof.
    ERA5's h, u* and h/L at 06 UTC at the site's grid point come from
    ``outputs/agents/A5A-SUB/met/surface_series.csv``. A5's own 17 Jan TACn record is added
    when ``A5_RECORD_DIR`` is given. The rows go to ``--json`` (default
    ``RECORD_DIR/nights_table.json``).
    """

    from scipy import stats

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
    from grading import paired_ratio

    ap = argparse.ArgumentParser(prog="analysis.py nights-table")
    ap.add_argument("records", type=Path)
    ap.add_argument("a5_records", type=Path, nargs="?", default=None)
    ap.add_argument("--json", type=Path, default=None, help="default RECORDS/nights_table.json")
    a = ap.parse_args(argv)
    rec_dir, json_out = a.records, a.json  # (``a`` is reused below for a record's sites)
    runs: dict[str, dict[int, dict]] = defaultdict(dict)
    pat = re.compile(r"_n(\d+)_.*_night(\d{8}(?:hk)?)\.json$")  # hk: the half-kick diagnostic
    for f in sorted(rec_dir.glob("realmet_*_night*.json")):
        m = pat.search(f.name)
        if m:
            runs[m.group(2)][int(m.group(1))] = json.loads(f.read_text())
    if a.a5_records is not None:
        a5 = a.a5_records
        for n in (32, 64, 128):
            f = a5 / f"realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s42.json"
            if f.exists():
                r = json.loads(f.read_text())
                r["observables"]["names"] = [
                    nm if nm.startswith("TACn") else "skip_" + nm
                    for nm in r["observables"]["names"]
                ]
                runs["20240117(A5)"][n] = r
    print(
        "| night | site | ERA5 h 06 UTC (m) | u* | h/L | inlet vs h | 0-40 m at 128 | 32 vs 128 "
        "| 95% (t15) | 64 vs 128 | 95% (t15) | conc 32 vs 128 | wall 32/64/128 (s) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for night in sorted(runs):
        r = runs[night]
        if 128 not in r:
            continue
        ref = per_site(r[128])
        for site in sorted(ref):
            if site.startswith("skip"):
                continue
            z = 185.0 if site in ("TAC185", "TACn") else 10.0
            met = met_at(night[:8], site)
            rel = {}
            for n in (32, 64):
                if n in r:
                    a = per_site(r[n])[site]
                    rel[n] = paired_ratio(a["sfc"], ref[site]["sfc"])
                    rel[f"c{n}"] = paired_ratio(a["conc"], ref[site]["conc"])
            t = stats.t.ppf(0.975, ref[site]["sfc"].size - 1)

            def fmt(d, t=t):
                return (f"{100 * d['rel']:+.2f}% ± {100 * d['se']:.2f}%",
                        f"{100 * (d['rel'] - t * d['se']):+.2f} to {100 * (d['rel'] + t * d['se']):+.2f}")  # fmt: skip

            c32 = fmt(rel[32]) if 32 in rel else ("—", "—")
            c64 = fmt(rel[64]) if 64 in rel else ("—", "—")
            cc = fmt(rel["c32"])[0] if "c32" in rel else "—"
            walls = "/".join(
                f"{r[n]['wall_seconds']:.0f}" if n in r else "—" for n in (32, 64, 128)
            )
            where = ("above" if z > met.get("blh", 0) else "inside") if met else "?"
            print(f"| {night} | {site} | {met.get('blh', float('nan')):.0f} | "
                  f"{met.get('ustar', float('nan')):.3f} | {met.get('hL', float('nan')):.2f} | "
                  f"{where} | {ref[site]['sfc'].mean():.4g} | {c32[0]} | {c32[1]} | {c64[0]} | "
                  f"{c64[1]} | {cc} | {walls} |")  # fmt: skip
            rows.append({"night": night, "site": site, "met": met,
                         **{str(k): v for k, v in rel.items()}})  # fmt: skip
    (json_out or rec_dir / "nights_table.json").write_text(json.dumps(rows, indent=1))
    return 0


# ---------------------------------------------------------------------------
# order-pool (was order_pool.py)
# ---------------------------------------------------------------------------


def sites(rec, keep=None):
    o = rec["observables"]
    out: dict[str, list] = {}
    for i, nm in enumerate(o["names"]):
        s = nm.rsplit("_", 1)[0]
        if keep is None or s.startswith(keep):
            out.setdefault(s, []).append(o["layers_s_m3_kg"][i][0])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def cmd_order_pool(argv: list[str]) -> int:
    """Order on real meteorology from the item-4 records: R = (e32 − e128)/(e64 − e128) per site.

    ``order-pool ITEM4_DIR [A5_RECORD_DIR]``. e_n is the 0-40 m footprint at n sub-steps. For
    an error c·Δ^p, R = (4^p − 1)/(2^p − 1) = 2^p + 1, so p = log2(R − 1). Jackknife SE over
    the 16 members per site; inverse-variance pooled over the TAC rows whose jackknife SE is
    below 5 (this leaves out only 25 Jan 185 m, SE 28). Single rows are printed too; they
    cannot fix p on their own.
    """

    d = Path(argv[0])
    nights: dict[str, dict[int, dict]] = {}
    for f in d.glob("realmet_*_night????????.json"):
        m = re.search(r"_n(\d+)_.*_night(\d{8})\.json$", f.name)
        nights.setdefault(m.group(2), {})[int(m.group(1))] = sites(json.loads(f.read_text()))
    if len(argv) > 1:
        a5 = {}
        for n in (32, 64, 128):
            f = Path(argv[1]) / f"realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s42.json"
            a5[n] = sites(json.loads(f.read_text()), keep="TACn")
        nights["20240117(A5)"] = a5
    rows = []
    print("| night | site | R = (e32 − e128)/(e64 − e128) | implied p |")
    print("|---|---|---|---|")
    for night in sorted(nights):
        r = nights[night]
        if not all(n in r for n in (32, 64, 128)):
            continue
        for s in sorted(r[128]):
            k = r[128][s].size

            def ratio(sel, r=r, s=s):
                m = {n: r[n][s][sel].mean() for n in (32, 64, 128)}
                return (m[32] - m[128]) / (m[64] - m[128])

            full = ratio(np.ones(k, bool))
            jk = np.array([ratio(np.arange(k) != i) for i in range(k)])
            se = math.sqrt((k - 1) / k * ((jk - jk.mean()) ** 2).sum())
            p = math.log2(full - 1) if full > 1 else float("nan")
            print(f"| {night} | {s} | {full:.2f} ± {se:.2f} | {p:.2f} |")
            if s.startswith("TAC") and se < 5:
                rows.append((full, se))
    w = np.array([1 / s**2 for _, s in rows])
    m = float((w * np.array([r for r, _ in rows])).sum() / w.sum())
    se = 1 / math.sqrt(w.sum())
    p, lo, hi = (math.log2(x - 1) for x in (m, m - se, m + se))
    print(
        f"pooled over {len(rows)} TAC rows: R = {m:.2f} ± {se:.2f}; p = {p:.2f} ({lo:.2f}-{hi:.2f})"
    )
    return 0


# ---------------------------------------------------------------------------
# paired-hk (was paired_hk.py)
# ---------------------------------------------------------------------------


def load_realmet(p):
    with open(p) as fh:
        r = json.load(fh)
    o = r["observables"]
    out: dict[str, list] = {}
    for i, nm in enumerate(o["names"]):
        out.setdefault(nm.rsplit("_", 1)[0], []).append(o["layers_s_m3_kg"][i][0])
    return r, {k: np.asarray(v, dtype=float) for k, v in out.items()}


def cmd_paired_hk(argv: list[str]) -> int:
    """Production against half kick on a real night, paired by member.

    ``paired-hk PROD_32.json PROD_128.json HK_32.json HK_128.json``. The four real-night
    records share the seed, members and batch layout, so member i of every run starts from the
    same release positions. Per site (0-40 m footprint): the 32-vs-128 error of each scheme,
    their difference (production − half kick), the share of production's error the half kick
    removes, and half kick at 128 against production at 128. SEs by the jackknife over the
    members (Student's t with n − 1 dof for intervals). Checks that the records' settings
    agree before pairing.
    """

    recs = [load_realmet(p) for p in argv[0:4]]
    keys = ("hours", "dt_seconds", "seed", "members", "n_particles")
    sett = [{k: r[0].get("settings", {}).get(k) for k in keys} for r in recs]
    names = [r[0]["observables"]["names"] for r in recs]
    if any(s != sett[0] for s in sett) or any(n != names[0] for n in names):
        print("settings or member names differ:", sett)
        return 1
    print(f"settings {sett[0]}; members per site {len(next(iter(recs[0][1].values())))}")
    (_, p32), (_, p128), (_, h32), (_, h128) = recs
    print("| site | production 32 vs 128 | half kick 32 vs 128 | production − half kick | "
          "share removed | half kick 128 / production 128 − 1 |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    for s in sorted(p128):
        n = p128[s].size

        def stat(sel, s=s):
            ep = p32[s][sel].mean() / p128[s][sel].mean() - 1
            eh = h32[s][sel].mean() / h128[s][sel].mean() - 1
            return np.array(
                [ep, eh, ep - eh, (ep - eh) / ep, h128[s][sel].mean() / p128[s][sel].mean() - 1]
            )

        full = stat(np.ones(n, bool))
        jk = np.array([stat(np.arange(n) != i) for i in range(n)])
        se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
        c = [f"{100 * full[i]:+.2f}% ± {100 * se[i]:.2f}%" for i in (0, 1, 2)]
        print(f"| {s} | {c[0]} | {c[1]} | {c[2]} | {100 * full[3]:.0f}% ± {100 * se[3]:.0f}% | "
              f"{100 * full[4]:+.2f}% ± {100 * se[4]:.2f}% |")  # fmt: skip
    return 0


# ---------------------------------------------------------------------------
# steady-recip (was steady_recip.py)
# ---------------------------------------------------------------------------


def cmd_steady_recip(argv: list[str]) -> int:
    """Steady-column reciprocity: backward V_R·(residence in S) against forward V_S·(residence in R).

    ``steady-recip RECORD_DIR PREFIX [PREFIX ...]``. For each ``PREFIX`` (e.g. ``steady``,
    ``steadyhk``) it pools the chunks of ``<PREFIX>_b_n<count>_c<k>.json`` (backward from the
    receptor row R, residence in the source layer S over the run) and
    ``<PREFIX>_f_n<count>_c<k>.json`` (forward from S, residence in R), and prints V_R·b, V_S·f
    and their ratio per count; in a steady column the theorem makes the ratio 1. Chunks are
    independent; SEs from each record's own particle SE.
    """

    rec = Path(argv[0])
    for prefix in argv[1:]:
        got = {"b": defaultdict(list), "f": defaultdict(list)}
        for f in sorted(rec.glob(f"{prefix}_[bf]_n*_c*.json")):
            m = re.match(rf"{prefix}_([bf])_n(\d+)_c\d+$", f.stem)
            if not m:
                continue
            d = json.loads(f.read_text())
            s = d["spec"]
            vol = s["z_hi"] - s["z_lo"]  # the release layer's depth (per unit area)
            got[m.group(1)][int(m.group(2))].append(
                (d["res_target"][0] * vol, d["res_target"][1] * vol)
            )
        print(f"{prefix}: | count | backward V_R·b (chunks) | forward V_S·f (chunks) | B/F |")
        for n in sorted(set(got["b"]) | set(got["f"])):
            out = []
            for k in ("b", "f"):
                xs = got[k].get(n, [])
                if xs:
                    m = sum(x[0] for x in xs) / len(xs)
                    se = math.sqrt(sum(x[1] ** 2 for x in xs)) / len(xs)
                    out.append((m, se, len(xs)))
                else:
                    out.append(None)
            cells = [f"{o[0]:.0f} ± {o[1]:.0f} ({o[2]})" if o else "—" for o in out]
            ratio = "—"
            if all(out):
                r = out[0][0] / out[1][0]
                rse = r * math.hypot(out[0][1] / out[0][0], out[1][1] / out[1][0])
                ratio = f"{r:.3f} ± {rse:.3f}"
            print(f"| {n} | {cells[0]} | {cells[1]} | {ratio} |")
    return 0


# ---------------------------------------------------------------------------
# switches (was switches.py)
# ---------------------------------------------------------------------------

PAIRED_WITH_PRODUCTION = {"sw_free_interface", "sw_lid_interface", "sw_fd_drift_gradient",
                          "sw_no_density_drift", "sw_no_clip", "sw_basal_zero_gradient",
                          "sw_zubl10"}  # fmt: skip


def resid(d: dict) -> np.ndarray:
    return d["res_target_age"].double().sum(1).numpy()


def cmd_switches(argv: list[str]) -> int:
    """The item-2 attribution table: the sub-step error with one thing switched at a time.

    For each family ``<tag>_n<count>_c<chunk>`` (seed 3, noise coupled within the family) it
    prints the target-layer (0-40 m) residence at each count, the coarse count's paired
    difference from the fine one (the sub-step error at that switch), and, for switches that
    keep production's random draws (same seed, start and count), the paired difference of the
    switch from production at each count. Standard errors from per-particle differences, chunks
    pooled; N particles per count.
    """

    ap = argparse.ArgumentParser(prog="analysis.py switches")
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    tags = sorted({re.sub(r"_n\d+_c\d+$", "", f.stem) for f in a.records.glob("*_n*_c*.json")})
    fams = {t: load_family(a.records, a.particles, t) for t in tags}
    prod = fams.get("sw_production", {})
    rows = []
    print("| case | counts (sub-step s) | N | 0-40 m at fine | coarse vs fine, paired | r | "
          "switch vs production at coarse | at fine |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for t, fam in fams.items():
        counts = sorted(fam)
        coarse, fine = counts[0], counts[-1]  # one count so far: vs production only
        chunks = sorted(set(fam[coarse]) & set(fam[fine]))
        spec = fam[fine][chunks[0]]["summary"]["spec"]
        dt = spec["dt"]
        xc, xf = stack(fam, coarse, resid, chunks), stack(fam, fine, resid, chunks)
        d = xc - xf
        if coarse == fine:
            rel = se = r = float("nan")
        else:
            rel, se = d.mean() / xf.mean(), d.std(ddof=1) / math.sqrt(d.size) / xf.mean()
            r = float(np.corrcoef(xc, xf)[0, 1])
        vs = ["—", "—"]
        out = {"case": t, "coarse": coarse, "fine": fine, "dt": dt, "N": int(d.size),
               "fine_mean": float(xf.mean()), "fine_se": float(xf.std(ddof=1) / math.sqrt(xf.size)),
               "rel": float(rel), "se": float(se), "r": r}  # fmt: skip
        if t in PAIRED_WITH_PRODUCTION and prod:
            for i, n in enumerate((coarse, fine)):
                ch = sorted(set(fam[n]) & set(prod.get(n, {})))
                if not ch:
                    continue
                xs, xp = stack(fam, n, resid, ch), stack(prod, n, resid, ch)
                dd = xs - xp
                vs[i] = (f"{100 * dd.mean() / xp.mean():+.2f}% ± "
                         f"{100 * dd.std(ddof=1) / math.sqrt(dd.size) / xp.mean():.2f}%")  # fmt: skip
                out[f"vs_prod_n{n}"] = [float(dd.mean() / xp.mean()),
                                        float(dd.std(ddof=1) / math.sqrt(dd.size) / xp.mean())]  # fmt: skip
        rows.append(out)
        print(f"| {t} | {coarse} ({dt / coarse:.4g}) vs {fine} ({dt / fine:.4g}) | {d.size} | "
              f"{xf.mean():.5g} ± {xf.std(ddof=1) / math.sqrt(xf.size):.2g} | "
              f"{100 * rel:+.2f}% ± {100 * se:.2f}% | {r:+.2f} | {vs[0]} | {vs[1]} |")  # fmt: skip
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    return 0


# ---------------------------------------------------------------------------
# wm (was wm.py)
# ---------------------------------------------------------------------------


def start_weights(spec: dict) -> np.ndarray:
    from runner import R_D, RunSpec, _thermo, column_of, levels

    seed = 1000 * spec["seed"] + spec["chunk"]
    gen = torch.Generator().manual_seed(10_000 + seed)
    z0 = spec["z_lo"] + (spec["z_hi"] - spec["z_lo"]) * torch.rand(
        spec["n_particles"], generator=gen
    )
    col = column_of(RunSpec(**spec))
    lev = levels()
    t_k, p_hpa = _thermo(lev, col.n_bv)
    rho = p_hpa * 100.0 / (R_D * t_k)
    r0 = np.interp(z0.numpy().astype(np.float64), lev, rho)
    return r0 / r0.mean()


def _wm_ratio(fam: dict, n: int, chunks: list[int], inside, thick, h: float) -> np.ndarray:
    """Per-particle contributions to each layer's weighted residence per metre over the column
    mean (``cmd_wm``), chunks concatenated: [N, layers inside the column]."""

    parts = []
    for c in chunks:
        d = fam[n][c]
        w = start_weights(d["summary"]["spec"])
        parts.append(d["res_layer"].double().numpy()[:, inside] * w[:, None])
    r = np.concatenate(parts)  # [N, layers]
    col_mean = r.sum(1).mean() / h
    return r / thick[inside] / col_mean


def cmd_wm_indep(argv: list[str]) -> int:
    """SUBCOUNT: the closed columns with each count's OWN noise and seed (``runner.py specs
    wm_indep``): per count, every chunk it has, the weighted residence per metre over the column
    mean by layer (as ``wm``; 1 = well mixed) and the unpaired difference from the reference
    count (independent samples, SEs in quadrature). Rows: 0-10 m, 0-40 m pooled and the layer
    just below h.

    ``wm-indep RECORD_DIR PARTICLE_DIR PREFIX [--ref 128]``"""

    ap = argparse.ArgumentParser(prog="analysis.py wm-indep")
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("--ref", type=int, default=128)
    a = ap.parse_args(argv)
    fam = load_family(a.records, a.particles, a.prefix)
    counts = sorted(fam)
    n0 = counts[0]
    c0 = sorted(fam[n0])[0]
    h = fam[n0][c0]["summary"]["spec"]["z_hi"]
    edges = np.array(fam[n0][c0]["summary"]["z_edges"])
    top = np.minimum(edges[1:], h)
    thick = np.clip(top - edges[:-1], 0.0, None)
    inside = thick > 0
    th = thick[inside]
    lo = edges[:-1][inside]
    rows = {"0-10": [0], "0-40": [j for j, t in enumerate(top[inside]) if t <= 40.0],
            f"{lo[-1]:g}-{h:g} (top)": [len(th) - 1]}  # fmt: skip
    vals = {}
    for n in counts:
        r = _wm_ratio(fam, n, sorted(fam[n]), inside, thick, h)
        vals[n] = {}
        for name, idx in rows.items():
            x = (r[:, idx] * th[idx]).sum(1) / th[idx].sum()
            vals[n][name] = (float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size)), x.size)
    print(f"{a.prefix}: h = {h:g} m; each count its own seed and noise; weighted residence per "
          "metre over the column mean (1 = well mixed); difference from the reference unpaired")  # fmt: skip
    print("| layer (m) | n | particles | value ± SE | − 1 | − n=" + str(a.ref) + " |")
    print("|---|---|---|---|---|---|")
    for name in rows:
        for n in counts:
            v, se, N = vals[n][name]
            vr, ser, _ = vals[a.ref][name]
            d = "—" if n == a.ref else f"{v - vr:+.4f} ± {math.hypot(se, ser):.4f}"
            print(f"| {name} | {n} | {N} | {v:.4f} ± {se:.4f} | {v - 1:+.4f} | {d} |")
    return 0


def cmd_wm(argv: list[str]) -> int:
    """Closed-column well-mixed check (task A5a item 2b): residence per metre by layer.

    The runs start uniform in height in [0, h] under a lid at h. Each particle is weighted by
    ρ(z0) / mean ρ (its start height regenerated from the run's seed), so the weighted start is
    the well-mixed state (density ∝ ρ), which a well-mixed-consistent scheme keeps for all time.
    In that state the expected residence dt/ρ per metre is the same in every layer, so each
    layer's weighted residence per metre over the column's is 1 for an exact scheme: the table
    gives that ratio at each count (weighted particle means; SE over particles) and the paired
    difference of the ratio from the reference count (coupled noise; chunks pooled).
    """

    ap = argparse.ArgumentParser(prog="analysis.py wm")
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("--ref", type=int, default=128)
    a = ap.parse_args(argv)
    fam = load_family(a.records, a.particles, a.prefix)
    counts = sorted(fam)
    chunks = sorted(set.intersection(*(set(fam[n]) for n in counts)))
    spec0 = fam[counts[0]][chunks[0]]["summary"]["spec"]
    h = spec0["z_hi"]
    edges = np.array(fam[counts[0]][chunks[0]]["summary"]["z_edges"])
    top = np.minimum(edges[1:], h)
    thick = np.clip(top - edges[:-1], 0.0, None)
    inside = thick > 0
    ratio = {n: _wm_ratio(fam, n, chunks, inside, thick, h) for n in counts}
    labels = [f"{edges[j]:g}-{top[j]:g}" for j in np.flatnonzero(inside)]
    lay = {"0-40": [j for j, s in enumerate(labels) if float(s.split("-")[1]) <= 40.0]}
    print(f"{a.prefix}: h = {h:g} m, chunks {chunks}, N = {ratio[counts[0]].shape[0]}; "
          "weighted residence per metre over the column mean (1 = well mixed)")  # fmt: skip
    print("| layer (m) | " + " | ".join(f"n={n}" for n in counts) + " | "
          + " | ".join(f"n={n} − n={a.ref} (paired)" for n in counts if n != a.ref) + " |")  # fmt: skip
    print("|---" * (1 + 2 * len(counts) - 1) + "|")

    def row(name, cols_idx, thick_w):
        cells = []
        for n in counts:
            x = (ratio[n][:, cols_idx] * thick_w).sum(1) / thick_w.sum()
            cells.append(f"{x.mean():.4f} ± {x.std(ddof=1) / math.sqrt(x.size):.4f}")
        xr = (ratio[a.ref][:, cols_idx] * thick_w).sum(1) / thick_w.sum()
        for n in counts:
            if n == a.ref:
                continue
            x = (ratio[n][:, cols_idx] * thick_w).sum(1) / thick_w.sum()
            d = x - xr
            cells.append(f"{d.mean():+.4f} ± {d.std(ddof=1) / math.sqrt(d.size):.4f}")
        print(f"| {name} | " + " | ".join(cells) + " |")

    th = thick[inside]
    for j, s in enumerate(labels):
        row(s, [j], th[[j]])
    row("0-40 (pooled)", lay["0-40"], th[lay["0-40"]])
    return 0


# ---------------------------------------------------------------------------
# HALFKICK (19 Dec 2026)
# ---------------------------------------------------------------------------


class _RealmetName:
    """``realmet_L40_dt060_n<count>_p20000x16_h12_cuda_s<seed>_<tag>.json``; the seed is 42 unless
    the tag ends in ``_s<seed>`` (``runner.py gpu --seed``)."""

    @staticmethod
    def format(n: int, tag: str) -> str:
        m = re.search(r"_s(\d+)$", tag)
        seed = m.group(1) if m else "42"
        return f"realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s{seed}_{tag}.json"


REALMET_NAME = _RealmetName()


def jackknife(fn, n: int) -> tuple[float, float]:
    """Value of ``fn(all members)`` and its jackknife SE over the ``n`` members."""

    full = fn(np.ones(n, dtype=bool))
    loo = []
    for i in range(n):
        sel = np.ones(n, dtype=bool)
        sel[i] = False
        loo.append(fn(sel))
    loo = np.asarray(loo)
    return float(full), float(math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))


def realmet_case(rec_dir: Path, tag: str, counts: list[int], ref: int) -> dict | None:
    """Per site, e(n) = mean F(n) / mean F(ref) − 1 (0-40 m footprint) paired by member, and
    e_TAC185 − e_TAC10; wall seconds per run."""

    p_ref = rec_dir / REALMET_NAME.format(n=ref, tag=tag)
    if not p_ref.exists():
        return None
    r_ref, f_ref = load_realmet(p_ref)
    out = {"tag": tag, "wall": {ref: r_ref.get("wall_seconds")}, "sites": defaultdict(dict),
           "diff": {}}  # fmt: skip
    for n in counts:
        p = rec_dir / REALMET_NAME.format(n=n, tag=tag)
        if not p.exists():
            continue
        r, f = load_realmet(p)
        if r["observables"]["names"] != r_ref["observables"]["names"]:
            raise SystemExit(f"{p}: members differ from the reference")
        out["wall"][n] = r.get("wall_seconds")
        for s in sorted(f_ref):
            m = f_ref[s].size
            out["sites"][s][n] = jackknife(
                lambda sel, s=s, f=f: f[s][sel].mean() / f_ref[s][sel].mean() - 1, m
            )
        if "TAC185" in f and "TAC10" in f:
            m = f_ref["TAC185"].size
            out["diff"][n] = jackknife(
                lambda sel, f=f: (
                    (f["TAC185"][sel].mean() / f_ref["TAC185"][sel].mean())
                    - (f["TAC10"][sel].mean() / f_ref["TAC10"][sel].mean())
                ),
                m,
            )
    return out


def pct(v: tuple[float, float]) -> str:
    return f"{100 * v[0]:+.2f}% ± {100 * v[1]:.2f}%"


def cmd_realmet(argv: list[str]) -> int:
    """HALFKICK item 4: real meteorology, each count against a fine reference, paired by member.

    ``realmet RECORD_DIR TAG [TAG ...] [--counts 8 16 32 64] [--ref 128] [--json PATH]``. TAG
    is the run's tag (``night20240117hk``, ``day20240127h12hk``). Per case and site: the 0-40 m
    footprint at each count against the reference, member-paired, jackknife SE over the 16
    members; the TAC 185 m minus TAC 10 m difference (same members); the wall time of each run
    (the counts of one hold ran together on the GPU, so walls are not isolated timings). Then,
    per count, the tolerance each count would meet: the largest |e| + 2 SE over the cases (all
    sites, and TAC only), and the inverse-variance pooled e per site over the cases."""

    ap = argparse.ArgumentParser(prog="analysis.py realmet")
    ap.add_argument("rec_dir", type=Path)
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--counts", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--ref", type=int, default=128)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    cases = [c for t in a.tags if (c := realmet_case(a.rec_dir, t, a.counts, a.ref))]
    head = " | ".join(f"{n} vs {a.ref}" for n in a.counts)
    print(f"| case | site | {head} |")
    print("|---|---|" + "---|" * len(a.counts))
    for c in cases:
        for s, d in c["sites"].items():
            cells = " | ".join(pct(d[n]) if n in d else "—" for n in a.counts)
            print(f"| {c['tag']} | {s} | {cells} |")
        if c["diff"]:
            cells = " | ".join(pct(c["diff"][n]) if n in c["diff"] else "—" for n in a.counts)
            print(f"| {c['tag']} | TAC185 − TAC10 | {cells} |")
    print()
    print("| case | " + " | ".join(f"wall n={n} (s)" for n in [*a.counts, a.ref]) + " |")
    print("|---|" + "---|" * (len(a.counts) + 1))
    for c in cases:
        w = c["wall"]
        cells = " | ".join(f"{w[n]:.0f}" if w.get(n) else "—" for n in [*a.counts, a.ref])
        print(f"| {c['tag']} | {cells} |")
    print()
    print("| count | max |e| + 2 SE, all sites | max |e| + 2 SE, TAC | pooled e per site |")
    print("|---|---|---|---|")
    summary = {}
    for n in a.counts:
        allv = [(s, d[n]) for c in cases for s, d in c["sites"].items() if n in d]
        if not allv:
            continue
        b_all = max(abs(v[0]) + 2 * v[1] for _, v in allv)
        tac = [v for s, v in allv if s.startswith("TAC")]
        b_tac = max(abs(v[0]) + 2 * v[1] for v in tac) if tac else float("nan")
        pooled = {}
        for s in sorted({s for s, _ in allv}):
            vs = [v for ss, v in allv if ss == s and v[1] > 0]
            w = np.array([1 / v[1] ** 2 for v in vs])
            e = np.array([v[0] for v in vs])
            pooled[s] = (float((w * e).sum() / w.sum()), float(1 / math.sqrt(w.sum())))
        summary[n] = {"bound_all": b_all, "bound_tac": b_tac, "pooled": pooled}
        cells = "; ".join(f"{s} {pct(v)}" for s, v in pooled.items())
        print(f"| {n} | {100 * b_all:.2f}% | {100 * b_tac:.2f}% | {cells} |")
    diffs = [c["diff"][n] for c in cases for n in [32] if n in c["diff"]]
    if diffs:
        w = np.array([1 / v[1] ** 2 for v in diffs])
        e = np.array([v[0] for v in diffs])
        pe, pse = float((w * e).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
        print(f"\nTAC185 − TAC10 at 32, pooled over {len(diffs)} cases: {pct((pe, pse))}")
    if a.json:
        a.json.write_text(json.dumps({"cases": [dict(c, sites=dict(c["sites"])) for c in cases],
                                      "summary": summary}, indent=1, default=str))  # fmt: skip
    return 0


def cmd_realmet_switch(argv: list[str]) -> int:
    """HALFKICK item 3: a diagnostic switch's effect on the coarse-vs-fine error, paired by member.

    ``realmet-switch RECORD_DIR TAG SWITCH_TAG [--coarse 32] [--ref 128]``: e = F(coarse) /
    F(ref) − 1 per site for TAG and for SWITCH_TAG (same seed and members), and the change
    e_switch − e (jackknife over members)."""

    ap = argparse.ArgumentParser(prog="analysis.py realmet-switch")
    ap.add_argument("rec_dir", type=Path)
    ap.add_argument("tag")
    ap.add_argument("switch_tag")
    ap.add_argument("--coarse", type=int, default=32)
    ap.add_argument("--ref", type=int, default=128)
    a = ap.parse_args(argv)
    f = {}
    for t in (a.tag, a.switch_tag):
        for n in (a.coarse, a.ref):
            r, f[t, n] = load_realmet(a.rec_dir / REALMET_NAME.format(n=n, tag=t))
    print(f"| site | {a.tag} {a.coarse} vs {a.ref} | {a.switch_tag} | change | "
          f"switch / base at {a.ref} − 1 |")  # fmt: skip
    print("|---|---|---|---|---|")
    for s in sorted(f[a.tag, a.ref]):
        m = f[a.tag, a.ref][s].size

        def e(t, sel, s=s):
            return f[t, a.coarse][s][sel].mean() / f[t, a.ref][s][sel].mean() - 1

        base = jackknife(lambda sel: e(a.tag, sel), m)
        sw = jackknife(lambda sel: e(a.switch_tag, sel), m)
        ch = jackknife(lambda sel: e(a.switch_tag, sel) - e(a.tag, sel), m)
        lvl = jackknife(
            lambda sel, s=s: (
                f[a.switch_tag, a.ref][s][sel].mean() / f[a.tag, a.ref][s][sel].mean() - 1
            ),
            m,
        )
        print(f"| {s} | {pct(base)} | {pct(sw)} | {pct(ch)} | {pct(lvl)} |")
    return 0


def cmd_gate_values(argv: list[str]) -> int:
    """HALFKICK item 2: the values the near-surface and sigma-floor gates assert on.

    ``gate-values JSONL [JSONL ...]`` (``runner.py gate-values`` records): per gate, regime,
    count and option, each seed's value, the seed mean ± SE, and the tolerance or band; the
    number of sub-step loops run with the option (must be > 0 exactly when the option is on)."""

    rows = defaultdict(list)
    for p in argv:
        for r in map(json.loads, Path(p).read_text().splitlines()):
            rows[r["gate"], r["regime"], r["n_sub"], r["option"]].append(r)
    print(
        "| gate | regime | n | option | value(s) per seed | mean ± SE | limit | loops with option |"
    )
    print("|---|---|---|---|---|---|---|---|")
    bad = 0
    for k in sorted(rows, key=lambda k: (k[0], k[1], -k[2], k[3])):
        rs = sorted(rows[k], key=lambda r: r["seed"])
        if k[0] == "near_surface":
            keys, limit = ("lowest_5pc", "lowest_40m"), f"|x − 1| < {rs[0]['tolerance']}"
        else:
            keys, limit = ("ratio",), f"{rs[0]['band'][0]}–{rs[0]['band'][1]}"
        vals = " ; ".join("/".join(f"{r[q]:.3f}" for q in keys) for r in rs)
        ms = []
        for q in keys:
            x = np.array([r[q] for r in rs])
            se = x.std(ddof=1) / math.sqrt(x.size) if x.size > 1 else float("nan")
            ms.append(f"{x.mean():.3f} ± {se:.3f}")
        loops = [r["loops_with_option"] for r in rs]
        if (k[3] == "on") != all(v > 0 for v in loops) or (k[3] == "off" and any(loops)):
            bad += 1
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {vals} | {' / '.join(ms)} | {limit} | "
              f"{min(loops)}–{max(loops)} |")  # fmt: skip
    print(f"\nrows whose option count disagrees with the option: {bad}")
    return 0


def block_jackknife(fn, n: int, blocks: int = 50) -> tuple[float, float]:
    """``fn(index array)`` on all particles and its delete-a-block jackknife SE."""

    idx = np.arange(n)
    full = fn(idx)
    parts = np.array_split(idx, blocks)
    loo = np.array([fn(np.concatenate([p for j, p in enumerate(parts) if j != i]))
                    for i in range(blocks)])  # fmt: skip
    return float(full), float(math.sqrt((blocks - 1) / blocks * ((loo - loo.mean()) ** 2).sum()))


def cmd_transient(argv: list[str]) -> int:
    """HALFKICK item 2: the time-dependent spread of a release against a fine-sub-step reference.

    ``transient RECORD_DIR PARTICLE_DIR CASE [--ref 256]``: for ``CASE_<off|on>_n<count>_c<k>``
    (coupled to the reference, so counts are paired by particle), at each snapshot age: the mean
    and standard deviation of the particles' heights and the fraction below 40 m, each count's
    difference from the reference count of the same option (paired; SE by a 50-block
    jackknife over particles), and |on error| − |off error| at each count."""

    ap = argparse.ArgumentParser(prog="analysis.py transient")
    ap.add_argument("rec_dir", type=Path)
    ap.add_argument("part_dir", type=Path)
    ap.add_argument("case")
    ap.add_argument("--ref", type=int, default=256)
    a = ap.parse_args(argv)
    fams = {o: load_family(a.rec_dir, a.part_dir, f"{a.case}_{o}") for o in ("off", "on")}
    stats = {
        "mean z (m)": lambda z, i: z[i].mean(),
        "sd z (m)": lambda z, i: z[i].std(),
        "frac < 40 m": lambda z, i: (z[i] < 40.0).mean(),
    }
    counts = sorted(set(fams["off"]) & set(fams["on"]) - {a.ref})
    print(f"{a.case}: counts {counts} against {a.ref} (paired by particle), option off / on")
    for name, fn in stats.items():
        print(f"\n| age (h) | {name} at {a.ref} off / on | "
              + " | ".join(f"n={n} off − ref | n={n} on − ref" for n in counts) + " |")  # fmt: skip
        print("|---|---|" + "---|---|" * len(counts))
        ages = sorted(next(iter(fams["off"][a.ref].values()))["snap_z"])
        for age in ages:

            def z(o, n, age=age):
                f = fams[o][n]
                return np.concatenate([f[c]["snap_z"][age].double().numpy() for c in sorted(f)])

            ref = {o: z(o, a.ref) for o in ("off", "on")}
            cells = []
            for n in counts:
                for o in ("off", "on"):
                    zn, zr = z(o, n), ref[o]
                    v, se = block_jackknife(
                        lambda i, zn=zn, zr=zr, fn=fn: fn(zn, i) - fn(zr, i), zn.size
                    )
                    cells.append(f"{v:+.4g} ± {se:.2g}")
            r_off = fn(ref["off"], np.arange(ref["off"].size))
            r_on = fn(ref["on"], np.arange(ref["on"].size))
            print(f"| {age} | {r_off:.4g} / {r_on:.4g} | " + " | ".join(cells) + " |")
    return 0


def cmd_recip_coupled(argv: list[str]) -> int:
    """HALFKICK item 3: the steady reciprocity column with 32 and 128 coupled, by variant.

    ``recip-coupled RECORD_DIR PARTICLE_DIR [VARIANT ...]`` (default ``prod free``): for
    ``recipc_<variant>_<b|f>_n<count>_c<k>``, the target residence (backward: in the source layer;
    forward: in the receptor row) at 32 and 128, the paired relative difference 32/128 − 1 per
    direction (particle SE), B/F at each count, and the change of the forward 32-vs-128 difference
    between the first variant and each other one (independent particles: SEs added)."""

    rec, part = Path(argv[0]), Path(argv[1])
    variants = argv[2:] or ["prod", "free"]
    res = {}
    print("| variant | direction | 32 (mean, SE) | 128 | 32/128 − 1 (paired) |")
    print("|---|---|---|---|---|")
    for v in variants:
        for k in ("b", "f"):
            fam = load_family(rec, part, f"recipc_{v}_{k}")
            chunks = sorted(set(fam[32]) & set(fam[128]))
            x32 = np.concatenate([resid(fam[32][c]) for c in chunks])
            x128 = np.concatenate([resid(fam[128][c]) for c in chunks])
            m128 = x128.mean()
            d = (x32 - x128) / m128
            rel = (d.mean(), d.std(ddof=1) / math.sqrt(d.size))
            res[v, k] = (x32, x128, rel)
            print(f"| {v} | {k} | {x32.mean():.1f} ± {x32.std(ddof=1) / math.sqrt(x32.size):.1f} | "
                  f"{m128:.1f} ± {x128.std(ddof=1) / math.sqrt(x128.size):.1f} | "
                  f"{100 * rel[0]:+.2f}% ± {100 * rel[1]:.2f}% |")  # fmt: skip
    for v in variants[1:]:
        a, b = res[variants[0], "f"][2], res[v, "f"][2]
        print(f"\nforward 32-vs-128 change, {v} − {variants[0]}: {100 * (b[0] - a[0]):+.2f}% ± "
              f"{100 * math.hypot(a[1], b[1]):.2f}%")  # fmt: skip
    return 0


def cmd_interface(argv: list[str]) -> int:
    """HALFKICK item 2: decision 0028's open interface harness, production against the option.

    ``interface RECORD_DIR [--counts 8 16 32] [--seeds-min 5]``: reads
    ``open2h_<regime>_<prod|half>_n<count>.jsonl`` (``scripts/validation/wm_near_surface/
    interface_study.py``); per band the seed mean ± SE of each variant and the same-seed paired
    difference; the pre-stated criterion at 16 and 32 (every band h−200…h−50, h−50…h, h…h+50,
    h+50…h+200 within ±0.05 of 1, and |half − 1| − |prod − 1| ≤ 2 SE of the paired difference)."""

    ap = argparse.ArgumentParser(prog="analysis.py interface")
    ap.add_argument("rec_dir", type=Path)
    ap.add_argument("--counts", type=int, nargs="+", default=[8, 16, 32])
    a = ap.parse_args(argv)
    bands = ["below200", "below50", "above50", "above200", "below10", "above10", "lo5", "z40"]

    def load(p):
        return {r["seed"]: r["metrics"] for r in map(json.loads, open(p))}

    def msd(x):
        x = np.asarray(x)
        return x.mean(), x.std(ddof=1) / math.sqrt(x.size)

    print("| regime | n | band | production | half | half − production (paired) | criterion |")
    print("|---|---|---|---|---|---|---|")
    fails = []
    for reg in ("stable", "neutral", "convective"):
        for n in a.counts:
            P = load(a.rec_dir / f"open2h_{reg}_prod_n{n}.jsonl")
            H = load(a.rec_dir / f"open2h_{reg}_half_n{n}.jsonl")
            seeds = sorted(set(P) & set(H))
            for b in bands:
                p = [P[s][b] for s in seeds]
                h = [H[s][b] for s in seeds]
                (mp, sp), (mh, sh) = msd(p), msd(h)
                md, sd = msd(np.asarray(h) - np.asarray(p))
                crit = ""
                if b in bands[:4] and n in (16, 32):
                    ok1 = abs(mh - 1) <= 0.05
                    ok2 = abs(mh - 1) - abs(mp - 1) <= 2 * sd
                    crit = "pass" if ok1 and ok2 else "FAIL (" + ", ".join(
                        x for x, ok in (("band", ok1), ("worse", ok2)) if not ok) + ")"  # fmt: skip
                    if not (ok1 and ok2):
                        fails.append(f"{reg} n={n} {b}")
                print(f"| {reg} | {n} | {b} | {mp:.3f} ± {sp:.3f} | {mh:.3f} ± {sh:.3f} | "
                      f"{md:+.3f} ± {sd:.3f} | {crit} |")  # fmt: skip
    print(f"\nseeds per cell {len(seeds)}; criterion failures: {fails or 'none'}")
    return 0


# ---------------------------------------------------------------------------
# HKLOOSE (19-20 Dec 2026): the 64-sub-step offset
# ---------------------------------------------------------------------------

_REALMET_FILE = re.compile(r"realmet_L40_dt060_n(\d{3})_p20000x16_h12_cuda_s(\d+)_(.+)\.json$")
_SITES = ("TAC10", "TAC185", "MHD10")


def realmet_groups(dirs: list[Path]) -> dict[tuple[int, str], dict[int, dict]]:
    """Every real-meteorology record in ``dirs``, grouped by (seed, case): {count: members per
    site}. The case is the tag without its ``_s<seed>`` suffix; ``hk`` in it marks the option
    on. Diagnostic switches (``_free_interface``) are left out."""

    groups: dict[tuple[int, str], dict[int, dict]] = defaultdict(dict)
    for d in dirs:
        for p in sorted(Path(d).glob("realmet_*.json")):
            m = _REALMET_FILE.search(p.name)
            if not m or "free_interface" in m.group(3):
                continue
            n, seed, tag = int(m.group(1)), int(m.group(2)), re.sub(r"_s\d+$", "", m.group(3))
            groups[(seed, tag)][n] = load_realmet(p)[1]
    return groups


def _offset_fn(f: dict, site: str, lo: int, mid: int, hi: int | None):
    """Member-selection function of the offset of the ``mid`` run: against the line in 1/n
    through ``lo`` and ``hi`` (zero for any error linear in the sub-step), or, without ``hi``,
    ln F(mid) − ln F(lo) (zero when the sub-step dependence is flat, as with the option)."""

    if hi is None:
        return lambda sel: math.log(f[mid][site][sel].mean() / f[lo][site][sel].mean())
    w = (1 / mid - 1 / hi) / (1 / lo - 1 / hi)

    def fn(sel):
        y = {n: math.log(f[n][site][sel].mean()) for n in (lo, mid, hi)}
        return y[mid] - y[hi] - w * (y[lo] - y[hi])

    return fn


def _member_offsets(f: dict, site: str, lo: int, mid: int, hi: int | None) -> np.ndarray:
    """The same offset member by member (ln of each member's footprint), for correlations."""

    y = {n: np.log(f[n][site]) for n in (lo, mid, hi) if n is not None}
    if hi is None:
        return y[mid] - y[lo]
    w = (1 / mid - 1 / hi) / (1 / lo - 1 / hi)
    return y[mid] - y[hi] - w * (y[lo] - y[hi])


def _joint_jackknife(w: np.ndarray, loos: list[np.ndarray]) -> float:
    """SE of the inverse-variance pooled value (weights ``w`` fixed) by the joint jackknife over
    the member index: delete member k from every case at once (SECHECK's estimator). It allows
    for any correlation between cases that share the member index, as cases sharing a seed do;
    ``loos[i][k]`` is case i's value without member k."""

    pk = (np.asarray(w)[:, None] * np.array(loos)).sum(0) / np.sum(w)
    m = pk.size
    return float(math.sqrt((m - 1) / m * ((pk - pk.mean()) ** 2).sum()))


def cmd_count_offset(argv: list[str]) -> int:
    """HKLOOSE: is one sub-step count offset from its neighbours, and is the offset a property
    of the count or of one seed's noise?

    ``count-offset DIR [DIR ...] [--lo 32] [--mid 64] [--hi 128 | --hi 0] [--site TAC10]``.
    Reads every real-meteorology record in the DIRs (``realmet_groups``). Per case (seed, tag)
    and site: the offset of the ``--mid`` run, δ = ln F(mid) − [ln F(hi) + (ln F(lo) − ln F(hi))
    (1/mid − 1/hi)/(1/lo − 1/hi)] (zero for an error linear in the sub-step; ``--hi 0``: δ = ln
    F(mid) − ln F(lo), for the option, where the dependence is flat), member jackknife SE.
    Then, per option and seed class (42 or other), the inverse-variance pooled δ, the signs and
    the naive z treating cases as independent; the member correlation of δ between cases run
    with the SAME seed and between cases with different seeds; and the pooled SE inflated by
    that same-seed correlation (cases sharing a seed share the normals drawn, particle for
    particle, until a data-dependent draw, so they are not independent), and the joint
    jackknife over the member index (the estimator to quote; the correlation model is 0–17%
    smaller). Last, the member correlation of the footprint
    itself between cases sharing a seed: at the same count and at different counts."""

    import itertools

    ap = argparse.ArgumentParser(prog="analysis.py count-offset")
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--lo", type=int, default=32)
    ap.add_argument("--mid", type=int, default=64)
    ap.add_argument("--hi", type=int, default=128, help="0: no upper count (δ = ln F(mid/lo))")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    hi = a.hi or None
    need = {a.lo, a.mid} | ({hi} if hi else set())
    groups = {k: v for k, v in realmet_groups(a.dirs).items() if need <= set(v)}
    form = (f"ln F({a.mid}) − line in 1/n through {a.lo}, {hi}" if hi
            else f"ln F({a.mid}) − ln F({a.lo})")  # fmt: skip
    print(f"Offset δ = {form}; member jackknife SE; {len(groups)} cases.\n")
    print("| option | seed | case | " + " | ".join(_SITES) + " |")
    print("|---|---|---|" + "---|" * len(_SITES))
    rows = []
    for (seed, tag), f in sorted(groups.items(), key=lambda kv: ("hk" in kv[0][1], kv[0])):
        opt = "half" if "hk" in tag else "full"
        cells = []
        for s in _SITES:
            if s not in f[a.mid]:
                cells.append("—")
                continue
            fn, m = _offset_fn(f, s, a.lo, a.mid, hi), f[a.mid][s].size
            v, se = jackknife(fn, m)
            loo = np.array([fn(np.arange(m) != k) for k in range(m)])
            rows.append({"option": opt, "seed": seed, "case": tag, "site": s, "d": v, "se": se,
                         "members": _member_offsets(f, s, a.lo, a.mid, hi), "loo": loo})  # fmt: skip
            cells.append(pct((v, se)))
        print(f"| {opt} | {seed} | {tag} | " + " | ".join(cells) + " |")

    print("\nPooled (inverse variance), per option, seed class and site:\n")
    print("| option | seeds | site | cases | δ < 0 | pooled δ, cases independent | z | "
          "same-seed member r of δ | other-seed r | pooled SE with that r | z | "
          "joint-jackknife SE | z |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    summary = []
    for opt in ("full", "half"):
        for cls in ("42", "other"):
            for s in _SITES:
                sel = [r for r in rows if r["option"] == opt and r["site"] == s
                       and ((r["seed"] == 42) == (cls == "42"))]  # fmt: skip
                if not sel:
                    continue
                w = np.array([1 / r["se"] ** 2 for r in sel])
                e = np.array([r["d"] for r in sel])
                pooled, se0 = float((w * e).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
                same, other = [], []
                for r1, r2 in itertools.combinations(sel, 2):
                    c = float(np.corrcoef(r1["members"], r2["members"])[0, 1])
                    (same if r1["seed"] == r2["seed"] else other).append(c)
                rho = float(np.mean(same)) if same else 0.0
                # Var of the pooled mean with corr rho between cases sharing a seed.
                sd = np.array([r["se"] for r in sel])
                var = 0.0
                for i, j in itertools.product(range(len(sel)), repeat=2):
                    c = 1.0 if i == j else (rho if sel[i]["seed"] == sel[j]["seed"] else 0.0)
                    var += w[i] * w[j] * c * sd[i] * sd[j]
                se1 = math.sqrt(var) / w.sum()
                sejj = _joint_jackknife(w, [r["loo"] for r in sel])
                neg = int((e < 0).sum())
                summary.append({"option": opt, "seeds": cls, "site": s, "cases": len(sel),
                                "negative": neg, "pooled": pooled, "se_indep": se0,
                                "r_same_seed": rho if same else None,
                                "r_other_seed": float(np.mean(other)) if other else None,
                                "se_corr": se1, "se_jj": sejj})  # fmt: skip
                rs = f"{rho:+.2f} ({len(same)})" if same else "—"
                ro = f"{np.mean(other):+.2f} ({len(other)})" if other else "—"
                print(f"| {opt} | {cls} | {s} | {len(sel)} | {neg} | {pct((pooled, se0))} | "
                      f"{pooled / se0:+.1f} | {rs} | {ro} | {100 * se1:.3f}% | "
                      f"{pooled / se1:+.1f} | {100 * sejj:.3f}% | {pooled / sejj:+.1f} |")  # fmt: skip

    print("\nMember correlation of the footprint between cases run with the same seed "
          "(mean over case pairs and counts):\n")  # fmt: skip
    print("| option | seed | site | cases | same count | different counts | same case, "
          "different counts |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    full = realmet_groups(a.dirs)
    by_seed = defaultdict(list)
    for (seed, tag), f in full.items():
        by_seed[("half" if "hk" in tag else "full", seed)].append(f)
    for (opt, seed), fs in sorted(by_seed.items()):
        if len(fs) < 2:
            continue
        for s in _SITES:
            same, cross, within = [], [], []
            for f1, f2 in itertools.combinations(fs, 2):
                for n1, n2 in itertools.product(sorted(f1), sorted(f2)):
                    if s in f1[n1] and s in f2[n2]:
                        c = float(np.corrcoef(f1[n1][s], f2[n2][s])[0, 1])
                        (same if n1 == n2 else cross).append(c)
            for f1 in fs:
                for n1, n2 in itertools.combinations(sorted(f1), 2):
                    within.append(float(np.corrcoef(f1[n1][s], f1[n2][s])[0, 1]))
            cell = [f"{np.mean(x):+.2f} ({len(x)})" if x else "—" for x in (same, cross, within)]
            print(f"| {opt} | {seed} | {s} | {len(fs)} | " + " | ".join(cell) + " |")
    # The two options on the same night, seed and count draw the same normals too.
    xo = defaultdict(list)
    for (seed, tag), f in full.items():
        g = full.get((seed, tag.replace("hk", "", 1))) if "hk" in tag else None
        if g is None:
            continue
        for n in sorted(set(f) & set(g)):
            for s in _SITES:
                if s in f[n] and s in g[n]:
                    xo[s].append(float(np.corrcoef(f[n][s], g[n][s])[0, 1]))
    if xo:
        print("\nMember correlation, option on against off, same case, seed and count: " +
              "; ".join(f"{s} {np.mean(v):+.2f} ({len(v)})" for s, v in xo.items()))  # fmt: skip

    # Every count's shared offset at a seed with several cases, option on only (flat in the
    # count): per case, y(n) = ln F(n) minus the case's mean over its counts; pooled over the cases with the SE inflated by the
    # member correlation of y between cases (they share the seed's normals).
    for (opt, seed), _ in sorted(
        {(("half" if "hk" in t else "full"), sd): None for sd, t in full}.items()
    ):
        cases = [f for (sd, t), f in full.items() if sd == seed and ("hk" in t) == (opt == "half")]
        counts = sorted(set.intersection(*(set(f) for f in cases))) if cases else []
        if opt == "full" or len(cases) < 3 or len(counts) < 3:
            continue  # production has a real first-order trend: use δ above
        print(f"\nShared offset of each count, option {opt}, seed {seed}, {len(cases)} cases: "
              "pooled y(n) = ln F(n) − mean over the counts; SE with the same-seed correlation "
              "(joint jackknife in brackets); z on the joint jackknife. Σz² is not χ² on "
              "(counts − 1) dof: each z carries its own SE, which already includes the "
              "constraint, so with no offset E[Σz²] = counts per site (equal SEs: "
              "χ²(counts − 1) · counts/(counts − 1))\n")  # fmt: skip
        print("| site | " + " | ".join(str(n) for n in counts) + " | Σz² (E with no offset) |")
        print("|---|" + "---|" * (len(counts) + 1))
        for s in _SITES:
            if not all(s in f[counts[0]] for f in cases):
                continue
            cells, zs = [], []
            for n in counts:
                vals, ses, mem, loos = [], [], [], []
                for f in cases:
                    m = f[n][s].size

                    def fn(sel, f=f, n=n, s=s, counts=counts):
                        return math.log(f[n][s][sel].mean()) - np.mean(
                            [math.log(f[k][s][sel].mean()) for k in counts]
                        )

                    v, se = jackknife(fn, m)
                    loos.append(np.array([fn(np.arange(m) != k) for k in range(m)]))
                    vals.append(v)
                    ses.append(se)
                    mem.append(np.log(f[n][s]) - np.mean([np.log(f[k][s]) for k in counts], 0))
                rho = float(np.mean([np.corrcoef(x, y)[0, 1]
                                     for x, y in itertools.combinations(mem, 2)]))  # fmt: skip
                w = 1 / np.array(ses) ** 2
                pooled = float((w * np.array(vals)).sum() / w.sum())
                sd = np.array(ses)
                cov = rho * np.outer(w * sd, w * sd)
                np.fill_diagonal(cov, (w * sd) ** 2)
                se1 = math.sqrt(cov.sum()) / w.sum()
                sejj = _joint_jackknife(w, loos)
                zs.append(pooled / sejj)
                cells.append(f"{100 * pooled:+.2f}% ± {100 * se1:.2f}% ({100 * sejj:.2f}%) "
                             f"({pooled / sejj:+.1f})")  # fmt: skip
            chi2 = float((np.array(zs) ** 2).sum())
            print(f"| {s} | " + " | ".join(cells) + f" | {chi2:.1f} ({len(zs)}) |")
    if a.json:
        a.json.write_text(json.dumps({"rows": [{k: v for k, v in r.items() if k not in ("members", "loo")}
                                               for r in rows], "summary": summary}, indent=1))  # fmt: skip
    return 0


# ---------------------------------------------------------------------------
# SUBCOUNT (21 Dec 2026): how few sub-steps suffice with the half kick
# ---------------------------------------------------------------------------

SC_REP_SEEDS = range(690000, 700000)  # replicates of a case; shown per case, never pooled
_SC_FILE = re.compile(r"realmet_L40_dt060_n(\d{3})_p20000x16_h(\d+)_cuda_s(\d+)_(.+)\.json$")
SC_OBS = ("sfc", "mid", "high", "conc", "near", "age0_3", "age3_12")
SC_OBS_LABEL = {"sfc": "0-40 m", "mid": "40-1000 m", "high": "1-5 km", "conc": "conc. proxy",
                "near": "0-40 m within 50 km", "age0_3": "0-40 m, age 0-3 h",
                "age3_12": "0-40 m, age 3-12 h"}  # fmt: skip
SC_SITES = ("TAC185", "TAC10", "MHD10")


def _sc_members(rec: dict) -> dict[str, dict[str, np.ndarray]]:
    """Per site, per observable, the 16 member values of one real-meteorology record."""

    o = rec["observables"]
    out: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for i, nm in enumerate(o["names"]):
        s = nm.rsplit("_", 1)[0]
        lay, rb = o["layers_s_m3_kg"][i], np.asarray(o["ring_band_s_m3_kg"][i])
        vals = {"sfc": lay[0], "mid": lay[1], "high": lay[2], "conc": o["conc_mol_mol"][i],
                "near": rb[0].sum(), "age0_3": rb[:, 0].sum(), "age3_12": rb[:, 1].sum()}  # fmt: skip
        for k, v in vals.items():
            out[s][k].append(float(v))
    return {s: {k: np.asarray(v) for k, v in d.items()} for s, d in out.items()}


def sc_load(dirs: list[Path], hours: int = 12) -> dict:
    """SUBCOUNT records: {(case, drift): {"seed": s, "runs": {count: record}}}; the case is the
    tag without ``hk`` and ``_s<seed>`` (``night20240117``, ``day20240117h12``); a run at a seed in
    ``SC_REP_SEEDS`` is a replicate, labelled ``<case>_rep<seed>``."""

    out: dict = {}
    for d in dirs:
        for p in sorted(Path(d).glob("realmet_*.json")):
            m = _SC_FILE.search(p.name)
            if not m or int(m.group(2)) != hours:
                continue
            n, seed, tag = int(m.group(1)), int(m.group(3)), m.group(4)
            base = re.sub(r"_s\d+$", "", tag)
            drift = "half" if base.endswith("hk") else "full"
            case = base[:-2] if drift == "half" else base
            if seed in SC_REP_SEEDS:  # a replicate of a case at a second seed: its own label
                case = f"{case}_rep{seed}"
            rec = json.loads(p.read_text())
            rec["members"] = _sc_members(rec)
            g = out.setdefault((case, drift), {"seed": seed, "runs": {}})
            if g["seed"] != seed:
                raise SystemExit(f"{p.name}: case {case} {drift} has two seeds")
            g["runs"][n] = rec
    return out


def _sc_e(fa: np.ndarray, fb: np.ndarray) -> tuple[float, float, np.ndarray]:
    """100·ln(mean fa / mean fb), paired by member: value, jackknife SE, leave-one-out values
    (NaN where a mean is zero, e.g. no footprint in a layer)."""

    m = fa.size
    sa, sb = fa.sum(), fb.sum()
    if np.any(sa - fa <= 0) or np.any(sb - fb <= 0):
        return float("nan"), float("nan"), np.full(m, np.nan)
    full = 100 * math.log(sa / sb)
    loo = 100 * np.log((sa - fa) / (sb - fb))
    se = math.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum())
    return full, se, loo


def _sc_regime(case: str, site: str) -> str:
    if site == "MHD10":
        return "MHD"
    return "TAC day" if case.startswith("day") else "TAC night"


def _sc_pool(vals: list[tuple[float, float]], max_se: float = 0.4) -> dict:
    """Cases as the unit: equal-weight mean, SE = between-case sd/√K, t interval on K − 1 dof
    (entries with member SE above ``max_se`` % left out); inverse-variance mean with the member
    SEs and its heterogeneity χ²; and the worst case."""

    from scipy import stats

    keep = [(e, se) for e, se in vals if se <= max_se]
    out: dict = {"K": len(keep), "K_all": len(vals)}
    if not keep:
        return out
    e = np.array([v[0] for v in keep])
    se = np.array([v[1] for v in keep])
    out["mean"] = float(e.mean())
    if e.size > 1:
        out["se_between"] = float(e.std(ddof=1) / math.sqrt(e.size))
        t = float(stats.t.ppf(0.975, e.size - 1))
        out["ci95"] = (out["mean"] - t * out["se_between"], out["mean"] + t * out["se_between"])
    out["se_within"] = float(math.sqrt((se**2).sum()) / e.size)
    w = 1 / se**2
    out["ivw"] = float((w * e).sum() / w.sum())
    out["ivw_se"] = float(1 / math.sqrt(w.sum()))
    out["Q"] = float((w * (e - out["ivw"]) ** 2).sum())
    i = int(np.argmax(np.abs(e)))
    out["worst"] = (float(e[i]), float(se[i]))
    j = int(np.argmax(np.abs(e / se)))  # the entry furthest from zero in SEs, either sign
    out["max_z"] = float(e[j] / se[j])
    return out


def _sc_fmt(v: tuple[float, float] | None, z: bool = False) -> str:
    if v is None:
        return "—"
    s = f"{v[0]:+.2f}% ± {v[1]:.2f}%"
    if z and v[1] > 0 and abs(v[0] / v[1]) >= 2:
        s += f" ({v[0] / v[1]:+.1f})"
    return s


def _sc_fit(counts: list[int], e: np.ndarray, cov: np.ndarray, p: float | None) -> dict:
    """GLS fit of e(n) = a·(h_n^p − h_128^p), h_n = 60/n s, for fixed p or the best p on a grid;
    a·h_128^p is then the error of 128 against the limit (ln F(h) = ln F0 + a·h^p)."""

    h = DT / np.asarray(counts, dtype=float)
    w = np.linalg.inv(cov)
    ps = [p] if p is not None else list(np.linspace(0.5, 3.0, 251))
    best = None
    for pp in ps:
        x = h**pp - (DT / 128) ** pp
        a = float((x @ w @ e) / (x @ w @ x))
        chi = float((e - a * x) @ w @ (e - a * x))
        a_se = float(1 / math.sqrt(x @ w @ x))
        if best is None or chi < best["chi2"]:
            best = {"p": float(pp), "a": a, "a_se": a_se, "chi2": chi, "dof": len(counts) - 1}
    if p is None:
        chis = []
        for pp in ps:
            x = h**pp - (DT / 128) ** pp
            a = float((x @ w @ e) / (x @ w @ x))
            chis.append(float((e - a * x) @ w @ (e - a * x)))
        ok = [pp for pp, c in zip(ps, chis, strict=True) if c <= best["chi2"] + 1.0]
        best["p_lo"], best["p_hi"] = float(min(ok)), float(max(ok))
        best["dof"] = len(counts) - 2
    best["e128"] = best["a"] * (DT / 128) ** best["p"]
    best["e128_se"] = best["a_se"] * (DT / 128) ** best["p"]
    return best


def _sc_cells(rec_n: dict, rec_r: dict, site: str, share: float = 0.5) -> dict | None:
    """Per-cell error of the 0-40 m footprint (summed over age) of one site, count n against the
    reference: over the cells that hold ``share`` of the reference footprint, the footprint-
    weighted mean square of the relative difference of the member means, its noise part
    (paired member variance / 16) and the difference (the systematic part)."""

    fa, fb = rec_n["observables"].get("cells_file"), rec_r["observables"].get("cells_file")
    if not fa or not fb or not Path(fa).exists() or not Path(fb).exists():
        return None
    names = rec_r["observables"]["names"]
    idx = [i for i, nm in enumerate(names) if nm.rsplit("_", 1)[0] == site]
    a = np.load(fa)[idx].reshape(len(idx), -1).astype(np.float64)
    b = np.load(fb)[idx].reshape(len(idx), -1).astype(np.float64)
    bm, am = b.mean(0), a.mean(0)
    order = np.argsort(bm)[::-1]
    cum = np.cumsum(bm[order]) / bm.sum()
    sel = order[: int(np.searchsorted(cum, share)) + 1]
    wgt = bm[sel] / bm[sel].sum()
    d = (am[sel] - bm[sel]) / bm[sel]
    noise = (a[:, sel] - b[:, sel]).var(axis=0, ddof=1) / len(idx) / bm[sel] ** 2
    ms, ns = float((wgt * d**2).sum()), float((wgt * noise).sum())
    return {"cells": int(sel.size), "ms": ms, "noise": ns, "signed": float((wgt * d).sum())}


def cmd_subcount(argv: list[str]) -> int:
    """SUBCOUNT: sub-step counts against 128 on real meteorology, every case at its own seed.

    ``subcount RECORD_DIR [RECORD_DIR ...] [--counts 8 16 32 64] [--ref 128] [--max-se 0.4]
    [--json PATH]``. Reads the 12-h records (``runner.py gpu-runs``; tags ``night<date>[hk]_s<seed>``
    and ``day<date>h12[hk]_s<seed>``). Per case, kick (half, full), count and site:
    e(n) = 100·ln[mean F(n)/mean F(ref)], paired by member, jackknife SE over the 16 members.
    Pooled over cases with cases as the unit (``_sc_pool``), by site and by regime (TAC night,
    TAC day, MHD), for every observable; member correlations between counts and between kicks;
    the order fit and the extrapolated error of the reference (``_sc_fit``); errors against the
    limit; per-cell errors (``_sc_cells``, from ``--cells-dir`` files); the sub-step exceedance;
    wall times. The eager timing runs (3 h, ``GLIDE_PHASE_TIMERS``) are tabulated by
    ``--timing DIR``."""

    ap = argparse.ArgumentParser(prog="analysis.py subcount")
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--counts", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--ref", type=int, default=128)
    ap.add_argument("--max-se", type=float, default=0.4)
    ap.add_argument("--timing", type=Path, default=None)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    data = sc_load(a.dirs)
    cases = sorted({c for c, _ in data})
    pcases = [c for c in cases if "_rep" not in c]  # pooled, fitted: replicates left out
    res: dict = {}  # (case, drift, site, obs, n) -> (e, se, loo)
    for (case, drift), g in data.items():
        runs = g["runs"]
        if a.ref not in runs:
            continue
        ref = runs[a.ref]["members"]
        for n, rec in runs.items():
            if n == a.ref:
                continue
            for s in SC_SITES:
                for k in SC_OBS:
                    res[(case, drift, s, k, n)] = _sc_e(rec["members"][s][k], ref[s][k])
    # full kick against the half-kick 128 of the same case: same seed, paired by member; the
    # half-kick 128 stands in for the limit (its own error is estimated by the order fit)
    for case in cases:
        if (case, "full") not in data or a.ref not in data.get((case, "half"), {}).get("runs", {}):
            continue
        ref = data[(case, "half")]["runs"][a.ref]["members"]
        for n, rec in data[(case, "full")]["runs"].items():
            for s in SC_SITES:
                for k in SC_OBS:
                    res[(case, "full_h128", s, k, n)] = _sc_e(rec["members"][s][k], ref[s][k])
    drifts = ("half", "full", "full_h128")
    dlabel = {"half": "half kick", "full": "full kick",
              "full_h128": "full kick against the half-kick 128"}  # fmt: skip
    dcounts = {"half": a.counts, "full": a.counts, "full_h128": [*a.counts, a.ref]}
    print("## Per case, 0-40 m footprint, e(n) against 128 (member-paired, jackknife SE)\n")
    for drift in drifts:
        dd0 = "full" if drift == "full_h128" else drift
        cn = [n for n in dcounts[drift] if any(k[1] == drift and k[4] == n for k in res)]
        if not cn:
            continue
        print(f"**{dlabel[drift]}**\n")
        print("| case | seed | site | " + " | ".join(f"{n}" for n in cn) + " |")
        print("|---|---|---|" + "---|" * len(cn))
        for case in cases:
            if not any(k[0] == case and k[1] == drift for k in res):
                continue
            for s in SC_SITES:
                cells = [_sc_fmt(res.get((case, drift, s, "sfc", n), (None,))[:2]
                                 if (case, drift, s, "sfc", n) in res else None, z=True)
                         for n in cn]  # fmt: skip
                print(f"| {case} | {data[(case, dd0)]['seed']} | {s} | " + " | ".join(cells) + " |")
        print()
    # half against full at one count, paired (same seed and members)
    both = [c for c in cases if (c, "half") in data and (c, "full") in data
            and a.ref in data[(c, "full")]["runs"]]  # fmt: skip
    if both:
        print("## Full minus half kick at one count (0-40 m; e(n) each against its own 128; "
              "paired by member)\n")  # fmt: skip
        cn = [n for n in (16, 32) if any((c, "full", "TAC10", "sfc", n) in res for c in both)]
        print("| case | site | " + " | ".join(f"full − half at {n}" for n in cn)
              + " | full 128 / half 128 − 1 |")  # fmt: skip
        print("|---|---|" + "---|" * (len(cn) + 1))
        for c in both:
            hr, fr = data[(c, "half")]["runs"], data[(c, "full")]["runs"]
            for s in SC_SITES:
                cells = []
                for n in cn:
                    if n not in hr or n not in fr or a.ref not in fr:
                        cells.append("—")
                        continue
                    fh = [hr[x]["members"][s]["sfc"] for x in (n, a.ref)]
                    ff = [fr[x]["members"][s]["sfc"] for x in (n, a.ref)]

                    def dd(sel, fh=fh, ff=ff):
                        return 100 * (math.log(ff[0][sel].mean() / ff[1][sel].mean())
                                      - math.log(fh[0][sel].mean() / fh[1][sel].mean()))  # fmt: skip

                    cells.append(_sc_fmt(jackknife(dd, fh[0].size), z=True))
                if a.ref in fr:
                    cells.append(_sc_fmt(_sc_e(fr[a.ref]["members"][s]["sfc"],
                                               hr[a.ref]["members"][s]["sfc"])[:2], z=True))  # fmt: skip
                print(f"| {c} | {s} | " + " | ".join(cells) + " |")
        print()
    # pooled over cases
    summary: dict = {}
    print(f"## Pooled over cases (cases as the unit; entries with member SE > {a.max_se}% left "
          "out of the mean)\n")  # fmt: skip
    for drift in drifts:
        for k in SC_OBS:
            rows = []
            for s in SC_SITES:
                for reg in sorted({_sc_regime(c, s) for c in pcases}):
                    for n in dcounts[drift]:
                        vals = [res[(c, drift, s, k, n)][:2] for c in pcases
                                if (c, drift, s, k, n) in res and _sc_regime(c, s) == reg]  # fmt: skip
                        if vals:
                            rows.append((s, reg, n, _sc_pool(vals, a.max_se)))
                    for n in dcounts[drift]:
                        vals = [res[(c, drift, s, k, n)][:2] for c in pcases
                                if (c, drift, s, k, n) in res]  # fmt: skip
                        if vals and len({_sc_regime(c, s) for c in pcases}) > 1:
                            rows.append((s, "all", n, _sc_pool(vals, a.max_se)))
            if not rows:
                continue
            summary[f"{drift}/{k}"] = [(s, r, n, p) for s, r, n, p in rows]
            if k not in ("sfc",) and drift != "half":
                continue
            print(f"**{dlabel[drift]}, {SC_OBS_LABEL[k]}**\n")
            print("| site | cases | n | K (of) | mean ± SE (between) | 95% (t) | inverse-variance "
                  "± SE | Q (dof) | worst case | max z |")  # fmt: skip
            print("|---|---|---|---|---|---|---|---|---|---|")
            seen = set()
            for s, reg, n, pl in rows:
                if (s, reg, n) in seen or "mean" not in pl:
                    continue
                seen.add((s, reg, n))
                ci = pl.get("ci95")
                ci_s = f"{ci[0]:+.2f} to {ci[1]:+.2f}%" if ci else "—"
                mse = f"{pl['mean']:+.2f}% ± {pl.get('se_between', float('nan')):.2f}%"
                print(f"| {s} | {reg} | {n} | {pl['K']} ({pl['K_all']}) | {mse} | {ci_s} | "
                      f"{_sc_fmt((pl['ivw'], pl['ivw_se']))} | {pl['Q']:.1f} ({pl['K'] - 1}) | "
                      f"{_sc_fmt(pl['worst'])} | {pl['max_z']:+.1f} |")  # fmt: skip
            print()
    # member correlations
    print("## Member correlations (mean over cases, 0-40 m)\n")
    print("| kick | site | " + " | ".join(f"r(F{n}, F{a.ref})" for n in a.counts)
          + " | r(half, full) at 16 | at 32 | at 128 |")  # fmt: skip
    print("|---|---|" + "---|" * (len(a.counts) + 3))
    for drift in ("half", "full"):
        for s in SC_SITES:
            cells = []
            for n in a.counts:
                rs = [np.corrcoef(g["runs"][n]["members"][s]["sfc"],
                                  g["runs"][a.ref]["members"][s]["sfc"])[0, 1]
                      for (c, d), g in data.items()
                      if d == drift and n in g["runs"] and a.ref in g["runs"]]  # fmt: skip
                cells.append(f"{np.mean(rs):+.2f} ({len(rs)})" if rs else "—")
            for n in (16, 32, a.ref):
                rs = [np.corrcoef(data[(c, "half")]["runs"][n]["members"][s]["sfc"],
                                  data[(c, "full")]["runs"][n]["members"][s]["sfc"])[0, 1]
                      for c in pcases if (c, "half") in data and (c, "full") in data
                      and n in data[(c, "half")]["runs"] and n in data[(c, "full")]["runs"]]  # fmt: skip
                cells.append(f"{np.mean(rs):+.2f} ({len(rs)})" if rs and drift == "half" else "—")
            print(f"| {drift} | {s} | " + " | ".join(cells) + " |")
    print()
    # order and the error of 128
    print("## Order of the sub-step error and the error of 128 against the limit (0-40 m)\n")
    print("Case means of e(n) at the counts present in every case of the group; covariance from "
          "the member jackknife of each case (members are paired across counts within a case; "
          "cases independent), so it holds the within-case noise only.\n")  # fmt: skip
    print("| kick | site | counts | K | best p (±1σ) | χ² p=1 (dof) | χ² p=2 (dof) | "
          "128 vs limit, p=1 | p=2 | best p |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|")
    fits: dict = {}
    for drift in ("half", "full"):
        for s in SC_SITES:
            cs = [c for c in pcases if all((c, drift, s, "sfc", n) in res for n in (16, 32))
                  and res[(c, drift, s, "sfc", 32)][1] <= a.max_se]  # fmt: skip
            if len(cs) < 2:
                continue
            cn = [n for n in a.counts if all((c, drift, s, "sfc", n) in res for c in cs)]
            if len(cn) < 2:
                continue
            K = len(cs)
            e = np.array([np.mean([res[(c, drift, s, "sfc", n)][0] for c in cs]) for n in cn])
            cov = np.zeros((len(cn), len(cn)))
            for c in cs:
                L = np.array([res[(c, drift, s, "sfc", n)][2] for n in cn])  # [counts, members]
                m = L.shape[1]
                Lc = L - L.mean(1, keepdims=True)
                cov += (m - 1) / m * (Lc @ Lc.T) / K**2
            f1, f2 = _sc_fit(cn, e, cov, 1.0), _sc_fit(cn, e, cov, 2.0)
            fb = _sc_fit(cn, e, cov, None) if len(cn) >= 3 else None
            fits[f"{drift}/{s}"] = {"counts": cn, "K": K, "e": e.tolist(), "p1": f1, "p2": f2,
                                    "best": fb}  # fmt: skip
            bp = f"{fb['p']:.2f} ({fb['p_lo']:.2f}–{fb['p_hi']:.2f})" if fb else "—"
            bl = f"{fb['e128']:+.3f}% ± {fb['e128_se']:.3f}%" if fb else "—"
            print(f"| {drift} | {s} | {','.join(map(str, cn))} | {K} | {bp} | "
                  f"{f1['chi2']:.1f} ({f1['dof']}) | {f2['chi2']:.1f} ({f2['dof']}) | "
                  f"{f1['e128']:+.3f}% ± {f1['e128_se']:.3f}% | "
                  f"{f2['e128']:+.3f}% ± {f2['e128_se']:.3f}% | {bl} |")  # fmt: skip
    print()
    # per-cell errors
    cell_rows = []
    for share in (0.5, 0.9):
        print(f"## Per-cell error of the 0-40 m footprint (cells holding {100 * share:.0f}% of the "
              "128 footprint; rms over cells, footprint-weighted; systematic = sqrt(raw² − "
              "noise²), case mean of the squares)\n")  # fmt: skip
        print("| kick | site | n | cases | cells (median) | raw rms | noise rms | systematic rms "
              "| signed mean |")  # fmt: skip
        print("|---|---|---|---|---|---|---|---|---|")
        for drift in ("half", "full"):
            for s in SC_SITES:
                for n in a.counts:
                    rows = [_sc_cells(g["runs"][n], g["runs"][a.ref], s, share)
                            for (c, d), g in data.items()
                            if d == drift and n in g["runs"] and a.ref in g["runs"]
                            and "_rep" not in c]  # fmt: skip
                    rows = [r for r in rows if r]
                    if not rows:
                        continue
                    ms = np.mean([r["ms"] for r in rows])
                    ns = np.mean([r["noise"] for r in rows])
                    sy = math.sqrt(max(ms - ns, 0.0))
                    cell_rows.append((share, drift, s, n, len(rows), ms, ns))
                    print(f"| {drift} | {s} | {n} | {len(rows)} | "
                          f"{int(np.median([r['cells'] for r in rows]))} | "
                          f"{100 * math.sqrt(ms):.2f}% | {100 * math.sqrt(ns):.2f}% | "
                          f"{100 * sy:.2f}% | {100 * np.mean([r['signed'] for r in rows]):+.2f}% |")  # fmt: skip
        print()
    # exceedance
    print("## Sub-step exceedance (fraction of active particle-sub-steps with Δ > 0.5 T_Lw; "
          "worst Δ/T_Lw), mean (max) over cases\n")  # fmt: skip
    print("| kick | n | BL fraction | BL worst Δ/T_Lw | FT fraction | FT worst Δ/T_Lw | "
          "FT Δ > T_Lw fraction |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    for drift in ("half", "full"):
        for n in sorted({n for (c, d), g in data.items() if d == drift for n in g["runs"]}):
            ex = [g["runs"][n].get("substep_exceedance") or {} for (c, d), g in data.items()
                  if d == drift and n in g["runs"]]  # fmt: skip
            ex = [x for x in ex if "boundary_layer" in x]
            if not ex:
                continue

            def q(part, key, ex=ex):
                v = [x[part][key] for x in ex]
                return f"{np.mean(v):.2e} ({np.max(v):.2e})"

            def wst(part, ex=ex):
                return f"{max(x[part]['worst_sub_dt_over_T_Lw'] for x in ex):.2f}"

            print(
                f"| {drift} | {n} | {q('boundary_layer', 'exceeded_fraction')} | "
                f"{wst('boundary_layer')} | {q('free_troposphere', 'exceeded_fraction')} | "
                f"{wst('free_troposphere')} | {q('free_troposphere', 'over_T_L_fraction')} |"
            )
    print()
    # walls
    print("## Wall time per run (s; three runs at once on one GPU, so contended), mean (n runs)\n")
    print("| kick | " + " | ".join(f"n={n}" for n in [*a.counts, a.ref]) + " |")
    print("|---|" + "---|" * (len(a.counts) + 1))
    for drift in ("half", "full"):
        cells = []
        for n in [*a.counts, a.ref]:
            w = [g["runs"][n]["wall_seconds"] for (c, d), g in data.items()
                 if d == drift and n in g["runs"]]  # fmt: skip
            cells.append(f"{np.mean(w):.0f} ({len(w)})" if w else "—")
        print(f"| {drift} | " + " | ".join(cells) + " |")
    print()
    if a.timing:
        sc_timing(a.timing)
    if a.json:
        a.json.write_text(json.dumps({
            "cases": {f"{c}/{d}": {"seed": g["seed"], "counts": sorted(g["runs"])}
                      for (c, d), g in data.items()},
            "e": {"/".join(map(str, k)): v[:2] for k, v in res.items()},
            "pooled": summary, "fits": fits,
            "cells": [list(r) for r in cell_rows]}, indent=1, default=str))  # fmt: skip
    return 0


def sc_timing(rec_dir: Path) -> None:
    """The eager timing runs (3 h, solo, in run order, ``GLIDE_PHASE_TIMERS=1`` and
    ``GLIDE_PHASE_TIMERS_SYNC=1``): the ``step`` phase from the phase table that each run prints
    to its log (``run_<tag>.log`` beside the records; the table is not in the run metadata)."""

    row_re = re.compile(r"^\s+(?P<name>\S+)\s+(?P<total>-?[\d.]+)\s+(?P<pct>-?[\d.]+)%"
                        r"(?:\s+(?P<calls>\d+)\s+(?P<ms>[\d.]+))?\s*$")  # fmt: skip
    name_re = re.compile(r"run_(\d{8})h(\d\d)(hk)?_(.+)_n(\d+)_s(\d+)\.log$")
    wall_re = re.compile(r"GLIDE phase timers — total wall ([\d.]+)s")
    rows = []
    for p in rec_dir.glob("run_*.log"):
        m = name_re.search(p.name)
        text = p.read_text(errors="replace")
        w = wall_re.search(text)
        if not m or not w:
            continue
        step = None
        for line in text[w.end() :].splitlines():
            r = row_re.match(line)
            if r and r.group("name") == "step":
                step = (float(r.group("total")), int(r.group("calls")))
                break
        if step:
            rows.append((p.stat().st_mtime, int(m.group(5)), int(m.group(6)), step[0], step[1],
                         float(w.group(1)), "hk" if m.group(3) else "full"))  # fmt: skip
    print("## Eager step-phase time (solo runs, 3 h, CUDA-synced phase timers, in run order)\n")
    print("| order | kick | n | seed | step phase (s) | calls | ms per step | timed wall (s) |")
    print("|---|---|---|---|---|---|---|---|")
    by_n: dict = defaultdict(list)
    for i, (_, n, seed, tot, calls, wall, k) in enumerate(sorted(rows)):
        by_n[n].append(1000 * tot / calls)
        print(f"| {i + 1} | {k} | {n} | {seed} | {tot:.1f} | {calls} | {1000 * tot / calls:.1f} "
              f"| {wall:.0f} |")  # fmt: skip
    print()
    if 32 in by_n:
        ref = np.mean(by_n[32])
        for n, v in sorted(by_n.items()):
            print(f"- n = {n}: {np.mean(v):.1f} ms per step (runs: "
                  f"{', '.join(f'{x:.1f}' for x in v)}), {100 * (np.mean(v) / ref - 1):+.0f}% "
                  "against 32")  # fmt: skip
    print()


def main(argv=None) -> int:
    SUBCOMMANDS = {
        "analyse": cmd_analyse,
        "diagnose": cmd_diagnose,
        "mechanism": cmd_mechanism,
        "nights-table": cmd_nights_table,
        "order-pool": cmd_order_pool,
        "paired-hk": cmd_paired_hk,
        "steady-recip": cmd_steady_recip,
        "switches": cmd_switches,
        "wm": cmd_wm,
        "realmet": cmd_realmet,
        "realmet-switch": cmd_realmet_switch,
        "interface": cmd_interface,
        "gate-values": cmd_gate_values,
        "transient": cmd_transient,
        "recip-coupled": cmd_recip_coupled,
        "count-offset": cmd_count_offset,
        "subcount": cmd_subcount,
        "wm-indep": cmd_wm_indep,
    }
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    if argv[0] not in SUBCOMMANDS:
        raise SystemExit(f"unknown subcommand {argv[0]!r}; one of {', '.join(SUBCOMMANDS)}")
    return SUBCOMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
