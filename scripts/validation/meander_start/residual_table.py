"""(B − F)/F per source from ``residual_study.py`` records and/or ``run_synthetic.py``
records (task MEANDERFIX, sub-task "residual").

    python scripts/validation/meander_start/residual_table.py --bwd B.json [B2.json ...] \
        --fwd F.json [F2.json ...] [--shift -300] [--label TEXT]

Backward members are pooled over the ``--bwd`` files (a ``run_synthetic`` record
contributes its zero-start members); forward means are pooled over the ``--fwd``
files weighted by particle count (a ``residual_study`` record contributes the
column shift ``--shift``; a ``run_synthetic`` record its only forward). The
standard error treats B (over members) and F (over particles) as independent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SOURCES = [f"{b}/{r}" for b in ("upwind", "downwind") for r in ("wide", "axis", "flank")]


def bwd_members(paths: list[Path]) -> dict[str, np.ndarray]:
    out: dict[str, list] = {k: [] for k in SOURCES}
    for p in paths:
        r = json.loads(p.read_text())
        src = r["sources"] if r.get("kind") == "bwd" else r["backward"]["zero"]["sources"]
        for k in SOURCES:
            out[k] += src[k]["members"]
    return {k: np.asarray(v) for k, v in out.items()}


def fwd_rows(paths: list[Path], shift: float) -> dict[str, tuple[float, float, int]]:
    acc: dict[str, list] = {k: [] for k in SOURCES}
    for p in paths:
        r = json.loads(p.read_text())
        if r.get("kind") == "fwd":
            for band, by_shift in r["bands"].items():
                for row, v in by_shift[str(float(shift))].items():
                    acc[f"{band}/{row}"].append((v["mean"], v["se"], v["n"]))
        else:
            for k in SOURCES:
                v = r["forward"][k]
                acc[k].append((v["mean"], v["se"], v["n"]))
    out = {}
    for k, vals in acc.items():
        if not vals:
            continue
        n = np.array([v[2] for v in vals], float)
        w = n / n.sum()
        out[k] = (
            float(np.dot(w, [v[0] for v in vals])),
            float(np.sqrt(np.sum((w * np.array([v[1] for v in vals])) ** 2))),
            int(n.sum()),
        )
    return out


def rel(b: np.ndarray, f: tuple[float, float, int]) -> tuple[float, float]:
    bm, bse = b.mean(), b.std(ddof=1) / np.sqrt(b.size)
    fm, fse = f[0], f[1]
    d = bm / fm - 1
    return float(d), float((1 + d) * np.hypot(bse / bm, fse / fm))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bwd", type=Path, nargs="+", required=True)
    ap.add_argument("--fwd", type=Path, nargs="+", required=True)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    b = bwd_members(a.bwd)
    f = fwd_rows(a.fwd, a.shift)
    k0 = next(k for k in SOURCES if k in f)
    print(f"{a.label} (shift {a.shift:g} m; {b[k0].size} members; "
          f"forward {f[k0][2]:,} per band)")  # fmt: skip
    print("| source | B (ppb) | F (ppb) | (B − F)/F |")
    print("|---|---|---|---|")
    for k in SOURCES:
        if k not in f or f[k][0] <= 0 or b[k].mean() <= 0:
            continue
        d, se = rel(b[k], f[k])
        bse = b[k].std(ddof=1) / np.sqrt(b[k].size)
        print(f"| {k} | {b[k].mean() * 1e9:.4f} ± {bse * 1e9:.4f} "
              f"| {f[k][0] * 1e9:.4f} ± {f[k][1] * 1e9:.4f} | {d:+.2%} ± {se:.2%} |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
