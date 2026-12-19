"""Which particles carry the difference between two sub-step counts (task A5a item 2).

    python scripts/validation/substep/diagnose.py RECORD_DIR PARTICLE_DIR PREFIX COARSE FINE

For a coupled family (``PREFIX_n<count>_c<chunk>``) the coarse and the fine run share each
particle's Brownian path, so the per-particle difference of the target-layer residence can
be attributed to groups of particles: by the age at which the particle (in the fine run) is
first inside the boundary layer, by the fraction of its residence spent inside it, and by
the age band in which the residence is counted. Each row gives the group's share of the
particles, its paired difference relative to the fine run's total target residence, and the
standard error (independent particles).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from analyse import load_family, stack


def table(title: str, groups: list[tuple[str, np.ndarray]], d: np.ndarray, total: float) -> None:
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("coarse", type=int)
    ap.add_argument("fine", type=int)
    a = ap.parse_args()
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
    table("By the age at which the particle is first inside the boundary layer (fine run)",
          groups, d, total)  # fmt: skip
    q = [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0001]
    groups = [(f"BL fraction {lo:g}-{min(hi, 1):g}", (frac_bl >= lo) & (frac_bl < hi))
              for lo, hi in zip(q[:-1], q[1:], strict=True)]  # fmt: skip
    table("By the fraction of the particle's residence inside the boundary layer (fine run)",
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


if __name__ == "__main__":
    raise SystemExit(main())
