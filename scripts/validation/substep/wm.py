"""Closed-column well-mixed check (task A5a item 2b): residence per metre by layer.

    python scripts/validation/substep/wm.py RECORD_DIR PARTICLE_DIR PREFIX [--ref 128]

The runs start uniform in height in [0, h] under a lid at h. Each particle is weighted by
ρ(z0) / mean ρ (its start height regenerated from the run's seed), so the weighted start is
the well-mixed state (density ∝ ρ), which a well-mixed-consistent scheme keeps for all time.
In that state the expected residence dt/ρ per metre is the same in every layer, so each
layer's weighted residence per metre over the column's is 1 for an exact scheme: the table
gives that ratio at each count (weighted particle means; SE over particles) and the paired
difference of the ratio from the reference count (coupled noise; chunks pooled).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from analyse import load_family
from column import CHANNELS, R_D, RunSpec, _thermo, column_of, levels  # noqa: F401


def start_weights(spec: dict) -> np.ndarray:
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("prefix")
    ap.add_argument("--ref", type=int, default=128)
    a = ap.parse_args()
    fam = load_family(a.records, a.particles, a.prefix)
    counts = sorted(fam)
    chunks = sorted(set.intersection(*(set(fam[n]) for n in counts)))
    spec0 = fam[counts[0]][chunks[0]]["summary"]["spec"]
    h = spec0["z_hi"]
    edges = np.array(fam[counts[0]][chunks[0]]["summary"]["z_edges"])
    top = np.minimum(edges[1:], h)
    thick = np.clip(top - edges[:-1], 0.0, None)
    inside = thick > 0
    ratio = {}
    for n in counts:
        parts = []
        for c in chunks:
            d = fam[n][c]
            w = start_weights(d["summary"]["spec"])
            r = d["res_layer"].double().numpy()[:, inside] * w[:, None]
            parts.append(r)
        r = np.concatenate(parts)  # [N, layers]
        col_mean = r.sum(1).mean() / h
        ratio[n] = r / thick[inside] / col_mean  # per particle contributions to the ratio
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


if __name__ == "__main__":
    raise SystemExit(main())
