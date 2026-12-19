"""The derived sub-step bias of the well-mixed state in a closed column, by layer.

    python scripts/validation/substep/mechanism.py [--column fixed:376.6,0.515,-51.4] ...

The sub-step adds the drift kick Δ·D to w' and moves the particle with the new w', so the
drift's displacement in one sub-step is D·Δ² where the exact one is D·Δ²/2. In the
well-mixed state (E[1 + w'²/σ_w²] = 2) the excess acts as a mean velocity
v_s = (Δ/2)·∂σ_w²/∂z. Zero net flux with K = σ_w²·T_Lw gives
∂ ln p/∂z = (Δ / 2T_Lw)·∂ ln σ_w²/∂z (the density part of the drift is left out). This
prints the layer means of p/mean(p) over [0, h] for two sub-step lengths and their
difference, in the layers of ``wm.py``, to set beside its measured paired column.
σ_w and T_Lw are the scheme's own regime functions with the FLEXPART T_Lw floor (30 s).
Derived, not measured.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--column", default="fixed:376.6,0.515,-51.4",
                    help="fixed:<h>,<u*>,<H W/m2 upward> (the 00 UTC TAC column by default)")  # fmt: skip
    ap.add_argument("--dt", type=float, default=60.0)
    ap.add_argument("--counts", type=int, nargs=2, default=(32, 128))
    a = ap.parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())
