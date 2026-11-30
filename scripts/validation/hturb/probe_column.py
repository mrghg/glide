"""HTURB probe (decision 0035): normalised horizontal velocity variance
u'^2/sigma_u^2 and v'^2/sigma_v^2 in a horizontally uniform column (stable and
neutral), production against the private A/B switch
``_no_horizontal_gradient_correction`` (the behaviour before 0035).

Particles start in [10 m, 0.95 h] with velocities from the Eulerian distribution
and run 1 h of 60 s steps (dynamic path, 16 sub-steps); the top of the boundary
layer is open. Printed every 10 steps: the mean over all particles and in bands
of z/h. Run from the repository root:

    PYTHONPATH=src:. .venv/bin/python scripts/validation/hturb/probe_column.py [n] [steps]
"""

from __future__ import annotations

import math
import sys

import torch

import lpdm
import lpdm.turbulence.hanna as H
from lpdm.turbulence import HannaScheme
from tests.test_horizontal_frame import NEUTRAL, STABLE, _met, _particles, _run

WIND = (3.0, 4.0)  # m/s; along-wind = (0.6, 0.8)
BANDS = ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 9.0))


def main() -> None:
    print("lpdm from", lpdm.__file__)
    torch.set_num_threads(8)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    axes = torch.tensor([[0.6], [0.8]]).expand(2, n)
    for regime_name, regime in (("stable", STABLE), ("neutral", NEUTRAL)):
        blh, ustar, shf = regime
        for frame in ("grid", "wind"):
            for legacy in (True, False):
                scheme = HannaScheme(horizontal_frame=frame, static_substeps=False)
                scheme._no_horizontal_gradient_correction = legacy
                met = _met(*WIND, regime=regime)
                z0 = torch.linspace(10.0, 0.95 * blh, n)
                one = torch.ones(n)
                L = H.obukhov_length(ustar * one, shf * one, 280.0 * one, 101325.0 * one)
                su, sv, sw, *_ = H.in_bl_sigma_TL(
                    z0, blh * one, ustar * one, 0 * one, blh / L, 0 * one
                )
                sig0 = torch.stack([su, sv, sw], dim=1).clamp(min=H.SIGMA_MIN_M_S)
                gen = torch.Generator().manual_seed(3)
                state0 = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
                state0["sigma_last"] = sig0
                for i, key in enumerate(("u_prime", "v_prime", "w_prime")):
                    state0[key] = sig0[:, i] * torch.randn(n, generator=gen)
                if frame == "wind":
                    state0["u_prime"], state0["v_prime"] = HannaScheme._wind_to_grid(
                        state0["u_prime"], state0["v_prime"], axes
                    )
                rows = []

                def record(step, p, state, frame=frame, rows=rows, blh=blh):
                    sig = state["sigma_last"]
                    u, v = state["u_prime"], state["v_prime"]
                    if frame == "wind":
                        u, v = HannaScheme._grid_to_wind(u, v, axes)
                    nu = (u / sig[:, 0]).pow(2)
                    nv = (v / sig[:, 1]).pow(2)
                    z = p[:, 2]
                    out = []
                    for lo, hi in BANDS:
                        m = (z >= lo * blh) & (z < hi * blh)
                        k = int(m.sum())
                        out.append(
                            (
                                k,
                                float(nu[m].mean()) if k else math.nan,
                                float(nv[m].mean()) if k else math.nan,
                            )
                        )
                    rows.append((step, float(nu.mean()), float(nv.mean()), out))

                _run(
                    scheme, met, _particles(n, z0), steps=steps, record=record, state=state0, seed=7
                )
                print(f"== {regime_name} frame={frame} legacy={legacy}")
                for step, mu, mv, out in rows:
                    if step % 10 == 9 or step == 0:
                        bands = " ".join(f"[{k:5d} {a:5.2f} {b:5.2f}]" for k, a, b in out)
                        print(f"  step {step:2d} all u {mu:.3f} v {mv:.3f} | z/h bands {bands}")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
