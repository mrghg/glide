"""HTURB (decision 0035): the horizontal turbulent spread in the idealised stable
column with and without the correction, same seeds. The dynamic step path does not
advect, so the displacement is turbulent only. 20,000 particles started in
[10 m, 0.95 h] in equilibrium; after 10, 30 and 60 min, the standard deviation (m)
of the along-wind and cross-wind displacement for the particles that started in
each quarter of the boundary layer. Grid frame: the column is horizontally
uniform, so along/cross are east/north here.

    PYTHONPATH=src:. python scripts/validation/hturb/column_spread.py [seeds...]
"""

from __future__ import annotations

import sys

import numpy as np
import torch

import lpdm
from lpdm.turbulence import HannaScheme
from tests.test_horizontal_gradient import LAT0, NEUTRAL, STABLE, _equilibrium_start, _met, _run

M_LAT = 110540.0
M_LON = 111320.0


def spread(regime, legacy: bool, seed: int):
    n = 20_000
    scheme = HannaScheme(horizontal_frame="grid", static_substeps=False)
    scheme._no_horizontal_gradient_correction = legacy
    p, state = _equilibrium_start(scheme, regime, n, frame="grid", seed=seed)
    z0 = p[:, 2].clone()
    out = {}

    def record(k, p, st):
        if k + 1 in (10, 30, 60):
            x = (p[:, 0].double()) * M_LON * np.cos(np.deg2rad(LAT0))
            y = (p[:, 1].double() - LAT0) * M_LAT
            rows = []
            for q in range(4):
                m = (z0 >= q * 0.25 * regime[0]) & (z0 < (q + 1) * 0.25 * regime[0])
                rows.append((float(x[m].std()), float(y[m].std())))
            out[k + 1] = rows

    _run(scheme, _met(regime), p, state, steps=60, seed=seed + 1000, record=record)
    return out


def main() -> None:
    print("lpdm from", lpdm.__file__)
    torch.set_num_threads(4)
    seeds = [int(s) for s in sys.argv[1:]] or [3, 4, 5]
    for name, regime in (("stable", STABLE), ("neutral", NEUTRAL)):
        res = {lg: [spread(regime, lg, s) for s in seeds] for lg in (False, True)}
        print(
            f"== {name}: std of displacement (m), corrected / uncorrected, ratio "
            f"(mean ± sd over seeds {seeds}), by start quarter of h"
        )
        for t in (10, 30, 60):
            for q in range(4):
                for c, lab in ((0, "along"), (1, "cross")):
                    a = np.array([r[t][q][c] for r in res[False]])
                    b = np.array([r[t][q][c] for r in res[True]])
                    ratio = a / b
                    print(
                        f"  t {t:2d} min  z0/h {q * 0.25:.2f}-{(q + 1) * 0.25:.2f}  {lab}: "
                        f"{a.mean():8.1f} / {b.mean():8.1f}  ratio {ratio.mean():.3f} ± "
                        f"{ratio.std(ddof=1):.3f}"
                    )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
