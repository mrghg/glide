"""HTURB: the column test's worst z-score (|<u'^2/sigma^2> - 1| / SE over steps,
bands, components) per regime, frame and switch; and the top-band values at 1 h.
Run from the repository root: PYTHONPATH=src:. python scripts/validation/hturb/column_scores.py
"""

import torch

import lpdm
from tests.test_horizontal_gradient import NEUTRAL, STABLE, _column, _worst_z

print("lpdm from", lpdm.__file__)
torch.set_num_threads(8)
for name, regime in (("stable", STABLE), ("neutral", NEUTRAL)):
    for frame in ("grid", "wind"):
        for legacy in (False, True):
            hist = _column(regime, frame=frame, legacy=legacy)
            worst, where = _worst_z(hist)
            top = hist[-1][3]
            ft = hist[-1][4]
            print(
                f"{name:8s} {frame:5s} legacy={legacy!s:5s} worst z {worst:6.1f} at "
                f"(step, band, comp, n, value) {where}; 1 h: 0.75h-h n={top[0]} u {top[1]:.3f} "
                f"v {top[2]:.3f}; above h n={ft[0]} u {ft[1]:.3f} v {ft[2]:.3f}",
                flush=True,
            )
