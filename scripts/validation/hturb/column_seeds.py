"""HTURB: calibrate the column test's worst z-score over seeds (production, grid
frame; the wind frame is the same run rotated in a uniform column).
Run from the repository root: PYTHONPATH=src:. python scripts/validation/hturb/column_seeds.py
"""

import torch

import lpdm
from tests.test_horizontal_gradient import NEUTRAL, STABLE, _column, _worst_z

print("lpdm from", lpdm.__file__)
torch.set_num_threads(8)
for name, regime in (("stable", STABLE), ("neutral", NEUTRAL)):
    zs = []
    for k in range(8):
        worst, where = _worst_z(
            _column(regime, frame="grid", legacy=False, seeds=(100 + k, 200 + k))
        )
        zs.append(worst)
        print(f"{name} seeds ({100 + k}, {200 + k}): worst z {worst:.2f} {where}", flush=True)
    print(f"{name}: max {max(zs):.2f}, mean {sum(zs) / len(zs):.2f}", flush=True)
