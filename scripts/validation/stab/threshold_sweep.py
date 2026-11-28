"""Task STAB (1): the one-sided profiles at the h/L thresholds, by height (formula only).

    PYTHONPATH=<worktree>/src .venv/bin/python scripts/validation/stab/threshold_sweep.py [out.csv]

For one column (latitude, h, u*) evaluates GLIDE's stable, neutral and unstable
boundary-layer sigma_w, T_Lw (FLEXPART floor 30 s) and K = sigma_w^2 T_Lw at a set of
heights, with the unstable side at h/L = -1 (w* = u* / kappa^(1/3)), and the neutral
side with GLIDE's |f| and with FLEXPART's 1e-4 s-1. The review's check value is
sigma_w = 0.195 / 0.277 / 0.410 m/s at 45 deg, h = 1000 m, z = 500 m, u* = 0.3 m/s.
"""

from __future__ import annotations

import sys

import pandas as pd
import torch

import lpdm.turbulence.hanna as H


def main() -> None:
    rows = []
    for lat, h, us in [
        (45.0, 1000.0, 0.3),
        (53.3, 500.0, 0.3),
        (53.3, 1000.0, 0.5),
        (46.5, 2000.0, 0.3),
    ]:
        for zh in (0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9):
            z = torch.tensor([zh * h], dtype=torch.float64)
            hh = torch.tensor([h], dtype=torch.float64)
            u = torch.tensor([us], dtype=torch.float64)
            la = torch.tensor([lat], dtype=torch.float64)
            st = H._in_bl_stable(z, hh, u)
            nu = H._in_bl_neutral(z, u, H.coriolis_parameter(la))
            nf = H._in_bl_neutral(z, u, torch.tensor([1e-4], dtype=torch.float64))
            un = H._in_bl_unstable(z, hh, u, u / H.KARMAN ** (1 / 3), torch.tensor([-1.0]))
            r = {"lat": lat, "h": h, "ustar": us, "z_over_h": zh}
            for name, v in (("S", st), ("N", nu), ("Nf1e4", nf), ("U", un)):
                sw = float(v[2].clamp(min=H.SIGMA_MIN_M_S))
                tl = float(v[5].clamp(min=H.T_LW_FLOOR_FLEXPART_S))
                r[f"sw_{name}"], r[f"tlw_{name}"], r[f"K_{name}"] = sw, tl, sw * sw * tl
            rows.append(r)
    df = pd.DataFrame(rows).round(4)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.to_string(index=False))
    if len(sys.argv) > 1:
        df.to_csv(sys.argv[1], index=False)


if __name__ == "__main__":
    main()
