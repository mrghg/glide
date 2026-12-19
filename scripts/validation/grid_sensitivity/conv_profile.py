"""Task A5A-GRID, step 4 (offline): where the backward convection takes particles
from, on each grid.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/conv_profile.py OUT_JSON \
        [--grids 40,80,160,240] [--every-hours 6]

For the firing columns of the receptor box (as ``conv_offline.py``), the production
backward transition over one met interval gives, for a particle at height z (host
layer: its nearest level), the probability ``P_bl(z)`` of being sent into the
boundary-layer source levels (below the LCL level), and the probability of
leaving its layer at all. Both are sampled on a common height axis, relative to
the column's LCL height, and averaged over columns and windows. The entrainment
is mass-weighted, so where particles land in the boundary layer does not depend on
the grid; the detrainment weights are linear in level index between LCL and LNB,
so where they are taken from may.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from conv_offline import BOX, MAX_COLUMNS  # noqa: E402
from ft_offline import DEFAULT_CACHE, window_path  # noqa: E402

Z_REL = np.arange(0.0, 6000.0, 25.0)  # height above the column's LCL level (m)


def profile(window) -> dict:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    conv = EmanuelReducedConvection()
    cols = conv.column_state(window, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
    lon2, lat2 = np.meshgrid(np.asarray(window.metadata.lon), np.asarray(window.metadata.lat))
    in_box = ((lon2 >= BOX["lon"][0]) & (lon2 <= BOX["lon"][1])
              & (lat2 >= BOX["lat"][0]) & (lat2 <= BOX["lat"][1])).ravel()  # fmt: skip
    idx = np.flatnonzero(cols.fires.numpy() & in_box)
    if idx.size > MAX_COLUMNS:
        idx = np.sort(np.random.default_rng(0).choice(idx, MAX_COLUMNS, replace=False))
    use = torch.as_tensor(idx)
    prob = conv.transition_matrices(cols, use).double().numpy()  # [U, Z, Z]
    h = cols.height_m[use].double().numpy()
    lcl = cols.i_lcl[use].numpy()
    lnb = cols.i_lnb[use].numpy()
    p_bl_all, p_leave_all, z_lcl, z_lnb = [], [], [], []
    for u in range(idx.size):
        k = lcl[u]
        p_bl = prob[u, :, :k].sum(axis=1)  # per host level
        p_leave = 1.0 - np.diagonal(prob[u])
        z = h[u]
        zq = z[k] + Z_REL
        # Host level of a particle at zq: its nearest level.
        up = np.clip(np.searchsorted(z, zq), 1, z.size - 1)
        host = np.where(zq - z[up - 1] < z[up] - zq, up - 1, up)
        p_bl_all.append(p_bl[host])
        p_leave_all.append(p_leave[host])
        z_lcl.append(z[k])
        z_lnb.append(z[lnb[u]])
    return {"n_columns": int(idx.size), "p_bl": np.mean(p_bl_all, axis=0).tolist(),
            "p_leave": np.mean(p_leave_all, axis=0).tolist(),
            "z_lcl_median": float(np.median(z_lcl)), "z_lnb_median": float(np.median(z_lnb))}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"z_rel": Z_REL.tolist(), "grids": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        per = []
        for when in times:
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            per.append(profile(w) | {"when": when})
            del w
        p_bl = np.mean([p["p_bl"] for p in per], axis=0)
        res["grids"][str(g)] = {"windows": per, "p_bl_mean": p_bl.tolist(),
                                "p_leave_mean": np.mean([p["p_leave"] for p in per], axis=0).tolist()}  # fmt: skip
        sel = {f"{a}-{b}": float(p_bl[(a <= Z_REL) & (b > Z_REL)].mean())
               for a, b in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000))}  # fmt: skip
        print(f"L{g}: P_bl by height above LCL {sel}; LCL {np.median([p['z_lcl_median'] for p in per]):.0f} m, "
              f"LNB {np.median([p['z_lnb_median'] for p in per]):.0f} m", flush=True)  # fmt: skip
    args.out.write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
