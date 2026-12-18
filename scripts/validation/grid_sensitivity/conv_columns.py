"""Task A5A-GRID, step 4 (offline): convection column diagnostics on six A5 grids.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/conv_columns.py [OUT_JSON]

For the firing columns of the receptor box (``conv_offline.BOX``) in 9 saved met
windows (every 6 h; A5's cache, read only): the firing share, the median LCL and
LNB heights, the mean cloud depth and the mean cloud-base flux, by the production
``EmanuelReducedConvection.column_state``. Prints one line per grid and, with
OUT_JSON, writes the per-window values (the record).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
from conv_offline import BOX
from ft_offline import DEFAULT_CACHE, window_path

from lpdm.convection.emanuel import EmanuelReducedConvection

torch.set_grad_enabled(False)
times = (
    [f"20240115T{h:02d}00" for h in range(13, 24)]
    + [f"20240116T{h:02d}00" for h in range(24)]
    + [f"20240117T{h:02d}00" for h in range(14)]
)
times = times[::6]
record = {"box": BOX, "windows": times, "grids": {}}
for g in (40, 60, 80, 120, 160, 240):
    zl, zn, dep, nf, mb = [], [], [], [], []
    for t in times:
        w = torch.load(window_path(DEFAULT_CACHE, g, t), weights_only=False)
        conv = EmanuelReducedConvection()
        c = conv.column_state(w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
        lon2, lat2 = np.meshgrid(np.asarray(w.metadata.lon), np.asarray(w.metadata.lat))
        box = (
            (lon2 >= BOX["lon"][0])
            & (lon2 <= BOX["lon"][1])
            & (lat2 >= BOX["lat"][0])
            & (lat2 <= BOX["lat"][1])
        ).ravel()
        f = c.fires.numpy() & box
        h = c.height_m.numpy()
        il = c.i_lcl.numpy()
        inb = c.i_lnb.numpy()
        idx = np.flatnonzero(f)
        zl.append(np.median(h[idx, il[idx]]))
        zn.append(np.median(h[idx, inb[idx]]))
        dep.append(np.mean(c.cloud_depth_m.numpy()[idx]))
        nf.append(f.sum() / box.sum())
        mb.append(c.m_b.numpy()[idx].mean())
        del w
    record["grids"][str(g)] = {
        "fire_share": [float(x) for x in nf],
        "z_lcl_median_m": [float(x) for x in zl],
        "z_lnb_median_m": [float(x) for x in zn],
        "cloud_depth_mean_m": [float(x) for x in dep],
        "m_b_mean_kg_m2_s": [float(x) for x in mb],
    }
    print(
        g,
        f"fire {np.mean(nf):.3f}  z_lcl med {np.mean(zl):.0f}  z_lnb med {np.mean(zn):.0f}  mean depth {np.mean(dep):.0f}  mb {np.mean(mb):.5f}",
        flush=True,
    )

if len(sys.argv) > 1:
    for key in ("m_b_mean_kg_m2_s", "z_lnb_median_m", "z_lcl_median_m", "fire_share"):
        a = np.asarray(record["grids"]["40"][key])
        b = np.asarray(record["grids"]["240"][key])
        r = a / b - 1.0
        record.setdefault("paired_40_vs_240", {})[key] = {
            "mean_rel": float(r.mean()),
            "se": float(r.std(ddof=1) / np.sqrt(r.size)),
            "n_windows": int(r.size),
        }
        print(
            f"40 vs 240, {key}: {r.mean():+.2%} ± {r.std(ddof=1) / np.sqrt(r.size):.2%} (paired by window)"
        )
    Path(sys.argv[1]).write_text(json.dumps(record, indent=1))
