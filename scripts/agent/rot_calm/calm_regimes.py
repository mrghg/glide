"""Count scanned site-hours with a weak wind (9-cell mean speed < 1 and < 2 m/s at the
inlet's model level) by Hanna regime (h/L from ERA5, as rank_candidates.py).

usage: calm_regimes.py <scan_dir>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

rows = []
for f in sorted(Path(sys.argv[1]).glob("series_*.csv")):
    s = pd.read_csv(f, parse_dates=["time"], index_col="time")
    H = -s.sshf / 3600.0
    L = (
        -(s.ustar.clip(lower=0.01) ** 3)
        * 280
        * 1.25
        * 1005
        / (0.4 * 9.81 * H.where(H.abs() > 1e-10))
    )
    hl = (s.blh / L).fillna(0.0)
    reg = np.where(hl > 1, "stable", np.where(hl < -1, "unstable", "neutral"))
    for thr in (1.0, 2.0):
        weak = s.speed_cellmean < thr
        for r in ("stable", "neutral", "unstable"):
            rows.append(
                {
                    "site": f.stem.split("_")[1],
                    "thr": thr,
                    "regime": r,
                    "hours": int((weak & (reg == r)).sum()),
                    "of": len(s),
                }
            )
d = pd.DataFrame(rows)
print(d.pivot_table(index=["thr", "site"], columns="regime", values="hours").to_string())
print(d.groupby(["thr", "regime"]).hours.sum().unstack().to_string())
print("site-hours scanned:", d.groupby("site").of.first().sum())
