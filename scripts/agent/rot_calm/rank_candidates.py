"""Rank the scan windows (scan_calm.py output) by weak, turning wind under Hanna-stable
or neutral conditions. h/L per hour from ERA5 sshf (J m-2 per hour, downward positive),
ustar and BLH, as GLIDE's obukhov_length does (T = 280 K, rho = 1.25 kg m-3); the
regimes are h/L > 1 stable, h/L < -1 unstable, neutral between (GLIDE thresholds).

usage: rank_candidates.py <scan_dir>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = Path(sys.argv[1])
win = pd.read_csv(d / "windows.csv", parse_dates=["release_time"])
rows = []
for f in sorted(d.glob("series_*.csv")):
    s = pd.read_csv(f, parse_dates=["time"], index_col="time")
    H = -s.sshf / 3600.0  # upward W m-2
    L = (
        -(s.ustar.clip(lower=0.01) ** 3)
        * 280
        * 1.25
        * 1005
        / (0.4 * 9.81 * H.where(H.abs() > 1e-10))
    )
    hl = (s.blh / L).fillna(0.0)
    reg = np.where(hl > 1, "S", np.where(hl < -1, "U", "N"))
    site = f.stem.split("_")[1]
    for k in range(12, len(s)):
        w = slice(k - 12, k + 1)
        r = reg[w]
        rows.append(
            {
                "site": site,
                "release_time": s.index[k],
                "frac_stable": (r == "S").mean(),
                "frac_neutral": (r == "N").mean(),
                "frac_unstable": (r == "U").mean(),
                "regimes": "".join(r),
            }
        )
reg = pd.DataFrame(rows)
m = win.merge(reg, on=["site", "release_time"])
m.to_csv(d / "windows_regime.csv", index=False)
c = m[(m.mean_speed < 3.0) & (m.dir_range_deg > 90) & (m.frac_unstable <= 0.25)]
c = c.sort_values("mean_speed")
c.to_csv(d / "candidates_regime.csv", index=False)
cols = [
    "site",
    "release_time",
    "mean_speed",
    "min_speed",
    "frac_lt2",
    "dir_range_deg",
    "turn_cum_deg",
    "blh_mean",
    "ustar_mean",
    "frac_stable",
    "frac_neutral",
    "regimes",
]
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(c.groupby("site").size())
    print(c[cols].head(50).to_string())
