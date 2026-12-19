"""Order on real meteorology from the item-4 records: R = (e32 − e128)/(e64 − e128) per site.

    python scripts/validation/substep/order_pool.py ITEM4_DIR [A5_RECORD_DIR]

e_n is the 0-40 m footprint at n sub-steps. For an error c·Δ^p, R = (4^p − 1)/(2^p − 1)
= 2^p + 1, so p = log2(R − 1). Jackknife SE over the 16 members per site; inverse-variance
pooled over the TAC rows whose jackknife SE is below 5 (this leaves out only 25 Jan 185 m,
SE 28). Single rows are printed too; they cannot fix p on their own.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np


def sites(rec, keep=None):
    o = rec["observables"]
    out: dict[str, list] = {}
    for i, nm in enumerate(o["names"]):
        s = nm.rsplit("_", 1)[0]
        if keep is None or s.startswith(keep):
            out.setdefault(s, []).append(o["layers_s_m3_kg"][i][0])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def main() -> int:
    d = Path(sys.argv[1])
    nights: dict[str, dict[int, dict]] = {}
    for f in d.glob("realmet_*_night????????.json"):
        m = re.search(r"_n(\d+)_.*_night(\d{8})\.json$", f.name)
        nights.setdefault(m.group(2), {})[int(m.group(1))] = sites(json.loads(f.read_text()))
    if len(sys.argv) > 2:
        a5 = {}
        for n in (32, 64, 128):
            f = Path(sys.argv[2]) / f"realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s42.json"
            a5[n] = sites(json.loads(f.read_text()), keep="TACn")
        nights["20240117(A5)"] = a5
    rows = []
    print("| night | site | R = (e32 − e128)/(e64 − e128) | implied p |")
    print("|---|---|---|---|")
    for night in sorted(nights):
        r = nights[night]
        if not all(n in r for n in (32, 64, 128)):
            continue
        for s in sorted(r[128]):
            k = r[128][s].size

            def ratio(sel, r=r, s=s):
                m = {n: r[n][s][sel].mean() for n in (32, 64, 128)}
                return (m[32] - m[128]) / (m[64] - m[128])

            full = ratio(np.ones(k, bool))
            jk = np.array([ratio(np.arange(k) != i) for i in range(k)])
            se = math.sqrt((k - 1) / k * ((jk - jk.mean()) ** 2).sum())
            p = math.log2(full - 1) if full > 1 else float("nan")
            print(f"| {night} | {s} | {full:.2f} ± {se:.2f} | {p:.2f} |")
            if s.startswith("TAC") and se < 5:
                rows.append((full, se))
    w = np.array([1 / s**2 for _, s in rows])
    m = float((w * np.array([r for r, _ in rows])).sum() / w.sum())
    se = 1 / math.sqrt(w.sum())
    p, lo, hi = (math.log2(x - 1) for x in (m, m - se, m + se))
    print(
        f"pooled over {len(rows)} TAC rows: R = {m:.2f} ± {se:.2f}; p = {p:.2f} ({lo:.2f}-{hi:.2f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
