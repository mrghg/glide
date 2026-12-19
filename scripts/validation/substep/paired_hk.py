"""Production against half kick on a real night, paired by member.

    python scripts/validation/substep/paired_hk.py PROD_32.json PROD_128.json HK_32.json HK_128.json

The four ``run_nights.py`` records share the seed, members and batch layout, so member i of
every run starts from the same release positions. Per site (0-40 m footprint): the 32-vs-128
error of each scheme, their difference (production − half kick), the share of production's
error the half kick removes, and half kick at 128 against production at 128. SEs by the
jackknife over the members (Student's t with n − 1 dof for intervals). Checks that the
records' settings agree before pairing.
"""

from __future__ import annotations

import json
import sys

import numpy as np


def load(p):
    with open(p) as fh:
        r = json.load(fh)
    o = r["observables"]
    out: dict[str, list] = {}
    for i, nm in enumerate(o["names"]):
        out.setdefault(nm.rsplit("_", 1)[0], []).append(o["layers_s_m3_kg"][i][0])
    return r, {k: np.asarray(v, dtype=float) for k, v in out.items()}


def main() -> int:
    recs = [load(p) for p in sys.argv[1:5]]
    keys = ("hours", "dt_seconds", "seed", "members", "n_particles")
    sett = [{k: r[0].get("settings", {}).get(k) for k in keys} for r in recs]
    names = [r[0]["observables"]["names"] for r in recs]
    if any(s != sett[0] for s in sett) or any(n != names[0] for n in names):
        print("settings or member names differ:", sett)
        return 1
    print(f"settings {sett[0]}; members per site {len(next(iter(recs[0][1].values())))}")
    (_, p32), (_, p128), (_, h32), (_, h128) = recs
    print("| site | production 32 vs 128 | half kick 32 vs 128 | production − half kick | "
          "share removed | half kick 128 / production 128 − 1 |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    for s in sorted(p128):
        n = p128[s].size

        def stat(sel, s=s):
            ep = p32[s][sel].mean() / p128[s][sel].mean() - 1
            eh = h32[s][sel].mean() / h128[s][sel].mean() - 1
            return np.array(
                [ep, eh, ep - eh, (ep - eh) / ep, h128[s][sel].mean() / p128[s][sel].mean() - 1]
            )

        full = stat(np.ones(n, bool))
        jk = np.array([stat(np.arange(n) != i) for i in range(n)])
        se = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
        c = [f"{100 * full[i]:+.2f}% ± {100 * se[i]:.2f}%" for i in (0, 1, 2)]
        print(f"| {s} | {c[0]} | {c[1]} | {c[2]} | {100 * full[3]:.0f}% ± {100 * se[3]:.0f}% | "
              f"{100 * full[4]:+.2f}% ± {100 * se[4]:.2f}% |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
