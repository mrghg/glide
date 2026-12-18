"""The item-2 attribution table: the sub-step error with one thing switched at a time.

    python scripts/validation/substep/switches.py RECORD_DIR PARTICLE_DIR [--target-layers 0 3]

For each family ``<tag>_n<count>_c<chunk>`` (seed 3, noise coupled within the family) it
prints the target-layer (0-40 m) residence at each count, the coarse count's paired
difference from the fine one (the sub-step error at that switch), and, for switches that
keep production's random draws (same seed, start and count), the paired difference of the
switch from production at each count. Standard errors from per-particle differences, chunks
pooled; N particles per count.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from analyse import load_family, stack

PAIRED_WITH_PRODUCTION = {"sw_free_interface", "sw_lid_interface", "sw_fd_drift_gradient",
                          "sw_no_density_drift", "sw_no_clip", "sw_basal_zero_gradient",
                          "sw_zubl10"}  # fmt: skip


def resid(d: dict) -> np.ndarray:
    return d["res_target_age"].double().sum(1).numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    tags = sorted({re.sub(r"_n\d+_c\d+$", "", f.stem) for f in a.records.glob("*_n*_c*.json")})
    fams = {t: load_family(a.records, a.particles, t) for t in tags}
    prod = fams.get("sw_production", {})
    rows = []
    print("| case | counts (sub-step s) | N | 0-40 m at fine | coarse vs fine, paired | r | "
          "switch vs production at coarse | at fine |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for t, fam in fams.items():
        counts = sorted(fam)
        coarse, fine = counts[0], counts[-1]  # one count so far: vs production only
        chunks = sorted(set(fam[coarse]) & set(fam[fine]))
        spec = fam[fine][chunks[0]]["summary"]["spec"]
        dt = spec["dt"]
        xc, xf = stack(fam, coarse, resid, chunks), stack(fam, fine, resid, chunks)
        d = xc - xf
        if coarse == fine:
            rel = se = r = float("nan")
        else:
            rel, se = d.mean() / xf.mean(), d.std(ddof=1) / math.sqrt(d.size) / xf.mean()
            r = float(np.corrcoef(xc, xf)[0, 1])
        vs = ["—", "—"]
        out = {"case": t, "coarse": coarse, "fine": fine, "dt": dt, "N": int(d.size),
               "fine_mean": float(xf.mean()), "fine_se": float(xf.std(ddof=1) / math.sqrt(xf.size)),
               "rel": float(rel), "se": float(se), "r": r}  # fmt: skip
        if t in PAIRED_WITH_PRODUCTION and prod:
            for i, n in enumerate((coarse, fine)):
                ch = sorted(set(fam[n]) & set(prod.get(n, {})))
                if not ch:
                    continue
                xs, xp = stack(fam, n, resid, ch), stack(prod, n, resid, ch)
                dd = xs - xp
                vs[i] = (f"{100 * dd.mean() / xp.mean():+.2f}% ± "
                         f"{100 * dd.std(ddof=1) / math.sqrt(dd.size) / xp.mean():.2f}%")  # fmt: skip
                out[f"vs_prod_n{n}"] = [float(dd.mean() / xp.mean()),
                                        float(dd.std(ddof=1) / math.sqrt(dd.size) / xp.mean())]  # fmt: skip
        rows.append(out)
        print(f"| {t} | {coarse} ({dt / coarse:.4g}) vs {fine} ({dt / fine:.4g}) | {d.size} | "
              f"{xf.mean():.5g} ± {xf.std(ddof=1) / math.sqrt(xf.size):.2g} | "
              f"{100 * rel:+.2f}% ± {100 * se:.2f}% | {r:+.2f} | {vs[0]} | {vs[1]} |")  # fmt: skip
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
