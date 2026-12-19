"""Steady-column reciprocity: backward V_R·(residence in S) against forward V_S·(residence in R).

    python scripts/validation/substep/steady_recip.py RECORD_DIR PREFIX [PREFIX ...]

For each ``PREFIX`` (e.g. ``steady``, ``steadyhk``) it pools the chunks of
``<PREFIX>_b_n<count>_c<k>.json`` (backward from the receptor row R, residence in the source
layer S over the run) and ``<PREFIX>_f_n<count>_c<k>.json`` (forward from S, residence in R),
and prints V_R·b, V_S·f and their ratio per count; in a steady column the theorem makes the
ratio 1. Chunks are independent; SEs from each record's own particle SE.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    rec = Path(sys.argv[1])
    for prefix in sys.argv[2:]:
        got = {"b": defaultdict(list), "f": defaultdict(list)}
        for f in sorted(rec.glob(f"{prefix}_[bf]_n*_c*.json")):
            m = re.match(rf"{prefix}_([bf])_n(\d+)_c\d+$", f.stem)
            if not m:
                continue
            d = json.loads(f.read_text())
            s = d["spec"]
            vol = s["z_hi"] - s["z_lo"]  # the release layer's depth (per unit area)
            got[m.group(1)][int(m.group(2))].append(
                (d["res_target"][0] * vol, d["res_target"][1] * vol)
            )
        print(f"{prefix}: | count | backward V_R·b (chunks) | forward V_S·f (chunks) | B/F |")
        for n in sorted(set(got["b"]) | set(got["f"])):
            out = []
            for k in ("b", "f"):
                xs = got[k].get(n, [])
                if xs:
                    m = sum(x[0] for x in xs) / len(xs)
                    se = math.sqrt(sum(x[1] ** 2 for x in xs)) / len(xs)
                    out.append((m, se, len(xs)))
                else:
                    out.append(None)
            cells = [f"{o[0]:.0f} ± {o[1]:.0f} ({o[2]})" if o else "—" for o in out]
            ratio = "—"
            if all(out):
                r = out[0][0] / out[1][0]
                rse = r * math.hypot(out[0][1] / out[0][0], out[1][1] / out[1][0])
                ratio = f"{r:.3f} ± {rse:.3f}"
            print(f"| {n} | {cells[0]} | {cells[1]} | {ratio} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
