"""The item-4 frequency table: 32 and 64 against 128 sub-steps on each night and site.

    python scripts/validation/substep/nights_table.py RECORD_DIR [A5_RECORD_DIR]

Reads the ``run_nights.py`` records (``realmet_L40_dt060_n<count>_..._night<YYYYMMDD>.json``)
(and ``..._night<YYYYMMDD>hk.json``, the half-kick diagnostic, listed as its own night)
and prints, per night and site, the 0-40 m footprint and the concentration-like number at
128 sub-steps and the relative differences at 32 and 64, with A5's estimator
(``grading.paired_ratio``: matched members, SE of mean(a − R·b)/mean(b); 16 members, the
counts do not share a noise stream) and the 95% interval from Student's t with n − 1 dof.
ERA5's h, u* and h/L at 06 UTC at the site's grid point come from
``outputs/agents/A5A-SUB/met/surface_series.csv``. A5's own 17 Jan TACn record is added
when ``A5_RECORD_DIR`` is given.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
from grading import paired_ratio  # noqa: E402

MET = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/A5A-SUB/met/surface_series.csv")
GRID = {"TAC185": "TAC", "TAC10": "TAC", "MHD10": "MHD", "TACn": "TAC"}


def met_at(night: str, site: str) -> dict:
    t = f"{night[:4]}-{night[4:6]}-{night[6:]}T06:00"
    for r in csv.DictReader(MET.open()):
        if r["time"] == t and r["site"] == GRID[site]:
            h, us, raw = float(r["blh"]), float(r["ustar"]), float(r["shf"])
            H = -raw / 3600.0
            L = -(max(us, 1e-3) ** 3) * 275 * 1.27 * 1005 / (0.4 * 9.80665 * H) if H else math.inf
            return {"blh": h, "ustar": us, "H": H, "hL": max(h, 50.0) / L}
    return {}


def per_site(rec: dict) -> dict[str, dict[str, np.ndarray]]:
    obs = rec["observables"]
    out = defaultdict(lambda: {"sfc": [], "conc": []})
    for i, name in enumerate(obs["names"]):
        site = name.rsplit("_", 1)[0]
        out[site]["sfc"].append(obs["layers_s_m3_kg"][i][0])
        out[site]["conc"].append(obs["conc_mol_mol"][i])
    return {s: {k: np.asarray(v) for k, v in d.items()} for s, d in out.items()}


def main() -> int:
    rec_dir = Path(sys.argv[1])
    runs: dict[str, dict[int, dict]] = defaultdict(dict)
    pat = re.compile(r"_n(\d+)_.*_night(\d{8}(?:hk)?)\.json$")  # hk: the half-kick diagnostic
    for f in sorted(rec_dir.glob("realmet_*_night*.json")):
        m = pat.search(f.name)
        if m:
            runs[m.group(2)][int(m.group(1))] = json.loads(f.read_text())
    if len(sys.argv) > 2:
        a5 = Path(sys.argv[2])
        for n in (32, 64, 128):
            f = a5 / f"realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s42.json"
            if f.exists():
                r = json.loads(f.read_text())
                r["observables"]["names"] = [
                    nm if nm.startswith("TACn") else "skip_" + nm
                    for nm in r["observables"]["names"]
                ]
                runs["20240117(A5)"][n] = r
    print(
        "| night | site | ERA5 h 06 UTC (m) | u* | h/L | inlet vs h | 0-40 m at 128 | 32 vs 128 "
        "| 95% (t15) | 64 vs 128 | 95% (t15) | conc 32 vs 128 | wall 32/64/128 (s) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for night in sorted(runs):
        r = runs[night]
        if 128 not in r:
            continue
        ref = per_site(r[128])
        for site in sorted(ref):
            if site.startswith("skip"):
                continue
            z = 185.0 if site in ("TAC185", "TACn") else 10.0
            met = met_at(night[:8], site)
            rel = {}
            for n in (32, 64):
                if n in r:
                    a = per_site(r[n])[site]
                    rel[n] = paired_ratio(a["sfc"], ref[site]["sfc"])
                    rel[f"c{n}"] = paired_ratio(a["conc"], ref[site]["conc"])
            t = stats.t.ppf(0.975, ref[site]["sfc"].size - 1)

            def fmt(d, t=t):
                return (f"{100 * d['rel']:+.2f}% ± {100 * d['se']:.2f}%",
                        f"{100 * (d['rel'] - t * d['se']):+.2f} to {100 * (d['rel'] + t * d['se']):+.2f}")  # fmt: skip

            c32 = fmt(rel[32]) if 32 in rel else ("—", "—")
            c64 = fmt(rel[64]) if 64 in rel else ("—", "—")
            cc = fmt(rel["c32"])[0] if "c32" in rel else "—"
            walls = "/".join(
                f"{r[n]['wall_seconds']:.0f}" if n in r else "—" for n in (32, 64, 128)
            )
            where = ("above" if z > met.get("blh", 0) else "inside") if met else "?"
            print(f"| {night} | {site} | {met.get('blh', float('nan')):.0f} | "
                  f"{met.get('ustar', float('nan')):.3f} | {met.get('hL', float('nan')):.2f} | "
                  f"{where} | {ref[site]['sfc'].mean():.4g} | {c32[0]} | {c32[1]} | {c64[0]} | "
                  f"{c64[1]} | {cc} | {walls} |")  # fmt: skip
            rows.append({"night": night, "site": site, "met": met,
                         **{str(k): v for k, v in rel.items()}})  # fmt: skip
    (rec_dir / "nights_table.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
