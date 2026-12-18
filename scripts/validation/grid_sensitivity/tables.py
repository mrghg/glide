"""Tables of the A5A-GRID study from the run records.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/tables.py RECORDS_DIR A5_RECORDS_DIR \
        [--out-json F] [--out-md F]

For every variant (A5's baseline records, this study's reproduction and variants)
and every receptor (MHD 10 m 13 UTC, TACd 185 m 13 UTC, TACn 185 m 06 UTC), the
0–40 m footprint, the 40–1,000 m and 1–5 km layers and the concentration-like
number at each grid against the finest grid of the same variant, and each grid
against the next finer one, as ``mean(a)/mean(b) − 1`` paired by member (16
members, the same release seeds on every grid), with the ratio estimator's
standard error (``grading.paired_ratio``). Also the reproduction of A5's 40-level
record, member by member.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
import analyse  # noqa: E402
import grading  # noqa: E402

SITES = ("MHD", "TACd", "TACn")
OBS = ("0–40 m", "40–1,000 m", "1–5 km", "concentration")
GRIDS = ("40", "80", "160", "240")
# Bold: |difference| above the two-sided 95% point of Student's t with 15 degrees of freedom.
T15_975 = 2.131
BASE = "realmet_L{g}_dt060_n032_p20000x16_h48_cuda_s42{tag}.json"
VARIANTS = {
    "A5 baseline": ("a5", ""),
    "this build, production": ("own", ""),
    "(a) closure on 40-level grid": ("own", "_ftref40"),
    "(b) constant FT K": ("own", "_ftconst"),
    "no convection": ("own", "_noconv"),
    "convection movers in their mass cell": ("own", "_cellconv"),
}


def load_variant(own: Path, a5: Path, where: str, tag: str) -> dict[str, dict]:
    d = a5 if where == "a5" else own
    out = {}
    for g in GRIDS:
        p = d / BASE.format(g=g, tag=tag)
        if not p.exists() and where == "own" and tag == "_ftref40" and g == "40":
            # Variant (a) at 40 levels is production by construction (reference = run grid).
            p = own / BASE.format(g=g, tag="")
        if p.exists():
            out[g] = json.loads(p.read_text())
    return out


def fmt(r: dict) -> str:
    s = f"{100 * r['rel']:+.2f}% ± {100 * r['se']:.2f}%"
    return f"**{s}**" if abs(r["rel"]) > T15_975 * r["se"] else s


def variant_block(recs: dict[str, dict]) -> dict:
    grids = [g for g in GRIDS if g in recs]
    obs = {g: analyse.realmet_observables(recs[g]) for g in grids}
    block: dict = {"grids": grids, "vs_finest": {}, "successive": {}}
    if len(grids) < 2:
        return block
    finest = grids[-1]
    for site in SITES:
        for name in OBS:
            key = f"{site} / {name}"
            block["vs_finest"][key] = {
                g: grading.paired_ratio(obs[g][site][name], obs[finest][site][name])
                for g in grids[:-1]
            }
            block["successive"][key] = {
                f"{a}→{b}": grading.paired_ratio(obs[a][site][name], obs[b][site][name])
                for a, b in itertools.pairwise(grids)
            }
    block["finest"] = finest
    return block


def reproduction(own: Path, a5: Path) -> dict:
    a = json.loads((a5 / BASE.format(g="40", tag="")).read_text())
    b_path = own / BASE.format(g="40", tag="")
    if not b_path.exists():
        return {}
    b = json.loads(b_path.read_text())
    oa, ob = analyse.realmet_observables(a), analyse.realmet_observables(b)
    out = {}
    for site in SITES:
        for name in OBS:
            x, y = oa[site][name], ob[site][name]
            out[f"{site} / {name}"] = {"max_rel_member": float(np.max(np.abs(y / x - 1))),
                                       "mean_rel": float(y.mean() / x.mean() - 1)}  # fmt: skip
    out["wall_seconds"] = {"a5": a["wall_seconds"], "own": b["wall_seconds"]}
    out["src_tree"] = {"a5": a["provenance"]["src_tree"], "own": b["provenance"]["src_tree"]}
    return out


def markdown(res: dict) -> str:
    lines = []
    for site in SITES:
        for name in ("0–40 m", "concentration", "1–5 km"):
            key = f"{site} / {name}"
            lines.append(
                f"\n**{key}**, each grid against the finest of its variant (paired, 16 members)\n"
            )
            lines.append("| variant | finest | 40 | 80 | 160 |")
            lines.append("|---|---|---|---|---|")
            for v, blk in res["variants"].items():
                if key not in blk.get("vs_finest", {}):
                    continue
                row = blk["vs_finest"][key]
                cells = [fmt(row[g]) if g in row else "—" for g in ("40", "80", "160")]
                lines.append(f"| {v} | {blk['finest']} | " + " | ".join(cells) + " |")
            lines.append(f"\n**{key}**, each grid against the next finer one (paired)\n")
            lines.append("| variant | 40→80 | 80→160 | 160→240 |")
            lines.append("|---|---|---|---|")
            for v, blk in res["variants"].items():
                if key not in blk.get("successive", {}):
                    continue
                row = blk["successive"][key]
                cells = [fmt(row[s]) if s in row else "—" for s in ("40→80", "80→160", "160→240")]
                lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records", type=Path)
    ap.add_argument("a5_records", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args(argv)
    res = {"variants": {}, "reproduction": reproduction(args.records, args.a5_records)}
    for v, (where, tag) in VARIANTS.items():
        recs = load_variant(args.records, args.a5_records, where, tag)
        if recs:
            res["variants"][v] = variant_block(recs) | {
                "files": {g: r["name"] for g, r in recs.items()}
            }
    # Each variant against production (A5's records) at the same grid, paired by member.
    prod = load_variant(args.records, args.a5_records, "a5", "")
    res["vs_production"] = {}
    for v, (where, tag) in VARIANTS.items():
        if where == "a5" or not tag:
            continue
        recs = load_variant(args.records, args.a5_records, where, tag)
        blk = {}
        for g, r in recs.items():
            if g not in prod or (tag == "_ftref40" and g == "40"):
                continue
            oa, ob = analyse.realmet_observables(r), analyse.realmet_observables(prod[g])
            blk[g] = {f"{site} / {name}": grading.paired_ratio(oa[site][name], ob[site][name])
                      for site in SITES for name in OBS}  # fmt: skip
        if blk:
            res["vs_production"][v] = blk
    # The FLEXPART-style grid (production physics) against each stretched grid.
    fx = args.records / BASE.format(g="flexpart", tag="")
    if fx.exists():
        rf = json.loads(fx.read_text())
        of = analyse.realmet_observables(rf)
        res["flexpart"] = {"n_levels": rf["settings"]["n_levels"], "wall_seconds": rf["wall_seconds"],
                           "peak_rss_gib": (rf["runtime"]["peak_rss_bytes"] or 0) / 2**30,
                           "vs": {g: {f"{site} / {name}": grading.paired_ratio(
                               of[site][name], analyse.realmet_observables(prod[g])[site][name])
                               for site in SITES for name in OBS} for g in prod}}  # fmt: skip
    md = markdown(res)
    for v, blk in res["vs_production"].items():
        md += f"\n**{v} against production at the same grid** (paired)\n\n"
        md += "| observable | " + " | ".join(blk) + " |\n|---|" + "---|" * len(blk) + "\n"
        for key in next(iter(blk.values())):
            if key.split(" / ")[1] in ("0–40 m", "1–5 km"):
                md += f"| {key} | " + " | ".join(fmt(blk[g][key]) for g in blk) + " |\n"
    if "flexpart" in res:
        f = res["flexpart"]
        md += (f"\n**FLEXPART-style grid** ({f['n_levels']} levels; production physics) against "
               "each stretched grid (paired)\n\n| observable | " + " | ".join(f["vs"]) + " |\n|---|"
               + "---|" * len(f["vs"]) + "\n")  # fmt: skip
        for key in next(iter(f["vs"].values())):
            if key.split(" / ")[1] in ("0–40 m", "concentration", "1–5 km"):
                md += f"| {key} | " + " | ".join(fmt(f["vs"][g][key]) for g in f["vs"]) + " |\n"
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=1))
    if args.out_md:
        args.out_md.write_text(md)
    print(json.dumps(res["reproduction"], indent=1))
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
