"""Tables of task ALLON (the four proposed options together). Records from ``run_allon.py``
and from the earlier studies, which are reused where their configuration matches (checked
by ``confighash``).

    PYTHONPATH=src python scripts/validation/allon/analysis.py <command> ...

Commands
- ``tests COUNTS.jsonl JUNIT.xml``: per test, outcome and which options' own code ran
  (from ``allon_plugin.py``); the failures, with the options each exercised.
- ``confighash RECORD --runner grid|night --arm ARM [--case C] [--day D --hour H --n N]``:
  rebuild the earlier record's configuration with the runners at this head (its output
  path and store path taken from the record), drop the keys added since (the four options'
  keys, at their defaults), and say whether ``config_hash`` reproduces: if it does, the
  configurations are identical field by field apart from the dropped keys.
- ``reuse A B``: member-by-member comparison of two records of the same configuration
  (largest relative difference of each observable; a rerun on CUDA differs in the last
  bits, by the gridder's ``scatter_add_`` order).
- ``additivity REAL_DIR``: 17 January (48 h, 40 levels, 32 sub-steps): each option alone,
  all on, the sum of the singles, and the interaction I = (on − rng) − Σ (single − off)
  over half, meander and conv, per receptor and quantity; per-cell (9 × 9 box) rms of the
  all-on change and of I beyond noise.
- ``substep REAL_DIR``: all on at 8, 16, 32 against 128 on the nights and the day, against
  the half kick alone (task HALFKICK's records).
- ``grid REAL_DIR``: 40 against 240 levels, all on, 17 and 19 January, against the
  convection option alone and production (task CONVFIX's records).
- ``total REAL_DIR``: all on against all off in every case run: layer totals, the
  receptor's cell, its 3 × 3 block, the 9 × 9 box (rms of per-cell changes beyond noise),
  regional sums.
- ``shares REAL_DIR``: each option's share of the all-on change on the 40-level grid cases.
- ``corr REAL_DIR``: member correlations between arms (17 January grid case).
- ``all REAL_DIR OUT_DIR``: every table above, as markdown and JSON in OUT_DIR, and
  ``member_correlation.json``.

Differences between two comparisons (all on − half alone, n against 128; all on − conv
alone, 40 against 240 levels) are member-paired: one joint jackknife over the member index
of all four runs (they share seed 42), not the two SEs in quadrature.

Standard errors: jackknife over the 16 members (the release index; the same member index
in every arm), the convention of tasks A5A-SUB, HALFKICK and CONVFIX, which the HALFKICK
review found sound for seed-to-seed spread (χ²/dof 28.0/24). An arm with
``rng_streams: independent`` draws other release times than one without, so it is only
loosely paired with it; the jackknife over members still applies (the members are
independent releases), it just gives larger SEs for such pairs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "substep"))
sys.path.insert(0, str(HERE.parent / "convergence"))
sys.path.insert(0, str(HERE.parent / "grid_sensitivity"))
sys.path.insert(0, str(HERE))


def _substep_analysis():
    # scripts/validation/substep/analysis.py, by path (grid_sensitivity has an analysis.py too)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "substep_analysis", HERE.parent / "substep" / "analysis.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jackknife = _substep_analysis().jackknife

AG = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents")
GRID = "realmet_L{L}_dt060_n032_p20000x16_h48_cuda_s{seed}{tag}.json"
NIGHT = "realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s42_{tag}.json"
# Earlier records reused (``confighash`` checks each against this head's runners).
REUSED = {
    ("grid", "off", "40", "jan17"): AG / "A5A-GRID/records" / GRID.format(L=40, tag="", seed=42),
    ("grid", "conv", "40", "jan17"): AG / "CONVFIX/records" / GRID.format(L=40, tag="_convfix", seed=42),
    ("grid", "conv", "240", "jan17"): AG / "CONVFIX/records" / GRID.format(L=240, tag="_convfix", seed=42),
    ("grid", "off", "240", "jan17"): AG / "A5/records/realmet" / GRID.format(L=240, tag="", seed=42),
    ("grid", "off", "40", "jan19"): AG / "CONVFIX/records" / GRID.format(L=40, tag="_jan19", seed=42),
    ("grid", "off", "240", "jan19"): AG / "CONVFIX/records" / GRID.format(L=240, tag="_jan19", seed=42),
    ("grid", "conv", "40", "jan19"): AG / "CONVFIX/records" / GRID.format(L=40, tag="_convfix_jan19", seed=42),
    ("grid", "conv", "240", "jan19"): AG / "CONVFIX/records"
    / GRID.format(L=240, tag="_convfix_jan19", seed=42),
}  # fmt: skip
NIGHT_CASES = {  # case -> (day, hour, HALFKICK tag, production records dir, production tag)
    "night0117": ("2024-01-17", 6, "night20240117hk", AG / "A5A-SUB/review/item4", "night20240117"),
    "night0119": ("2024-01-19", 6, "night20240119hk", AG / "A5A-SUB/item4", "night20240119"),
    "day0117": ("2024-01-17", 12, "day20240117h12hk", None, None),
}  # fmt: skip
HK_DIR = AG / "HALFKICK/item4"
LAYERS = ("0-40 m", "40-1000 m", "1-5 km")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load(path: Path) -> dict:
    r = json.loads(Path(path).read_text())
    o = r["observables"]
    sites: dict[str, list[int]] = {}
    for i, nm in enumerate(o["names"]):
        sites.setdefault(nm.rsplit("_", 1)[0], []).append(i)
    lay = np.asarray(o["layers_s_m3_kg"], dtype=float)  # [R, 3]
    out = {"path": str(path), "names": o["names"], "sites": {}, "record": r}
    al = o.get("allon")
    for s, idx in sites.items():
        d = {q: lay[idx, k] for k, q in enumerate(LAYERS)}
        d["conc"] = np.asarray(o["conc_mol_mol"], dtype=float)[idx]
        d["total"] = lay[idx].sum(axis=1)
        if al:
            box = np.asarray(al["box_0_40m"], dtype=float)[idx]  # [m, 9, 9]
            c = box.shape[1] // 2
            d["box"] = box
            d["cell"] = box[:, c, c]
            d["block3"] = box[:, c - 1 : c + 2, c - 1 : c + 2].sum(axis=(1, 2))
            for reg, v in al["regional_0_40m"].items():
                d[reg] = np.asarray(v, dtype=float)[idx]
        out["sites"][s] = d
    return out


def arm_options(rec: dict) -> dict | None:
    al = rec["record"]["observables"].get("allon")
    return al.get("config_options") if al else None


def rel(a: np.ndarray, b: np.ndarray):
    """mean(a)/mean(b) − 1, jackknife over members (paired by member index)."""

    return jackknife(lambda s: a[s].mean() / b[s].mean() - 1.0, a.size)


MASK_FRAC = 0.01


def pct(v, digits: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return f"({v})"
    return f"{100 * v[0]:+.{digits}f}% ± {100 * v[1]:.{digits}f}%"


def z(v) -> float:
    return v[0] / v[1] if v and v[1] > 0 else float("nan")


def cell_stat(boxes: dict, fn, min_frac: float = 0.0, ref: str = "off") -> dict:
    """``fn(means)`` per cell of 9 × 9 boxes (``boxes[arm]`` of shape [m, 9, 9]; ``means`` maps
    an arm to that cell's member mean), jackknife SE per cell, over the cells every arm
    reaches in every member (and, with ``min_frac``, holding at least that share of the
    reference arm's largest cell). Returns the de-biased rms √mean(v² − SE²) (the RNGSTREAM
    review's selection-free estimate, signed if negative), the raw rms, the median SE, the
    count beyond 3 SE and the cell with the largest |v|/SE."""

    arms = list(boxes)
    m = boxes[arms[0]].shape[0]
    reached = np.all([(boxes[a] > 0).all(axis=0) for a in arms], axis=0)
    if min_frac:
        mb = boxes[ref].mean(axis=0)
        reached &= mb >= min_frac * mb.max()
    vals, ses = [], []
    for iy, ix in zip(*np.nonzero(reached), strict=True):
        cell = {a: boxes[a][:, iy, ix] for a in arms}
        v, se = jackknife(lambda s, cell=cell: fn({a: c[s].mean() for a, c in cell.items()}), m)
        vals.append(v)
        ses.append(se)
    vals, ses = np.asarray(vals), np.asarray(ses)
    if vals.size == 0:
        return {"cells": 0}
    ms = float(np.mean(vals**2 - ses**2))
    k = int(np.argmax(np.abs(vals) / ses))
    return {
        "cells": int(vals.size),
        "rms_beyond_noise": math.copysign(math.sqrt(abs(ms)), ms),
        "raw_rms": float(np.sqrt(np.mean(vals**2))),
        "median_se": float(np.median(ses)),
        "n_over_3se": int((np.abs(vals) > 3 * ses).sum()),
        "largest_z": [float(vals[k]), float(ses[k])],
    }


def cell_rms(a: np.ndarray, b: np.ndarray, min_frac: float = 0.0) -> dict:
    """Per-cell mean(a)/mean(b) − 1 (`cell_stat`)."""

    return cell_stat({"a": a, "off": b}, lambda mu: mu["a"] / mu["off"] - 1.0, min_frac)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


def cmd_tests(counts: Path, junit: Path) -> dict:
    rows = [json.loads(line) for line in counts.read_text().splitlines() if line.strip()]
    used = {"half": "substep_loops_half", "meander": "meander_start_particles",
            "conv": "conv_place_by_mass_calls", "rng": "rng_independent_stream_calls"}  # fmt: skip
    tree = ET.parse(junit).getroot()
    outcome = {}
    for tc in tree.iter("testcase"):
        nid = f"{tc.get('classname').replace('.', '/')}.py::{tc.get('name')}"
        res = "passed"
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                res = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                outcome[nid] = (res, (el.get("message") or "")[:300])
                break
        else:
            outcome[nid] = (res, "")
    table = {"n": len(outcome), "by_outcome": {}, "options_used_in_tests": {}, "failures": []}
    for res, _ in outcome.values():
        table["by_outcome"][res] = table["by_outcome"].get(res, 0) + 1
    by_id = {r["nodeid"]: r for r in rows}

    def is_used(c: dict, o: str) -> bool:
        # half: a sub-step loop run eagerly, or a step of a half scheme (a compiled core's
        # loops are not counted while traced; see allon_plugin.loop)
        extra = c.get("hanna_steps_half", 0) if o == "half" else 0
        return c.get(used[o], 0) + extra > 0

    for o in used:
        table["options_used_in_tests"][o] = sum(1 for r in rows if is_used(r.get("counts", {}), o))
    combos: dict[str, int] = {}
    for r in rows:
        c = r.get("counts", {})
        on = tuple(o for o in used if is_used(c, o))
        combos["+".join(on) or "none"] = combos.get("+".join(on) or "none", 0) + 1
    table["option_combinations"] = dict(sorted(combos.items(), key=lambda kv: -kv[1]))
    for nid, (res, msg) in sorted(outcome.items()):
        if res in ("failed", "error"):
            r = by_id.get(nid, {})
            c = r.get("counts", {})
            table["failures"].append({
                "test": nid, "outcome": res, "message": msg,
                "options_used": [o for o in used if is_used(c, o)],
                "counts": c,
            })  # fmt: skip
    return table


# ---------------------------------------------------------------------------
# configuration check
# ---------------------------------------------------------------------------

NEW_KEYS = (
    ("simulation", "rng_streams"),
    ("turbulence", "meander", "stationary_start"),
    ("turbulence", "drift_displacement"),
    ("convection", "emanuel", "mass_consistent_layers"),
    ("output_grid", "footprint_subsets"),  # task A7's key, off (None) by default
)


def _drop(cfg: dict, path: tuple[str, ...]) -> None:
    node = cfg
    for p in path[:-1]:
        node = node.get(p, {})
    node.pop(path[-1], None)


def cmd_confighash(argv: list[str]) -> dict:
    ap = argparse.ArgumentParser(prog="analysis.py confighash")
    ap.add_argument("record", type=Path)
    ap.add_argument("--runner", choices=("grid", "night"), required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--case", default="jan17")
    ap.add_argument("--day")
    ap.add_argument("--hour", type=int)
    a = ap.parse_args(argv)
    import common
    import run_allon
    import run_grid
    import run_realmet

    rec = json.loads(a.record.read_text())
    prov = rec["provenance"]
    st = rec["settings"]
    repo = Path(prov["lpdm"]).parents[2]  # <checkout>/src/lpdm/__init__.py
    cmd = prov["command"].split()
    out = Path(next(c for c in cmd[1:] if c.startswith("/") and not c.endswith(".py")))
    if a.runner == "grid":
        if a.case != "jan17":
            run_realmet.CASE = {
                k: dict(v, start=run_grid.CASES[a.case][k]) for k, v in run_realmet.CASE.items()
            }
        store = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
    else:
        import runner

        run_realmet.CASE = {
            k: {**v, "start": f"{a.day}T{a.hour:02d}:00:00Z"} for k, v in runner.SITES.items()
        }
        store = runner.STORE
    ns = argparse.Namespace(levels=str(st["levels"]), dt=st["dt_seconds"],
                            n_substeps=st["n_substeps"], n_particles=st["n_particles"],
                            members=st["members"], hours=st["hours"], seed=42,
                            device=prov["device"])  # fmt: skip
    from lpdm.config import RunConfig

    target = prov["config_hash"]
    found, used_store = None, None
    # The store as the grid wrapper names it, or run_realmet's own default glob (task A5).
    for st_name in (store, "data/era5-arco/EUROPE_*_ERA5-ARCO.zarr"):
        common_repo = common.REPO
        try:
            common.REPO = repo
            run_realmet.STORE = st_name
            cfg = run_realmet.build_config(ns, out / f"run_{rec['name']}")
            cfg["io"]["zarr_store"] = str(repo / st_name)
        finally:
            common.REPO = common_repo
        cfg = run_allon.apply_arm(cfg, a.arm)
        dumped = RunConfig.model_validate(cfg).model_dump(mode="json")
        for k in range(len(NEW_KEYS) + 1):
            for drop in itertools.combinations(NEW_KEYS, k):
                d = json.loads(json.dumps(dumped))
                for p in drop:
                    _drop(d, p)
                if common.config_hash(d) == target:
                    found = [".".join(p) for p in drop]
                    break
            if found is not None:
                break
        if found is not None:
            used_store = st_name
            break
    return {
        "record": str(a.record),
        "source_sha": prov["source_sha"],
        "config_hash": target,
        "reproduced": found is not None,
        "dropped_keys": found,
        "store": used_store,
        "arm": a.arm,
        "options_in_rebuilt": run_allon._options_of(dumped),
    }


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------


def cmd_reuse(a: Path, b: Path) -> dict:
    ra, rb = load(a), load(b)
    if ra["names"] != rb["names"]:
        return {"a": str(a), "b": str(b), "error": "member names differ"}
    out = {"a": str(a), "b": str(b), "max_rel_diff": {}}
    for s in ra["sites"]:
        for q in (*LAYERS, "conc"):
            x, y = ra["sites"][s][q], rb["sites"][s][q]
            out["max_rel_diff"][f"{s} {q}"] = float(np.max(np.abs(x / y - 1)))
    out["identical"] = all(v == 0.0 for v in out["max_rel_diff"].values())
    out["largest"] = max(out["max_rel_diff"].values())
    return out


def grid_path(
    real: Path, arm: str, levels: str = "40", case: str = "jan17", seed: int = 42
) -> Path | None:
    tag = f"_allon_{arm}" + ("" if case == "jan17" else f"_{case}")
    p = real / GRID.format(L=levels, tag=tag, seed=seed)
    if p.exists():
        return p
    if seed != 42:
        return None
    r = REUSED.get(("grid", arm, levels, case))
    return r if r is not None and r.exists() else None


def night_path(real: Path, arm: str, case: str, n: int) -> Path | None:
    day, hour, hk_tag, pdir, ptag = NIGHT_CASES[case]
    p = real / NIGHT.format(n=n, tag=f"allon_{arm}_{day.replace('-', '')}h{hour:02d}")
    if p.exists():
        return p
    if arm == "half" and (HK_DIR / NIGHT.format(n=n, tag=hk_tag)).exists():
        return HK_DIR / NIGHT.format(n=n, tag=hk_tag)
    if arm == "off" and pdir is not None and (pdir / NIGHT.format(n=n, tag=ptag)).exists():
        return pdir / NIGHT.format(n=n, tag=ptag)
    return None


QUANTS = (*LAYERS, "conc")


def cmd_additivity(real: Path) -> dict:
    arms = {a: grid_path(real, a) for a in ("off", "on", "rng", "meander", "conv", "half")}
    missing = [a for a, p in arms.items() if p is None]
    if missing:
        return {"missing": missing, "paths": {a: str(p) for a, p in arms.items()}}
    R = {a: load(p) for a, p in arms.items()}
    names = R["off"]["names"]
    for a, r in R.items():
        assert r["names"] == names, a
    out = {"paths": {a: str(p) for a, p in arms.items()}, "sites": {}}
    phys = ("half", "meander", "conv")
    for s in R["off"]["sites"]:
        rows = {}
        for q in QUANTS:
            x = {a: R[a]["sites"][s][q] for a in R}
            m = x["off"].size
            row = {a: rel(x[a], x["off"]) for a in ("rng", "meander", "conv", "half", "on")}
            row["sum_singles"] = jackknife(
                lambda sel, x=x: sum(x[a][sel].mean() / x["off"][sel].mean() - 1
                                     for a in ("rng", *phys)), m)  # fmt: skip
            row["on_vs_rng"] = rel(x["on"], x["rng"])
            row["I"] = jackknife(
                lambda sel, x=x: (x["on"][sel].mean() / x["rng"][sel].mean() - 1)
                - sum(x[a][sel].mean() / x["off"][sel].mean() - 1 for a in phys), m)  # fmt: skip
            row["I_all"] = jackknife(
                lambda sel, x=x: (x["on"][sel].mean() / x["off"][sel].mean() - 1)
                - sum(x[a][sel].mean() / x["off"][sel].mean() - 1 for a in ("rng", *phys)),
                m)  # fmt: skip
            rows[q] = row
        cells = {}
        if "box" in R["off"]["sites"][s] and all("box" in R[a]["sites"][s] for a in R):
            b = {a: R[a]["sites"][s]["box"] for a in R}
            cells["on_vs_off"] = cell_rms(b["on"], b["off"])
            cells["rng_vs_off"] = cell_rms(b["rng"], b["off"])
            for a in phys:
                cells[f"{a}_vs_off"] = cell_rms(b[a], b["off"])
            cells["interaction"] = cell_stat(
                b, lambda mu: (mu["on"] / mu["rng"] - 1)
                - sum(mu[a] / mu["off"] - 1 for a in phys))  # fmt: skip
        out["sites"][s] = {"rows": rows, "cells": cells}
    return out


COMBOS = ("half+meander+conv", "half+meander", "half+conv")


def cmd_combos(real: Path) -> dict:
    """Interaction of each combination arm C on 17 January, all exactly paired with off (no
    rng): I_C = (C − off) − Σ over the options in C of (single − off). And all on against
    half+meander+conv, which isolates what rng adds on top of the three (its expectation is
    the rng-alone change, about zero)."""

    singles = ("off", "half", "meander", "conv")
    paths = {a: grid_path(real, a) for a in (*singles, "on", *COMBOS)}
    have = [c for c in COMBOS if paths[c] is not None]
    if any(paths[a] is None for a in singles) or not have:
        return {"missing": [a for a, p in paths.items() if p is None]}
    R = {a: load(p) for a, p in paths.items() if p is not None}
    out = {"paths": {a: str(p) for a, p in paths.items() if p}, "sites": {}}
    for s in R["off"]["sites"]:
        rows = {}
        for q in (*QUANTS, "cell", "block3", "british_isles"):
            if not all(q in R[a]["sites"][s] for a in R):
                continue
            x = {a: R[a]["sites"][s][q] for a in R}
            m = x["off"].size
            row = {}
            for c in have:
                parts = c.split("+")
                row[c] = rel(x[c], x["off"])
                row[f"I[{c}]"] = jackknife(
                    lambda sel, x=x, c=c, parts=parts: (x[c][sel].mean() / x["off"][sel].mean())
                    - 1 - sum(x[o][sel].mean() / x["off"][sel].mean() - 1 for o in parts), m)  # fmt: skip
            if "half+meander+conv" in have and "on" in x:
                row["on_vs_hmc"] = rel(x["on"], x["half+meander+conv"])
            rows[q] = row
        cells = {}
        if all("box" in R[a]["sites"][s] for a in R):
            b = {a: R[a]["sites"][s]["box"] for a in R}
            for c in have:
                parts = c.split("+")
                sub = {a: b[a] for a in ("off", c, *parts)}
                cells[f"I[{c}]"] = cell_stat(
                    sub, lambda mu, c=c, parts=parts: (mu[c] / mu["off"] - 1)
                    - sum(mu[o] / mu["off"] - 1 for o in parts))  # fmt: skip
        out["sites"][s] = {"rows": rows, "cells": cells}
    return out


def cmd_replicate(real: Path, seed: int) -> dict:
    """The two-option interactions I[half+meander] and I[half+conv] (`cmd_combos`) at a second
    seed, and pooled with seed 42 by inverse variance (the seeds share no random numbers)."""

    pairs = ("half+meander", "half+conv")
    arms = ("off", "half", "meander", "conv", *pairs)
    out = {"seed": seed, "sites": {}}
    paths = {(a, sd): grid_path(real, a, seed=sd) for a in arms for sd in (42, seed)}
    if any(p is None for p in paths.values()):
        return {"missing": [f"{a} s{sd}" for (a, sd), p in paths.items() if p is None]}
    R = {k: load(p) for k, p in paths.items()}
    out["paths"] = {f"{a} s{sd}": str(p) for (a, sd), p in paths.items()}
    for s in R[("off", 42)]["sites"]:
        rows = {}
        for q in (*QUANTS, "cell", "british_isles"):
            row = {}
            for c in pairs:
                parts = c.split("+")
                est = []
                for sd in (42, seed):
                    x = {a: R[(a, sd)]["sites"][s][q] for a in ("off", c, *parts)}
                    est.append(jackknife(
                        lambda sel, x=x, c=c, parts=parts: x[c][sel].mean() / x["off"][sel].mean()
                        - 1 - sum(x[o][sel].mean() / x["off"][sel].mean() - 1 for o in parts),
                        x["off"].size))  # fmt: skip
                w = [1 / e[1] ** 2 if e[1] > 0 else 0.0 for e in est]
                pooled = ((est[0][0] * w[0] + est[1][0] * w[1]) / sum(w), sum(w) ** -0.5) if sum(
                    w) > 0 else (0.0, 0.0)  # fmt: skip
                row[c] = {"s42": est[0], f"s{seed}": est[1], "pooled": pooled}
            rows[q] = row
        out["sites"][s] = rows
    return out


def md_replicate(t: dict) -> str:
    if "missing" in t:
        return f"missing: {t['missing']}\n"
    sd = t["seed"]
    lines = [f"| receptor | quantity | interaction | seed 42 | seed {sd} | pooled | pooled/SE |",
             "|" + "---|" * 7]  # fmt: skip
    for s, rows in t["sites"].items():
        for q, r in rows.items():
            for c, v in r.items():
                lines.append(f"| {s} | {q} | {c} | {pct(v['s42'])} | {pct(v[f's{sd}'])} | "
                             f"{pct(v['pooled'])} | {z(v['pooled']):+.1f} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def md_combos(t: dict) -> str:
    if "missing" in t:
        return f"missing arms: {t['missing']}\n"
    lines = ["| receptor | quantity | arm C | C vs off | I_C | I_C/SE |", "|" + "---|" * 6]
    for s, d in t["sites"].items():
        for q, r in d["rows"].items():
            for c in COMBOS:
                if c in r:
                    i = r[f"I[{c}]"]
                    lines.append(f"| {s} | {q} | {c} | {pct(r[c])} | {pct(i)} | {z(i):+.1f} |")
            if "on_vs_hmc" in r:
                lines.append(f"| {s} | {q} | all on vs half+meander+conv | "
                             f"{pct(r['on_vs_hmc'])} | | {z(r['on_vs_hmc']):+.1f} |")  # fmt: skip
    lines += ["", "| receptor | I_C per cell | cells | rms beyond noise | > 3 SE | largest |",
              "|" + "---|" * 6]  # fmt: skip
    for s, d in t["sites"].items():
        for k, c in d["cells"].items():
            if c.get("cells"):
                lines.append(f"| {s} | {k} | {c['cells']} | {100 * c['rms_beyond_noise']:+.2f}% | "
                             f"{c['n_over_3se']} | {pct(c['largest_z'])} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def cmd_substep(real: Path) -> dict:
    out = {}
    for case in NIGHT_CASES:
        ref_on = night_path(real, "on", case, 128)
        ref_hk = night_path(real, "half", case, 128)
        if ref_on is None:
            out[case] = {"missing": "all-on 128"}
            continue
        Ron, Rhk = load(ref_on), (load(ref_hk) if ref_hk else None)
        rows = {}
        for n in (8, 16, 32, 64):
            p_on, p_hk = night_path(real, "on", case, n), night_path(real, "half", case, n)
            Pon = load(p_on) if p_on else None
            Phk = load(p_hk) if p_hk else None
            for s in Ron["sites"]:
                e_on = rel(Pon["sites"][s]["0-40 m"], Ron["sites"][s]["0-40 m"]) if Pon else None
                e_hk = (rel(Phk["sites"][s]["0-40 m"], Rhk["sites"][s]["0-40 m"])
                        if Phk and Rhk else None)  # fmt: skip
                diff = None
                if e_on and e_hk:  # paired: the arms share seed 42 and the member index
                    xa, xb = Pon["sites"][s]["0-40 m"], Ron["sites"][s]["0-40 m"]
                    ya, yb = Phk["sites"][s]["0-40 m"], Rhk["sites"][s]["0-40 m"]
                    diff = jackknife(
                        lambda sel, xa=xa, xb=xb, ya=ya, yb=yb: xa[sel].mean() / xb[sel].mean()
                        - ya[sel].mean() / yb[sel].mean(), xa.size)  # fmt: skip
                rows.setdefault(s, {})[n] = {"on": e_on, "half": e_hk, "on_minus_half": diff}
        # production 32 vs 128 where the records exist
        p32, p128 = night_path(real, "off", case, 32), night_path(real, "off", case, 128)
        prod = {}
        if p32 and p128:
            A, B = load(p32), load(p128)
            prod = {s: rel(A["sites"][s]["0-40 m"], B["sites"][s]["0-40 m"]) for s in A["sites"]}
        out[case] = {"rows": rows, "production_32_vs_128": prod,
                     "paths": {"on128": str(ref_on), "half128": str(ref_hk)}}  # fmt: skip
    return out


def cmd_grid(real: Path) -> dict:
    out = {}
    for case in ("jan17", "jan19"):
        res, loaded = {}, {}
        for arm in ("on", "conv", "off"):
            p40, p240 = grid_path(real, arm, "40", case), grid_path(real, arm, "240", case)
            if not (p40 and p240):
                res[arm] = None
                continue
            A, B = load(p40), load(p240)
            loaded[arm] = (A, B)
            res[arm] = {s: {q: rel(A["sites"][s][q], B["sites"][s][q]) for q in QUANTS}
                        for s in A["sites"]}  # fmt: skip
            res[arm]["paths"] = [str(p40), str(p240)]
        if res.get("on") and res.get("conv"):
            # paired: all four runs share seed 42 and the member index (joint jackknife)
            (A1, B1), (A2, B2) = loaded["on"], loaded["conv"]
            res["on_minus_conv"] = {}
            for s in A1["sites"]:
                row = {}
                for q in QUANTS:
                    xa, xb = A1["sites"][s][q], B1["sites"][s][q]
                    ya, yb = A2["sites"][s][q], B2["sites"][s][q]
                    row[q] = jackknife(
                        lambda sel, xa=xa, xb=xb, ya=ya, yb=yb: xa[sel].mean() / xb[sel].mean()
                        - ya[sel].mean() / yb[sel].mean(), xa.size)  # fmt: skip
                res["on_minus_conv"][s] = row
        out[case] = res
    return out


def cmd_shares(real: Path) -> dict:
    """Share of the all-on change (against off) supplied by conv alone, half alone and
    half+meander, and the remainder all on − conv alone, on the 40-level grid cases. Ratios of
    member-paired changes, joint jackknife."""

    out = {}
    for case in ("jan17", "jan19"):
        arms = {a: grid_path(real, a, "40", case) for a in ("off", "on", "conv", "half",
                                                           "half+meander")}  # fmt: skip
        R = {a: load(p) for a, p in arms.items() if p is not None}
        if "on" not in R or "off" not in R or "conv" not in R:
            out[case] = {"missing": [a for a in arms if a not in R]}
            continue
        res = {}
        for site in R["off"]["sites"]:
            row = {}
            for q in ("0-40 m", "1-5 km"):
                x = {a: R[a]["sites"][site][q] for a in R}
                on = x["on"]
                row[q] = {"on": rel(on, x["off"])}
                for a in ("conv", "half", "half+meander"):
                    if a in x:
                        row[q][f"{a}/on"] = jackknife(
                            lambda sel, x=x, a=a: (x[a][sel].mean() / x["off"][sel].mean() - 1)
                            / (x["on"][sel].mean() / x["off"][sel].mean() - 1), on.size)  # fmt: skip
                row[q]["(on-conv)/on"] = jackknife(
                    lambda sel, x=x: 1 - (x["conv"][sel].mean() / x["off"][sel].mean() - 1)
                    / (x["on"][sel].mean() / x["off"][sel].mean() - 1), on.size)  # fmt: skip
            res[site] = row
        out[case] = res
    return out


def md_shares(t: dict) -> str:
    lines = ["| case | receptor | quantity | all on vs off | conv alone / all on |"
             " half alone / all on | half+meander / all on | (all on − conv alone) / all on |",
             "|" + "---|" * 8]  # fmt: skip

    def f(v):
        return "—" if v is None else f"{v[0]:+.2f} ± {v[1]:.2f}"

    for case, d in t.items():
        if "missing" in d:
            lines.append(f"| {case} | missing {d['missing']} |" + " |" * 6)
            continue
        for site, row in d.items():
            for q, r in row.items():
                lines.append(f"| {case} | {site} | {q} | {pct(r['on'])} | {f(r.get('conv/on'))} | "
                             f"{f(r.get('half/on'))} | {f(r.get('half+meander/on'))} | "
                             f"{f(r.get('(on-conv)/on'))} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def cmd_corr(real: Path) -> dict:
    """Member correlation (16 members) between arms of the 17 January 40-level grid case, for
    0–40 m and 1–5 km: how well each comparison is paired (tables/member_correlation.json)."""

    arms = ("off", "on", "rng", "half", "meander", "conv", "half+meander+conv")
    L = {a: load(grid_path(real, a)) for a in arms}
    pairs = [("half", "off"), ("meander", "off"), ("conv", "off"), ("half+meander+conv", "off"),
             ("rng", "off"), ("on", "off"), ("on", "rng"), ("on", "half+meander+conv")]  # fmt: skip
    out = {}
    for site in L["off"]["sites"]:
        out[site] = {}
        for q in ("0-40 m", "1-5 km"):
            out[site][q] = {
                f"{a}~{b}": round(float(np.corrcoef(L[a]["sites"][site][q],
                                                    L[b]["sites"][site][q])[0, 1]), 3)
                for a, b in pairs
            }  # fmt: skip
    return out


def cmd_total(real: Path) -> dict:
    cases = []
    for case in ("jan17", "jan19"):
        for L in ("40",):
            cases.append((f"grid {case} L{L}", grid_path(real, "on", L, case),
                          grid_path(real, "off", L, case)))  # fmt: skip
    for case in NIGHT_CASES:
        cases.append((f"{case} n32", night_path(real, "on", case, 32),
                      night_path(real, "off", case, 32)))  # fmt: skip
    for case in NIGHT_CASES:  # against production at 128 sub-steps (its own sub-step error out)
        p128 = night_path(real, "off", case, 128)
        if p128:
            cases.append((f"{case} n128", night_path(real, "on", case, 128), p128))
    out = {}
    for label, p_on, p_off in cases:
        if not (p_on and p_off):
            out[label] = {"missing": True}
            continue
        A, B = load(p_on), load(p_off)
        res = {"paths": [str(p_on), str(p_off)], "sites": {}}
        for s in A["sites"]:
            a, b = A["sites"][s], B["sites"][s]
            row = {q: rel(a[q], b[q]) for q in (*QUANTS, "total")}
            # Mask rule: a layer whose all-off footprint is under MASK_FRAC of the column total
            # has a near-zero denominator; its relative change is not reported.
            for q in LAYERS:
                if b[q].mean() < MASK_FRAC * b["total"].mean():
                    row[q] = "masked"
            for q in ("cell", "block3", "british_isles", "nw_europe"):
                if q in a and q in b:
                    row[q] = rel(a[q], b[q])
            if "box" in a and "box" in b:
                row["box_cells"] = cell_rms(a["box"], b["box"])
                row["box_cells_1pc"] = cell_rms(a["box"], b["box"], min_frac=0.01)
            res["sites"][s] = row
        out[label] = res
    return out


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------


def md_additivity(t: dict) -> str:
    if "missing" in t:
        return f"missing arms: {t['missing']}\n"
    lines = ["| receptor | quantity | rng | meander | conv | half | sum of singles | all on |"
             " I (on − rng − Σ physics) | I/SE |", "|" + "---|" * 10]  # fmt: skip
    for s, d in t["sites"].items():
        for q, r in d["rows"].items():
            lines.append(
                f"| {s} | {q} | {pct(r['rng'])} | {pct(r['meander'])} | {pct(r['conv'])} | "
                f"{pct(r['half'])} | {pct(r['sum_singles'])} | {pct(r['on'])} | {pct(r['I'])} | "
                f"{z(r['I']):+.1f} |"
            )
    lines += ["", "Per cell (9 × 9 box of 0–40 m cells around the receptor, cells every run "
              "reaches; rms of the relative change beyond noise, √mean(rel² − SE²); cells "
              "beyond 3 SE; largest):", "",
              "| receptor | comparison | cells | rms beyond noise | raw rms | median SE | > 3 SE |"
              " largest |", "|" + "---|" * 8]  # fmt: skip
    for s, d in t["sites"].items():
        for k, c in d["cells"].items():
            if not c.get("cells"):
                continue
            lines.append(
                f"| {s} | {k} | {c['cells']} | {100 * c['rms_beyond_noise']:+.2f}% | "
                f"{100 * c['raw_rms']:.2f}% | {100 * c['median_se']:.2f}% | {c['n_over_3se']} | "
                f"{pct(c['largest_z'])} |"
            )
    return "\n".join(lines) + "\n"


def md_substep(t: dict) -> str:
    lines = []
    for case, d in t.items():
        lines.append(f"\n**{case}** (0–40 m, n against 128, member-paired):\n")
        if "missing" in d:
            lines.append(f"missing: {d['missing']}\n")
            continue
        lines += ["| receptor | n | all on | half alone | all on − half |", "|---|---|---|---|---|"]
        for s, rows in d["rows"].items():
            for n, r in rows.items():
                lines.append(f"| {s} | {n} | {pct(r['on'])} | {pct(r['half'])} | "
                             f"{pct(r['on_minus_half'])} |")  # fmt: skip
        if d["production_32_vs_128"]:
            lines.append("")
            lines.append("Production 32 vs 128: " + "; ".join(
                f"{s} {pct(v)}" for s, v in d["production_32_vs_128"].items()))  # fmt: skip
    return "\n".join(lines) + "\n"


def md_grid(t: dict) -> str:
    lines = []
    for case, d in t.items():
        lines.append(f"\n**{case}**, 40 against 240 levels (0–40 m, then 1–5 km):\n")
        lines += ["| receptor | all on | conv alone | production | all on − conv |",
                  "|---|---|---|---|---|"]  # fmt: skip
        sites = next((list(v) for v in d.values() if v), [])
        for s in [x for x in sites if x != "paths"]:
            cells = []
            for arm in ("on", "conv", "off"):
                v = d.get(arm)
                cells.append(f"{pct(v[s]['0-40 m'])}; {pct(v[s]['1-5 km'])}" if v else "—")
            oc = d.get("on_minus_conv")
            cells.append(f"{pct(oc[s]['0-40 m'])}" if oc else "—")
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def md_total(t: dict) -> str:
    lines = ["| case | receptor | 0–40 m | 40–1000 m | 1–5 km | conc | receptor cell | 3 × 3 |"
             " British Isles | NW Europe | box cells: rms beyond noise (cells ≥ 1% of max) |",
             "|" + "---|" * 11]  # fmt: skip
    for label, d in t.items():
        if d.get("missing"):
            lines.append(f"| {label} | (missing) |" + " |" * 9)
            continue
        for s, r in d["sites"].items():
            bc = r.get("box_cells_1pc", {})
            box = (f"{100 * bc['rms_beyond_noise']:+.2f}% ({bc['cells']} cells, "
                   f"{bc['n_over_3se']} > 3 SE)" if bc.get("cells") else "—")  # fmt: skip
            lines.append(
                f"| {label} | {s} | {pct(r['0-40 m'])} | {pct(r['40-1000 m'])} | "
                f"{pct(r['1-5 km'])} | {pct(r['conc'])} | {pct(r.get('cell'))} | "
                f"{pct(r.get('block3'))} | {pct(r.get('british_isles'))} | "
                f"{pct(r.get('nw_europe'))} | {box} |"
            )
    return "\n".join(lines) + "\n"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "tests":
        print(json.dumps(cmd_tests(Path(rest[0]), Path(rest[1])), indent=1))
    elif cmd == "confighash":
        print(json.dumps(cmd_confighash(rest), indent=1))
    elif cmd == "reuse":
        print(json.dumps(cmd_reuse(Path(rest[0]), Path(rest[1])), indent=1))
    elif cmd == "corr":
        print(json.dumps(cmd_corr(Path(rest[0])), indent=1))
    elif cmd == "shares":
        print(md_shares(cmd_shares(Path(rest[0]))))
    elif cmd == "replicate":
        print(md_replicate(cmd_replicate(Path(rest[0]), int(rest[1]))))
    elif cmd in ("additivity", "combos", "substep", "grid", "total"):
        fn = {"additivity": (cmd_additivity, md_additivity), "combos": (cmd_combos, md_combos),
              "substep": (cmd_substep, md_substep),
              "grid": (cmd_grid, md_grid), "total": (cmd_total, md_total)}[cmd]  # fmt: skip
        t = fn[0](Path(rest[0]))
        print(fn[1](t))
    elif cmd == "all":
        real, out = Path(rest[0]), Path(rest[1])
        out.mkdir(parents=True, exist_ok=True)
        for name, (f, m) in {"additivity": (cmd_additivity, md_additivity),
                             "combos": (cmd_combos, md_combos),
                             "substep": (cmd_substep, md_substep), "grid": (cmd_grid, md_grid),
                             "total": (cmd_total, md_total),
                             "shares": (cmd_shares, md_shares)}.items():  # fmt: skip
            t = f(real)
            (out / f"{name}.json").write_text(json.dumps(_jsonable(t), indent=1) + "\n")
            (out / f"{name}.md").write_text(m(t))
            print(f"wrote {out / name}.md", flush=True)
        (out / "member_correlation.json").write_text(json.dumps(cmd_corr(real), indent=1) + "\n")
        print(f"wrote {out / 'member_correlation.json'}", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
