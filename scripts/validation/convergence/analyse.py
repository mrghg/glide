"""Tables and grades of the A5 convergence study, from the saved run records.

    PYTHONPATH=src python scripts/validation/convergence/analyse.py RECORDS_DIR \
        [--rerun-pulse DIR] [--out docs/validation]

``RECORDS_DIR`` holds ``synthetic/``, ``plume/`` and ``realmet/`` (the records
of ``run_synthetic.py``, ``run_plume.py`` and ``run_realmet.py``).
``--rerun-pulse`` is the archive of task RERUN's emission-pulse study, from
which the sub-step count's numbers are regenerated with that study's own tool
(``scripts/validation/reciprocity/run_pulse.py``); the sub-step count is
decided (decision 0027) and is graded here only from those records.

Every record is first checked by ``validate_records.py`` (complete, well formed,
and with ``--logs`` equal to what its run printed); one failure stops the analysis.

Writes ``<out>/convergence-summary.json`` (every number of the tables and
figures, and the grades) and ``<out>/convergence.md`` (the tables). Records
whose ``src/lpdm`` tree differs are refused: one study, one model source.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import grading  # noqa: E402

PRODUCTION_PARTICLES = 20_000  # per release in the shipped configurations
SITES = ("MHD", "TACd", "TACn")
SITE_LABELS = {
    "MHD": "Mace Head 10 m, 13 UTC",
    "TACd": "Tacolneston 185 m, 13 UTC",
    "TACn": "Tacolneston 185 m, 06 UTC (stable)",
}
LEVEL_ORDER = ("ladder23", "40", "60", "80", "120", "160")
# Grids finer than the designed sweep, added after it was seen (the differences between
# successive grids were not shrinking). They extend the grid-to-grid table and are named as
# additions; the tables and grades keep the designed sweep and its reference.
EXTRA_LEVELS = ("240",)
# Hours back of the real-meteorology runs: the vertical-grid sweep, and the shorter runs of
# the time-step and particle-count sweeps (an eager GPU run costs about 0.24 s a step).
LEVELS_HOURS = 48
SHORT_HOURS = 24
# A sub-step count sweep on real meteorology, added after the time-step sweeps had shown
# the sub-step length to matter at the stable night-time receptor; it is not in the design.
SUBSTEP_HOURS = 12


def load(dirpath: Path, pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) | {"_path": str(p)} for p in sorted(dirpath.glob(pattern))]


def check_one_source(records: list[dict]) -> dict:
    trees = defaultdict(list)
    for r in records:
        trees[r["provenance"]["src_tree"]].append(r["_path"])
    if len(trees) > 1:
        lines = [f"- {t}: {len(v)} records, e.g. {v[0]}" for t, v in trees.items()]
        raise ValueError("records from different src/lpdm trees:\n" + "\n".join(lines))
    shas = sorted({r["provenance"]["source_sha"] for r in records})
    return {"src_tree": next(iter(trees), None), "source_shas": shas, "n_records": len(records)}


def exceedance_row(recs: list[dict]) -> dict:
    """Run totals of the sub-step exceedance counters over ``recs`` (decision 0027)."""

    tot = defaultdict(float)
    worst = {"boundary_layer": 0.0, "free_troposphere": 0.0}
    n = 0
    for r in recs:
        ex = r.get("substep_exceedance")
        if not ex:
            continue
        n += 1
        for layer in worst:
            for k in ("substeps", "exceeded", "over_T_L"):
                tot[f"{layer}.{k}"] += ex[layer][k]
            worst[layer] = max(worst[layer], ex[layer]["worst_sub_dt_over_T_Lw"])
    if not n:
        return {}

    def frac(layer: str, k: str) -> float:
        d = tot[f"{layer}.substeps"]
        return tot[f"{layer}.{k}"] / d if d else 0.0

    return {
        "bl_exceeded_fraction": frac("boundary_layer", "exceeded"),
        "bl_over_TL_fraction": frac("boundary_layer", "over_T_L"),
        "bl_worst_ratio": worst["boundary_layer"],
        "ft_exceeded_fraction": frac("free_troposphere", "exceeded"),
        "ft_over_TL_fraction": frac("free_troposphere", "over_T_L"),
        "ft_worst_ratio": worst["free_troposphere"],
        "ft_share_of_substeps": tot["free_troposphere.substeps"]
        / max(1.0, tot["free_troposphere.substeps"] + tot["boundary_layer.substeps"]),
    }


# --------------------------------------------------------------------------- pulse, hx


def synthetic_points(records: list[dict], case: str, key: str) -> dict[tuple[int, int], dict]:
    """Per (dt, n): the backward members keyed by (seed, member index), the pooled
    backward and forward estimates and the exceedance counters."""

    by = defaultdict(list)
    for r in records:
        s = r["settings"]
        if s["family"] == "count":  # single-release members of other sizes: their own table
            continue
        if s["case"] == case and s["deposition"] == "trapezoid" and "backward" in r:
            by[(int(s["dt_seconds"]), int(s["n_substeps"]))].append(r)
    out = {}
    for (dt, n), recs in sorted(by.items()):
        seeds = [int(r["provenance"]["seeds"]["seed"]) for r in recs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{case} dt {dt} n {n}: two records of one seed")
        members = {}
        for r, seed in zip(recs, seeds, strict=True):
            for i, v in enumerate(r["backward"][key]["members"]):
                members[(seed, i)] = v
        b = np.array(list(members.values()))
        point = {
            "dt": dt, "n": n, "substep_s": dt / n, "seeds": sorted(seeds),
            "members": members,
            "n_back": sum(r["settings"]["n_back"] * r["settings"]["members"] for r in recs),
            "B": float(b.mean()), "B_se": float(b.std(ddof=1) / math.sqrt(b.size)),
            "exceedance": exceedance_row(recs),
            "backward_seconds": float(np.mean([r["backward_seconds"] for r in recs])),
        }  # fmt: skip
        fw = [r["forward"][key] for r in recs if "forward" in r]
        if fw:
            groups = np.concatenate([f["groups"] for f in fw])
            point.update(
                n_fwd=sum(f["n"] for f in fw), F=float(np.mean([f["mean"] for f in fw])),
                F_se=float(math.sqrt(sum(f["se"] ** 2 for f in fw)) / len(fw)),
                F_se_groups=float(groups.std(ddof=1) / math.sqrt(groups.size)),
            )  # fmt: skip
            point["gap"] = grading.unpaired_ratio(point["B"], point["B_se"], point["F"],
                                                  point["F_se"])  # fmt: skip
        out[(dt, n)] = point
    return out


def family(points: dict, name: str) -> list[dict]:
    """The points of one sweep, coarse to fine in Δt: ``S`` holds the sub-step
    length at the default's, ``N`` the count at the default's."""

    if name == "S":
        sel = [p for p in points.values()
               if abs(p["substep_s"] - common.DEFAULT_SUBSTEP_S) < 1e-9]  # fmt: skip
    else:
        sel = [p for p in points.values() if p["n"] == common.DEFAULT_N_SUBSTEPS]
    return sorted(sel, key=lambda p: -p["dt"])


def versus_finest(fam: list[dict]) -> list[dict]:
    """Each point's backward prediction against the finest Δt of the sweep, from
    the members both have (matched by seed and member index)."""

    ref = fam[-1]
    rows = []
    for p in fam:
        row = {k: v for k, v in p.items() if k != "members"}
        if p is not ref:
            keys = sorted(set(p["members"]) & set(ref["members"]))
            row["vs_finest"] = grading.paired_ratio(
                [p["members"][k] for k in keys], [ref["members"][k] for k in keys]
            )
            if "F" in p and "F" in ref:
                row["forward_vs_finest"] = grading.unpaired_ratio(
                    p["F"], p["F_se"], ref["F"], ref["F_se"]
                )
        rows.append(row)
    return rows


def rate_block(rows: list[dict], field: str, predicted: float) -> dict:
    """The graded slope of ``field`` (a ``{"rel", "se"}`` per row) against Δt."""

    pts = [(r["dt"], r[field]["rel"], r[field]["se"]) for r in rows if field in r]
    if not pts:
        return {}
    x, e, s = map(np.array, zip(*pts, strict=True))
    fit = grading.fit_rate(x, e, s)
    x_ref = min(r["dt"] for r in rows)
    return {
        "grade": grading.grade_rate(fit, predicted),
        "finite_reference_fit": grading.fit_rate_finite_reference(x, e, s, x_ref),
        "two_orders": grading.fit_two_orders(x, e, s, x_ref),
        "reference_dt": x_ref,
    }


def gap_fit(rows: list[dict]) -> dict:
    """The reciprocity gap against Δt: ``gap = g0 + c·Δt`` by weighted least squares
    (a first-order splitting error predicts a straight line), with the quadratic
    alternative's χ² for comparison. Not graded: no reference is exact here."""

    pts = [(r["dt"], r["gap"]["rel"], r["gap"]["se"]) for r in rows if "gap" in r]
    if len(pts) < 3:
        return {}
    x, g, s = map(np.array, zip(*pts, strict=True))
    out = {}
    for label, basis in (("linear", x), ("quadratic", x**2)):
        a = np.vstack([np.ones_like(x), basis]).T / s[:, None]
        coef, *_ = np.linalg.lstsq(a, g / s, rcond=None)
        cov = np.linalg.inv(a.T @ a)
        chi2 = float((((g - coef[0] - coef[1] * basis) / s) ** 2).sum())
        out[label] = {"g0": float(coef[0]), "g0_se": float(math.sqrt(cov[0, 0])),
                      "c": float(coef[1]), "c_se": float(math.sqrt(cov[1, 1])),
                      "chi2": chi2, "dof": len(pts) - 2}  # fmt: skip
    return out


def substep_at_fixed_dt(points: dict) -> list[dict]:
    """Where both sweeps have a point at one Δt: the count-32 prediction against the
    one at the default sub-step length (the sub-step effect at that Δt)."""

    rows = []
    for (dt, n), p in sorted(points.items()):
        if n != common.DEFAULT_N_SUBSTEPS:
            continue
        other = [q for (d2, n2), q in points.items()
                 if d2 == dt and n2 != n and abs(q["substep_s"] - common.DEFAULT_SUBSTEP_S) < 1e-9]  # fmt: skip
        for q in other:
            keys = sorted(set(p["members"]) & set(q["members"]))
            if len(keys) < 2:
                continue
            rows.append({"dt": dt, "n": n, "substep_s": p["substep_s"], "against_n": q["n"],
                         "against_substep_s": q["substep_s"],
                         "change": grading.paired_ratio([p["members"][k] for k in keys],
                                                        [q["members"][k] for k in keys])})  # fmt: skip
    return rows


def synthetic_block(records: list[dict], case: str, key: str) -> dict:
    points = synthetic_points(records, case, key)
    out = {"substep_at_fixed_dt": substep_at_fixed_dt(points)}
    for fam in ("S", "N"):
        pts = family(points, fam)
        if len(pts) < 2:
            continue
        rows = versus_finest(pts)
        out[fam] = {
            "rows": rows,
            "backward_vs_finest": rate_block(rows, "vs_finest", 1.0),
            "forward_vs_finest": rate_block(rows, "forward_vs_finest", 1.0),
            "gap_fit": gap_fit(rows),
        }
    return out


def pulse_count_block(records: list[dict], reference: dict | None) -> dict:
    """The RMS error of the backward prediction from N particles (one member of a
    ``count`` run) against the forward tracer and against the pooled backward
    prediction at the default setting."""

    recs = [r for r in records if r["settings"]["case"] == "pulse"
            and r["settings"]["family"] == "count" and "backward" in r]  # fmt: skip
    if not recs or reference is None:
        return {}
    rows = []
    for r in sorted(recs, key=lambda r: r["settings"]["n_back"]):
        m = np.array(r["backward"]["main"]["members"])
        row = {"n": r["settings"]["n_back"], "members": int(m.size)}
        for label, ref in (("forward", reference["F"]), ("backward", reference["B"])):
            e = m / ref - 1.0
            row[f"rms_vs_{label}"] = float(np.sqrt(np.mean(e**2)))
            row[f"mean_vs_{label}"] = float(e.mean())
            row[f"mean_se_vs_{label}"] = float(e.std(ddof=1) / math.sqrt(e.size))
        row["rms_se_fraction"] = 1.0 / math.sqrt(2 * m.size)
        rows.append(row)
    return {"rows": rows, "reference": {k: reference[k] for k in ("B", "B_se", "F", "F_se")},
            "rates": {label: count_rates(rows, f"rms_vs_{label}", f"mean_vs_{label}")
                      for label in ("forward", "backward")}}  # fmt: skip


def count_rates(rows: list[dict], rms_key: str, mean_key: str) -> dict:
    """The particle-count slope: over every N, and over the N whose RMS error is at
    least twice the bias floor (|mean error| at the largest N)."""

    n = np.array([r["n"] for r in rows], dtype=float)
    rms = np.array([r[rms_key] for r in rows])
    se = rms * np.array([r["rms_se_fraction"] for r in rows])
    floor = abs(rows[-1][mean_key])
    everything = grading.fit_rate(n, rms, se, use=np.ones(n.size, dtype=bool))
    above = grading.fit_rate(n, rms, se, use=rms >= 2 * floor)
    return {"bias_floor": floor, "all_points": grading.grade_rate(everything, -0.5),
            "above_twice_the_floor": grading.grade_rate(above, -0.5)}  # fmt: skip


# --------------------------------------------------------------------------- plume


def plume_block(records: list[dict]) -> dict:
    by = defaultdict(list)
    for r in records:
        s = r["settings"]
        by[(s["family"], float(s["dt_seconds"]), int(s["n_particles"]), s["deposition"])].append(r)
    dt_rows, centred_rows, count_rows, rule_rows = [], [], [], []
    for (fam, dt, n, rule), recs in sorted(by.items()):
        tot = np.array([r["result"]["total_ratio"] - 1.0 for r in recs])
        row = {"dt": dt, "n": n, "rule": rule, "runs": len(recs),
               "seeds": sorted(r["provenance"]["seeds"]["seed"] for r in recs),
               "total_rel": float(tot.mean()),
               "total_se": float(tot.std(ddof=1) / math.sqrt(tot.size)) if tot.size > 1
               else float(recs[0]["result"]["total_ratio_se"]),
               "width_rel": float(np.mean([r["result"]["width_rel_mean"] for r in recs])),
               "column_rms": float(np.mean([r["result"]["column_rel_rms"] for r in recs])),
               "cell_l2": float(np.mean([r["result"]["cell_l2_rel"] for r in recs]))}  # fmt: skip
        w = np.array([r["result"]["width_rel_mean"] for r in recs])
        row["width_se"] = float(w.std(ddof=1) / math.sqrt(w.size)) if w.size > 1 else None
        if fam == "dt":
            dt_rows.append(row)
        elif fam == "dt_centred":
            centred_rows.append(row)
        elif fam == "count":
            row.update(rms_total=float(np.sqrt(np.mean(tot**2))),
                       rms_cell=float(np.sqrt(np.mean(
                           [r["result"]["cell_l2_rel"] ** 2 for r in recs]))),
                       rms_se_fraction=1.0 / math.sqrt(2 * tot.size))  # fmt: skip
            count_rows.append(row)
        else:
            rule_rows.append(row)
    out = {"dt_rows": dt_rows, "centred_rows": centred_rows, "count_rows": count_rows,
           "rule_rows": rule_rows}  # fmt: skip
    for rows, suffix in ((dt_rows, ""), (centred_rows, "_centred")):
        if not rows:
            continue
        x = np.array([r["dt"] for r in rows])
        for name, e_key, s_key in (("total", "total_rel", "total_se"),
                                   ("width", "width_rel", "width_se")):  # fmt: skip
            e = np.array([r[e_key] for r in rows], dtype=float)
            sd = np.array([r[s_key] for r in rows], dtype=float)
            ok = np.isfinite(e) & np.isfinite(sd)
            out[f"rate_{name}{suffix}"] = grading.grade_rate(
                grading.fit_rate(x[ok], e[ok], sd[ok]), 2.0
            )
    if count_rows:
        n = np.array([r["n"] for r in count_rows], dtype=float)
        floor = abs(count_rows[-1]["total_rel"])
        for name, key in (("total", "rms_total"), ("cell", "rms_cell")):
            rms = np.array([r[key] for r in count_rows])
            se = rms * np.array([r["rms_se_fraction"] for r in count_rows])
            every = grading.fit_rate(n, rms, se, use=np.ones(n.size, dtype=bool))
            out[f"count_rate_{name}"] = {"all_points": grading.grade_rate(every, -0.5)}
            if name == "total":
                above = grading.fit_rate(n, rms, se, use=rms >= 2 * floor)
                out[f"count_rate_{name}"].update(
                    bias_floor=floor, above_twice_the_floor=grading.grade_rate(above, -0.5)
                )
    return out


# --------------------------------------------------------------------------- real met


def realmet_observables(rec: dict) -> dict[str, dict[str, np.ndarray]]:
    """{site: {observable: per-member values}} of one record. Observables: the
    footprint by layer, the 0–40 m footprint by ring and by band, and the
    concentration-like number."""

    obs = rec["observables"]
    ring_e, band_e = obs["ring_edges_km"], obs["band_edges_h"]
    out: dict[str, dict[str, np.ndarray]] = {}
    for site in SITES:
        idx = sorted((n, i) for i, n in enumerate(obs["names"]) if n.startswith(site + "_"))
        ii = [i for _, i in idx]
        layers = np.array([obs["layers_s_m3_kg"][i] for i in ii])
        rb = np.array([obs["ring_band_s_m3_kg"][i] for i in ii])  # [member, ring, band]
        d = {"0–40 m": layers[:, 0], "40–1,000 m": layers[:, 1], "1–5 km": layers[:, 2],
             "concentration": np.array([obs["conc_mol_mol"][i] for i in ii])}  # fmt: skip
        for k in range(rb.shape[1]):
            hi = "∞" if ring_e[k + 1] > 1e8 else f"{ring_e[k + 1]:g}"
            d[f"ring {ring_e[k]:g}–{hi} km"] = rb[:, k].sum(axis=1)
        for k in range(rb.shape[2]):
            hi = "∞" if band_e[k + 1] > 1e8 else f"{band_e[k + 1]:g}"
            d[f"age {band_e[k]:g}–{hi} h"] = rb[:, :, k].sum(axis=1)
        out[site] = d
    return out


PRIMARY = ("0–40 m", "concentration")
# Share of a site's 0–40 m footprint below which a ring or an age band is not compared.
NEGLIGIBLE = 0.01


def realmet_block(records: list[dict]) -> dict:
    base = {"dt_seconds": common.DEFAULT_DT_S, "n_substeps": common.DEFAULT_N_SUBSTEPS,
            "n_particles": PRODUCTION_PARTICLES}  # fmt: skip

    def pick(**want) -> dict | None:
        got = [r for r in records
               if all(str(r["settings"][k]) == str(v) for k, v in want.items())]  # fmt: skip
        if len(got) > 1:
            raise ValueError(f"several real-met records for {want}: {[r['_path'] for r in got]}")
        return got[0] if got else None

    out: dict = {"site_labels": SITE_LABELS}
    # --- vertical levels
    lev = {lv: pick(levels=lv, hours=LEVELS_HOURS, **base) for lv in LEVEL_ORDER + EXTRA_LEVELS}
    lev = {k: v for k, v in lev.items() if v is not None}
    if len([k for k in lev if k in LEVEL_ORDER]) >= 2:
        out["levels"] = levels_block(lev)
    # --- time step (two ways), against the finest step of each sweep
    short = [r for r in records if str(r["settings"]["levels"]) == "40"
             and r["settings"]["hours"] == SHORT_HOURS]  # fmt: skip
    dts = sorted({int(r["settings"]["dt_seconds"]) for r in short
                  if r["settings"]["n_particles"] == PRODUCTION_PARTICLES})  # fmt: skip
    families: dict[str, dict[int, dict]] = {}
    for fam in ("S", "N"):
        pts = {}
        for dt in dts:
            n = round(dt / common.DEFAULT_SUBSTEP_S) if fam == "S" else common.DEFAULT_N_SUBSTEPS
            r = pick(levels="40", hours=SHORT_HOURS, dt_seconds=dt, n_substeps=n,
                     n_particles=PRODUCTION_PARTICLES)  # fmt: skip
            if r is not None:
                pts[dt] = r
        families[fam] = pts
        if len(pts) >= 2:
            out[f"dt_{fam}"] = realmet_dt_block(pts)
    # --- the sub-step length at each step: the count-32 run against the 1.875 s run
    sub_rows = []
    for dt in sorted(set(families["S"]) & set(families["N"])):
        a, b = families["N"][dt], families["S"][dt]
        if a is b:
            continue
        oa, ob = realmet_observables(a), realmet_observables(b)
        sub_rows.append({
            "dt": dt, "n": a["settings"]["n_substeps"], "against_n": b["settings"]["n_substeps"],
            "substep_s": dt / a["settings"]["n_substeps"],
            "change": {f"{site} / {name}": grading.paired_ratio(oa[site][name], ob[site][name])
                       for site in SITES for name in PRIMARY}})  # fmt: skip
    if sub_rows:
        out["substep_at_fixed_dt"] = sub_rows
    # --- the sub-step count at the default step (post hoc; 12 hours back)
    subs = {int(r["settings"]["n_substeps"]): r for r in records
            if str(r["settings"]["levels"]) == "40" and r["settings"]["hours"] == SUBSTEP_HOURS
            and int(r["settings"]["dt_seconds"]) == common.DEFAULT_DT_S
            and r["settings"]["n_particles"] == PRODUCTION_PARTICLES}  # fmt: skip
    if len(subs) >= 2 and common.DEFAULT_N_SUBSTEPS in subs:
        order = sorted(subs)
        out["substeps"] = {
            "order": order, "reference": order[-1], "default": common.DEFAULT_N_SUBSTEPS,
            "hours": SUBSTEP_HOURS, "post_hoc": True,
            "table": _paired_table({k: subs[k] for k in order}, order[-1]),
            "substep_s": {k: common.DEFAULT_DT_S / k for k in order}}  # fmt: skip
    # --- particle count
    cnt = {int(r["settings"]["n_particles"]): r for r in short
           if r["settings"]["dt_seconds"] == common.DEFAULT_DT_S
           and r["settings"]["n_substeps"] == common.DEFAULT_N_SUBSTEPS}  # fmt: skip
    if len(cnt) >= 3:
        out["count"] = realmet_count_block(cnt)
    out["hours"] = {
        "levels": LEVELS_HOURS,
        "time_step_and_count": SHORT_HOURS,
        "substeps": SUBSTEP_HOURS,
    }
    out["runs"] = [
        {"name": r["name"], "levels": r["settings"]["levels"], "n_levels": r["settings"]["n_levels"],
         "dt": r["settings"]["dt_seconds"], "n": r["settings"]["n_substeps"],
         "hours": r["settings"]["hours"],
         "particles": r["settings"]["n_particles"] * r["settings"]["members"] * len(SITES),
         "wall_seconds": r["wall_seconds"], "steps": r["runtime"]["steps"],
         "peak_rss_gib": (r["runtime"]["peak_rss_bytes"] or 0) / 2**30,
         "peak_device_gib": (r["runtime"]["peak_device_allocated_bytes"] or 0) / 2**30,
         "met_cache": r.get("met_cache"), "exceedance": exceedance_row([r])}
        for r in sorted(records, key=lambda r: (
            -r["settings"]["hours"],
            (LEVEL_ORDER + EXTRA_LEVELS).index(str(r["settings"]["levels"])),
            -r["settings"]["dt_seconds"], r["settings"]["n_substeps"],
            r["settings"]["n_particles"]))
    ]  # fmt: skip
    return out


def _paired_table(recs: dict, ref_key) -> dict:
    """{site: {observable: [{setting, value, se, vs_ref}]}}; settings in the order of
    ``recs``, each against ``recs[ref_key]``, paired by member."""

    obs = {k: realmet_observables(r) for k, r in recs.items()}
    table: dict = {}
    for site in SITES:
        table[site] = {}
        surface = float(obs[ref_key][site]["0–40 m"].mean())
        for name in obs[ref_key][site]:
            rows = []
            ref = obs[ref_key][site][name]
            # A ring or an age band that holds next to nothing of the footprint has no
            # relative difference worth the name (a few particles decide it).
            negligible = name.startswith(("ring", "age")) and ref.mean() < NEGLIGIBLE * surface
            for k in recs:
                v = obs[k][site][name]
                row = {"setting": k, "mean": float(v.mean()),
                       "se": float(v.std(ddof=1) / math.sqrt(v.size)),
                       "member_cv": float(v.std(ddof=1) / v.mean()) if v.mean() else None}  # fmt: skip
                if negligible:
                    row["negligible"] = True
                elif k != ref_key and v.size == ref.size and ref.mean() > 0:
                    row["vs_ref"] = grading.paired_ratio(v, ref)
                rows.append(row)
            table[site][name] = rows
    return table


def levels_block(lev: dict) -> dict:
    """The vertical-grid sweep. ``lev`` may also hold grids of ``EXTRA_LEVELS``."""

    order = [k for k in LEVEL_ORDER if k in lev]
    finest = order[-1]
    table = _paired_table({k: lev[k] for k in order}, finest)
    stretched = [k for k in order if k != "ladder23"]
    grades = {}
    obs = {k: realmet_observables(r) for k, r in lev.items()}
    for site in SITES:
        for name in PRIMARY:
            rows = {r["setting"]: r for r in table[site][name]}
            err = [rows[k].get("vs_ref", {"rel": 0.0})["rel"] for k in stretched]
            se = [rows[k].get("vs_ref", {"se": 0.0})["se"] for k in stretched]
            if "40" not in stretched or len(stretched) < 3:
                continue
            nxt = stretched[stretched.index("40") + 1]
            step = grading.paired_ratio(obs["40"][site][name], obs[nxt][site][name])
            to_finest = grading.paired_ratio(obs["40"][site][name], obs[finest][site][name])
            grades[f"{site} / {name}"] = grading.grade_refinement(
                stretched,
                err,
                se,
                default="40",
                step=step | {"against": nxt},
                to_finest=to_finest | {"against": finest},
                production_noise=rows["40"]["member_cv"],
            )
    # Each grid against the next finer one: whether refining is still changing the answer.
    extra = [k for k in EXTRA_LEVELS if k in lev]
    successive, default_vs_extra = {}, {}
    for site in SITES:
        for name in PRIMARY:
            successive[f"{site} / {name}"] = [
                grading.paired_ratio(obs[a][site][name], obs[b][site][name])
                | {"coarse": a, "fine": b, "added": b in extra}
                for a, b in itertools.pairwise(stretched + extra)
            ]
            if extra and "40" in obs:
                default_vs_extra[f"{site} / {name}"] = grading.paired_ratio(
                    obs["40"][site][name], obs[extra[-1]][site][name]
                ) | {"against": extra[-1]}
    return {"order": order, "reference": finest, "table": table, "grades": grades,
            "successive": successive, "extra": extra, "default_vs_extra": default_vs_extra,
            "grids": {k: grid_description(k) for k in order + extra},
            "n_levels": {k: lev[k]["settings"]["n_levels"] for k in order}}  # fmt: skip


def grid_description(levels: str, alt_max_m: float = 15_000.0) -> dict:
    """Where a vertical grid of the sweep puts its levels (heights above ground)."""

    from lpdm.vertical_grid import default_agl_levels, stretched_agl_levels

    z = np.asarray(default_agl_levels(alt_max_m) if levels == "ladder23"
                   else stretched_agl_levels(int(levels), alt_max_m), dtype=float)  # fmt: skip
    dz = np.diff(z)

    def spacing(h: float) -> float:
        return float(dz[min(np.searchsorted(z, h, side="right") - 1, dz.size - 1)])

    return {"n": int(z.size), "below_200_m": int((z < 200).sum()),
            "below_1_km": int((z < 1000).sum()),
            "spacing_m": {str(h): spacing(h) for h in (100, 500, 1500, 5000)}}  # fmt: skip


def realmet_dt_block(pts: dict[int, dict]) -> dict:
    order = sorted(pts, reverse=True)
    finest = order[-1]
    table = _paired_table({k: pts[k] for k in order}, finest)
    rates, finite = {}, {}
    for site in SITES:
        for name in PRIMARY:
            rows = [r for r in table[site][name] if "vs_ref" in r]
            x = np.array([r["setting"] for r in rows], dtype=float)
            e = np.array([r["vs_ref"]["rel"] for r in rows])
            s = np.array([r["vs_ref"]["se"] for r in rows])
            key = f"{site} / {name}"
            rates[key] = grading.grade_rate(grading.fit_rate(x, e, s), 1.0)
            # beside the graded slope, as for the synthetic cases: the power law against the
            # finite reference (not graded)
            finite[key] = grading.fit_rate_finite_reference(x, e, s, float(finest))
    return {"order": order, "reference": finest, "table": table, "rates": rates,
            "finite_reference_fit": finite,
            "n_substeps": {k: pts[k]["settings"]["n_substeps"] for k in order}}  # fmt: skip


def realmet_count_block(cnt: dict[int, dict]) -> dict:
    order = sorted(cnt)
    ref_n = order[-1]
    obs = {k: realmet_observables(r) for k, r in cnt.items()}
    table, rates = {}, {}
    for site in SITES:
        table[site] = {}
        for name in PRIMARY:
            ref = float(obs[ref_n][site][name].mean())
            ref_se = float(obs[ref_n][site][name].std(ddof=1)
                           / math.sqrt(obs[ref_n][site][name].size))  # fmt: skip
            rows = []
            for n in order[:-1]:
                e = obs[n][site][name] / ref - 1.0
                rows.append({"n": n, "members": int(e.size),
                             "rms": float(np.sqrt(np.mean(e**2))), "mean": float(e.mean()),
                             "mean_se": float(e.std(ddof=1) / math.sqrt(e.size)),
                             "rms_se_fraction": 1.0 / math.sqrt(2 * e.size)})  # fmt: skip
            table[site][name] = {"rows": rows, "reference_n": ref_n * len(obs[ref_n][site][name]),
                                 "reference_rel_se": ref_se / ref}  # fmt: skip
            n = np.array([r["n"] for r in rows], dtype=float)
            rms = np.array([r["rms"] for r in rows])
            se = rms * np.array([r["rms_se_fraction"] for r in rows])
            fit = grading.fit_rate(n, rms, se, use=np.ones(n.size, dtype=bool))
            rates[f"{site} / {name}"] = grading.grade_rate(fit, -0.5)
    return {"order": order, "table": table, "rates": rates}


# --------------------------------------------------------------------------- sub-steps (cited)


def cited_substeps(rerun_dir: Path | None) -> dict:
    """The sub-step count on the emission pulse, regenerated from task RERUN's
    records with that task's tool (decision 0027; nothing is rerun here)."""

    if rerun_dir is None or not rerun_dir.exists():
        return {}
    sys.path.insert(0, str(common.REPO / "scripts" / "validation" / "reciprocity"))
    import run_pulse

    runs: dict[int, list[dict]] = defaultdict(list)
    for _, r in run_pulse.load_runs([rerun_dir], legacy_forward="trap"):
        runs[int(r["args"]["n_substeps"])].append(r)
    counts = sorted(runs)
    finest = counts[-1]
    rows = []
    for n in counts:
        row = {"n": n, "substep_s": 60.0 / n, "runs": len(runs[n]),
               "n_back": sum(int(r["args"]["n_back"]) * int(r["args"]["members"])
                             for r in runs[n])}  # fmt: skip
        b = np.array([r["backward"] for r in runs[n]])
        row["B"], row["B_se"] = float(b.mean()), float(b.std(ddof=1) / math.sqrt(b.size))
        if n != finest:
            pc = run_pulse.paired_change(runs[n], runs[finest], n, finest)
            row["vs_finest"] = {"rel": pc["change"], "se": pc["se"], "lo": pc["lo"],
                                "hi": pc["hi"], "dof": pc["dof"]}  # fmt: skip
        rows.append(row)
    default = common.DEFAULT_N_SUBSTEPS
    nxt = counts[counts.index(default) + 1]
    pc_next = run_pulse.paired_change(runs[default], runs[nxt], default, nxt)
    pc_fin = run_pulse.paired_change(runs[default], runs[finest], default, finest)
    # One production release's noise: the spread of single-member predictions,
    # scaled from the members' particle count to 20,000.
    members = np.array([m for r in runs[default] for m in r["backward_members"]])
    n_member = int(runs[default][0]["args"]["n_back"])
    prod_noise = float(members.std(ddof=1) / members.mean()
                       * math.sqrt(n_member / PRODUCTION_PARTICLES))  # fmt: skip
    grade = grading.grade_refinement(
        [str(c) for c in counts],
        [r.get("vs_finest", {"rel": 0.0})["rel"] for r in rows],
        [r.get("vs_finest", {"se": 0.0})["se"] for r in rows],
        default=str(default),
        step={"rel": pc_next["change"], "se": pc_next["se"], "against": str(nxt)},
        to_finest={"rel": pc_fin["change"], "se": pc_fin["se"], "against": str(finest)},
        production_noise=prod_noise,
    )
    return {"source": str(rerun_dir), "rows": rows, "grade": grade,
            "tool": "scripts/validation/reciprocity/run_pulse.py (paired_change)"}  # fmt: skip


# --------------------------------------------------------------------------- driver


def build(records_dir: Path, rerun_dir: Path | None) -> dict:
    syn = load(records_dir / "synthetic", "*.json")
    plume = load(records_dir / "plume", "*.json")
    real = load(records_dir / "realmet", "*.json")
    summary: dict = {"provenance": check_one_source(syn + plume + real),
                     "noise_sigmas": grading.NOISE_SIGMAS,
                     "rate_tolerance": grading.RATE_TOLERANCE}  # fmt: skip
    if syn:
        summary["pulse"] = synthetic_block(syn, "pulse", "main")
        ref = synthetic_points(syn, "pulse", "main").get(
            (common.DEFAULT_DT_S, common.DEFAULT_N_SUBSTEPS)
        )
        summary["pulse"]["count"] = pulse_count_block(syn, ref)
        summary["hx"] = {k: synthetic_block(syn, "hx", k) for k in ("upwind", "downwind")}
    if plume:
        summary["plume"] = plume_block(plume)
    if real:
        summary["realmet"] = realmet_block(real)
    summary["substeps_cited"] = cited_substeps(rerun_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records", type=Path)
    ap.add_argument("--rerun-pulse", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=common.REPO / "docs" / "validation")
    ap.add_argument("--logs", type=Path, default=None,
                    help="the run logs: every record must also match what its run printed")  # fmt: skip
    ap.add_argument("--while-running", action="store_true",
                    help="an interim table while sweeps run: run directories without a "
                         "record yet are reported, not refused")  # fmt: skip
    args = ap.parse_args(argv)
    # No table from a record that is incomplete, malformed or unvouched for.
    import validate_records

    checked = validate_records.validate_dir(args.records, args.logs)
    bad = [r for r in checked["records"] if r["problems"]]
    if args.while_running and checked["stray"]:
        print("in progress, not pooled:", *checked["stray"], sep="\n  ")
    if bad or (checked["stray"] and not args.while_running):
        lines = [f"- {r['kind']}/{r['name']}: {'; '.join(r['problems'])}" for r in bad]
        lines += [f"- unfinished: {s}" for s in checked["stray"]]
        raise SystemExit("records failed validation (validate_records.py):\n" + "\n".join(lines))
    summary = build(args.records, args.rerun_pulse)
    summary["provenance"]["validated"] = {
        "records": len(checked["records"]), "against_logs": args.logs is not None,
        "runs_in_progress": len(checked["stray"])}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "convergence-summary.json").write_text(
        json.dumps(summary, indent=1, default=float) + "\n"
    )
    import report

    (args.out / "convergence.md").write_text(report.render(summary))
    print(f"wrote {args.out / 'convergence-summary.json'} and {args.out / 'convergence.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
