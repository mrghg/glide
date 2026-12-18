"""Check every run record of the A5 convergence study before it is pooled.

    python scripts/validation/convergence/validate_records.py RECORDS_DIR [--logs LOG_DIR]

A record is one JSON file written at the end of a run (``common.write_record``:
written whole to a temporary name, then renamed). This checks, for every file
under ``RECORDS_DIR/{synthetic,plume,realmet}``:

- it parses, and its ``name`` is its file name;
- nothing unfinished lies beside it: a ``run_*`` directory (a run that did not
  reach its record) or a ``*.tmp`` file (a write that did not complete);
- the fields its kind must have are there, with the shapes its settings imply
  (members, forward groups, sites × members, layers, rings × bands), every
  number finite and of the sign it must have;
- the stored summaries are those of the stored samples (mean of the members);
- the completion marker: the model run's own ``runtime.status == "completed"``
  with the number of steps the settings imply (synthetic and real-met), or the
  step count of the plume;
- provenance: a full source SHA of a clean ``src``, the ``src/lpdm`` tree hash,
  the imported ``lpdm`` path, the seeds, and settings identical to the record's.

With ``--logs`` it also looks every record up in the run logs: the runners print
each result as they write the record, and the printed numbers must be the
record's (so a record that no log line vouches for, or one that differs from
what its run printed, is reported). Exit status 1 if any record fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HEX40 = re.compile(r"^[0-9a-f]{40}$")
SITES = ("MHD", "TACd", "TACn")
# Model seconds of a whole synthetic run (backward), by case: steps × Δt.
SYNTHETIC_SECONDS = {"pulse": 10_800, "hx": 9_000}
EXCEEDANCE_KEYS = ("substeps", "exceeded", "over_T_L", "worst_sub_dt_over_T_Lw")


class Problems(list):
    def check(self, ok: bool, text: str) -> bool:
        if not ok:
            self.append(text)
        return bool(ok)


def _finite(x) -> bool:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(a.size and np.isfinite(a).all())


def _sample(p: Problems, where: str, block: dict, samples_key: str, n: int | None,
            rel_tol: float = 1e-9) -> None:  # fmt: skip
    """``block`` holds a mean, a standard error and the samples they summarise."""

    vals = block.get(samples_key)
    if not p.check(isinstance(vals, list) and _finite(vals), f"{where}: no finite {samples_key}"):
        return
    a = np.asarray(vals, dtype=float)
    if n is not None:
        p.check(a.size == n, f"{where}: {a.size} {samples_key}, settings say {n}")
    p.check((a > 0).all(), f"{where}: a {samples_key} value is not positive")
    p.check(_finite(block.get("mean")) and math.isclose(block["mean"], a.mean(), rel_tol=rel_tol),
            f"{where}: mean is not the mean of its {samples_key}")  # fmt: skip
    p.check(_finite(block.get("se")) and block["se"] >= 0, f"{where}: no standard error")


def _exceedance(p: Problems, rec: dict) -> None:
    ex = rec.get("substep_exceedance")
    if not p.check(isinstance(ex, dict), "no substep_exceedance"):
        return
    for layer in ("boundary_layer", "free_troposphere"):
        ok = isinstance(ex.get(layer), dict) and all(_finite(ex[layer].get(k))
                                                     for k in EXCEEDANCE_KEYS)  # fmt: skip
        p.check(ok, f"substep_exceedance.{layer}: fields missing")
    if not p:
        p.check(ex["boundary_layer"]["substeps"] + ex["free_troposphere"]["substeps"] > 0,
                "substep_exceedance: no sub-steps counted")  # fmt: skip
        p.check(ex.get("n_substeps") == rec["settings"]["n_substeps"],
                "substep_exceedance.n_substeps is not the setting")  # fmt: skip


def _runtime(p: Problems, rec: dict, steps: int | None) -> None:
    rt = rec.get("runtime") or {}
    p.check(rt.get("status") == "completed", f"runtime.status is {rt.get('status')!r}")
    if steps is not None:
        p.check(rt.get("steps") == steps, f"runtime.steps {rt.get('steps')}, expected {steps}")
    p.check(rt.get("device") == rec["settings"].get("device", rt.get("device")), "device differs")


def _provenance(p: Problems, rec: dict) -> None:
    pv = rec.get("provenance")
    if not p.check(isinstance(pv, dict), "no provenance"):
        return
    p.check(bool(HEX40.match(str(pv.get("source_sha")))),
            f"source_sha {pv.get('source_sha')!r} is not a clean 40-digit SHA")  # fmt: skip
    p.check(bool(HEX40.match(str(pv.get("src_tree")))), "src_tree is not a tree hash")
    p.check(str(pv.get("lpdm", "")).endswith("src/lpdm/__init__.py"), "lpdm path not recorded")
    p.check(isinstance(pv.get("seeds"), dict) and "seed" in pv["seeds"], "seeds not recorded")
    p.check(pv.get("settings") == rec.get("settings"), "provenance.settings differ from settings")
    p.check(bool(pv.get("config_hash")) and bool(pv.get("device")), "config hash or device missing")


def check_synthetic(rec: dict) -> Problems:
    p = Problems()
    s = rec["settings"]
    case = s.get("case")
    if not p.check(case in SYNTHETIC_SECONDS, f"case {case!r}"):
        return p
    keys = ("main",) if case == "pulse" else ("upwind", "downwind")
    if "backward" in rec:
        for k in keys:
            _sample(p, f"backward.{k}", rec["backward"].get(k) or {}, "members", s["members"])
        _exceedance(p, rec)
        _runtime(p, rec, round(SYNTHETIC_SECONDS[case] / s["dt_seconds"]))
    if "forward" in rec:
        for k in keys:
            blk = rec["forward"].get(k) or {}
            # the forward mean is over the particles; the groups are of nearly equal size
            _sample(p, f"forward.{k}", blk, "groups", None, rel_tol=1e-6)
            p.check(0 < blk.get("n_reaching", 0) <= blk.get("n", 0) <= s["n_fwd"],
                    f"forward.{k}: particle counts inconsistent")  # fmt: skip
    p.check("backward" in rec or "forward" in rec, "neither backward nor forward")
    p.check(math.isclose(s["substep_seconds"], s["dt_seconds"] / s["n_substeps"]),
            "substep_seconds is not dt / n")  # fmt: skip
    p.check((rec.get("case_parameters") or {}).get("dt_s") == s["dt_seconds"],
            "case_parameters.dt_s is not the setting")  # fmt: skip
    return p


def check_plume(rec: dict) -> Problems:
    p = Problems()
    s, r = rec["settings"], rec.get("result") or {}
    sub = r.get("subset_total_ratios")
    if p.check(isinstance(sub, list) and len(sub) == 10 and _finite(sub), "subset totals"):
        p.check(math.isclose(r.get("total_ratio", math.nan), float(np.mean(sub)), rel_tol=1e-9),
                "total_ratio is not the mean of its subsets")  # fmt: skip
        p.check(math.isclose(r.get("total_ratio_se", math.nan),
                             float(np.std(sub, ddof=1) / math.sqrt(10)), rel_tol=1e-9),
                "total_ratio_se is not that of its subsets")  # fmt: skip
        p.check(0.5 < r["total_ratio"] < 1.5, "total_ratio outside (0.5, 1.5)")
    for k in ("column_rel_rms", "column_rel_mean", "column_rel_max", "cell_l2_rel"):
        p.check(_finite(r.get(k)), f"{k} not finite")
    # the fitted width is undefined where a step skips cells (Δt > 50 s): NaN there only
    p.check(_finite(r.get("width_rel_mean")) or s["dt_seconds"] > 50, "width not finite")
    p.check(r.get("n_steps") == round(s["travel_seconds"] / s["dt_seconds"]),
            "n_steps is not travel / dt")  # fmt: skip
    p.check(r.get("n_columns", 0) > 0, "no columns scored")
    return p


def check_realmet(rec: dict) -> Problems:
    p = Problems()
    s, o = rec["settings"], rec.get("observables") or {}
    n = len(SITES) * s["members"]
    names = o.get("names")
    if p.check(isinstance(names, list) and len(names) == n, f"names: expected {n}"):
        p.check(all(any(str(x).startswith(site) for site in SITES) for x in names),
                "a release name belongs to no site")  # fmt: skip
    rings, bands = len(o.get("ring_edges_km", [])) - 1, len(o.get("band_edges_h", [])) - 1
    layers = len(o.get("z_edges_m", [])) - 1
    for key, shape in (("layers_s_m3_kg", (n, layers)), ("ring_band_s_m3_kg", (n, rings, bands)),
                       ("conc_mol_mol", (n,)), ("conc_by_band_mol_mol", (n, bands))):  # fmt: skip
        if not p.check(_finite(o.get(key)), f"{key}: missing or not finite"):
            continue
        a = np.asarray(o[key], dtype=float)
        p.check(a.shape == shape, f"{key}: shape {a.shape}, expected {shape}")
        p.check((a >= 0).all(), f"{key}: negative value")
    if not p:
        lay = np.asarray(o["layers_s_m3_kg"], dtype=float)
        rb = np.asarray(o["ring_band_s_m3_kg"], dtype=float)
        p.check((lay[:, 0] > 0).all(), "a release has no surface footprint")
        p.check(np.allclose(rb.sum(axis=(1, 2)), lay[:, 0], rtol=1e-4),
                "rings × bands do not sum to the surface layer")  # fmt: skip
        p.check(np.allclose(np.asarray(o["conc_by_band_mol_mol"]).sum(axis=1),
                            o["conc_mol_mol"], rtol=1e-4),
                "concentration by band does not sum to the concentration")  # fmt: skip
    _exceedance(p, rec)
    _runtime(p, rec, None)
    rt = rec.get("runtime") or {}
    if _finite(rt.get("steps")) and _finite(rt.get("hour_windows")):
        p.check(rt["steps"] * s["dt_seconds"] == rt["hour_windows"] * 3600,
                "steps × dt is not the hour windows run")  # fmt: skip
        p.check(rt["hour_windows"] >= s["hours"], "fewer hour windows than hours back")
    mc = rec.get("met_cache") or {}
    p.check(mc.get("misses") == 0 and mc.get("hits", 0) > 0,
            f"met windows not all from the saved cache: {mc}")  # fmt: skip
    return p


CHECKS = {"synthetic": check_synthetic, "plume": check_plume, "realmet": check_realmet}


def check_file(kind: str, path: Path) -> tuple[dict | None, Problems]:
    p = Problems()
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        p.append(f"does not load: {err}")
        return None, p
    if not p.check(isinstance(rec, dict) and isinstance(rec.get("settings"), dict), "no settings"):
        return None, p
    p.check(rec.get("name") == path.stem, f"name {rec.get('name')!r} is not the file name")
    try:
        p.extend(CHECKS[kind](rec))
    except (KeyError, TypeError, ValueError) as err:
        p.append(f"field missing or malformed: {err!r}")
    _provenance(p, rec)
    return rec, p


# --------------------------------------------------------------------------- the logs


def _log_text(log_dir: Path) -> str:
    return "\n".join(f.read_text(errors="replace") for f in sorted(log_dir.glob("*.log")))


def _close(printed: str, value: float) -> bool:
    """``printed`` is ``value`` at the precision it was printed with."""

    digits = len(printed.split(".")[1]) if "." in printed else 0
    if "." not in printed:  # %.4g of a large number: 4 significant figures
        return math.isclose(float(printed), value, rel_tol=6e-4)
    return abs(float(printed) - value) <= 0.51 * 10.0**-digits + 1e-12


def check_against_logs(kind: str, rec: dict, text: str) -> Problems:
    """Every result of ``rec`` was printed by its run, with the same numbers."""

    p = Problems()
    name = re.escape(rec["name"])
    if kind == "synthetic":
        for side in ("backward", "forward"):
            for k, v in (rec.get(side) or {}).items():
                m = re.findall(rf"{name} {side} {k}: ([-\d.]+) ± ([-\d.]+) ppb", text)
                if p.check(bool(m), f"no log line for {side} {k}"):
                    p.check(any(_close(a, v["mean"] * 1e9) and _close(b, v["se"] * 1e9)
                                for a, b in m), f"log line for {side} {k} differs")  # fmt: skip
    elif kind == "plume":
        m = re.findall(rf"{name}: total ([-+\d.]+)% ± ([\d.]+)%", text)
        r = rec["result"]
        if p.check(bool(m), "no log line"):
            p.check(any(_close(a, (r["total_ratio"] - 1) * 100)
                        and _close(b, r["total_ratio_se"] * 100) for a, b in m),
                    "log line differs")  # fmt: skip
    else:
        o = rec["observables"]
        conc = np.asarray(o["conc_mol_mol"], dtype=float) * 1e9
        for site in SITES:
            idx = [i for i, nm in enumerate(o["names"]) if str(nm).startswith(site + "_")]
            m = re.findall(rf"{name} {site}: 0-40 m [-\d.e+]+ ± [-\d.e+]+ s m3 kg-1; "
                           r"conc ([-\d.]+) ± ([-\d.]+) ppb", text)  # fmt: skip
            if p.check(bool(m), f"no log line for {site}"):
                p.check(any(_close(a, conc[idx].mean()) for a, _ in m),
                        f"log line for {site} differs")  # fmt: skip
        p.check(bool(re.search(rf"{name}: wall \d+ s, steps {rec['runtime']['steps']},", text)),
                "no closing log line with the step count")  # fmt: skip
    return p


# --------------------------------------------------------------------------- everything


def validate_dir(records_dir: Path, log_dir: Path | None = None) -> dict:
    """``{"records": [...], "stray": [...]}``: one row per record file, with its
    problems (empty if none), and the unfinished runs or writes found beside them."""

    text = _log_text(log_dir) if log_dir else None
    rows, stray = [], []
    for kind in CHECKS:
        d = records_dir / kind
        if not d.is_dir():
            continue
        for path in sorted(d.iterdir()):
            if path.suffix != ".json" or path.is_dir():
                stray.append(str(path))
                continue
            rec, problems = check_file(kind, path)
            if rec is not None and not problems and text is not None:
                problems.extend(check_against_logs(kind, rec, text))
            written = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
            rows.append({"kind": kind, "name": path.stem, "path": str(path),
                         "written": written.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "source_sha": ((rec or {}).get("provenance") or {}).get("source_sha"),
                         "problems": list(problems)})  # fmt: skip
    return {"records": rows, "stray": stray}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("records", type=Path)
    ap.add_argument("--logs", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="write the full result here")
    args = ap.parse_args(argv)
    out = validate_dir(args.records, args.logs)
    bad = [r for r in out["records"] if r["problems"]]
    by_kind: dict[str, int] = {}
    for r in out["records"]:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    print(f"{len(out['records'])} records ({by_kind}); {len(bad)} with problems; "
          f"{len(out['stray'])} unfinished runs or writes"
          + ("; each checked against the logs" if args.logs else ""))  # fmt: skip
    for r in bad:
        print(f"FAIL {r['kind']}/{r['name']} (written {r['written']}): " + "; ".join(r["problems"]))
    for s in out["stray"]:
        print(f"STRAY {s}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 1 if bad or out["stray"] else 0


if __name__ == "__main__":
    sys.exit(main())
