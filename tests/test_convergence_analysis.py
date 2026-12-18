"""The A5 convergence analysis end to end, on fabricated run records.

``scripts/validation/convergence/analyse.py`` turns saved run records into the
summary, the grades and the results table. These tests write small records
with a known law into a temporary directory (no model run) and check that the
analysis recovers it, refuses records from two model sources, and renders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "convergence")
)

import analyse  # noqa: E402
import report  # noqa: E402

TREE = "a" * 40
EXCEEDANCE = {
    layer: {"substeps": 1000, "exceeded": 0, "over_T_L": 0, "worst_sub_dt_over_T_Lw": 0.0625}
    for layer in ("boundary_layer", "free_troposphere")
}


def _write(path: Path, rec: dict, tree: str = TREE) -> None:
    rec["provenance"] = {"src_tree": tree, "source_sha": "b" * 40, "seeds": rec.pop("seeds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def _pulse(root: Path, dt: int, n: int, value: float, rng, *, tree: str = TREE) -> None:
    members = value * (1.0 + 2e-4 * rng.standard_normal(20))
    groups = 2.75e-8 * (1.0 + 2e-4 * rng.standard_normal(10))
    rec = {
        "name": f"pulse_dt{dt:03d}_n{n:03d}",
        "settings": {"case": "pulse", "dt_seconds": dt, "n_substeps": n,
                     "deposition": "trapezoid", "n_back": 1000, "members": 20, "family": "S"},
        "backward": {"main": {"mean": float(members.mean()), "se": 0.0,
                              "members": members.tolist()}},
        "forward": {"main": {"mean": float(groups.mean()), "n": 1000,
                             "se": float(groups.std(ddof=1) / np.sqrt(10)),
                             "groups": groups.tolist()}},
        "substep_exceedance": EXCEEDANCE,
        "backward_seconds": 1.0,
        "seeds": {"seed": 0},
    }  # fmt: skip
    _write(root / "synthetic" / f"{rec['name']}.json", rec, tree)


def _realmet(root: Path, levels: str, shift: float, rng, *, hours: int | None = None,
             n_substeps: int = 32, dt: int = 60) -> None:  # fmt: skip
    hours = analyse.LEVELS_HOURS if hours is None else hours
    names = [f"{site}_{k:02d}" for site in analyse.SITES for k in range(4)]
    base = np.random.default_rng(7).uniform(0.9, 1.1, len(names))  # shared by every grid: paired
    val = base * (1.0 + shift) * (1.0 + 1e-4 * rng.standard_normal(len(names)))
    obs = {
        "names": names,
        "ring_edges_km": [0, 50, 1e9],
        "band_edges_h": [0, 24, 1e9],
        "layers_s_m3_kg": [[v, 2 * v, 3 * v] for v in val],
        "ring_band_s_m3_kg": [[[0.4 * v, 0.1 * v], [0.3 * v, 0.2 * v]] for v in val],
        "conc_mol_mol": (1e-9 * val).tolist(),
    }
    rec = {
        "name": f"realmet_L{levels}_dt{dt}_n{n_substeps}_h{hours}",
        "settings": {"case": "realmet", "levels": levels, "n_levels": int(levels),
                     "dt_seconds": dt, "n_substeps": n_substeps, "n_particles": 20_000,
                     "members": 4, "hours": hours, "family": "levels"},
        "observables": obs,
        "wall_seconds": 1.0,
        "substep_exceedance": EXCEEDANCE,
        "runtime": {"steps": 10, "peak_rss_bytes": 0, "peak_device_allocated_bytes": 0},
        "seeds": {"seed": 42},
    }  # fmt: skip
    _write(root / "realmet" / f"{rec['name']}.json", rec)


@pytest.fixture
def records(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    for dt in (15, 60, 180, 300, 900):  # first order: −1e-4 per second of step
        _pulse(tmp_path, dt, round(dt / 1.875), 2.75e-8 * (1.0 - 1e-4 * dt), rng)
    for levels, shift in (("40", 0.02), ("80", 0.005), ("160", 0.0)):
        _realmet(tmp_path, levels, shift, rng)
    return tmp_path


def test_summary_recovers_a_first_order_time_step_error(records: Path) -> None:
    summary = analyse.build(records, None)
    block = summary["pulse"]["S"]
    assert [r["dt"] for r in block["rows"]] == [900, 300, 180, 60, 15]  # coarse to fine
    grade = block["backward_vs_finest"]["grade"]
    assert grade["verdict"] == "pass" and grade["n_points"] == 4
    assert block["backward_vs_finest"]["finite_reference_fit"]["slope"] == pytest.approx(
        1.0, abs=0.05
    )
    two = block["backward_vs_finest"]["two_orders"]
    assert two["first"] == pytest.approx(-1e-4, rel=0.05)
    assert abs(two["second"]) < 3 * two["second_se"] + 1e-9


def test_summary_grades_the_vertical_grid_under_both_readings_of_the_noise(records: Path) -> None:
    levels = analyse.build(records, None)["realmet"]["levels"]
    assert levels["order"] == ["40", "80", "160"] and levels["reference"] == "160"
    grade = levels["grades"]["MHD / 0–40 m"]
    # 2% from the finest grid: far outside this study's noise, and outside one release's
    # (the members' spread here is about 6%, so 2 standard errors is about 12%: inside).
    assert grade["falls"] and grade["default_vs_finest"]["rel"] == pytest.approx(0.02, abs=1e-3)
    assert grade["verdict_study_noise"] == "fail"
    assert grade["verdict_production_noise"] == "pass"


def test_summary_compares_sub_step_counts_on_real_meteorology(records: Path) -> None:
    rng = np.random.default_rng(5)
    for n, shift in ((32, 0.03), (64, 0.015), (128, 0.0)):  # first order in the sub-step
        _realmet(records, "40", shift, rng, hours=analyse.SUBSTEP_HOURS, n_substeps=n)
    summary = analyse.build(records, None)
    block = summary["realmet"]["substeps"]
    assert block["order"] == [32, 64, 128] and block["reference"] == 128
    rows = {r["setting"]: r for r in block["table"]["TACn"]["0–40 m"]}
    assert rows[32]["vs_ref"]["rel"] == pytest.approx(0.03, abs=1e-3)
    assert rows[64]["vs_ref"]["rel"] == pytest.approx(0.015, abs=1e-3)
    # the 12-hour runs stay out of the vertical-grid sweep, which is read at its own length
    assert summary["realmet"]["levels"]["order"] == ["40", "80", "160"]
    text = report.render(summary)
    assert "not in the design" in text and "128 sub-steps" in text


def test_a_first_order_error_against_a_finite_reference_is_reported_both_ways(
    records: Path,
) -> None:
    rng = np.random.default_rng(11)
    for dt in (30, 60, 120, 300):  # exactly first order: 1e-4 per second of step
        _realmet(records, "40", 1e-4 * dt, rng, hours=analyse.SHORT_HOURS, dt=dt)
    summary = analyse.build(records, None)
    block = summary["realmet"]["dt_N"]
    assert block["reference"] == 30
    graded = block["rates"]["TACn / 0–40 m"]
    finite = block["finite_reference_fit"]["TACn / 0–40 m"]
    # against the 30 s run the log-log slope of a first-order error is above 1 ...
    assert graded["slope"] > 1.15 and graded["verdict"] in ("pass", "fail")
    # ... and the fit that allows for the finite reference recovers the order
    assert finite["slope"] == pytest.approx(1.0, abs=0.08)
    text = report.render(summary)
    assert "allows for the finite reference, gives p = +1.0" in text


def test_every_graded_line_is_in_the_table_of_grades(records: Path) -> None:
    text = report.render(analyse.build(records, None))
    head, body = text.split("## 1. The time step")
    table = [ln for ln in head.splitlines() if ln.startswith("| ") and "---" not in ln][1:]
    graded = [ln for ln in body.splitlines() if ln.startswith("- ")
              and (": predicted rate" in ln or "Verdict against this study's noise" in ln)]  # fmt: skip
    assert graded and len(table) == len(graded)
    for verdict in ("pass", "fail", "cannot be evaluated"):
        assert sum(f"**{verdict}**" in ln for ln in graded if ": predicted rate" in ln) == sum(
            ln.rstrip(" |").endswith(verdict) for ln in table if "| none |" not in ln
        )


def test_records_of_two_model_sources_are_refused(records: Path) -> None:
    _pulse(records, 30, 16, 2.74e-8, np.random.default_rng(0), tree="c" * 40)
    with pytest.raises(ValueError, match="different src/lpdm trees"):
        analyse.build(records, None)


def test_report_renders_every_section_present(records: Path) -> None:
    text = report.render(analyse.build(records, None))
    assert "## 1. The time step" in text and "## 2. The vertical grid" in text
    assert "Sub-step exceedance counters" in text
    assert "**pass**" in text and "**fail**" in text
    assert "$" not in text  # no LaTeX: the page must render as plain GitHub Markdown


# --------------------------------------------------------------------------- record validation


def _plume_record(root: Path, seed: int = 0) -> Path:
    import validate_records  # noqa: F401  (import check: the module is on the path)

    sub = (1.0 + 1e-3 * np.random.default_rng(seed).standard_normal(10)).tolist()
    settings = {"case": "plume", "dt_seconds": 5.0, "n_particles": 1000,
                "deposition": "trapezoid", "family": "dt", "travel_seconds": 4000.0}  # fmt: skip
    rec = {
        "name": f"plume_dt5_n1000_trapezoid_s{seed}",
        "settings": settings,
        "result": {"total_ratio": float(np.mean(sub)),
                   "total_ratio_se": float(np.std(sub, ddof=1) / np.sqrt(10)),
                   "subset_total_ratios": sub, "column_rel_rms": 0.01, "column_rel_mean": 0.0,
                   "column_rel_max": 0.02, "cell_l2_rel": 0.05, "width_rel_mean": 0.001,
                   "n_columns": 74, "n_steps": 800},
        "seconds": 1.0,
        "provenance": {"source_sha": "b" * 40, "src_tree": TREE, "config_hash": "0123456789",
                       "lpdm": "/repo/src/lpdm/__init__.py", "seeds": {"seed": seed},
                       "device": "cpu", "settings": settings},
    }  # fmt: skip
    path = root / "plume" / f"{rec['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return path


def _log_line(path: Path) -> str:
    r = json.loads(path.read_text())
    res = r["result"]
    return (f"{r['name']}: total {res['total_ratio'] - 1:+.4%} ± {res['total_ratio_se']:.4%}, "
            "columns rms 1.0000%, width +0.1000% (1 s)\n")  # fmt: skip


def test_a_complete_record_that_its_log_vouches_for_is_valid(tmp_path: Path) -> None:
    import validate_records

    path = _plume_record(tmp_path / "records")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "plume.log").write_text(_log_line(path))
    out = validate_records.validate_dir(tmp_path / "records", tmp_path / "logs")
    assert [r["problems"] for r in out["records"]] == [[]] and out["stray"] == []


def test_truncated_altered_unlogged_and_unfinished_records_are_reported(tmp_path: Path) -> None:
    import validate_records

    root = tmp_path / "records"
    good, cut, altered, unlogged = (_plume_record(root, seed) for seed in range(4))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "plume.log").write_text(
        _log_line(good) + _log_line(cut) + _log_line(altered)
    )
    cut.write_text(cut.read_text()[:200])  # a write that ran out of disk
    rec = json.loads(altered.read_text())
    rec["result"]["total_ratio"] += 0.01  # no longer the mean of its subsets, nor the logged value
    altered.write_text(json.dumps(rec))
    (root / "plume" / "run_plume_dt5_unfinished").mkdir()  # a run that never reached its record
    out = validate_records.validate_dir(root, tmp_path / "logs")
    problems = {r["name"]: r["problems"] for r in out["records"]}
    assert problems[good.stem] == []
    assert any("does not load" in p for p in problems[cut.stem])
    assert any("not the mean of its subsets" in p for p in problems[altered.stem])
    assert problems[unlogged.stem] == ["no log line"]
    assert len(out["stray"]) == 1 and out["stray"][0].endswith("run_plume_dt5_unfinished")
    assert validate_records.main([str(root), "--logs", str(tmp_path / "logs")]) == 1
