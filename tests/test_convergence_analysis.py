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


def _realmet(root: Path, levels: str, shift: float, rng) -> None:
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
        "name": f"realmet_L{levels}",
        "settings": {"case": "realmet", "levels": levels, "n_levels": int(levels),
                     "dt_seconds": 60, "n_substeps": 32, "n_particles": 20_000, "members": 4,
                     "hours": analyse.LEVELS_HOURS, "family": "levels"},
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
