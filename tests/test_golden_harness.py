"""Tests for the golden-fixture comparison and benchmark parser (scripts/agent, task A0).

Synthetic arrays and log text only: no meteorology, no model run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "agent"))

import benchmark  # noqa: E402
import compare_golden as cg  # noqa: E402
import golden_common as gc  # noqa: E402

CUDA_TOL = cg.Tolerance(exact=False, **cg.CUDA_DEFAULTS)


def _fixture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    b = rng.random((3, 1, 2, 8, 9)).astype(np.float32) * 100.0
    b[:, :, :, :2, :] = 0.0  # empty cells, as in a real footprint
    return b


def test_identical_footprints_pass_exact_and_cuda():
    b = _fixture()
    for tol in (cg.Tolerance(exact=True), CUDA_TOL):
        r = cg.compare_footprints(b.copy(), b, tol)
        assert r["pass"]
        assert r["worst"]["max_abs"] == 0.0
        assert r["worst"]["releases_bitwise_equal"] == 3


def test_one_ulp_fails_exact_passes_cuda():
    b = _fixture()
    a = b.copy()
    a[1, 0, 1, 5, 5] = np.nextafter(a[1, 0, 1, 5, 5], np.float32(np.inf))
    assert not cg.compare_footprints(a, b, cg.Tolerance(exact=True))["pass"]
    r = cg.compare_footprints(a, b, CUDA_TOL)
    assert r["pass"]
    assert r["releases"][1]["cells_differing"] == 1
    assert r["releases"][0]["bitwise_equal"] and not r["releases"][1]["bitwise_equal"]


def test_cell_bound_is_relative_plus_floor_of_release_max():
    b = _fixture()
    maxb = float(np.abs(b[0]).max())
    a = b.copy()
    # An empty cell may take up to 1e-7 * max|b| ...
    a[0, 0, 0, 0, 0] = 0.9e-7 * maxb
    r = cg.compare_footprints(a, b, CUDA_TOL)
    assert r["releases"][0]["cell_ratio"] == pytest.approx(0.9, rel=1e-3)
    assert r["releases"][0]["cells_new_nonzero"] == 1
    # ... but not more.
    a[0, 0, 0, 0, 0] = 1.1e-7 * maxb
    r = cg.compare_footprints(a, b, CUDA_TOL)
    assert r["releases"][0]["cell_ratio"] > 1.0
    assert not r["pass"]


def test_relative_cell_error_above_limit_fails():
    b = _fixture()
    a = b.copy()
    i = (2, 0, 1, 6, 3)
    a[i] = b[i] * (1 + 5e-5)
    r = cg.compare_footprints(a, b, CUDA_TOL)
    assert not r["releases"][2]["pass"]
    assert r["worst"]["max_rel"] == pytest.approx(5e-5, rel=1e-2)


def test_release_total_criterion():
    b = _fixture()
    a = b.copy()
    # Every cell 4e-6 high: inside the per-cell bound (1e-5), outside the total (1e-6).
    a[0] = (b[0].astype(np.float64) * (1 + 4e-6)).astype(np.float32)
    r = cg.compare_footprints(a, b, CUDA_TOL)
    assert r["releases"][0]["cell_ratio"] < 1.0
    assert r["releases"][0]["total_rel"] == pytest.approx(4e-6, rel=0.05)
    assert not r["pass"]
    loose = cg.Tolerance(exact=False, rtol=1e-5, atol_frac=1e-7, total_rtol=1e-5)
    assert cg.compare_footprints(a, b, loose)["pass"]


def test_shape_mismatch_fails():
    b = _fixture()
    r = cg.compare_footprints(b[:2], b, CUDA_TOL)
    assert not r["pass"] and "shape" in r["error"]


LOG = """\
2026-11-24 12:42:22,473 INFO __main__: something
GLIDE phase timers — total wall 1202.8s  (met fetches: 168)  [no CUDA sync: GPU phases under-counted]
------------------------------------------------------------------------------
  phase                      total_s   % wall      calls      ms/call
  met_fetch                   943.31    78.4%      17280       54.590
  gridder                      75.69     6.3%      17280        4.380
  convection                   14.61     1.2%        288       50.728
  (residual/untimed)          103.60     8.6%
==============================================================================
LPDM run complete
\tMaximum resident set size (kbytes): 53300000
\tElapsed (wall clock) time (h:mm:ss or m:ss): 20:17.70
"""


def test_parse_phase_table_and_time_v(tmp_path):
    t = benchmark.parse_phase_table(LOG)
    assert t["total_wall_s"] == 1202.8 and t["met_fetches"] == 168
    assert not t["gpu_synced"]
    names = [p["phase"] for p in t["phases"]]
    assert names == ["met_fetch", "gridder", "convection", "(residual/untimed)"]
    assert t["phases"][0]["calls"] == 17280 and t["phases"][0]["ms_per_call"] == 54.59
    assert t["phases"][-1]["calls"] is None
    log = tmp_path / "run.log"
    log.write_text(LOG)
    s = benchmark.summarise(log, None, None)
    assert s["process_wall_s"] == pytest.approx(1217.7)
    assert s["max_rss_gb"] == pytest.approx(53.3)
    md = benchmark.to_markdown(s)
    assert "| met_fetch | 943.31 | 78.4 | 17280 | 54.590 |" in md


@pytest.mark.parametrize(
    ("source", "label"),
    [
        ("allocator_high_water_mark", "| peak GPU allocated / reserved | 3.38 / 4.38 GiB |"),
        (None, "| GPU allocated / reserved, largest step sample (under-reports the peak) |"),
    ],
)
def test_benchmark_labels_sampled_device_memory_as_not_the_peak(tmp_path, source, label):
    """Metadata from before the high-water-mark fix (no ``peak_device_memory_source``)
    holds the largest step-boundary sample, which missed the transients (0.85 GiB on a
    run whose batch peak was 3.38 GiB): the table must not call it the peak."""

    import json

    runtime = {"peak_device_allocated_bytes": int(3.38 * 2**30)}
    runtime["peak_device_reserved_bytes"] = int(4.38 * 2**30)
    if source is not None:
        runtime["peak_device_memory_source"] = source
    (tmp_path / gc.METADATA_FILE).write_text(json.dumps({"runtime": runtime}))
    log = tmp_path / "run.log"
    log.write_text(LOG)
    md = benchmark.to_markdown(benchmark.summarise(log, tmp_path, None))
    assert label in md
    assert ("| peak GPU" in md) == (source is not None)


def test_parse_phase_table_absent():
    assert benchmark.parse_phase_table("no timers here\n") is None


def _resolved(**turbulence):
    return {
        "io": {"output_dir": "/somewhere"},
        "simulation": {"device": "cpu", "dt_seconds": 60},
        "turbulence": {"n_substeps": 32, "meander": {"enabled": True}, **turbulence},
        "output_grid": {"z_edges": [0.0, 40.0]},
    }


def test_config_diff_separates_a_new_key_from_a_changed_one():
    """A key the fixture predates is a note; a changed default is a difference."""

    fixture = _resolved()
    same = _resolved()
    same["io"]["output_dir"] = "/elsewhere"  # run-specific, ignored
    same["simulation"]["device"] = "cuda"
    assert gc.config_diff_notes(gc.config_diff(fixture, same)) == []

    with_new_key = _resolved(drift_displacement="full")
    diff = gc.config_diff(fixture, with_new_key)
    assert diff == {
        "added": {"turbulence.drift_displacement": "full"},
        "removed": {},
        "changed": {},
    }
    (note,) = gc.config_diff_notes(diff)
    assert "the fixture predates" in note and "DIFFERS" not in note

    changed_default = _resolved(n_substeps=16)
    diff = gc.config_diff(fixture, changed_default)
    assert diff["changed"] == {"turbulence.n_substeps": [32, 16]}
    (note,) = gc.config_diff_notes(diff)
    assert "DIFFERS" in note and "turbulence.n_substeps: 32 -> 16" in note

    both = _resolved(drift_displacement="half", n_substeps=16)
    del both["output_grid"]["z_edges"]
    notes = gc.config_diff_notes(gc.config_diff(fixture, both))
    assert len(notes) == 2 and "DIFFERS" in notes[0] and "removed" in notes[0]
    # A list is compared whole, and a nested new section is reported by its leaves.
    nested = _resolved()
    nested["convection"] = {"emanuel": {"mass_consistent_layers": False}}
    assert list(gc.config_diff(fixture, nested)["added"]) == [
        "convection.emanuel.mass_consistent_layers"
    ]


def test_env_notes_flag_a_compiled_run_against_an_eager_fixture():
    """FREEZE2: a CPU check run with GLIDE_COMPILE=1 (left over from a CUDA step)
    differed from the eager fixture; the comparison now prints both environments
    and notes the difference."""

    fixture = {"OMP_NUM_THREADS": "8"}
    assert not gc.compile_on(fixture)
    assert gc.compile_on({"GLIDE_COMPILE": "1"})
    assert not gc.compile_on({"GLIDE_COMPILE": "0"})
    assert gc.env_notes(fixture, {"OMP_NUM_THREADS": "8", "GLIDE_COMPILE": "0"}) == []
    notes = gc.env_notes(fixture, {"OMP_NUM_THREADS": "8", "GLIDE_COMPILE": "1"})
    assert len(notes) == 1 and "torch.compile is on in this run but off" in notes[0]
    assert "OMP_NUM_THREADS 4" in gc.env_notes(fixture, {"OMP_NUM_THREADS": "4"})[0]
    assert gc.env_summary(fixture, 8) == (
        "GLIDE_COMPILE=unset (compile off), OMP_NUM_THREADS=8, torch threads 8"
    )


_FAKE_PY = """#!/bin/bash
# Stands in for python: records each golden step's device and GLIDE_COMPILE, and
# writes the run log where golden_common.run_glide would.
[ "$1" = "-" ] && exit 0
step=$(basename "$1"); shift
device=""; run_dir=""
while [ $# -gt 0 ]; do
  case $1 in --device) device=$2; shift ;; --run-dir) run_dir=$2; shift ;; esac
  shift
done
echo "$step $device GLIDE_COMPILE=${GLIDE_COMPILE:-unset}" >> "$FAKE_RECORD"
[ -n "$run_dir" ] && : > "$run_dir.log"
[ -n "$run_dir" ] && [ -n "${FAKE_LOG_COMPILE:-}" ] && echo "torch.compile enabled" > "$run_dir.log"
exit 0
"""


def test_a_cpu_step_after_a_cuda_step_runs_uncompiled(tmp_path):
    """FREEZE2: `regenerate_golden.sh cuda-smoke-check cpu-smoke-check` ran the CPU
    check with the CUDA step's GLIDE_COMPILE=1. With a stand-in python (no model
    run, no GPU), the CUDA step sees GLIDE_COMPILE=1 and the CPU step after it 0."""

    import os
    import subprocess

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "agent" / "regenerate_golden.sh"
    dirty = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "src"])
    if dirty.returncode != 0:
        pytest.skip("the script refuses to run with uncommitted src/ changes")
    fake_py = tmp_path / "python"
    fake_py.write_text(_FAKE_PY)
    fake_py.chmod(0o755)
    env_root = tmp_path / "env"
    (env_root / "scripts").mkdir(parents=True)
    (env_root / "scripts" / "gpu_env.sh").write_text("export FAKE_GPU_ENV=1\n")
    record = tmp_path / "record.txt"
    env = {
        **os.environ,
        "GLIDE_PYTHON": str(fake_py),
        "GLIDE_ENV_ROOT": str(env_root),
        "GLIDE_GPU_LOCK": str(tmp_path / "gpu.lock"),
        "FAKE_RECORD": str(record),
    }
    env.pop("GLIDE_COMPILE", None)
    out = subprocess.run(
        ["bash", str(script), str(tmp_path / "out"), "cuda-smoke-check", "cpu-smoke-check"],
        env=env,
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert record.read_text().splitlines() == [
        "compare_golden.py  GLIDE_COMPILE=1",
        "compare_golden.py  GLIDE_COMPILE=0",
    ]
    # And a CPU run whose log shows torch.compile fails its step.
    env["FAKE_LOG_COMPILE"] = "1"
    out = subprocess.run(
        ["bash", str(script), str(tmp_path / "out2"), "cpu-smoke-check"],
        env=env,
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert out.returncode != 0 and "the CPU run used torch.compile" in out.stderr
