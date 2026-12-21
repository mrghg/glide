"""The CONVMEM measurement scripts (scripts/agent/convmem_probe.py, convmem_micro.py).

Review of PR #85: the probe's nested peak resets understated the event peak, the
CPU sweep reported growth of a lifetime high-water mark as each build's peak, and
``--compare`` exited 0 on a mismatch. Each test here fails on the old scripts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "agent"))

import convmem_micro as micro  # noqa: E402
import convmem_probe as probe_mod  # noqa: E402


class FakeAllocator:
    """``torch.cuda``'s four memory calls over a scripted allocation count."""

    def __init__(self, start: int) -> None:
        self.current = start
        self.peak = start

    def set(self, value: int) -> None:
        self.current = value
        self.peak = max(self.peak, value)

    def synchronize(self) -> None:
        pass

    def memory_allocated(self) -> int:
        return self.current

    def max_memory_allocated(self) -> int:
        return self.peak

    def reset_peak_memory_stats(self) -> None:
        self.peak = self.current


def test_probe_event_peak_spans_the_inner_reset() -> None:
    """The reviewer's case: event from 100, up to 500, down to 150, matrices up to
    230. Matrices +80, event +400, run peak 500 (the old probe gave +130)."""

    mem = FakeAllocator(100)
    probe = probe_mod.Probe(mem)
    event = probe.begin()
    mem.set(500)
    mem.set(150)
    inner = probe.begin()
    mem.set(230)
    assert probe.end(inner) == 80
    mem.set(120)
    assert probe.end(event) == 400
    assert probe.final_run_peak() == 500


def test_probe_records_the_whole_event_peak_through_the_wrappers() -> None:
    """Through `install`: a fake scheme whose event allocates before building the
    matrices; the event record carries the true peak above its baseline."""

    mem = FakeAllocator(100)

    class Scheme:
        def column_state(self, **k):
            mem.set(500)  # column profiles of every column
            mem.set(150)
            return SimpleNamespace(
                fires=torch.ones(4, dtype=torch.bool), pressure_pa=torch.zeros(4, 3)
            )

        def transition_matrices(self, cols, idx, **k):
            mem.set(230)
            mem.set(150)
            return torch.zeros(int(idx.numel()), 3, 3)

        def maybe_convect(self, **k):
            cols = self.column_state()
            self.transition_matrices(cols, torch.arange(2))
            return "particles", "state"

    em = SimpleNamespace(EmanuelReducedConvection=Scheme)
    records: list[dict] = []
    probe = probe_mod.Probe(mem)
    probe_mod.install(em, probe, records.append)
    window = SimpleNamespace(metadata=SimpleNamespace(time_start="t0"))
    out = Scheme().maybe_convect(met_window=window, active_mask=torch.ones(3, dtype=torch.bool))
    assert out == ("particles", "state")
    (rec,) = records
    assert rec["U"] == 2 and rec["n_fire"] == 4 and rec["Z"] == 3
    assert rec["base_bytes"] == 100
    assert rec["tm_peak_bytes"] == 80
    assert rec["mc_peak_bytes"] == 400


def _json_lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def test_micro_cpu_cases_are_measured_in_fresh_processes(capfd) -> None:
    """Two identical CPU builds, each in its own process: each starts from the same
    baseline and reports a build peak of at least the float32 result (in one
    process, by ru_maxrss growth, the second read 0). RSS also holds C-allocator
    arenas, so the peak is not checked from above."""

    assert micro.main(["--device", "cpu", "--cols", "1200", "1200", "--levels", "24"]) == 0
    a, b = _json_lines(capfd.readouterr().out)
    assert a["U"] == b["U"] == 1200
    result_bytes = 1200 * 24 * 24 * 4
    for r in (a, b):
        assert r["build_peak_bytes"] >= result_bytes, r
        assert r["peak_rss_bytes"] == r["rss_before_bytes"] + r["build_peak_bytes"]
    assert abs(a["rss_before_bytes"] - b["rss_before_bytes"]) < 0.25 * a["rss_before_bytes"]


def test_micro_compare_fails_on_a_planted_mismatch(capfd) -> None:
    args = ["--device", "cpu", "--cols", "300", "--levels", "16", "--compare"]
    assert micro.main(args) == 0
    good = [r for r in _json_lines(capfd.readouterr().out) if r.get("compare")]
    assert good and good[0]["bit_identical"] and good[0]["max_abs_diff"] == 0.0
    assert micro.main([*args, "--plant-mismatch"]) == 1
    bad = [r for r in _json_lines(capfd.readouterr().out) if r.get("compare")]
    assert bad and not bad[0]["bit_identical"] and bad[0]["max_abs_diff"] > 0.5


def test_micro_compare_max_difference_is_chunked() -> None:
    """The difference is found whichever column chunk holds it."""

    ref = torch.zeros(10, 4, 4)
    out = ref.clone()
    out[7, 1, 2] = 0.25
    rec = micro.compare(out, ref, chunk=3)
    assert rec == {"bit_identical": False, "max_abs_diff": 0.25}
    assert micro.compare(ref.clone(), ref, chunk=3) == {"bit_identical": True, "max_abs_diff": 0.0}


def test_micro_synthetic_columns_leave_every_optional_field_unset() -> None:
    """Review of PR #119: `synthetic_columns` zero-filled every field it did not name, so
    the fields `ColumnConvection` gained with a None default (task CLOUDHT's
    ``xi_base``/``xi_top``, before that task CONVFIX's ``layer_pressure_pa``) became zero
    tensors and the benchmark built a degenerate matrix (no updraft: ξ_b = ξ_t = 0). Every
    field with a None default must stay None, and the matrix must move air off the
    diagonal (the default path's cloud from Z/8 to 3Z/4)."""

    from lpdm.convection.emanuel import ColumnConvection, EmanuelReducedConvection

    cols = micro.synthetic_columns(4, 40, "cpu", torch.float32)
    for name, default in ColumnConvection._field_defaults.items():
        if default is None:
            assert getattr(cols, name) is None, name
    prob = EmanuelReducedConvection().transition_matrices(cols, torch.arange(4))
    off = prob - torch.diag_embed(torch.diagonal(prob, dim1=1, dim2=2))
    assert float(off.amax()) > 1e-3
