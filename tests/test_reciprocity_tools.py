"""The reciprocity study tools (``scripts/validation/reciprocity``): the
forward record's summaries, and the checks before pooling
run records (the #91 and #92 reviews)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import test_reciprocity_pulse as tp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/validation/reciprocity"))

import provenance  # noqa: E402
import run_hx  # noqa: E402
import run_pulse  # noqa: E402

import lpdm  # noqa: E402


def test_forward_record_takes_every_summary_from_the_trapezoid_contributions() -> None:
    """The reaching count and the 20 group means come from the same contribution
    array as the reported enhancement (``a_trap``); the left rule is a labelled
    diagnostic (the #91 review: they used ``a_left``)."""

    rng = np.random.default_rng(0)
    a_trap = np.where(rng.random(400) < 0.3, rng.random(400), 0.0)
    a_left = np.where(rng.random(400) < 0.6, 2.0 + rng.random(400), 0.0)
    f = tp.ForwardResult(a_left=a_left, a_trap=a_trap, n_steps=120)
    rec = run_pulse.forward_summary(f)
    assert rec["forward"] == pytest.approx(a_trap.mean())
    assert rec["forward_n_reaching"] == int((a_trap > 0).sum())
    assert np.mean(rec["forward_groups"]) == pytest.approx(a_trap.mean())
    assert rec["diagnostic_left_rule_forward"] == pytest.approx(a_left.mean())
    assert not any(k.startswith("forward") and "left" in k for k in rec)


def _pulse_record(seed: int, conventions: dict | None, n: int = 16, device: str = "cpu") -> dict:
    rec = {
        "args": {"n_substeps": str(n), "seed": str(seed), "device": device, "tag": "",
                 "deposition": "trapezoid", "zero_start": "False", "n_back": "10",
                 "members": "2", "n_fwd": "100"},
        "backward": 1.0, "backward_se": 0.1, "forward": 1.0, "forward_se": 0.1,
    }  # fmt: skip
    if conventions is not None:
        rec["provenance"] = provenance.provenance(lpdm.__file__, conventions)
    else:  # a record made before FREEZE2: 'forward' is the left rule, the trapezoid beside it
        rec.update(forward_trap=1.0, forward_trap_se=0.1)
    return rec


_CONV = {"forward_receptor_sampling": "trapezoid", "forward_start": "random"}


def _write(d: Path, name: str, rec: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    p.write_text(json.dumps(rec))
    return p


def test_pulse_table_refuses_duplicates_and_mixed_conventions(tmp_path: Path) -> None:
    """``run_pulse`` pools only records with one physics revision and set of
    conventions, one per (sub-steps, device, seed), naming the offending files; a
    zero-start control is left out of the pool, not mixed into it."""

    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, "n16_s0", _pulse_record(0, _CONV))
    _write(a, "n16_s1", _pulse_record(1, _CONV))
    _write(a, "n16_s2", _pulse_record(2, {**_CONV, "forward_start": "zero"}))
    assert len(run_pulse.load_runs([a])) == 2
    dup = _write(b, "n16_s0", _pulse_record(0, _CONV))
    with pytest.raises(ValueError, match="duplicate") as err:
        run_pulse.load_runs([a, b])
    assert str(dup) in str(err.value) and str(a / "n16_s0.json") in str(err.value)
    dup.unlink()
    old = _write(b, "n16_s5", _pulse_record(5, None))  # made before provenance was recorded
    with pytest.raises(ValueError, match="refusing to pool") as err:
        run_pulse.load_runs([a, b])
    assert str(old) in str(err.value)
    old.unlink()
    _write(b, "n16_s6", _pulse_record(6, {**_CONV, "forward_receptor_sampling": "left"}))
    with pytest.raises(ValueError, match="refusing to pool"):
        run_pulse.load_runs([a, b])


def test_pulse_table_refuses_an_archive_of_only_unrecorded_runs(tmp_path: Path) -> None:
    """Records that all lack provenance are refused too (the second review of
    #91: they pooled silently); ``--legacy-forward`` tabulates such an archive on
    its own, and still never mixes it with recorded runs."""

    old = tmp_path / "old"
    for seed in (0, 1):
        _write(old, f"n16_s{seed}", _pulse_record(seed, None))
    with pytest.raises(ValueError, match="no recorded provenance") as err:
        run_pulse.load_runs([old])
    assert str(old / "n16_s0.json") in str(err.value)
    assert len(run_pulse.load_runs([old], legacy_forward="trap")) == 2
    new = tmp_path / "new"
    _write(new, "n16_s2", _pulse_record(2, _CONV))
    with pytest.raises(ValueError, match="refusing to pool"):
        run_pulse.load_runs([old, new], legacy_forward="trap")
    with pytest.raises(ValueError, match="no recorded provenance"):
        provenance.check_poolable([(Path("x.json"), {"args": {}})])


def test_legacy_pulse_record_takes_the_declared_forward_sampling(tmp_path: Path) -> None:
    """A pre-provenance record holding both forwards (PR #89 and RERUN both do;
    'forward' the left rule, 'forward_trap' the trapezoid) is tabulated with the
    sampling the caller declares, which the table prints: #89 matches left,
    RERUN trap (PR #93 review). Without a declaration, or without the estimate
    declared, it is refused."""

    old = tmp_path / "old"
    for seed in (0, 1):
        rec = _pulse_record(seed, None)
        rec.update(forward=2.0, forward_se=0.2, forward_trap=1.5, forward_trap_se=0.15)
        _write(old, f"n16_s{seed}", rec)
    with pytest.raises(ValueError, match="no recorded provenance"):
        run_pulse.load_runs([old])
    for conv, (m, se) in {"trap": (1.5, 0.15), "left": (2.0, 0.2)}.items():
        for _, r in run_pulse.load_runs([old], legacy_forward=conv):
            assert (r["forward"], r["forward_se"]) == (m, se)
            assert r["forward_source"] == run_pulse.LEGACY_FORWARD_LABELS[conv]
        out = run_pulse.table([old], ref=16, legacy_forward=conv)
        assert run_pulse.LEGACY_FORWARD_LABELS[conv] in out
        assert f"{m * 1e9:.4f} ±" in out
    with pytest.raises(ValueError, match="'left' or 'trap'"):
        run_pulse.load_runs([old], legacy_forward="both")
    # a record whose 'forward' equals 'forward_trap' (3421946 to FREEZE2) has no left rule
    same = _pulse_record(2, None)
    same.update(forward=1.5, forward_trap=1.5)
    p = _write(old, "n16_s2", same)
    assert len(run_pulse.load_runs([old], legacy_forward="trap")) == 3
    with pytest.raises(ValueError, match="cannot take left") as err:
        run_pulse.load_runs([old], legacy_forward="left")
    assert str(p) in str(err.value)
    bare = _pulse_record(3, None)
    del bare["forward_trap"], bare["forward_trap_se"]
    _write(old, "n16_s3", bare)
    with pytest.raises(ValueError, match="cannot take trap"):
        run_pulse.load_runs([old], legacy_forward="trap")


def test_provenance_records_the_source_and_physics_revision() -> None:
    prov = provenance.provenance(lpdm.__file__, _CONV)
    assert len(prov["source_sha"].split("-")[0]) == 40
    assert prov["physics_revision"]["latest_decision"] >= "0037"
    assert len(prov["physics_revision"]["decisions_digest"]) == 16
    assert prov["conventions"] == _CONV


def test_hx_tables_select_by_the_recorded_start_and_refuse_unrecorded(tmp_path: Path) -> None:
    """``run_hx`` reads each run's start from its record; a record without one
    (#90's, whose ``eulerian_release`` False meant a zero start before #91 and the
    production start after it) is refused, naming the file."""

    def rec(start: str | None) -> dict:
        r = {"args": {"n_substeps": 64, "seed": 0, "device": "cpu", "case": "near"}}
        if start is not None:
            r["provenance"] = provenance.provenance(
                lpdm.__file__, {"backward_start": start, "forward_start": "Eulerian"}
            )
        return r

    _write(tmp_path, "n64_s0", rec("production"))
    _write(tmp_path, "n64_s1", rec("zero"))
    assert len(run_hx._load([tmp_path], "production")) == 1
    assert len(run_hx._load([tmp_path], "zero")) == 1
    old = _write(tmp_path, "n64_s2", rec(None))
    with pytest.raises(ValueError, match="no recorded start convention") as err:
        run_hx._load([tmp_path], "production")
    assert str(old) in str(err.value)
