"""``scripts/validation/reciprocity/pulse_coverage.py`` on the trapezoid runtime:
a known hit, a genuine zero, and a hook that was never called (the #91 review:
the script hooked ``_deposit_step``, which the runtime no longer calls, and
failed with ``KeyError: 'hit'``)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import test_reciprocity_pulse as tp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/validation/reciprocity"))

import pulse_coverage  # noqa: E402

_TINY = {"n_particles": 400, "n_members": 2, "seed": 3, "n_substeps": 4}

# Every particle starts in the 0-40 m receptor layer, inside the output grid, at a
# node whose next half step it is active in; a source patch over the whole grid,
# with a "pulse" spanning every age, is reached by all of them.
_EVERYWHERE = replace(
    tp.PULSE,
    source_lon=tp.PULSE.lon_bounds,
    source_lat=tp.PULSE.lat_bounds,
    emission_t=(tp.PULSE.receptor_t[1] - 10 * 3600.0, tp.PULSE.receptor_t[1] + 3600.0),
)
# A pulse older than any counted age (the run length plus the window): no one.
_NEVER = replace(
    _EVERYWHERE,
    emission_t=(tp.PULSE.receptor_t[1] - 10 * 3600.0, tp.PULSE.receptor_t[1] - 9 * 3600.0),
)


def test_pulse_coverage_counts_a_known_hit_and_a_genuine_zero(tmp_path: Path) -> None:
    """Default suite, seconds: on the trapezoid runtime the coverage hook (ported
    from `_deposit_step` to `_deposit_trapezoid_node`) counts every particle for a
    source everywhere at every age, none for a pulse older than any counted age,
    and a number in between for the PULSE source; with `endpoint` deposition, where
    the node deposit is never called, it raises rather than reporting zero."""

    targets = {"everywhere": _EVERYWHERE, "never": _NEVER, "pulse": tp.PULSE}
    counts = pulse_coverage.run_coverage(tmp_path / "trap", targets, **_TINY)
    n = _TINY["n_particles"] * _TINY["n_members"]
    assert counts["everywhere"] == n
    assert counts["never"] == 0
    assert 0 <= counts["pulse"] < n
    with pytest.raises(pulse_coverage.HookNotCalled):
        pulse_coverage.run_coverage(tmp_path / "endpoint", targets, deposition="endpoint", **_TINY)
