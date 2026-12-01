"""Plant faults in GLIDE's footprint writing and show the PULSE comparison fails.

    PYTHONPATH=src python scripts/validation/reciprocity/pulse_planted_faults.py OUT_DIR [--slow]

The faults in ``tests/test_reciprocity_pulse.py::FAULTS`` are in the reading of
the store. These are in the model's own counting, patched for the run only
(nothing in ``src/`` changes) into both deposit functions of ``lpdm.main``:
``_deposit_trapezoid_node``, which the default ``trapezoid`` runtime calls (one
deposit per node), and ``_deposit_step``, which ``endpoint`` calls:

- ``age_bin_off_by_one``: every deposit lands one age bin older than it is;
- ``density_missing``: residence is counted in plain seconds (no 1/ρ_d) while
  the store still declares ``dry_air`` in s m³ kg⁻¹.

Every plant (``none`` too) counts the calls it intercepts, and the script stops
if a run made none, so a renamed or bypassed deposit function cannot leave a
fault silently unplanted. For each it runs the test's comparison
(``pulse_comparisons``, the quick counts, or the slow test's with ``--slow``) and
prints the production prediction's verdict against the test's criteria.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_pulse as tp  # noqa: E402

import lpdm.main as lm  # noqa: E402

_STEP = lm._deposit_step
_NODE = lm._deposit_trapezoid_node
CALLS = {"_deposit_step": 0, "_deposit_trapezoid_node": 0}
_IN_NODE = [False]


def _older(half, by_s):
    return None if half is None else lm._HalfStep(half.mask, half.age_s + by_s, half.half_s)


def _step_age_bin_off_by_one(kw):
    kw["elapsed_s"] = kw["elapsed_s"] + kw["time_bin_s"]
    kw["t_idx"] = kw["t_idx"] + 1
    return kw


def _node_age_bin_off_by_one(kw):
    kw["before"] = _older(kw["before"], kw["time_bin_s"])
    kw["after"] = _older(kw["after"], kw["time_bin_s"])
    return kw


def _density_missing(kw):
    kw["particle_density"] = None
    return kw


def _unchanged(kw):
    return kw


def _plant(step_fault, node_fault):
    """Wrappers for the two deposit functions that apply the faults and count calls."""

    def step(*args, **kw):
        CALLS["_deposit_step"] += 1
        return _STEP(*args, **step_fault(kw))

    def node(*args, **kw):
        # At a met-window-edge node `_deposit_trapezoid_node` calls itself (through
        # the module global, so this wrapper) once per half: the fault is applied
        # on the outer call only.
        if _IN_NODE[0]:
            return _NODE(*args, **kw)
        CALLS["_deposit_trapezoid_node"] += 1
        _IN_NODE[0] = True
        try:
            return _NODE(*args, **node_fault(kw))
        finally:
            _IN_NODE[0] = False

    return step, node


PLANTS = {
    "none": _plant(_unchanged, _unchanged),
    "age_bin_off_by_one": _plant(_step_age_bin_off_by_one, _node_age_bin_off_by_one),
    "density_missing": _plant(_density_missing, _density_missing),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--slow", action="store_true")
    args = ap.parse_args(argv)
    counts = tp.SLOW_COUNTS if args.slow else tp.QUICK
    print("lpdm", lm.__file__, "counts", counts, flush=True)
    rows = []
    for name, (step, node) in PLANTS.items():
        for k in CALLS:
            CALLS[k] = 0
        lm._deposit_step, lm._deposit_trapezoid_node = step, node
        try:
            res = tp.pulse_comparisons(args.out / name, **counts)
        finally:
            lm._deposit_step, lm._deposit_trapezoid_node = _STEP, _NODE
        if not any(CALLS.values()):
            raise SystemExit(f"{name}: no deposit call was intercepted; the faults are not planted")
        c = res["production"]
        quick_ok = c.n_reaching > 0 and abs(c.ratio - 1.0) <= tp.QUICK_BAND
        row = {"plant": name, "calls": dict(CALLS), "slow_verdict": tp._verdict(c) if args.slow else None,
               "quick_band_ok": quick_ok, **c.summary()}  # fmt: skip
        print(json.dumps(row), flush=True)
        rows.append(row)
    (args.out / ("planted_slow.json" if args.slow else "planted_quick.json")).write_text(
        json.dumps(rows, indent=1) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
