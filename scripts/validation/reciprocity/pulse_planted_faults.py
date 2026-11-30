"""Plant faults in GLIDE's footprint writing and show the PULSE comparison fails.

    PYTHONPATH=src python scripts/validation/reciprocity/pulse_planted_faults.py OUT_DIR [--slow]

The faults in ``tests/test_reciprocity_pulse.py::FAULTS`` are in the reading of
the store. These are in the model's own counting, patched into
``lpdm.main._deposit_step`` for the run only (nothing in ``src/`` changes):

- ``age_bin_off_by_one``: every deposit lands one age bin older than it is;
- ``density_missing``: residence is counted in plain seconds (no 1/ρ_d) while
  the store still declares ``dry_air`` in s m³ kg⁻¹.

For each it runs the test's comparison (``pulse_comparisons``, the quick counts,
or the slow test's with ``--slow``) and prints the production prediction's
verdict against the test's criteria.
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

_ORIGINAL = lm._deposit_step


def _age_bin_off_by_one(*args, **kw):
    kw["elapsed_s"] = kw["elapsed_s"] + kw["time_bin_s"]
    kw["t_idx"] = kw["t_idx"] + 1
    return _ORIGINAL(*args, **kw)


def _density_missing(*args, **kw):
    kw["particle_density"] = None
    return _ORIGINAL(*args, **kw)


PLANTS = {"none": _ORIGINAL, "age_bin_off_by_one": _age_bin_off_by_one,
          "density_missing": _density_missing}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--slow", action="store_true")
    args = ap.parse_args(argv)
    counts = tp.SLOW_COUNTS if args.slow else tp.QUICK
    print("lpdm", lm.__file__, "counts", counts, flush=True)
    rows = []
    for name, fn in PLANTS.items():
        lm._deposit_step = fn
        try:
            res = tp.pulse_comparisons(args.out / name, **counts)
        finally:
            lm._deposit_step = _ORIGINAL
        c = res["production"]
        quick_ok = c.n_reaching > 0 and abs(c.ratio - 1.0) <= tp.QUICK_BAND
        row = {"plant": name, "slow_verdict": tp._verdict(c) if args.slow else None, "quick_band_ok": quick_ok,
               **c.summary()}  # fmt: skip
        print(json.dumps(row), flush=True)
        rows.append(row)
    (args.out / ("planted_slow.json" if args.slow else "planted_quick.json")).write_text(
        json.dumps(rows, indent=1) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
