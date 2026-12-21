"""Run the moving-h reciprocity cases and the row-level check across a stable h.

    .venv/bin/python scripts/validation/reciprocity/run_moving_h.py OUT_DIR \
        [--cases NAME ...] [--faults FAULT ...] [--n-substeps N] [--seed S]
    .venv/bin/python scripts/validation/reciprocity/run_moving_h.py OUT_DIR \
        --rows COLUMN [--seeds 0 1 ...] [--n-substeps N] [--fd-only]

The first form runs ``tests/test_reciprocity_moving_h.py::MOVING_CASES`` through
the test's own procedure (``moving_reciprocity``), and with ``--faults`` the
planted faults (``no_carry``, ``met_time_reversed``) on the entrained-receptor
case; it writes ``<name>_n<N>_s<S>.json`` (summary, timings) and ``.npz`` (both
maps, tested cells, 95% ranges). The second runs
``tests/test_reciprocity.py::row_transfer`` for each seed and writes one JSON
line per seed to ``rows_<COLUMN>_n<N>[_fdonly].jsonl``. CPU only.

``--scheme-option KEY=VALUE`` passes an extra ``HannaScheme`` constructor keyword
to every variant of the moving cases and faults, in both directions (an option
that is off by default, e.g. ``drift_displacement=half``); it is recorded in the
JSON with the ``lpdm`` that ran and its provenance. ``--expect-src`` refuses to
run unless ``lpdm`` is imported from under DIR.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity as tr  # noqa: E402
import test_reciprocity_moving_h as mh  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402
from run_cases import _parse_options  # noqa: E402


def _save(out: Path, name: str, res: mh.MovingResult, extra: dict) -> None:
    summary = {**res.summary(), **extra}
    summary["case"] = dataclasses.asdict(res.case)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    np.savez_compressed(
        out / f"{name}.npz", backward=res.backward, forward=res.forward, tested=res.tested,
        tested_backward=res.tested_backward, tested_forward=res.tested_forward, lo=res.lo,
        hi=res.hi, sum_lo=res.sum_lo, sum_hi=res.sum_hi, z_edges=np.asarray(res.case.grid.z_edges),
    )  # fmt: skip
    keys = (
        "verdict",
        "frac_agree",
        "sum_ratio",
        "sum_range_rel",
        "n_tested",
        "excluded_fraction",
        "sum_ratio_backward_selected",
        "row_ratios",
    )
    print(name, json.dumps({k: summary[k] for k in keys}), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", nargs="*", default=list(mh.MOVING_CASES))
    ap.add_argument("--faults", nargs="*", default=[])
    ap.add_argument("--n-substeps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", default=None, help="row-level check on this column instead")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--n-per-row", type=int, default=20_000)
    ap.add_argument("--fd-only", action="store_true")
    ap.add_argument("--steady", action="store_true",
                    help="control: the same cases with the met held at its t_r values")  # fmt: skip
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--production-start", action="store_true",
                    help="backward runs keep initialize_state's start (decision 0037) instead of "
                    "the Eulerian draw; the forward runs keep the Eulerian draw")  # fmt: skip
    ap.add_argument("--recheck", nargs="*", type=Path, default=None,
                    help="re-score saved .npz maps with the current verdict and coverage rules "
                    "(no particles are run); prints one JSON line per file")  # fmt: skip
    ap.add_argument("--scheme-option", action="append", default=[], metavar="KEY=VALUE",
                    help="extra HannaScheme keyword for every variant (both directions)")  # fmt: skip
    ap.add_argument("--expect-src", type=Path, default=None,
                    help="refuse to run unless lpdm is imported from under this directory")  # fmt: skip
    a = ap.parse_args(argv)
    import lpdm

    lpdm_file = str(Path(lpdm.__file__).resolve())
    if a.expect_src is not None and not lpdm_file.startswith(str(a.expect_src.resolve()) + "/"):
        raise SystemExit(f"lpdm imported from {lpdm_file}, not under {a.expect_src}")
    options = _parse_options(a.scheme_option)
    if options and a.rows:
        # row_transfer builds its own HannaScheme, so the option would be ignored.
        ap.error("--scheme-option is not supported with --rows")
    if options:
        for key, cls in list(mh.VARIANTS.items()):
            mh.VARIANTS[key] = partial(cls, **options)
    record = {
        "lpdm": lpdm_file,
        "scheme_options": options,
        "provenance": provenance.provenance(
            lpdm_file, {"scheme_options": options, "production_start": a.production_start}
        ),
    }
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.recheck is not None:
        for path in a.recheck:
            d = np.load(path)
            res = mh.MovingResult(
                mh.MovingCase(-1, n_back=0, n_fwd=0), d["backward"], d["forward"], d["tested"],
                d["lo"], d["hi"], float(d["sum_lo"]), float(d["sum_hi"]), d["tested_backward"],
                d["tested_forward"],
            )  # fmt: skip
            summ = res.summary()
            keep = ("verdict", "n_selected_backward", "n_tested", "excluded_fraction",
                    "sum_ratio_backward_selected", "sum_ratio", "frac_agree", "coverage_by_row")  # fmt: skip
            print(json.dumps({"file": path.name, **{k: summ[k] for k in keep}}), flush=True)
        return 0

    if a.rows:
        tag = f"rows_{a.rows}_n{a.n_substeps}_p{a.n_per_row}" + ("_fdonly" if a.fd_only else "")
        with open(a.out / f"{tag}.jsonl", "a") as fh:
            for seed in a.seeds:
                t0 = time.time()
                case = tr.RowCase(a.rows, n_back=a.n_per_row, n_fwd=a.n_per_row,
                                  n_substeps=a.n_substeps, seed=seed)  # fmt: skip
                r = tr.row_transfer(case, fd_drift_gradient_only=a.fd_only)
                r["seconds"] = round(time.time() - t0, 1)
                r["n_per_row"] = a.n_per_row
                line = json.dumps(r)
                fh.write(line + "\n")
                fh.flush()
                print(line, flush=True)
        return 0

    for name in a.cases:
        case = dataclasses.replace(mh.MOVING_CASES[name], n_substeps=a.n_substeps, seed=a.seed)
        if a.steady:
            case = dataclasses.replace(case, profile=mh.STEADY)
        t0 = time.time()
        res = mh.moving_reciprocity(case, production_start=a.production_start)
        tag = "steady_" if a.steady else ""
        _save(a.out, f"{tag}{name}_n{a.n_substeps}_s{a.seed}", res,
              {"seconds": round(time.time() - t0, 1), "production_start": a.production_start,
               **record})  # fmt: skip
    for fault in a.faults:
        case = dataclasses.replace(
            mh.MOVING_CASES[mh.FAULT_CASE], n_substeps=a.n_substeps, seed=a.seed
        )
        t0 = time.time()
        kw = {"variant": "no_carry"} if fault == "no_carry" else {"met_time_reversed": True}
        res = mh.moving_reciprocity(case, **kw)
        _save(a.out, f"fault_{fault}_n{a.n_substeps}_s{a.seed}", res,
              {"seconds": round(time.time() - t0, 1), "fault": fault, **record})  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
