"""Paired (common random numbers) effect of a horizontal shift of the h column
in the HXREC case (task HXREC).

    PYTHONPATH=src python scripts/validation/reciprocity/hx_paired.py OUT_DIR \
        --side forward|backward --shift M [--n-substeps N] [--seed S] \
        [--n N] [--members K] [--device cpu|cuda]

Runs the same particles with the same random numbers twice, once with h read at
each particle's own position (production) and once ``--shift`` metres east of
it (``tests/test_reciprocity_hx.py::column_shift``), and reports the relative
change of the steady enhancement per patch with its paired standard error.

- ``--side backward``: the production backward run (``backward_run``, CPU, as
  the planted fault), the change in ``predict_steady`` per member;
- ``--side forward``: ``forward_steady``, the change per particle. ``--shift
  -300`` (= −U·Δt) removes the mean-advection offset between the forward and backward
  (turbulence from the column at the start of the step), so the change
  measures the operator-splitting asymmetry of the outer step.

Writes ``OUT_DIR/paired_<side>_shift<M>_n<N>_s<S>.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_hx as hx  # noqa: E402


def _paired(a0: np.ndarray, a1: np.ndarray) -> dict:
    d = a1 - a0
    m0 = float(a0.mean())
    if not m0 > 0:  # nothing arrived: no relative change
        return {"base": m0, "shifted": float(a1.mean()), "rel_change": None,
                "rel_change_se": None, "n": int(d.size)}  # fmt: skip
    return {
        "base": m0,
        "shifted": float(a1.mean()),
        "rel_change": float(d.mean() / m0),
        "rel_change_se": float(d.std(ddof=1) / math.sqrt(d.size) / m0),
        "n": int(d.size),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--side", choices=("forward", "backward"), required=True)
    ap.add_argument("--shift", type=float, required=True)
    ap.add_argument("--n-substeps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--case", choices=sorted(hx.CASES), default="near")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"paired_{args.case}_{args.side}_shift{args.shift:g}_n{args.n_substeps}_s{args.seed}"
    import lpdm

    case = hx.CASES[args.case]
    rec: dict = {"args": vars(args) | {"out": str(args.out)}, "lpdm": lpdm.__file__}
    t0 = time.time()
    if args.side == "backward":
        runs = []
        for shift in (0.0, args.shift):
            d = args.out / f"bwd_{name}_{shift:g}"
            store = hx.backward_run(
                case, d, n_particles=args.n // args.members, n_members=args.members,
                seed=1000 * args.seed + 1, n_substeps=args.n_substeps, column_shift_m=shift,
                device=args.device,
            )  # fmt: skip
            runs.append({p: hx.predict_steady(store, case, patch).members
                         for p, patch in case.patches.items()})  # fmt: skip
            shutil.rmtree(d, ignore_errors=True)
        rec["patches"] = {p: _paired(runs[0][p], runs[1][p]) for p in case.patches}
    else:
        rec["patches"] = {}
        for i, (p, patch) in enumerate(case.patches.items()):
            a = [
                hx.forward_steady(case, patch, n_particles=args.n, n_substeps=args.n_substeps,
                                  seed=1000 * args.seed + 2 + i, device=args.device,
                                  column_shift_m=shift).a
                for shift in (0.0, args.shift)
            ]  # fmt: skip
            rec["patches"][p] = _paired(a[0], a[1])
    rec["seconds"] = time.time() - t0
    (args.out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    for p, r in rec["patches"].items():
        if r["rel_change"] is None:
            print(f"{name} {p}: base value 0 (no arrivals), no relative change", flush=True)
            continue
        print(f"{name} {p}: {r['rel_change']:+.3%} ± {r['rel_change_se']:.3%} (n {r['n']})",
              flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
