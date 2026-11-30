"""Run the emission-pulse reciprocity case (task PULSE) at one sub-step count.

    PYTHONPATH=src python scripts/validation/reciprocity/run_pulse.py OUT_DIR \
        --n-substeps N --seed S [--n-back N_PER_MEMBER --members K] [--n-fwd N] \
        [--deposition trapezoid|endpoint] [--device cpu|cuda] [--zero-start] \
        [--no-backward] [--no-forward] [--tag TAG]

The backward run goes through the production run path (``lpdm.main._run``)
and writes ``OUT_DIR/bwd_<name>/footprints.zarr``; the prediction is read from
that store (``tests/test_reciprocity_pulse.py::predict_from_store``), with the
planted faults alongside. The forward run is ``forward_run`` of the same file.
Writes ``OUT_DIR/<name>.json``, ``<name>`` = ``n<N>_s<S>[_<TAG>]``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_pulse as tp  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-substeps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-back", type=int, default=50_000, help="particles per member")
    ap.add_argument("--members", type=int, default=20)
    ap.add_argument("--n-fwd", type=int, default=1_000_000)
    ap.add_argument("--deposition", default="trapezoid")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--zero-start", action="store_true", help="forward starts at u' = 0")
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--no-forward", action="store_true")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    import lpdm

    print("lpdm", lpdm.__file__, "torch threads", torch.get_num_threads(), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"n{args.n_substeps}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    case = tp.PULSE
    rec: dict = {"name": name, "args": {k: str(v) for k, v in vars(args).items()},
                 "lpdm": lpdm.__file__, "case": repr(case)}  # fmt: skip
    if not args.no_backward:
        store_dir = args.out / f"bwd_{name}"
        if store_dir.exists():
            shutil.rmtree(store_dir)
        t = time.perf_counter()
        store = tp.backward_run(
            case, store_dir, n_particles=args.n_back, n_members=args.members,
            seed=1000 * args.seed + 1, n_substeps=args.n_substeps,
            deposition=args.deposition, device=args.device,
        )  # fmt: skip
        rec["backward_seconds"] = time.perf_counter() - t
        pred = tp.predict_from_store(store, case)
        rec["backward_members"] = pred.members.tolist()
        rec["backward"], rec["backward_se"] = pred.mean, pred.se
        for label, kw in (("shift_plus1", {"age_bin_shift": 1}),
                          ("shift_minus1", {"age_bin_shift": -1}),
                          ("plain_seconds", {"treat_as_plain_seconds": True})):  # fmt: skip
            p = tp.predict_from_store(store, case, **kw)
            rec[f"fault_{label}"], rec[f"fault_{label}_se"] = p.mean, p.se
        if not args.keep_store:
            shutil.rmtree(store_dir)
        print(name, "backward", pred.mean, "+-", pred.se, f"({rec['backward_seconds']:.0f} s)",
              flush=True)  # fmt: skip
    if not args.no_forward:
        t = time.perf_counter()
        f = tp.forward_run(case, n_particles=args.n_fwd, n_substeps=args.n_substeps,
                           seed=1000 * args.seed + 2, eulerian_start=not args.zero_start,
                           device=args.device)  # fmt: skip
        rec["forward_seconds"] = time.perf_counter() - t
        rec["forward"], rec["forward_se"] = f.mean, f.se
        rec["forward_trap"] = float(f.a_trap.mean())
        rec["forward_trap_se"] = float(f.a_trap.std(ddof=1) / np.sqrt(f.a_trap.size))
        rec["forward_n"] = int(f.a_left.size)
        rec["forward_n_reaching"] = int((f.a_left > 0).sum())
        # 20 groups of particles, for pooling with other runs.
        rec["forward_groups"] = [float(g.mean()) for g in np.array_split(f.a_left, 20)]
        print(name, "forward", f.mean, "+-", f.se, f"({rec['forward_seconds']:.0f} s)",
              flush=True)  # fmt: skip
    (args.out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
