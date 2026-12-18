"""One sweep point of the A5 convergence study on a synthetic reciprocity case.

    PYTHONPATH=src python scripts/validation/convergence/run_synthetic.py OUT_DIR \
        --case pulse|hx --dt DT --n-substeps N --seed S [--n-back N_PER_MEMBER] \
        [--members K] [--n-fwd N] [--device cpu|cuda] [--deposition trapezoid|endpoint] \
        [--no-forward] [--no-backward] [--family NAME]

``pulse`` is the emission-pulse case of ``tests/test_reciprocity_pulse.py`` and
``hx`` the horizontal-h case of ``tests/test_reciprocity_hx.py`` (the ``near``
geometry), each with its outer step replaced by ``--dt``. Nothing else of the
harnesses is changed: the backward run goes through ``lpdm.main._run`` and the
prediction is read from the written ``footprints.zarr`` with the documented
units; the forward tracer runs through the production step in forward mode at
the same ``--dt`` and ``--n-substeps`` (the reference "at each setting").

Writes ``OUT_DIR/<case>_dt<DT>_n<N>_<device>_s<S>.json``: the settings, the
backward members, the forward estimate with 20 group means, the sub-step
exceedance counters of the backward run (``runtime.substep_exceedance``), the
timings and the provenance (``common.provenance``). The footprint store is
deleted once it has been read.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

sys.path.insert(0, str(common.REPO / "tests"))


def _group_means(a: np.ndarray, k: int = 20) -> list[float]:
    return [float(g.mean()) for g in np.array_split(a, k)]


def run_pulse(args: argparse.Namespace, rec: dict, scratch: Path) -> dict:
    import test_reciprocity_pulse as tp

    case = replace(tp.PULSE, dt_s=args.dt)
    cfg = tp.pulse_config(
        case, str(scratch), n_particles=args.n_back, n_members=args.members,
        seed=1000 * args.seed + 1, n_substeps=args.n_substeps, deposition=args.deposition,
        device=args.device,
    )  # fmt: skip
    config = cfg.model_dump(mode="json")
    if not args.no_backward:
        t = time.perf_counter()
        store = tp.backward_run(
            case, scratch, n_particles=args.n_back, n_members=args.members,
            seed=1000 * args.seed + 1, n_substeps=args.n_substeps,
            deposition=args.deposition, device=args.device,
        )  # fmt: skip
        rec["backward_seconds"] = time.perf_counter() - t
        pred = tp.predict_from_store(store, case)
        rec["backward"] = {
            "main": {"mean": pred.mean, "se": pred.se, "members": pred.members.tolist()}
        }
        rec["substep_exceedance"] = common.exceedance_of(scratch)
        rec["runtime"] = common.runtime_of(scratch)
    if not args.no_forward:
        t = time.perf_counter()
        f = tp.forward_run(
            case, n_particles=args.n_fwd, n_substeps=args.n_substeps,
            seed=1000 * args.seed + 2, start="random", device=args.device,
        )  # fmt: skip
        rec["forward_seconds"] = time.perf_counter() - t
        rec["forward"] = {
            "main": {"mean": f.mean, "se": f.se, "n": int(f.a_trap.size),
                     "n_reaching": int((f.a_trap > 0).sum()), "n_steps": f.n_steps,
                     "groups": _group_means(f.a_trap)}
        }  # fmt: skip
    rec["case_parameters"] = asdict(case)
    return config


def run_hx(args: argparse.Namespace, rec: dict, scratch: Path) -> dict:
    import test_reciprocity_hx as hx
    import test_reciprocity_pulse as tp

    case = replace(hx.CASES["near"], dt_s=args.dt)
    cfg = tp.pulse_config(
        case, str(scratch), n_particles=args.n_back, n_members=args.members,
        seed=1000 * args.seed + 1, n_substeps=args.n_substeps, device=args.device,
    )  # fmt: skip
    config = cfg.model_dump(mode="json")
    if not args.no_backward:
        t = time.perf_counter()
        store = hx.backward_run(
            case, scratch, n_particles=args.n_back, n_members=args.members,
            seed=1000 * args.seed + 1, n_substeps=args.n_substeps, start="production",
            device=args.device,
        )  # fmt: skip
        rec["backward_seconds"] = time.perf_counter() - t
        rec["backward"] = {}
        for name, patch in case.patches.items():
            p = hx.predict_steady(store, case, patch)
            rec["backward"][name] = {"mean": p.mean, "se": p.se, "tail": p.tail,
                                     "members": p.members.tolist()}  # fmt: skip
        rec["substep_exceedance"] = common.exceedance_of(scratch)
        rec["runtime"] = common.runtime_of(scratch)
    if not args.no_forward:
        t = time.perf_counter()
        rec["forward"] = {}
        for i, (name, patch) in enumerate(case.patches.items()):
            f = hx.forward_steady(
                case, patch, n_particles=args.n_fwd, n_substeps=args.n_substeps,
                seed=1000 * args.seed + 2 + i, device=args.device, chunk=args.chunk,
            )  # fmt: skip
            rec["forward"][name] = {"mean": f.mean, "se": f.se, "n": int(f.a.size),
                                    "n_reaching": f.n_reaching, "n_steps": f.n_steps,
                                    "box_m": f.box_m, "groups": _group_means(f.a)}  # fmt: skip
        rec["forward_seconds"] = time.perf_counter() - t
    rec["case_parameters"] = {k: v for k, v in asdict(case).items() if k != "patches"}
    rec["case_parameters"]["patches"] = {k: asdict(v) for k, v in case.patches.items()}
    return config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--case", choices=("pulse", "hx"), required=True)
    ap.add_argument("--dt", type=int, required=True, help="outer step (s)")
    ap.add_argument("--n-substeps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-back", type=int, default=25_000, help="particles per member")
    ap.add_argument("--members", type=int, default=20)
    ap.add_argument("--n-fwd", type=int, default=500_000)
    ap.add_argument("--chunk", type=int, default=None, help="hx forward chunk (memory)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deposition", default="trapezoid")
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--no-forward", action="store_true")
    ap.add_argument("--family", default="", help="label only: the sweep this point belongs to")
    ap.add_argument("--tag", default="", help="suffix of the record name")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    lpdm_file = common.assert_worktree_lpdm()
    import torch

    print("lpdm", lpdm_file, "torch threads", torch.get_num_threads(), flush=True)
    name = f"{args.case}_dt{args.dt:03d}_n{args.n_substeps:03d}_{args.device}_s{args.seed}"
    if args.deposition != "trapezoid":
        name += f"_{args.deposition}"
    if args.tag:
        name += f"_{args.tag}"
    scratch = args.out / f"run_{name}"
    if scratch.exists():
        shutil.rmtree(scratch)
    settings = {
        "case": args.case, "dt_seconds": args.dt, "n_substeps": args.n_substeps,
        "substep_seconds": args.dt / args.n_substeps, "deposition": args.deposition,
        "n_back": args.n_back, "members": args.members, "n_fwd": args.n_fwd,
        "family": args.family,
    }  # fmt: skip
    rec: dict = {"name": name, "settings": settings}
    config = (run_pulse if args.case == "pulse" else run_hx)(args, rec, scratch)
    seeds = {"seed": args.seed, "backward": 1000 * args.seed + 1, "forward": 1000 * args.seed + 2}
    rec["provenance"] = common.provenance(
        config, seeds=seeds, device=args.device, settings=settings
    )
    shutil.rmtree(scratch, ignore_errors=True)
    common.write_record(args.out / f"{name}.json", rec)
    for side in ("backward", "forward"):
        for k, v in rec.get(side, {}).items():
            print(f"{name} {side} {k}: {v['mean'] * 1e9:.4f} ± {v['se'] * 1e9:.4f} ppb "
                  f"({rec[side + '_seconds']:.0f} s)", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
