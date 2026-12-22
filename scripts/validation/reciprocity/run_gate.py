"""Runs and analysis for the proposed reciprocity gate (task RECIPGATE).

    .venv/bin/python scripts/validation/reciprocity/run_gate.py run ROOT TASK [TASK ...] \
        [--threads N] [--expect-src DIR]
    .venv/bin/python scripts/validation/reciprocity/run_gate.py worker ROOT TASKFILE \
        --index I --of N [--threads N] [--expect-src DIR]

A TASK is ``fwd:<regime>:<config>:<seed>`` (one forward run of every source row
of the regime, saved for each of its receptor rows) or
``bwd:<case>:<config>:<seed>`` (one backward run of a case of
``tests/test_reciprocity.py::CASES``). A config is ``<kick>_<split>[_<fault>]``
(``tests/test_reciprocity_gate_v2.py::Config``: kick ``half`` or ``full``, split
``AV``, ``TF`` or ``SYM``). Each run writes ``ROOT/s<seed>/<kind>_<name>_<config>[_r<row>].npz``
(per-particle block sums, cell means, contributing particles, bootstrap
deviations) and a ``.json`` with its timing and the ``lpdm`` that ran; an existing
output is skipped, so a worker can be restarted (delete the stale ``.claim`` of a
task it was running). ``worker`` takes every N-th line of TASKFILE from line I
(``--of 1`` for all), claiming each task with an exclusive ``.claim`` file so that
several workers can share one file. The analysis is ``analyse_gate.py``. CPU only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity as tr  # noqa: E402
import test_reciprocity_gate_v2 as g2  # noqa: E402

RECEPTOR_ROWS = {"convective": (0, 10), "stable": (0, 9, 10)}
REGIME_CASE = {"convective": "convective_surface", "stable": "stable_surface"}
# The study's records use the existing test's seeds; --seed-scheme independent
# (test_reciprocity_gate_v2.seeds_for) gives every case and every direction its own.
SEED_SCHEME = "inherited"


def _case(name: str, seed: int) -> tr.Case:
    """A case of ``CASES`` (or a regime's surface case for a forward run) with
    modifiers after ``@``: ``n<N>`` sub-steps, ``dt<S>`` outer step (the case's
    2 h kept), ``nb<N>`` backward and ``nf<N>`` forward particles, ``h<H>`` run
    hours."""

    base, *mods = name.split("@")
    c = dataclasses.replace(tr.CASES[REGIME_CASE.get(base, base)], seed=seed)
    hours = c.n_steps * c.dt / 3600.0
    for m in mods:
        if m.startswith("nb"):
            c = dataclasses.replace(c, n_back=int(m[2:]))
        elif m.startswith("nf"):
            c = dataclasses.replace(c, n_fwd=int(m[2:]))
        elif m.startswith("n"):
            c = dataclasses.replace(c, n_substeps=int(m[1:]))
        elif m.startswith("dt"):
            c = dataclasses.replace(c, dt=float(m[2:]))
        elif m.startswith("h"):
            hours = float(m[1:])
        else:
            raise SystemExit(f"unknown case modifier {m!r}")
    return dataclasses.replace(c, n_steps=round(hours * 3600.0 / c.dt))


def _out(root: Path, task: str) -> Path:
    kind, name, cfg, seed = task.split(":")
    return root / f"s{int(seed)}" / f"{kind}_{name}_{cfg}"


def run_task(root: Path, task: str, lpdm_file: str) -> None:
    kind, name, cfg_s, seed_s = task.split(":")
    cfg = g2.Config.parse(cfg_s)
    base = _out(root, task)
    # Not ``with_suffix``: a config such as ``drift0.01`` has a dot in its name.
    done = base.parent / (base.name + ".json")
    rows = RECEPTOR_ROWS[_case(name, 0).regime] if kind == "fwd" else (None,)
    npz = [base.parent / (base.name + ("" if r is None else f"_r{r}") + ".npz") for r in rows]
    if done.exists() or all(p.exists() for p in npz):
        print("skip", task, flush=True)
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    try:  # claim the task (several workers share one task file)
        os.close(os.open(str(base) + ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print("claimed elsewhere", task, flush=True)
        return
    t0 = time.perf_counter()
    case = _case(name, int(seed_s))
    if kind == "bwd":
        arms = {None: g2.backward_arm(case, cfg, seeds=SEED_SCHEME)}
    elif kind == "fwd":
        arms = g2.forward_arms(case, cfg, RECEPTOR_ROWS[case.regime], seeds=SEED_SCHEME)
    else:
        raise SystemExit(f"task kind {kind!r}")
    for rr, arm in arms.items():
        if bad := g2.arm_problems(arm):  # leave the claim, write no record
            raise SystemExit(f"{task} row {rr}: {'; '.join(bad)}")
        path = base.parent / (base.name + ("" if rr is None else f"_r{rr}") + ".npz")
        np.savez(path, fine=arm.fine, mean=arm.mean, count=arm.count, dev=arm.dev,
                 c_max=arm.c_max, kind=arm.kind)  # fmt: skip
    seconds = time.perf_counter() - t0
    done.write_text(json.dumps({"task": task, "seconds": seconds, "lpdm": lpdm_file,
                                "threads": torch.get_num_threads(),
                                "case": dataclasses.asdict(case)}, indent=1) + "\n")  # fmt: skip
    print(f"done {task} {seconds:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["run", "worker"])
    ap.add_argument("root", type=Path)
    ap.add_argument("items", nargs="+")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--expect-src", type=Path, default=None)
    ap.add_argument("--seed-scheme", choices=["inherited", "independent"], default="inherited")
    a = ap.parse_args(argv)
    global SEED_SCHEME
    SEED_SCHEME = a.seed_scheme
    import lpdm

    lpdm_file = str(Path(lpdm.__file__).resolve())
    if a.expect_src is not None and not lpdm_file.startswith(str(a.expect_src.resolve()) + "/"):
        raise SystemExit(f"lpdm imported from {lpdm_file}, not under {a.expect_src}")
    print("lpdm:", lpdm_file, flush=True)
    torch.set_num_threads(a.threads)
    if a.mode == "run":
        tasks = a.items
    else:
        lines = [x.strip() for x in Path(a.items[0]).read_text().splitlines()]
        tasks = [x for x in lines if x and not x.startswith("#")][a.index :: a.of]
    for task in tasks:
        run_task(a.root, task, lpdm_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
