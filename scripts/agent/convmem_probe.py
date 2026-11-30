#!/usr/bin/env python
"""Convection memory probe: run ``lpdm.main`` with the Emanuel convection instrumented.

For each convection event it records (GPU-synchronised): the firing and total
columns, the occupied firing columns ``U`` passed to ``transition_matrices``,
the level count ``Z``, the peak device memory allocated above the pre-event
baseline during ``transition_matrices`` and during the whole ``maybe_convect``,
and their wall times. One JSON line per event goes to ``$CONVMEM_OUT``, and a
summary line at exit.

The peak resets make ``run_metadata.json``'s peak GPU number meaningless for
this run, so the probe keeps the run peak itself (the maximum over the readings
taken before each reset). The extra synchronisations make the phase timings of
a probed run slightly pessimistic; benchmark with ``benchmark.py`` instead.

Usage (repository root, GPU environment sourced)::

    CONVMEM_OUT=events.jsonl python scripts/agent/convmem_probe.py \\
        --config configs/ab_multisite_perf.yaml --device cuda --output-uri <dir>
"""

import atexit
import json
import os
import sys
import time

import torch

import lpdm
from lpdm.convection import emanuel as em

OUT = os.environ["CONVMEM_OUT"]
fh = open(OUT, "w")  # noqa: SIM115 - closed at exit
cuda = torch.cuda.is_available()
state: dict = {"run_peak": 0, "cur": None}
print(f"convmem_probe: lpdm from {lpdm.__file__}", file=sys.stderr)


def _sync() -> None:
    if cuda:
        torch.cuda.synchronize()


def _begin() -> int:
    _sync()
    if not cuda:
        return 0
    state["run_peak"] = max(state["run_peak"], torch.cuda.max_memory_allocated())
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return base


def _end(base: int) -> int:
    _sync()
    if not cuda:
        return 0
    peak = torch.cuda.max_memory_allocated()
    state["run_peak"] = max(state["run_peak"], peak)
    return peak - base


_orig_cs = em.EmanuelReducedConvection.column_state
_orig_tm = em.EmanuelReducedConvection.transition_matrices
_orig_mc = em.EmanuelReducedConvection.maybe_convect


def column_state(self, *a, **k):
    cols = _orig_cs(self, *a, **k)
    if state["cur"] is not None:
        state["cur"]["n_col"] = int(cols.fires.numel())
        state["cur"]["n_fire"] = int(cols.fires.sum())
        state["cur"]["Z"] = int(cols.pressure_pa.shape[1])
    return cols


def transition_matrices(self, cols, idx, **k):
    base = _begin()
    t0 = time.perf_counter()
    out = _orig_tm(self, cols, idx, **k)
    d = _end(base)
    if state["cur"] is not None and k.get("interval_s") is None:
        state["cur"].update(
            U=int(idx.numel()),
            tm_peak_bytes=int(d),
            tm_s=time.perf_counter() - t0,
            out_bytes=int(out.numel() * out.element_size()),
        )
    return out


def maybe_convect(self, particles, st, met_window, **k):
    state["cur"] = {"t": str(met_window.metadata.time_start), "U": 0}
    base = _begin()
    state["cur"]["base_bytes"] = int(base)
    state["cur"]["n_active"] = int(k["active_mask"].sum())
    t0 = time.perf_counter()
    out = _orig_mc(self, particles, st, met_window, **k)
    d = _end(base)
    state["cur"].update(mc_peak_bytes=int(d), mc_s=time.perf_counter() - t0)
    fh.write(json.dumps(state["cur"]) + "\n")
    fh.flush()
    state["cur"] = None
    return out


em.EmanuelReducedConvection.column_state = column_state
em.EmanuelReducedConvection.transition_matrices = transition_matrices
em.EmanuelReducedConvection.maybe_convect = maybe_convect


@atexit.register
def _summary() -> None:
    if cuda:
        state["run_peak"] = max(state["run_peak"], torch.cuda.max_memory_allocated())
    fh.write(json.dumps({"summary": True, "run_peak_alloc_bytes": state["run_peak"]}) + "\n")
    fh.close()


from lpdm.main import main  # noqa: E402

main(sys.argv[1:])
