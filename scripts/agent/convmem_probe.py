#!/usr/bin/env python
"""Convection memory probe: run ``lpdm.main`` with the Emanuel convection instrumented.

For each convection event it records (GPU-synchronised): the firing and total
columns, the occupied firing columns ``U`` passed to ``transition_matrices``,
the level count ``Z``, the peak device memory allocated above the pre-event
baseline during ``transition_matrices`` and during the whole ``maybe_convect``,
and their wall times. One JSON line per event goes to ``$CONVMEM_OUT``, and a
summary line at exit.

The matrix measurement resets the CUDA peak counter inside the event, so the
event's peak is taken over its segments: the peak read just before that inner
reset and the peak after it (`Probe`). The resets also make
``run_metadata.json``'s peak GPU number meaningless for a probed run, so the
probe keeps the run peak itself. The extra synchronisations make the phase
timings of a probed run slightly pessimistic; benchmark with ``benchmark.py``.

Usage (repository root, GPU environment sourced)::

    CONVMEM_OUT=events.jsonl python scripts/agent/convmem_probe.py \\
        --config configs/ab_multisite_perf.yaml --device cuda --output-uri <dir>
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import time


class Probe:
    """Peak-memory bookkeeping over nested measurement segments.

    ``mem`` provides ``synchronize``, ``memory_allocated``,
    ``max_memory_allocated`` and ``reset_peak_memory_stats`` (``torch.cuda``,
    or a simulated allocator in tests), or is None (no device: all zeros).
    A measurement is opened with `begin` and closed with `end`; `begin` resets
    the peak counter, so before it does so it folds the peak so far into every
    open measurement. `end` returns the measurement's peak above its baseline.
    """

    def __init__(self, mem) -> None:
        self.mem = mem
        self.run_peak = 0
        self._open: list[dict] = []

    def begin(self) -> dict:
        seg = {"base": 0, "peak": 0}
        if self.mem is not None:
            self.mem.synchronize()
            peak_so_far = self.mem.max_memory_allocated()
            self.run_peak = max(self.run_peak, peak_so_far)
            for outer in self._open:
                outer["peak"] = max(outer["peak"], peak_so_far)
            seg["base"] = self.mem.memory_allocated()
            self.mem.reset_peak_memory_stats()
        self._open.append(seg)
        return seg

    def end(self, seg: dict) -> int:
        self._open.remove(seg)
        if self.mem is None:
            return 0
        self.mem.synchronize()
        peak = self.mem.max_memory_allocated()
        self.run_peak = max(self.run_peak, peak)
        # The counter now covers this segment's tail and any nested segment's,
        # so outer measurements still open see it too.
        for outer in self._open:
            outer["peak"] = max(outer["peak"], peak)
        return max(seg["peak"], peak) - seg["base"]

    def final_run_peak(self) -> int:
        if self.mem is not None:
            self.run_peak = max(self.run_peak, self.mem.max_memory_allocated())
        return self.run_peak


def install(em, probe: Probe, write) -> None:
    """Wrap the Emanuel scheme's methods to record one dict per event via ``write``."""

    state: dict = {"cur": None}
    orig_cs = em.EmanuelReducedConvection.column_state
    orig_tm = em.EmanuelReducedConvection.transition_matrices
    orig_mc = em.EmanuelReducedConvection.maybe_convect

    def column_state(self, *a, **k):
        cols = orig_cs(self, *a, **k)
        if state["cur"] is not None:
            state["cur"]["n_col"] = int(cols.fires.numel())
            state["cur"]["n_fire"] = int(cols.fires.sum())
            state["cur"]["Z"] = int(cols.pressure_pa.shape[1])
        return cols

    def transition_matrices(self, cols, idx, **k):
        seg = probe.begin()
        t0 = time.perf_counter()
        out = orig_tm(self, cols, idx, **k)
        d = probe.end(seg)
        if state["cur"] is not None and k.get("interval_s") is None:
            state["cur"].update(
                U=int(idx.numel()),
                tm_peak_bytes=int(d),
                tm_s=time.perf_counter() - t0,
                out_bytes=int(out.numel() * out.element_size()),
            )
        return out

    def maybe_convect(self, **k):
        state["cur"] = {"t": str(k["met_window"].metadata.time_start), "U": 0}
        seg = probe.begin()
        state["cur"]["base_bytes"] = int(seg["base"])
        state["cur"]["n_active"] = int(k["active_mask"].sum())
        t0 = time.perf_counter()
        out = orig_mc(self, **k)
        d = probe.end(seg)
        state["cur"].update(mc_peak_bytes=int(d), mc_s=time.perf_counter() - t0)
        write(state["cur"])
        state["cur"] = None
        return out

    em.EmanuelReducedConvection.column_state = column_state
    em.EmanuelReducedConvection.transition_matrices = transition_matrices
    em.EmanuelReducedConvection.maybe_convect = maybe_convect


def main(argv: list[str]) -> None:
    import torch  # noqa: PLC0415

    import lpdm  # noqa: PLC0415
    from lpdm.convection import emanuel as em  # noqa: PLC0415
    from lpdm.main import main as lpdm_main  # noqa: PLC0415

    print(f"convmem_probe: lpdm from {lpdm.__file__}", file=sys.stderr)
    fh = open(os.environ["CONVMEM_OUT"], "w")  # noqa: SIM115 - closed at exit
    probe = Probe(torch.cuda if torch.cuda.is_available() else None)

    def write(rec: dict) -> None:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()

    install(em, probe, write)

    @atexit.register
    def _summary() -> None:
        write({"summary": True, "run_peak_alloc_bytes": probe.final_run_peak()})
        fh.close()

    lpdm_main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
