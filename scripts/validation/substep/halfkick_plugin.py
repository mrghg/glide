"""pytest plugin (diagnostic, A5a): run the suite with the half-kick displacement.

    PYTHONPATH=src:scripts/validation/substep pytest -p halfkick_plugin tests/...

Patches ``GPUEngine`` for the session only: each sub-step's vertical displacement uses
w' − ½Δ·D (D the drift passed with the w' update) instead of w'; the stored w' keeps the
whole kick. Nothing under ``src/`` changes. A test of the fix proposed in
dev/agent/progress/A5A-SUB.md, not a fix.
"""

from __future__ import annotations

import torch

from lpdm.gpu_engine import GPUEngine

_orig_update = GPUEngine.update_langevin_velocity
_count = {"adjusted": 0}
_orig_vert = GPUEngine.apply_vertical_turbulence


def _update(self, w_prime, *args, drift=0.0, **kw):
    out = _orig_update(self, w_prime, *args, drift=drift, **kw)
    if isinstance(drift, torch.Tensor):
        dt = kw.get("dt_seconds", args[2] if len(args) > 2 else None)
        self._hk_drift_dt = drift * torch.as_tensor(dt, dtype=drift.dtype, device=drift.device)
    return out


def _vert(self, particles, w_prime, dt_seconds, *, backward=True):
    d = getattr(self, "_hk_drift_dt", None)
    self._hk_drift_dt = None
    if d is not None and d.shape == w_prime.shape:
        w_prime = w_prime - 0.5 * d
        _count["adjusted"] += 1
    return _orig_vert(self, particles, w_prime, dt_seconds, backward=backward)


GPUEngine.update_langevin_velocity = _update
GPUEngine.apply_vertical_turbulence = _vert


_per_test: dict[str, int] = {}


def pytest_runtest_setup(item):
    _count["at_start"] = _count["adjusted"]


def pytest_runtest_teardown(item):
    _per_test[item.nodeid] = _count["adjusted"] - _count.get("at_start", 0)


def pytest_terminal_summary(terminalreporter):
    for k, v in _per_test.items():
        terminalreporter.write_line(f"halfkick_plugin: {v} adjusted calls in {k}")
    terminalreporter.write_line(
        f"halfkick_plugin: adjusted displacements in {_count['adjusted']} calls"
    )
