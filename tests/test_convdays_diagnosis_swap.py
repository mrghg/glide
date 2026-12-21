"""The diagnosis-swap wrapper of task CONVDAYS (``run_grid.reference_diagnosis_column_state``):
with the run's own window as its reference, every mode returns the run's own diagnosis bit
for bit; a reference window on another horizontal grid is refused."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from lpdm.convection.emanuel import EmanuelReducedConvection

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "grid_sensitivity")
)
import run_grid  # noqa: E402
from test_convection_mass_layers import _reader_like_column, _window  # noqa: E402


def _convective_window(n_levels: int = 40, n_col: int = 6):
    cols = []
    for k in range(n_col):
        c = _reader_like_column(n_levels)
        low = c["height"] < 1500.0
        # warm, moist low levels (heating tapering to 0 at 1.5 km): every column fires
        c["t"] = c["t"] + np.where(low, 3.0 * (1.0 - c["height"] / 1500.0) + 0.5 * k, 0.0)
        c["q"] = c["q"] * np.where(low, 1.3, 1.0)
        cols.append(c)
    return _window(cols)


def _stats() -> dict:
    return {
        "windows": [],
        "calls": 0,
        "fires_ref": 0,
        "fires_own": 0,
        "lnb_bumped": 0,
        "dropped": 0,
    }


@pytest.mark.parametrize("mode", ["nearest", "rule", "mb"])
def test_own_window_as_reference_is_the_identity(mode: str) -> None:
    window = _convective_window()
    scheme = EmanuelReducedConvection(mass_consistent_layers=True)
    kw = {"t_alpha": 0.5, "device": torch.device("cpu"), "dtype": torch.float32}
    own = EmanuelReducedConvection.column_state(scheme, window, **kw)
    wrap = run_grid.reference_diagnosis_column_state(
        [], 40, _stats(), mode=mode, load=lambda t0: window
    )
    got = wrap(scheme, window, **kw)
    for name in ("i_lcl", "i_lnb", "fires", "m_b"):
        assert torch.equal(getattr(got, name), getattr(own, name)), name
    assert bool(own.fires.any())  # the test window convects


def test_reference_on_another_grid_is_refused() -> None:
    window = _convective_window(n_col=6)
    other = _convective_window(n_col=5)
    scheme = EmanuelReducedConvection(mass_consistent_layers=True)
    wrap = run_grid.reference_diagnosis_column_state([], 40, _stats(), load=lambda t0: other)
    with pytest.raises(RuntimeError, match="does not match"):
        wrap(scheme, window, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
