"""Per-met-window caches are keyed by the window, not only by its start time.

`HannaScheme` caches the raw met it moved to the device (`_raw_met_cache`) and the
grid stacks it derives from a window (`_window_field_cache`: free-troposphere
σ/T_L, density, meander), and `ParticleDryAirDensity` caches its channel stack.
Until 30 Nov 2026 these were keyed by `metadata.time_start` alone, so an instance
reused with a second met source whose windows share the times returned the first
source's fields (static path: wind, surface fields and all three stacks; dynamic
path: the stacks). In the runtime one reader feeds one scheme per run, where a
window's time does identify its data; the stale fields reached tests and scripts
that reuse one instance across synthetic windows, and `_run(scheme=...)` callers
that pass one instance to two runs.
"""

from __future__ import annotations

import gc
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from test_density_weighting import _window as density_window
from test_horizontal_frame import CONVECTIVE, STABLE, _met, _particles
from test_horizontal_frame import _run as step_scheme
from test_main_runtime import _make_hanna_reader, _make_run_config

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _run as run_glide
from lpdm.met_reader import MetWindowRef
from lpdm.turbulence import HannaScheme


def _met_pair():
    """Two windows with the same times and different data. B differs in wind,
    boundary layer, wind shear and temperature, so every cached field differs."""

    met_a = _met(5.0, 0.0, regime=STABLE)
    met_b = _met(-2.0, 6.0, regime=CONVECTIVE)
    level = torch.as_tensor(met_b.metadata.level, dtype=torch.float32).view(-1, 1, 1)
    t_index = met_b.channel_names.index("t")
    for half in (met_b.hour_start, met_b.hour_end):
        half[0] += 0.004 * level  # u: 4 m/s per km of shear
        half[t_index] = 300.0 - 0.0065 * level
    assert met_a.metadata.time_start == met_b.metadata.time_start
    return met_a, met_b


def _cloud() -> torch.Tensor:
    # Through the boundary layer and into the free troposphere of both regimes.
    return _particles(512, torch.linspace(5.0, 3500.0, 512))


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_reused_scheme_matches_a_fresh_one_on_a_second_met_source(static: bool) -> None:
    """One instance stepped on met A and then met B gives, on B, bit for bit what a
    fresh instance gives (on main the static path differed by hundreds of metres
    in height, the dynamic path by ~100 m: the stale stacks)."""

    met_a, met_b = _met_pair()
    fresh, fresh_state = step_scheme(
        HannaScheme(static_substeps=static), met_b, _cloud(), steps=4, seed=3
    )
    scheme = HannaScheme(static_substeps=static)
    step_scheme(scheme, met_a, _cloud(), steps=4, seed=3)
    reused, reused_state = step_scheme(scheme, met_b, _cloud(), steps=4, seed=3)
    torch.testing.assert_close(reused, fresh, rtol=0, atol=0)
    for key in fresh_state:
        torch.testing.assert_close(reused_state[key], fresh_state[key], rtol=0, atol=0)


def test_static_buffers_keep_their_addresses_across_met_sources() -> None:
    """The fix rebuilds the window's inputs into the same persistent buffers
    (decision 0004): a new met source refills them in place, so a captured CUDA
    graph keeps reading the same addresses. Within a window the cache hits: the
    entries are not rebuilt step to step."""

    met_a, met_b = _met_pair()
    scheme = HannaScheme(static_substeps=True)
    step_scheme(scheme, met_a, _cloud(), steps=1, seed=3)
    addresses = {k: v.data_ptr() for k, v in scheme._static_input_buffers.items()}
    raw_entry = scheme._raw_met_cache
    field_entries = dict(scheme._window_field_cache)
    step_scheme(scheme, met_a, _cloud(), steps=2, seed=3)
    assert scheme._raw_met_cache is raw_entry
    assert all(scheme._window_field_cache[k] is v for k, v in field_entries.items())

    step_scheme(scheme, met_b, _cloud(), steps=1, seed=3)
    assert scheme._raw_met_cache is not raw_entry
    assert {k: v.data_ptr() for k, v in scheme._static_input_buffers.items()} == addresses


def test_reused_dry_air_density_matches_a_fresh_one_on_a_second_met_source() -> None:
    engine = GPUEngine(device="cpu", dtype=torch.float64, compile_hot_paths=False)
    xyz = torch.tensor([[0.0, 0.0, 10.0], [0.3, -0.2, 800.0]], dtype=torch.float64)
    win_a = density_window(270.0, 270.0, 0.002, 0.002, 100000.0)
    win_b = density_window(300.0, 300.0, 0.015, 0.015, 90000.0)
    assert win_a.metadata.time_start == win_b.metadata.time_start
    fresh = ParticleDryAirDensity("cpu", dtype=torch.float64).inverse_density(
        xyz, win_b, 0.5, engine
    )
    density = ParticleDryAirDensity("cpu", dtype=torch.float64)
    density.inverse_density(xyz, win_a, 0.5, engine)
    torch.testing.assert_close(
        density.inverse_density(xyz, win_b, 0.5, engine), fresh, rtol=0, atol=0
    )


def test_met_window_ref_matches_only_its_own_live_object() -> None:
    met_a, met_b = _met_pair()
    ref = MetWindowRef(met_a)
    assert ref.matches(met_a)
    assert not ref.matches(met_b)
    del met_a
    gc.collect()
    # A freed window matches nothing, including an object that reuses its id.
    assert not ref.matches(_met(5.0, 0.0, regime=STABLE))
    assert not ref.matches(None)
    # Objects without weakref support are held instead.
    plain = (1, 2)
    assert MetWindowRef(plain).matches(plain)


def test_scheme_passed_to_two_runs_matches_a_fresh_one(tmp_path: Path, monkeypatch) -> None:
    """Through the runtime: one `HannaScheme` passed to two `_run` calls whose
    readers share the window times. Both runs lie inside one met window (30 min),
    so the second run starts in the window the first ended in, and on main took
    the first reader's wind and turbulence there."""

    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "1")

    def footprint(name: str, scheme: HannaScheme, wind) -> np.ndarray:
        cfg = _make_run_config(
            output_uri=str(tmp_path / name),
            turbulence_scheme="hanna_1982",
            # 12:41 back to 12:10: every step is in the 12:00-13:00 window.
            start_time=datetime(2024, 1, 1, 12, 40, tzinfo=UTC),
            release_duration_seconds=60,
            simulation_length_seconds=1800,
            n_time_bins=1,
            n_particles=128,
        )
        run_glide(cfg, reader=_make_hanna_reader(cfg, wind_fn=lambda _: wind), scheme=scheme)
        return xr.open_zarr(tmp_path / name / "footprints.zarr")["footprint"].values

    fresh = footprint("fresh", HannaScheme(), (-3.0, 4.0, 0.0))
    scheme = HannaScheme()
    footprint("first", scheme, (5.0, 0.0, 0.0))
    np.testing.assert_array_equal(footprint("reused", scheme, (-3.0, 4.0, 0.0)), fresh)
