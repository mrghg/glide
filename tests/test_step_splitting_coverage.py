"""Coverage of `simulation.step_splitting` that the steady, horizontally uniform column of
`tests/test_step_splitting.py` cannot give (task SPLITORDER, after its independent review).

1. The runtime's own calls of ``scheme.ground_after_advection`` in ``main._run`` (the
   dynamic branch, and the static branch for a scheme that does not fold the advection):
   adapted from the reviewer's test, everything through ``main._run``.
2. Where the turbulence step starts (where its column is read) and the time weights of
   every advection leg, in a wind that changes in time and along x and over a boundary
   layer whose depth and friction velocity change along x: on both paths and for each
   arrangement, the position the sub-step loop receives and the step's end position
   equal the positions built from the legs written out here, each an RK2 at its own
   midpoint time. Swapped half-leg weights or a column read before the leading leg move
   them by about 1e-4 degrees, against agreement to about 1e-7.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
import torch

from lpdm.config import RunConfig
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _advect_active_particles, _advection_alpha_wind_mean
from lpdm.turbulence import STEP_SPLITTINGS, HannaScheme

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_reciprocity import LAT0, REGIMES, T0, reciprocity_met  # noqa: E402

# ---------------------------------------------------------------------------------------
# 1. The runtime's ground hook (both call sites in main._run)


@pytest.mark.parametrize(
    ("scheme", "static"),
    [("hanna_1982", False), ("placeholder_constant_ou", True), ("placeholder_constant_ou", False)],
    ids=["hanna-dynamic", "placeholder-static", "placeholder-dynamic"],
)
@pytest.mark.parametrize("split", ["turbulence_first", "symmetric"])
def test_runtime_leaves_no_endpoint_below_the_ground(
    tmp_path: Path, monkeypatch, split: str, scheme: str, static: bool
) -> None:
    """With a downward resolved w (backward, w > 0) strong enough to carry near-ground
    particles through the ground in one leg, no endpoint particle (the state after the
    last step, whose last leg has no turbulence step after it) is below the ground.
    Hanna on the dynamic path exercises the dynamic call site; the placeholder scheme on
    the static path (it does not fold the advection, so the runtime's legs and
    where-gate run) exercises the static call site. Written by the PR's independent
    reviewer, who measured that all six cases fail with the hook removed."""

    from test_main_runtime import _make_hanna_reader, _make_run_config

    from lpdm.main import _run as run_glide

    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "1" if static else "0")
    cfg = _make_run_config(
        release_duration_seconds=60,
        simulation_length_seconds=1800,
        dt_seconds=300,
        n_particles=512,
        release_seed=42,
        release_alt_agl_m=5.0,
        output_uri=str(tmp_path / "out"),
        turbulence_scheme=scheme,
        n_time_bins=1,
    )
    data = cfg.model_dump()
    data["simulation"]["step_splitting"] = split
    cfg = RunConfig.model_validate(data)
    # 0.2 m/s for 300 s: 60 m down per whole leg, 30 m per half leg.
    reader = _make_hanna_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.2))
    torch.manual_seed(0)
    run_glide(cfg, reader=reader)
    ep = pd.read_parquet(tmp_path / "out" / "endpoint_particles.parquet")
    n_below = int((ep["alt"] < 0.0).sum())
    assert n_below == 0, f"{n_below} of {len(ep)} endpoint particles below the ground"


# ---------------------------------------------------------------------------------------
# 2. Column-read position and leg time weights in a varying field


def _varying_met():
    """The convective reciprocity window made unsteady and horizontally varying: the
    wind grows by 60% from west to east across the grid and doubles over the hour;
    h and u* grow by a factor 2.3 from west to east."""

    met = reciprocity_met(*REGIMES["convective"])
    names = met.channel_names
    n_lon = met.hour_start.shape[-1]
    ramp = torch.linspace(0.0, 1.0, n_lon)
    start, end = met.hour_start.clone(), met.hour_end.clone()
    iu, ib, iz = names.index("u"), names.index("blh"), names.index("ustar")
    start[iu] = start[iu] * (1.0 + 0.6 * ramp)
    end[iu] = 2.0 * start[iu]
    for i in (ib, iz):
        start[i] = start[i] * (0.6 + 0.8 * ramp)
        end[i] = start[i]
    return replace(met, hour_start=start, hour_end=end)


class _RecordingScheme(HannaScheme):
    """Production ``HannaScheme``; records the positions its sub-step loop receives (the
    turbulence step's start, where its column is read) and returns."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.seen_in: list[torch.Tensor] = []
        self.seen_out: list[torch.Tensor] = []

    def _integrate_vertical_substeps(self, **kw):
        self.seen_in.append(kw["active_xyz"][:, :3].clone())
        out = super()._integrate_vertical_substeps(**kw)
        self.seen_out.append(out[0][:, :3].clone())
        return out


# The legs of one backward step (t_cursor - dt, t_cursor], written out independently of
# `lpdm.turbulence.base.advection_legs`: (upper time offset in units of dt, length in dt).
_LEGS = {
    "advect_first": (((0.0, 1.0),), ()),
    "turbulence_first": ((), ((0.0, 1.0),)),
    "symmetric": (((0.0, 0.5),), ((0.5, 0.5),)),
}


@pytest.mark.parametrize("split", STEP_SPLITTINGS)
def test_column_read_and_leg_times_in_a_varying_field(split: str) -> None:
    """On each path: the sub-step loop starts after the leading leg(s) only, and the step
    ends after the trailing leg(s), each leg an RK2 at its own midpoint time (checked
    against legs written out here). Between the paths: the same heights, latitudes and
    longitudes, so the static core reads the column where the runtime's dynamic path
    does (at the particle's position when the turbulence step starts)."""

    met = _varying_met()
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    dt = 300.0
    t_cursor = T0 + timedelta(minutes=37)  # a generic time: no midpoint on the hour
    t_alpha = float(
        _advection_alpha_wind_mean(met, t_cursor, dt, torch.device("cpu"), torch.float32)[0]
    )
    n = 400
    gen = torch.Generator().manual_seed(5)
    p0 = torch.zeros(n, 4)
    p0[:, 0] = -1.5 + 3.0 * torch.rand(n, generator=gen)
    p0[:, 1] = LAT0
    p0[:, 2] = 200.0 + 1200.0 * torch.rand(n, generator=gen)
    p0[:, 3] = 1.0 / n

    def legs(p, which):
        for off, length in which:
            upper = t_cursor - timedelta(seconds=off * dt)
            p = _advect_active_particles(
                engine, engine.device, p, met, upper, length * dt, torch.float32
            )[0]
        return p

    before, after = _LEGS[split]
    ends = []
    for static in (False, True):
        torch.manual_seed(3)
        scheme = _RecordingScheme(n_substeps=4, static_substeps=static, step_splitting=split)
        state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        active = torch.ones(n, dtype=torch.bool)
        p = p0.clone()
        if not scheme.step_includes_advection(engine):
            p = legs(p, before)
        p, state = scheme.step(p, state, met, t_alpha, dt, active, engine)
        if not scheme.step_includes_advection(engine):
            p = legs(p, after)
            p, state = scheme.ground_after_advection(p, state, active, engine)
        assert len(scheme.seen_in) == 1
        # Where the turbulence step starts: after the leading leg(s) only.
        start = legs(p0.clone(), before)[:, :3]
        torch.testing.assert_close(scheme.seen_in[0][:, :2], start[:, :2], rtol=0, atol=2e-6)
        torch.testing.assert_close(scheme.seen_in[0][:, 2], start[:, 2], rtol=0, atol=1e-3)
        # The end of the step: the turbulence step's end, then the trailing leg(s).
        end = legs(torch.cat([scheme.seen_out[0], p0[:, 3:]], dim=1), after)[:, :3]
        torch.testing.assert_close(p[:, :2], end[:, :2], rtol=0, atol=2e-6)
        ends.append(p)
    # The same column on both paths: heights (m), latitudes and longitudes (degrees).
    torch.testing.assert_close(ends[0][:, 2], ends[1][:, 2], rtol=0, atol=0.05)
    torch.testing.assert_close(ends[0][:, :2], ends[1][:, :2], rtol=0, atol=2e-6)
    # The field varies enough for a wrong leg time to show: moving the first half leg's
    # time by dt/2 moves the start by much more than the tolerance.
    shifted = legs(p0.clone(), ((0.5, 0.5),))[:, 0]
    reference = legs(p0.clone(), ((0.0, 0.5),))[:, 0]
    assert float((shifted - reference).abs().min()) > 2e-5
