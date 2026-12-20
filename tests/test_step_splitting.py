"""The order of the advection and the turbulence step within an outer step (task
SPLITORDER; ``simulation.step_splitting``, proposed decision 0044; docs/physics.md §6).

Each outer step splits the mean-wind advection A from the turbulence step T. GLIDE does
A then T ("advect_first", the default): the wind is taken at the height the particle
starts the step at. With the wind sheared in the vertical, the backward position after
n steps is then the left Riemann sum of U over the step heights, against the right sum
for T then A ("turbulence_first") and the trapezoid for the symmetric (Strang) split.
The first two differ from the continuous path by ±(Δt/2)[U(z_n) − U(z_0)], first order
in Δt with opposite signs; the symmetric split by O(Δt²). And A then T backward is the
exact time reverse of T then A forward.

The tests use a stand-in for the turbulence sub-step loop that moves each particle by a
prescribed height increment per step (``_PrescribedPathScheme``), so the vertical path
is known exactly and replayable in reverse, through the production code on both step
paths (the runtime's advection legs on the dynamic path, the fold in ``_step_core`` on
the static path), in the sheared column of the reciprocity test (U from 3 m s⁻¹ at the
ground to 6 m s⁻¹ at h = 1,500 m, uniform in x and steady).
"""

from __future__ import annotations

import math
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch

from lpdm.config import RunConfig
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _advect_active_particles, _scheme_kwargs
from lpdm.turbulence import STEP_SPLITTING_DEFAULT, STEP_SPLITTINGS, HannaScheme
from lpdm.turbulence.base import advection_legs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_reciprocity import (  # noqa: E402
    LAT0,
    LON0,
    M_PER_DEG_LON,
    REGIMES,
    T0,
    _negated_wind,
    reciprocity_met,
)

MIRROR = {
    "advect_first": "turbulence_first",
    "turbulence_first": "advect_first",
    "symmetric": "symmetric",
}
H = REGIMES["convective"][0]


def wind_at(z: torch.Tensor) -> torch.Tensor:
    """The reciprocity column's westerly wind (m s⁻¹) at height ``z`` (m)."""

    return 3.0 + 3.0 * (z / H).clamp(0.0, 1.0)


class _PrescribedPathScheme(HannaScheme):
    """``HannaScheme`` with the sub-step loop replaced by a prescribed vertical move:
    call ``k`` adds ``increments[k]`` (one per particle) to the height, and nothing else
    (no velocity change, no horizontal move). Everything around the loop (the column
    read, the fold of the advection on the static path, the write-back) is production."""

    def __init__(self, increments: torch.Tensor, **kw) -> None:
        super().__init__(n_substeps=1, **kw)
        self.increments = increments
        self.calls = 0

    def _integrate_vertical_substeps(self, *, active_xyz, u_prime_in, v_prime_in, w_prime_in,
                                     active_mask=None, **_kw):  # fmt: skip
        dz = self.increments[self.calls]
        self.calls += 1
        if active_mask is not None:
            dz = torch.where(active_mask, dz, torch.zeros_like(dz))
        xyz = active_xyz.clone()
        xyz[:, 2] = xyz[:, 2] + dz
        counts = torch.zeros(6, dtype=torch.int64)
        worst = torch.zeros(2, dtype=xyz.dtype)
        return xyz, u_prime_in, v_prime_in, w_prime_in, counts, worst, None


def _run(scheme: HannaScheme, particles: torch.Tensor, n_steps: int, dt: float, *,
         forward: bool, static: bool, met=None) -> torch.Tensor:  # fmt: skip
    """``n_steps`` outer steps of ``scheme`` (its ``step_splitting``) in the sheared
    column: on the static path the scheme's own fold, on the dynamic path the runtime's
    legs (``advection_legs`` + ``main._advect_active_particles``, the wind-negated
    window forward, as ``tests/test_reciprocity.py`` does)."""

    if met is None:
        met = reciprocity_met(*REGIMES["convective"])
    advect_met = _negated_wind(met) if forward else met
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    scheme._forward_in_time = forward
    scheme._static_substeps = static
    n = particles.shape[0]
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    active = torch.ones(n, dtype=torch.bool)
    t_cursor = T0 + timedelta(minutes=30)
    legs_before, legs_after = advection_legs(scheme.step_splitting, t_cursor, dt)
    p = particles.clone()
    for _ in range(n_steps):
        if not scheme.step_includes_advection(engine):
            for upper, seconds in legs_before:
                p = _advect_active_particles(
                    engine, engine.device, p, advect_met, upper, seconds, torch.float32
                )[0]
        p, state = scheme.step(p, state, met, 0.5, dt, active, engine)
        if not scheme.step_includes_advection(engine):
            for upper, seconds in legs_after:
                p = _advect_active_particles(
                    engine, engine.device, p, advect_met, upper, seconds, torch.float32
                )[0]
            if legs_after:
                p, state = scheme.ground_after_advection(p, state, active, engine)
    scheme._forward_in_time = False
    return p


def _start(n: int, gen: torch.Generator) -> torch.Tensor:
    p = torch.zeros(n, 4)
    p[:, 0] = LON0 + 0.01 * torch.rand(n, generator=gen)
    p[:, 1] = LAT0
    p[:, 2] = 150.0 + 300.0 * torch.rand(n, generator=gen)
    p[:, 3] = 1.0 / n
    return p


def test_option_validated_and_default_unchanged() -> None:
    assert STEP_SPLITTING_DEFAULT == "advect_first"
    assert STEP_SPLITTINGS == ("advect_first", "turbulence_first", "symmetric")
    assert HannaScheme().step_splitting == "advect_first"
    for split in STEP_SPLITTINGS:
        assert HannaScheme(step_splitting=split).step_splitting == split
    with pytest.raises(ValueError, match="step_splitting"):
        HannaScheme(step_splitting="strang")
    with pytest.raises(ValueError, match="step_splitting"):
        advection_legs("strang", T0, 60.0)


def test_config_default_and_forwarded() -> None:
    from test_main_config import _base_dict

    cfg = RunConfig.model_validate(_base_dict())
    assert cfg.simulation.step_splitting == "advect_first"
    assert _scheme_kwargs(cfg)["step_splitting"] == "advect_first"
    base = _base_dict()
    on = RunConfig.model_validate(
        {**base, "simulation": {**base["simulation"], "step_splitting": "symmetric"}}
    )
    assert _scheme_kwargs(on)["step_splitting"] == "symmetric"
    assert on.model_dump(mode="json")["simulation"]["step_splitting"] == "symmetric"
    with pytest.raises(ValueError):
        RunConfig.model_validate(
            {**base, "simulation": {**base["simulation"], "step_splitting": "strang"}}
        )


def test_advection_legs() -> None:
    """The legs cover the step once, each with its RK2 midpoint inside its own part."""

    for split in STEP_SPLITTINGS:
        before, after = advection_legs(split, T0, 60.0)
        legs = (*before, *after)
        assert sum(s for _, s in legs) == 60.0
    assert advection_legs("advect_first", T0, 60.0) == (((T0, 60.0),), ())
    assert advection_legs("turbulence_first", T0, 60.0) == ((), ((T0, 60.0),))
    assert advection_legs("symmetric", T0, 60.0) == (
        ((T0, 30.0),),
        ((T0 - timedelta(seconds=30), 30.0),),
    )


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize("split", STEP_SPLITTINGS)
def test_forward_then_mirrored_backward_returns_to_the_start(split: str, static: bool) -> None:
    """Exact time reversal with a sheared wind. Forward n steps under one arrangement,
    then backward n steps under its mirror (advect first ↔ turbulence first; symmetric
    is its own mirror) with the vertical moves replayed in reverse, returns every
    particle to its start (to float32 rounding, centimetres). Backward under the SAME
    arrangement as forward misses the start by Δt·[U(z_0) − U(z_n)] for the two
    one-sided orders (tens of metres here) and returns for the symmetric one."""

    n, n_steps, dt = 400, 30, 60.0
    gen = torch.Generator().manual_seed(7)
    start = _start(n, gen)
    # Heights rise by 300-600 m over the run, with a wiggle; all within (0, h).
    rise = 300.0 + 300.0 * torch.rand(n, generator=gen)
    k = torch.arange(n_steps + 1, dtype=torch.float32)[:, None]
    path = start[:, 2] + rise * (k / n_steps) + 40.0 * torch.sin(0.7 * k + rise / 50.0)
    path[0] = start[:, 2]
    inc = path[1:] - path[:-1]
    fwd = _run(_PrescribedPathScheme(inc, step_splitting=split), start, n_steps, dt,
               forward=True, static=static)  # fmt: skip
    assert torch.allclose(fwd[:, 2], path[-1], atol=1e-3)
    back_inc = -inc.flip(0)
    back = _run(_PrescribedPathScheme(back_inc, step_splitting=MIRROR[split]), fwd, n_steps, dt,
                forward=False, static=static)  # fmt: skip
    miss_m = (back[:, 0] - start[:, 0]) * M_PER_DEG_LON
    assert torch.allclose(back[:, 2], start[:, 2], atol=1e-3)
    assert float(miss_m.abs().max()) < 0.2, float(miss_m.abs().max())
    # Teeth: the same arrangement both ways.
    same = _run(_PrescribedPathScheme(back_inc, step_splitting=split), fwd, n_steps, dt,
                forward=False, static=static)  # fmt: skip
    miss_same = (same[:, 0] - start[:, 0]) * M_PER_DEG_LON
    expected = {
        "advect_first": dt * (wind_at(path[0]) - wind_at(path[-1])),
        "turbulence_first": dt * (wind_at(path[-1]) - wind_at(path[0])),
        "symmetric": torch.zeros(n),
    }[split]
    assert torch.allclose(miss_same, expected, atol=0.2)
    if split != "symmetric":
        assert float(miss_same.abs().min()) > 25.0


def _exact_backward_displacement_m(z_c, amp, period, t_end):
    """−∫ U(z(s)) ds over [0, t_end] for z(s) = z_c + amp·sin(2πs/period), U linear."""

    w = 2.0 * math.pi / period
    integral_z = z_c * t_end + amp / w * (1.0 - math.cos(w * t_end))
    return -(3.0 * t_end + 3.0 / H * integral_z)


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_convergence_order_in_the_step(static: bool) -> None:
    """A smooth known vertical path z(s) = z_c + A sin(2πs/P) in the sheared column
    (U linear in z below h), backward over one hour: the along-wind position error
    against the exact −∫U(z(s))ds halves with the step for advect first and turbulence
    first, with opposite signs and the predicted size ∓(Δt/2)[U(z(T)) − U(z(0))], and
    quarters for the symmetric split."""

    z_c, amp, period, t_end = 700.0, 500.0, 4800.0, 3600.0
    exact = _exact_backward_displacement_m(z_c, amp, period, t_end)
    du = 3.0 / H * amp * math.sin(2.0 * math.pi * t_end / period)  # U(z(T)) − U(z(0))
    errors: dict[str, list[float]] = {s: [] for s in STEP_SPLITTINGS}
    steps = (240.0, 120.0, 60.0)
    for dt in steps:
        n_steps = int(t_end / dt)
        s = torch.arange(n_steps + 1, dtype=torch.float64) * dt
        z = (z_c + amp * torch.sin(2.0 * math.pi * s / period)).float()
        inc = (z[1:] - z[:-1])[:, None].expand(n_steps, 8).contiguous()
        start = torch.zeros(8, 4)
        start[:, 1] = LAT0
        start[:, 2] = z[0]
        start[:, 3] = 1.0 / 8
        for split in STEP_SPLITTINGS:
            end = _run(_PrescribedPathScheme(inc, step_splitting=split), start, n_steps, dt,
                       forward=False, static=static)  # fmt: skip
            disp = float(end[:, 0].double().mean()) * M_PER_DEG_LON
            errors[split].append(disp - exact)
    av, tf, sym = (errors[s] for s in STEP_SPLITTINGS)
    for i, dt in enumerate(steps):
        # Backward, the position error of advect first is +(Δt/2)·[U(z(T)) − U(z(0))]
        # (here U falls along the path, so it over-travels upwind), turbulence first the
        # opposite, each to O(Δt²); their difference is exactly Δt·[U(z(T)) − U(z(0))],
        # and the symmetric split is their mean (the trapezoid rule) in this column.
        assert av[i] == pytest.approx(0.5 * dt * du, rel=0.06)
        assert tf[i] == pytest.approx(-0.5 * dt * du, rel=0.06)
        assert av[i] - tf[i] == pytest.approx(dt * du, rel=1e-3)
        assert sym[i] == pytest.approx(0.5 * (av[i] + tf[i]), abs=0.05)
    assert av[0] / av[1] == pytest.approx(2.0, rel=0.05)
    assert av[1] / av[2] == pytest.approx(2.0, rel=0.05)
    assert tf[1] / tf[2] == pytest.approx(2.0, rel=0.05)
    assert abs(sym[0]) > 1.0  # resolved above float32 rounding (centimetres)
    assert sym[0] / sym[1] == pytest.approx(4.0, rel=0.15)
    assert abs(sym[2]) < 0.05 * abs(av[2])


@pytest.mark.parametrize("forward", [False, True], ids=["backward", "forward"])
def test_static_and_dynamic_paths_agree_for_every_arrangement(forward: bool) -> None:
    """The production scheme (real sub-steps) on the static path (the advection folded
    into ``_step_core``) and on the dynamic path (the runtime's legs) give the same
    heights, latitudes and velocities for each arrangement; longitudes to rounding of
    the two RK2 codes (as ``test_forward_step_static_and_dynamic_paths_agree``). The
    arrangements give different longitudes (the option acts on both paths)."""

    met = reciprocity_met(*REGIMES["convective"])
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    t_cursor = T0 + timedelta(minutes=30)
    lon: dict[str, torch.Tensor] = {}
    for split in STEP_SPLITTINGS:
        results = []
        for static in (False, True):
            torch.manual_seed(3)
            scheme = HannaScheme(n_substeps=4, static_substeps=static, step_splitting=split)
            scheme._forward_in_time = forward
            n = 2000
            gen = torch.Generator().manual_seed(4)
            particles = torch.zeros(n, 4)
            particles[:, 1] = LAT0
            particles[:, 2] = torch.rand(n, generator=gen) * 2500.0
            particles[:, 3] = 1.0 / n
            state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
            active = torch.ones(n, dtype=torch.bool)
            adv_met = _negated_wind(met) if forward else met
            before, after = advection_legs(split, t_cursor, 60.0)
            for _ in range(4):
                if not scheme.step_includes_advection(engine):
                    for upper, seconds in before:
                        particles = _advect_active_particles(
                            engine, engine.device, particles, adv_met, upper, seconds,
                            torch.float32,
                        )[0]  # fmt: skip
                particles, state = scheme.step(particles, state, met, 0.5, 60.0, active, engine)
                if not scheme.step_includes_advection(engine):
                    for upper, seconds in after:
                        particles = _advect_active_particles(
                            engine, engine.device, particles, adv_met, upper, seconds,
                            torch.float32,
                        )[0]  # fmt: skip
            results.append((particles, state))
        (p_dyn, s_dyn), (p_stat, s_stat) = results
        torch.testing.assert_close(p_dyn[:, 1:], p_stat[:, 1:], rtol=0.0, atol=1e-4)
        torch.testing.assert_close(p_dyn[:, 0], p_stat[:, 0], rtol=0.0, atol=1e-8)
        for key in ("u_prime", "v_prime", "w_prime"):
            torch.testing.assert_close(s_dyn[key], s_stat[key], rtol=0.0, atol=1e-5)
        lon[split] = p_dyn[:, 0]
    sign = 1.0 if forward else -1.0
    # 4 min at 3-6 m/s: carried 700-1,500 m in the direction of integration.
    assert sign * float(lon["symmetric"].mean()) * M_PER_DEG_LON > 500.0
    for a, b in (("advect_first", "turbulence_first"), ("advect_first", "symmetric")):
        assert float((lon[a] - lon[b]).abs().mean()) * M_PER_DEG_LON > 1.0


@pytest.mark.parametrize("split", ["turbulence_first", "symmetric"])
def test_step_core_traces_as_one_graph_with_the_option(split: str) -> None:
    """The static core with the option on still traces as ONE graph (no graph break):
    the arrangement is a construction-time constant and the half legs' time weights are
    0-d tensor inputs."""

    import torch._dynamo

    torch._dynamo.reset()
    prev = torch._dynamo.config.suppress_errors
    torch._dynamo.config.suppress_errors = False
    try:
        met = reciprocity_met(*REGIMES["convective"])
        engine = GPUEngine(device="cpu", dtype=torch.float32)
        scheme = HannaScheme(meander_enabled=True, n_substeps=4, step_splitting=split)
        n = 48
        particles = torch.zeros(n, 4)
        particles[:, 1] = LAT0
        particles[:, 2] = torch.rand(n) * 1500.0 + 100.0
        particles[:, 3] = 1.0
        state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        inputs = scheme._gather_static_inputs(
            met, 0.5, torch.device("cpu"), torch.float32, frame=engine.frame,
            wind_dtype=engine.wind_dtype,
        )  # fmt: skip
        if split == "symmetric":
            a1, a2 = scheme._half_leg_alphas(met, 0.5, 60.0)
            inputs["alpha_first"] = scheme._scalar_input_buffer("alpha_first", a1, engine.device,
                                                                torch.float32)  # fmt: skip
            inputs["alpha_second"] = scheme._scalar_input_buffer("alpha_second", a2,
                                                                 engine.device, torch.float32)  # fmt: skip
        compiled = torch.compile(scheme._step_core, fullgraph=True, backend="eager")
        out = compiled(
            particles=particles, u_prime=state["u_prime"], v_prime=state["v_prime"],
            w_prime=state["w_prime"], sigma_last=state["sigma_last"],
            u_meander=state["u_meander"], v_meander=state["v_meander"],
            active_mask=torch.ones(n, dtype=torch.bool), dt_seconds=60.0, engine=engine,
            **inputs,
        )  # fmt: skip
        assert len(out) == 9 and all(torch.isfinite(o).all() for o in out)
    finally:
        torch._dynamo.config.suppress_errors = prev
        torch._dynamo.reset()


def test_half_leg_alphas() -> None:
    """The symmetric split's two half legs take the window's weight at the midpoints of
    the step's later and earlier halves (backward: the later half first)."""

    met = reciprocity_met(*REGIMES["convective"])  # a one-hour window
    a1, a2 = HannaScheme._half_leg_alphas(met, 0.5, 60.0)
    assert a1 == pytest.approx(0.5 + 15.0 / 3600.0)
    assert a2 == pytest.approx(0.5 - 15.0 / 3600.0)


@pytest.mark.parametrize("scheme", ["hanna_1982", "placeholder_constant_ou"])
@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize("split", STEP_SPLITTINGS)
def test_runtime_advects_once_per_step_in_every_arrangement(
    tmp_path: Path, monkeypatch, split: str, static: bool, scheme: str
) -> None:
    """Through ``main._run`` with a uniform 5 m s⁻¹ wind, every arrangement carries the
    ensemble mean back by U·T (the advection is applied once per step, never twice or
    not at all), on both step paths, for a scheme that folds the advection on the static
    path (Hanna) and one that does not (the runtime's legs with the where-gate)."""

    import pandas as pd
    from test_main_runtime import _make_hanna_reader, _make_run_config

    from lpdm.main import _run as run_glide

    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "1" if static else "0")
    cfg = _make_run_config(
        release_duration_seconds=60,
        simulation_length_seconds=3600,
        dt_seconds=300,
        n_particles=256,
        release_seed=42,
        output_uri=str(tmp_path / "out"),
        turbulence_scheme=scheme,
        n_time_bins=1,
    )
    data = cfg.model_dump()
    data["simulation"]["step_splitting"] = split
    cfg = RunConfig.model_validate(data)
    reader = _make_hanna_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.0))
    run_glide(cfg, reader=reader)
    traj = pd.read_parquet(tmp_path / "out" / "trajectory_diagnostics.parquet")
    expected_lon = cfg.release.lon - 5.0 * cfg.simulation.length_seconds / 111320.0
    assert abs(float(traj.iloc[-1]["mean_lon"]) - expected_lon) < 1e-2


def _with_resolved_w(met, w: float):
    """The window with a uniform resolved vertical wind ``w`` (m s⁻¹)."""

    from dataclasses import replace

    i = met.channel_names.index("w")
    start, end = met.hour_start.clone(), met.hour_end.clone()
    start[i] = w
    end[i] = w
    return replace(met, hour_start=start, hour_end=end)


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize("split", STEP_SPLITTINGS)
def test_no_node_below_the_ground_with_downward_resolved_w(split: str, static: bool) -> None:
    """A resolved w that takes particles down through the ground during an advection leg
    (backward, w > 0) leaves no particle below the ground at the end of a step, in every
    arrangement and on both paths: under "advect_first" the turbulence step's smooth-wall
    reflection follows the leg; a leg that ends the step gets the same joint reflection
    (`ground_after_advection`). Fails on the code before it (1-4% of these particles
    were below the ground at the nodes under "turbulence_first")."""

    met = _with_resolved_w(reciprocity_met(*REGIMES["stable"]), 0.03)
    gen = torch.Generator().manual_seed(3)
    n = 4000
    p = torch.zeros(n, 4)
    p[:, 0] = LON0 + 0.01 * torch.rand(n, generator=gen)
    p[:, 1] = LAT0
    p[:, 2] = 40.0 * torch.rand(n, generator=gen)
    p[:, 3] = 1.0 / n
    torch.manual_seed(7)
    scheme = HannaScheme(n_substeps=8, step_splitting=split)
    for _ in range(10):
        p = _run(scheme, p, 1, 60.0, forward=False, static=static, met=met)
        assert bool((p[:, 2] >= 0.0).all()), f"{int((p[:, 2] < 0).sum())} below the ground"


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_footprint_mass_is_the_same_in_every_arrangement(
    tmp_path: Path, monkeypatch, static: bool
) -> None:
    """Through ``main._run`` with a downward resolved w and residence in plain seconds,
    every node deposit lands in the output grid in every arrangement, so the footprint's
    total (all cells, all layers) is the same for the three arrangements: the gridder
    loses no particle below the ground."""

    import xarray as xr
    from test_main_runtime import _make_hanna_reader, _make_run_config

    from lpdm.main import _run as run_glide

    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "1" if static else "0")
    totals = {}
    for split in STEP_SPLITTINGS:
        out = tmp_path / split
        cfg = _make_run_config(
            release_duration_seconds=60,
            simulation_length_seconds=3600,
            dt_seconds=300,
            n_particles=512,
            release_seed=42,
            release_alt_agl_m=5.0,
            output_uri=str(out),
            turbulence_scheme="hanna_1982",
            n_time_bins=1,
        )
        data = cfg.model_dump()
        data["simulation"]["step_splitting"] = split
        data["output_grid"]["density_weighting"] = "none"
        cfg = RunConfig.model_validate(data)
        reader = _make_hanna_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.05))
        torch.manual_seed(0)
        run_glide(cfg, reader=reader)
        totals[split] = float(xr.open_zarr(out / "footprints.zarr")["footprint"].values.sum())
    ref = totals["advect_first"]
    for total in totals.values():
        assert total == pytest.approx(ref, rel=1e-5), totals


def test_half_leg_alphas_agree_with_the_runtime_at_a_met_timestamp() -> None:
    """At Δt = 480 s (7200/Δt odd) a step's midpoint can fall exactly on a met
    timestamp, where the window's weight is 0: the static path's half-leg weights must
    still be the runtime's (`advection_legs` + `_advection_alpha_wind_mean`), not both
    0 (the guard removed in task SPLITORDER)."""

    from lpdm.main import _advection_alpha_wind_mean

    met = reciprocity_met(*REGIMES["convective"])
    dt = 480.0
    t_start = met.metadata.time_start
    t_cursor = t_start + timedelta(seconds=dt / 2)  # midpoint exactly on time_start
    t_alpha = _advection_alpha_wind_mean(met, t_cursor, dt, torch.device("cpu"), torch.float32)[0]
    assert float(t_alpha) == 0.0
    static = HannaScheme._half_leg_alphas(met, float(t_alpha), dt)
    before, after = advection_legs("symmetric", t_cursor, dt)
    runtime = tuple(
        float(_advection_alpha_wind_mean(met, upper, sec, torch.device("cpu"), torch.float32)[0])
        for upper, sec in (*before, *after)
    )
    assert static == pytest.approx(runtime, abs=1e-6)
    assert static[0] > 0.0


def test_static_and_dynamic_paths_agree_at_a_step_with_a_midpoint_on_the_hour() -> None:
    """Static against dynamic path for a symmetric step whose midpoint is a met
    timestamp (Δt = 480 s, 7200/Δt odd), in a window whose wind doubles over the hour
    so that the half legs' time weights matter: the longitudes agree to rounding (they
    differed by tens of metres with the old guard in `_half_leg_alphas`)."""

    from dataclasses import replace

    from lpdm.main import _advection_alpha_wind_mean

    met = reciprocity_met(*REGIMES["convective"])
    i = met.channel_names.index("u")
    end = met.hour_end.clone()
    end[i] = 2.0 * end[i]
    met = replace(met, hour_end=end)
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    dt = 480.0
    t_cursor = met.metadata.time_start + timedelta(seconds=dt / 2)
    t_alpha = float(
        _advection_alpha_wind_mean(met, t_cursor, dt, torch.device("cpu"), torch.float32)[0]
    )
    assert t_alpha == 0.0
    before, after = advection_legs("symmetric", t_cursor, dt)
    results = []
    for static in (False, True):
        torch.manual_seed(3)
        scheme = HannaScheme(n_substeps=4, static_substeps=static, step_splitting="symmetric")
        n = 1000
        gen = torch.Generator().manual_seed(4)
        particles = torch.zeros(n, 4)
        particles[:, 1] = LAT0
        particles[:, 2] = 100.0 + torch.rand(n, generator=gen) * 2000.0
        particles[:, 3] = 1.0 / n
        state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        active = torch.ones(n, dtype=torch.bool)
        if not scheme.step_includes_advection(engine):
            for upper, seconds in before:
                particles = _advect_active_particles(
                    engine, engine.device, particles, met, upper, seconds, torch.float32
                )[0]
        particles, state = scheme.step(particles, state, met, t_alpha, dt, active, engine)
        if not scheme.step_includes_advection(engine):
            for upper, seconds in after:
                particles = _advect_active_particles(
                    engine, engine.device, particles, met, upper, seconds, torch.float32
                )[0]
            particles, state = scheme.ground_after_advection(particles, state, active, engine)
        results.append(particles)
    torch.testing.assert_close(results[0][:, 0], results[1][:, 0], rtol=0.0, atol=1e-6)
