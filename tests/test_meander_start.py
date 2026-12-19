"""The stationary start of the meander velocities (tasks MEANDER, MEANDERFIX).

By default each particle's meander velocities (u_m, v_m) start at zero
(`HannaScheme.initialize_state`); they reach their stationary distribution
N(0, σ_m²) over the meander timescale τ_m (docs/turbulence.md §7). The option
``turbulence.meander.stationary_start`` (`HannaScheme(meander_stationary_start=True)`)
starts them from N(0, σ_m²) instead, with σ_m at the particle at its first step,
as the turbulent velocities start (decision 0037).

In the first tests σ_m is prescribed (a field that varies along longitude, so a wrong or
repeated scaling shows), the small-scale turbulence is replaced by the identity
and the wind is zero, so the meander is the only thing that moves a particle.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest
import torch
from test_hanna import _window_with

from lpdm.gpu_engine import GPUEngine
from lpdm.local_frame import DEGREES
from lpdm.turbulence import HannaScheme
from lpdm.turbulence.hanna import EXCEEDANCE_COUNT_KEYS

TAU_S = 1800.0
DT_S = 60.0
A = math.exp(-DT_S / TAU_S)
T0 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
# The engine's metres per degree of longitude (at the equator, where the particles are)
# and of latitude.
M_PER_DEG_LON = 111_320.0
M_PER_DEG_LAT = 110_540.0


def _sigma_u(lon: torch.Tensor) -> torch.Tensor:
    return 0.1 + 0.1 * (lon + 2.0)  # 0.1 at -2°E to 0.5 at 2°E (m/s)


def _sigma_v(lon: torch.Tensor) -> torch.Tensor:
    return 0.5 - 0.1 * (lon + 2.0)


def _scheme(*, static: bool, stationary: bool, uniform_sigma: float | None = None):
    """A scheme whose only motion is the meander, with a prescribed σ_m field, and
    its met window (zero wind)."""

    met = _window_with(T0, u=0.0, v=0.0, w=0.0)
    scheme = HannaScheme(
        meander_enabled=True,
        meander_timescale_seconds=TAU_S,
        static_substeps=static,
        meander_stationary_start=stationary,
    )
    lon = torch.as_tensor(np.asarray(met.metadata.lon), dtype=torch.float32)
    shape = met.hour_start.shape[1:]
    if uniform_sigma is None:
        fields = torch.stack(
            [_sigma_u(lon).view(1, 1, -1).expand(shape), _sigma_v(lon).view(1, 1, -1).expand(shape)]
        ).contiguous()
    else:
        fields = torch.full((2, *shape), uniform_sigma, dtype=torch.float32)
    scheme._meander_sigma_fields = lambda met_window, device, dtype, frame=DEGREES: (
        fields,
        HannaScheme._grid_bounds(met_window, frame),
    )

    def _no_small_scale_turbulence(*, active_xyz, u_prime_in, v_prime_in, w_prime_in, **_):
        counts = torch.zeros(len(EXCEEDANCE_COUNT_KEYS), dtype=torch.int64)
        return active_xyz, u_prime_in, v_prime_in, w_prime_in, counts, torch.zeros(2), None

    scheme._integrate_vertical_substeps = _no_small_scale_turbulence
    return scheme, met


def _particles(n: int, seed: int = 3) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    p = torch.zeros(n, 4, dtype=torch.float32)
    p[:, 0] = -1.5 + 3.0 * torch.rand(n, generator=gen)
    p[:, 2] = 500.0
    p[:, 3] = 1.0 / n
    return p


def _step(scheme, met, particles, state, active):
    return scheme.step(
        particles=particles,
        state=state,
        met_window=met,
        t_alpha=0.5,
        dt_seconds=DT_S,
        active_mask=active,
        engine=GPUEngine(device="cpu"),
    )


def _init(scheme, n: int, seed: int = 11):
    torch.manual_seed(seed)
    return scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)


def _check_standard_normal_by_band(x: torch.Tensor, lon: torch.Tensor, label) -> None:
    """Mean 0 and variance 1 in each of four longitude bands (σ_m differs by band)."""

    band = ((lon + 1.5) / 3.0 * 4).floor().clamp(0, 3).long()
    for b in range(4):
        xb = x[band == b]
        assert xb.shape[0] > 8_000, (label, b, xb.shape)
        # About 10,000 per band: sampling s.d. 0.010 for the mean, 0.014 for the variance.
        assert abs(float(xb.mean())) < 0.05, (label, b, float(xb.mean()))
        assert abs(float(xb.var()) - 1.0) < 0.07, (label, b, float(xb.var()))


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_stationary_start_is_the_local_stationary_distribution(static: bool) -> None:
    """After a particle's first step u_m/σ_m,u and v_m/σ_m,v (σ_m where the step
    read it) are N(0, 1) wherever the particle is, the first displacement is that
    velocity times Δt (backward: −u_m Δt), and the marker is cleared. With the
    production zero start the variance after one step is 1 − a² = 0.064."""

    n = 40_000
    for stationary in (True, False):
        scheme, met = _scheme(static=static, stationary=stationary)
        p0 = _particles(n)
        state = _init(scheme, n)
        assert ("meander_unstarted" in state) is stationary
        p1, state = _step(scheme, met, p0.clone(), state, torch.ones(n, dtype=torch.bool))
        lon0 = p0[:, 0]
        un, vn = state["u_meander"] / _sigma_u(lon0), state["v_meander"] / _sigma_v(lon0)
        if stationary:
            _check_standard_normal_by_band(un, lon0, "u")
            _check_standard_normal_by_band(vn, lon0, "v")
            assert abs(float(torch.corrcoef(torch.stack([un, vn]))[0, 1])) < 0.03
            assert not bool(state["meander_unstarted"].any())
        else:
            for x in (un, vn):
                assert abs(float(x.var()) - (1.0 - A * A)) < 0.005, float(x.var())
        # The displacement of the step is the velocity after the update times Δt.
        dx = (p1[:, 0] - p0[:, 0]).double() * M_PER_DEG_LON
        dy = (p1[:, 1] - p0[:, 1]).double() * M_PER_DEG_LAT
        np.testing.assert_allclose(dx, -state["u_meander"].double() * DT_S, atol=0.15)
        np.testing.assert_allclose(dy, -state["v_meander"].double() * DT_S, atol=0.15)
        assert torch.equal(p1[:, 2], p0[:, 2])


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_a_particle_released_late_starts_when_it_first_moves(static: bool) -> None:
    """A particle inactive at the first step keeps its draw, its marker and its
    position; at its own first step it gets N(0, σ_m²). A particle already started
    is not scaled a second time (σ_m is 0.15 to 0.45 here, so a second scaling
    would leave a variance below 0.25)."""

    n = 80_000
    scheme, met = _scheme(static=static, stationary=True)
    p0 = _particles(n)
    state = _init(scheme, n)
    xi_u = state["u_meander"].clone()
    early = torch.arange(n) % 2 == 0
    p1, state = _step(scheme, met, p0.clone(), state, early)
    assert torch.equal(state["meander_unstarted"], ~early)
    assert torch.equal(state["u_meander"][~early], xi_u[~early])
    assert torch.equal(p1[~early], p0[~early])
    p2, state = _step(scheme, met, p1.clone(), state, torch.ones(n, dtype=torch.bool))
    assert not bool(state["meander_unstarted"].any())
    # σ_m is read at the start-of-step position: p1 for this step.
    lon1 = p1[:, 0]
    un = state["u_meander"] / _sigma_u(lon1)
    vn = state["v_meander"] / _sigma_v(lon1)
    for sel, label in ((early, "second step"), (~early, "first step, released late")):
        _check_standard_normal_by_band(un[sel], p0[sel, 0], ("u", label))
        _check_standard_normal_by_band(vn[sel], p0[sel, 0], ("v", label))


def _stationary_displacement_variance(sigma: float, k: int) -> float:
    """Var X_k for x_k = x_{k−1} + u_k Δt with u stationary: u_0 ~ N(0, σ²),
    u_k = a u_{k−1} + σ(1 − a²)^½ η_k. Cov(u_i, u_j) = σ² a^|i−j|, so
    Var X_k = Δt² σ² [k + 2 Σ_{m=1}^{k−1} (k − m) a^m]."""

    m = np.arange(1, k, dtype=np.float64)
    return DT_S**2 * sigma**2 * (k + 2.0 * float(np.sum((k - m) * A**m)))


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_stationary_start_gives_the_stationary_ou_displacement_variance(static: bool) -> None:
    """With a uniform σ_m the cloud's horizontal variance after k steps from the
    stationary start is that of a stationary Ornstein–Uhlenbeck velocity (the
    counterpart of `test_meander_alone_gives_the_exact_ou_displacement_variance`,
    which is the zero start): 12 times the zero start's at 5 minutes, 2.7 times at
    30 minutes, 1.2 times at 3 hours."""

    sigma, n = 0.25, 20_000
    scheme, met = _scheme(static=static, stationary=True, uniform_sigma=sigma)
    particles = torch.zeros(n, 4, dtype=torch.float32)
    particles[:, 2] = 500.0
    state = _init(scheme, n, seed=2024)
    active = torch.ones(n, dtype=torch.bool)
    checks = (5, 30, 180)
    for k in range(1, max(checks) + 1):
        particles, state = _step(scheme, met, particles, state, active)
        if k in checks:
            x = particles[:, 0].double() * M_PER_DEG_LON
            y = particles[:, 1].double() * M_PER_DEG_LAT
            var = 0.5 * (float(x.var()) + float(y.var()))
            expected = _stationary_displacement_variance(sigma, k)
            # 4 standard errors of a variance pooled over two axes of n particles.
            assert abs(var / expected - 1.0) < 4.0 / math.sqrt(n), (k, var, expected)


def test_the_default_start_and_the_default_random_stream_are_untouched() -> None:
    """The option is off by default; with it off the state has zero meander
    velocities and no marker; with it on or off the default generator gives the
    same release velocities and the same next draws (the stationary start draws
    from a stream of its own), and the stationary draws are reproducible for a
    seed, differ from one release to the next, and keep no state on the scheme (a
    second batch of the same release draws the same ξ; until review of PR #106 a
    batch counter on the scheme made it differ)."""

    assert HannaScheme(meander_enabled=True).meander_stationary_start is False
    n = 1_000
    out = {}
    for stationary in (False, True):
        scheme, _ = _scheme(static=False, stationary=stationary)
        state = _init(scheme, n, seed=5)
        nxt = torch.rand(8)
        second = scheme.initialize_state(
            n,
            device=torch.device("cpu"),
            dtype=torch.float32,
            release_idx=torch.ones(n, dtype=torch.int64),
        )
        again = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        if stationary:
            assert torch.equal(again["u_meander"], state["u_meander"])  # release 0 again
        out[stationary] = (state, nxt, second)
    off, on = out[False][0], out[True][0]
    assert set(off) == {"u_prime", "v_prime", "w_prime", "sigma_last", "u_meander", "v_meander"}
    assert not bool(off["u_meander"].any()) and not bool(off["v_meander"].any())
    for k in ("u_prime", "v_prime", "w_prime", "sigma_last"):
        assert torch.equal(off[k], on[k]), k
    assert torch.equal(out[False][1], out[True][1])
    assert on["meander_unstarted"].all() and on["meander_unstarted"].dtype == torch.bool
    assert abs(float(on["u_meander"].var()) - 1.0) < 0.2
    assert not torch.equal(on["u_meander"], on["v_meander"])
    assert not torch.equal(on["u_meander"], out[True][2]["u_meander"])  # release 1
    again, _ = _scheme(static=False, stationary=True)
    assert torch.equal(_init(again, n, seed=5)["u_meander"], on["u_meander"])
    other, _ = _scheme(static=False, stationary=True)
    assert not torch.equal(_init(other, n, seed=6)["u_meander"], on["u_meander"])


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_the_start_changes_only_the_meander_in_a_full_step(static: bool) -> None:
    """One full step (the real sub-step loop, uniform met) from the same seed with
    the flag off and on: u′, v′, w′ and the height are bit-identical (same
    default-generator draws, and nothing vertical depends on the meander in
    uniform met), the meander velocities differ, and off gives exactly the
    velocity the production update gives from zero."""

    n = 2_000
    met = _window_with(T0, u=0.0, v=0.0, w=0.0, shf=50.0)
    results = {}
    for stationary in (False, True):
        scheme = HannaScheme(
            meander_enabled=True,
            meander_timescale_seconds=TAU_S,
            static_substeps=static,
            meander_stationary_start=stationary,
        )
        fields = torch.full((2, *met.hour_start.shape[1:]), 0.25, dtype=torch.float32)
        scheme._meander_sigma_fields = lambda met_window, device, dtype, frame=DEGREES, f=fields: (
            f,
            HannaScheme._grid_bounds(met_window, frame),
        )
        particles = torch.zeros(n, 4, dtype=torch.float32)
        particles[:, 2] = torch.linspace(5.0, 1400.0, n)
        state = _init(scheme, n, seed=17)
        results[stationary] = _step(scheme, met, particles, state, torch.ones(n, dtype=torch.bool))
    (p_off, s_off), (p_on, s_on) = results[False], results[True]
    for k in ("u_prime", "v_prime", "w_prime", "sigma_last"):
        assert torch.equal(s_off[k], s_on[k]), k
    assert torch.equal(p_off[:, 2], p_on[:, 2])
    assert not torch.equal(s_off["u_meander"], s_on["u_meander"])
    # Off: u_1 = σ_m (1 − a²)^½ η, so u_1 / σ_m has variance 1 − a²; on: 1.
    assert abs(float((s_off["u_meander"] / 0.25).var()) - (1.0 - A * A)) < 0.01
    assert abs(float((s_on["u_meander"] / 0.25).var()) - 1.0) < 0.15
    # The same η in both: on − off = a ξ σ_m, exactly the carried start.
    diff = (s_on["u_meander"] - s_off["u_meander"]) / (A * 0.25)
    assert abs(float(diff.var()) - 1.0) < 0.15


# ---------------------------------------------------------------------------
# The option (task MEANDERFIX): configuration, random stream, and the analytic
# displacement through the production run path.
# ---------------------------------------------------------------------------


def test_the_option_is_validated_passed_to_the_scheme_and_echoed() -> None:
    """``turbulence.meander.stationary_start`` defaults to false, is refused without
    the meander, reaches the scheme through `_scheme_kwargs`, and is echoed in the
    run metadata's configuration."""

    from pydantic import ValidationError

    from lpdm.config import MeanderConfig, RunConfig
    from lpdm.main import _config_metadata, _scheme_kwargs

    assert MeanderConfig().stationary_start is False
    with pytest.raises(ValidationError, match="needs turbulence.meander.enabled"):
        MeanderConfig(stationary_start=True)
    with pytest.raises(ValueError, match="needs meander_enabled"):
        HannaScheme(meander_stationary_start=True)
    base = RunConfig.from_yaml("configs/smoke_mhd_single_release.yaml").model_dump()
    for on in (False, True):
        d = base | {"turbulence": base["turbulence"] | {"meander": {"enabled": True}}}
        d["turbulence"]["meander"]["stationary_start"] = on
        cfg = RunConfig.model_validate(d)
        assert _scheme_kwargs(cfg)["meander_stationary_start"] is on
        meta = _config_metadata(cfg, T0, T0)
        assert meta["turbulence"]["meander"]["stationary_start"] is on


def test_the_start_stream_is_not_coupled_to_the_other_draws() -> None:
    """The stationary start's standard normals are uncorrelated with the turbulent
    start (u′, v′, w′ from the default generator), with the release-time draws of
    the same seed (release k uses a CPU generator seeded seed + k), with the next
    seed's start and between u and v; they come from `meander_start_normals` of
    (run seed, release index). Tolerance: |r| < 4/√n (n = 200,000, so 0.0089), for each of
    3 seeds × 9 pairs."""

    from lpdm.turbulence.hanna import meander_start_normals

    n = 200_000
    tol = 4.0 / math.sqrt(n)
    for seed in (0, 7, 42):
        scheme = HannaScheme(meander_enabled=True, meander_stationary_start=True)
        state = _init(scheme, n, seed=seed)
        xi = meander_start_normals(seed, 0, n)
        assert torch.equal(state["u_meander"], torch.from_numpy(xi[0]).float())
        assert torch.equal(state["v_meander"], torch.from_numpy(xi[1]).float())
        others = {k: state[k] for k in ("u_prime", "v_prime", "w_prime")}
        for k in (0, 1):
            gen = torch.Generator(device="cpu").manual_seed(seed + k)
            others[f"release {k} times"] = torch.empty(n).uniform_(0.0, 3600.0, generator=gen)
        others["next seed"] = torch.from_numpy(meander_start_normals(seed + 1, 0, n)[0])
        others["v_meander"] = state["v_meander"]
        for name, x in others.items():
            for m in ("u_meander", "v_meander"):
                if name == m:
                    continue
                r = float(torch.corrcoef(torch.stack([state[m], x.float()]))[0, 1])
                assert abs(r) < tol, (seed, m, name, r)


def _ou_displacement_variance(sigma: float, k: int, *, stationary: bool) -> float:
    """Var of X_k = Δt Σ_{i=1..k} u_i for the scheme's meander update
    u_i = a u_{i−1} + σ (1 − a²)^½ η_i from u_0 = σ ξ (stationary) or 0 (zero):
    Cov(u_i, u_j) = σ² a^|i−j| (1 − a^(2 min(i, j))) from zero, σ² a^|i−j| stationary."""

    i = np.arange(1, k + 1, dtype=np.float64)
    lag = np.abs(i[:, None] - i[None, :])
    cov = A**lag
    if not stationary:
        cov = cov * (1.0 - A ** (2.0 * np.minimum(i[:, None], i[None, :])))
    return DT_S**2 * sigma**2 * float(cov.sum())


K_STEPS = 90  # outer steps every particle of `paired_meander_displacements` takes


def uniform_cases() -> dict:
    """Horizontally uniform steady cases of the forward/backward harness."""

    from dataclasses import replace

    from test_reciprocity_meander import MND_LOW, MND_STABLE_LOW

    return {"stable_low": MND_STABLE_LOW, "unstable_uniform": replace(MND_LOW, h_amp=0.0)}


def paired_meander_displacements(
    case_name: str,
    out_dir,
    *,
    n: int,
    sigma: float,
    seed: int = 11,
    n_substeps: int = 4,
    device: str = "cpu",
) -> dict:
    """Per start and release: the variance of the meander displacement measured as
    the difference between a run with a prescribed uniform σ_m and the same seed's
    run with σ_m = 0, beside the discrete OU variance of each start.

    Runs `lpdm.main._run` in a horizontally uniform steady case (`uniform_cases`)
    with two releases of ``n`` particles and 20 s: one at the run's first node,
    one 600 s (10 steps) later, which waits inactive; each is followed for 90
    steps (decision 0036). Returns ``{start: {release: {...}}}`` with ``var`` (the
    variance pooled over x and y, m²), ``var_x``, ``var_y``, ``n``, ``expected``
    and ``other`` (the OU variance of this start and of the other one), ``corr_y``
    (correlation of the meander's y displacement with the σ_m = 0 run's), and
    ``alt_q99`` (99th percentile of the height difference, m)."""

    from dataclasses import replace
    from datetime import timedelta
    from pathlib import Path

    import pandas as pd
    from test_reciprocity_hx import hx_windows
    from test_reciprocity_meander import prescribed_meander, with_meander_start
    from test_reciprocity_pulse import WindowReader, pulse_config

    from lpdm.main import _run

    case = replace(uniform_cases()[case_name], receptor_t=(3 * 3600.0, 3 * 3600.0 + 20.0))
    m_per_deg_lon = M_PER_DEG_LON * math.cos(math.radians(case.receptor_lat))

    def run(sigma_m: float, start: str) -> pd.DataFrame:
        out = Path(out_dir) / f"{case_name}_{start}_{sigma_m}"
        cfg = pulse_config(
            case, str(out), n_particles=n, n_members=2, seed=seed, n_substeps=n_substeps,
            device=device,
        )  # fmt: skip
        d = cfg.model_dump()
        d["release"]["samples"][1]["start_time"] -= timedelta(seconds=600)
        cfg = with_meander_start(type(cfg).model_validate(d), start)
        with prescribed_meander(sigma_m):
            meta = _run(cfg, reader=WindowReader(hx_windows(case)))
        assert meta["runtime"]["status"] == "completed"
        return pd.read_parquet(out / "endpoint_particles.parquet")

    still = run(0.0, "zero")
    result: dict = {}
    for start in ("stationary", "zero"):
        moved = run(sigma, start)
        assert np.array_equal(moved["release_idx"], still["release_idx"])
        dx = (moved["lon"] - still["lon"]).to_numpy(np.float64) * m_per_deg_lon
        dy = (moved["lat"] - still["lat"]).to_numpy(np.float64) * M_PER_DEG_LAT
        dz = np.abs((moved["alt"] - still["alt"]).to_numpy(np.float64))
        still_dy = (still["lat"].to_numpy(np.float64) - case.receptor_lat) * M_PER_DEG_LAT
        result[start] = {}
        for r in (0, 1):
            sel = moved["release_idx"].to_numpy() == r
            result[start][r] = {
                "n": int(sel.sum()),
                "var_x": float(dx[sel].var()),
                "var_y": float(dy[sel].var()),
                "var": 0.5 * float(dx[sel].var() + dy[sel].var()),
                "expected": _ou_displacement_variance(
                    sigma, K_STEPS, stationary=start == "stationary"
                ),
                "other": _ou_displacement_variance(
                    sigma, K_STEPS, stationary=start != "stationary"
                ),
                "corr_y": float(np.corrcoef(dy[sel], still_dy[sel])[0, 1]),
                "alt_q99": float(np.quantile(dz[sel], 0.99)),
            }
    return result


@pytest.mark.parametrize("case_name", ["stable_low", "unstable_uniform"])
def test_run_meander_displacement_is_the_analytic_ou_one(tmp_path, case_name: str) -> None:
    """Through the production run path (`lpdm.main._run`, the full sub-step loop and
    the release at the nearest step boundary of decision 0036) in horizontally
    uniform steady met with a prescribed uniform σ_m: nothing else a particle does
    depends on x or y, and the meander noise is drawn whether σ_m is 0 or not, so a
    run with σ_m and the same seed's run with σ_m = 0 differ per particle by exactly
    the meander displacement (`paired_meander_displacements`). Its variance after
    the 90 steps every particle takes must be the discrete OU one: from N(0, σ_m²)
    with the option, from rest without, for a release at the first node and one
    that waits 10 steps. Tolerance (stated before running): 4 standard errors of a
    variance pooled over the two axes, 4/√n; the other start's formula is 22% away."""

    res = paired_meander_displacements(case_name, tmp_path, n=20_000, sigma=0.3)
    for start, by_rel in res.items():
        for r, m in by_rel.items():
            tol = 4.0 / math.sqrt(m["n"])
            assert abs(m["var"] / m["expected"] - 1.0) < tol, (start, r, m)
            assert abs(m["var"] / m["other"] - 1.0) > 0.15, (start, r, m)
            # The meander displacement is independent of the rest of the motion, and
            # moves nothing vertically (heights the same but for rounding).
            assert abs(m["corr_y"]) < tol, (start, r, m)
            assert m["alt_q99"] < 1.0, (start, r, m)


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_the_option_starts_the_meander_in_forward_mode_too(static: bool) -> None:
    """The scheme's forward mode (used by the reciprocity tests) uses the same
    state: with the option the first step's meander velocity is N(0, σ_m²) and the
    displacement is +u_m Δt. Tolerances as in the backward test (4 bands of about
    10,000 particles: 5 s.e. of the mean and the variance)."""

    n = 40_000
    scheme, met = _scheme(static=static, stationary=True)
    scheme._forward_in_time = True
    p0 = _particles(n)
    state = _init(scheme, n)
    p1, state = _step(scheme, met, p0.clone(), state, torch.ones(n, dtype=torch.bool))
    lon0 = p0[:, 0]
    _check_standard_normal_by_band(state["u_meander"] / _sigma_u(lon0), lon0, "u forward")
    _check_standard_normal_by_band(state["v_meander"] / _sigma_v(lon0), lon0, "v forward")
    dx = (p1[:, 0] - p0[:, 0]).double() * M_PER_DEG_LON
    np.testing.assert_allclose(dx, state["u_meander"].double() * DT_S, atol=0.15)


def test_the_start_reads_sigma_m_where_the_update_does_after_advection() -> None:
    """Static path (advection folded into the step): with a 50 m/s wind the step
    moves a particle 3 km (0.027°) before the turbulence, and σ_m is made to vary
    steeply along it (0.05 + 3 (lon + 2) m/s, so 0.20–0.50 m/s where the particles
    start and about 0.08 m/s less after the advection). The start must use the σ_m
    the meander update uses, at the advected position: u_m/σ_m(advected) is N(0, 1)
    in each band, and u_m/σ_m(start position) is not (σ_m falls westward, so its
    variance is (σ_m(advected)/σ_m(start))², 0.4–0.7 by band). Tolerances as in the
    other band tests. (As first written this test expected the second variance
    above 1, the sign of the gradient taken the wrong way round; corrected after
    its first run, the N(0, 1) check unchanged.)"""

    n = 40_000
    met = _window_with(T0, u=50.0, v=0.0, w=0.0)
    scheme, _ = _scheme(static=True, stationary=True)
    lon = torch.as_tensor(np.asarray(met.metadata.lon), dtype=torch.float32)
    shape = met.hour_start.shape[1:]

    def steep(x: torch.Tensor) -> torch.Tensor:
        return 0.05 + 3.0 * (x + 2.0)

    fields = torch.stack([steep(lon).view(1, 1, -1).expand(shape)] * 2).contiguous()
    scheme._meander_sigma_fields = lambda met_window, device, dtype, frame=DEGREES: (
        fields,
        HannaScheme._grid_bounds(met_window, frame),
    )
    gen = torch.Generator().manual_seed(4)
    p0 = torch.zeros(n, 4, dtype=torch.float32)
    p0[:, 0] = -1.95 + 0.1 * torch.rand(n, generator=gen)
    p0[:, 2] = 500.0
    p0[:, 3] = 1.0 / n
    state = _init(scheme, n)
    p1, state = _step(scheme, met, p0.clone(), state, torch.ones(n, dtype=torch.bool))
    # Undo the meander's own displacement (backward: −u_m Δt) to get the advected position.
    lon_adv = p1[:, 0].double() + state["u_meander"].double() * DT_S / M_PER_DEG_LON
    assert float((lon_adv - p0[:, 0]).mean()) < -0.02  # moved west by about 0.027°
    band = ((p0[:, 0] + 1.95) / 0.1 * 4).floor().clamp(0, 3).long()
    at_adv = state["u_meander"].double() / steep(lon_adv)
    at_start = state["u_meander"].double() / steep(p0[:, 0].double())
    for b in range(4):
        xb = at_adv[band == b]
        assert abs(float(xb.mean())) < 0.05 and abs(float(xb.var()) - 1.0) < 0.07, (b, xb.var())
        assert float(at_start[band == b].var()) < 0.8, (b, float(at_start[band == b].var()))


# --- The start's stream is the release's own (review of PR #106, S1 and S2) ---


def _hanna_run_config(tmp_path, name: str, *, stationary: bool, release: dict | None = None,
                      max_per_batch: int | None = None):  # fmt: skip
    """A short synthetic Hanna run with the meander on (σ_m prescribed by the caller)."""

    from test_main_runtime import _make_run_config

    cfg = _make_run_config(
        output_uri=str(tmp_path / name),
        turbulence_scheme="hanna_1982",
        start_time=datetime(2024, 1, 1, 12, 40, tzinfo=UTC),
        release_duration_seconds=60,
        simulation_length_seconds=1800,
        n_time_bins=1,
        n_particles=256,
    )
    d = cfg.model_dump()
    d["turbulence"]["meander"] = d["turbulence"]["meander"] | {
        "enabled": True,
        "stationary_start": stationary,
    }
    if release is not None:
        d["release"] = release
    if max_per_batch is not None:
        d["batch"] = d["batch"] | {"max_releases_per_batch": max_per_batch}
    return type(cfg).model_validate(d)


def _run_hanna(cfg, scheme=None) -> dict:
    from test_main_runtime import _make_hanna_reader
    from test_reciprocity_meander import prescribed_meander

    from lpdm.main import _run

    # A uniform wind has σ_m = 0 (no wind variance over the stencil): prescribe it.
    with prescribed_meander(0.3):
        return _run(
            cfg, reader=_make_hanna_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.0)), scheme=scheme
        )


@pytest.mark.parametrize("stationary", [False, True], ids=["off", "on"])
def test_a_scheme_reused_for_a_second_run_gives_what_a_fresh_one_gives(
    tmp_path, stationary: bool
) -> None:
    """`_run(scheme=...)` with one scheme twice and the same seed: both runs equal a
    fresh scheme's run, particle by particle (the reviewer's case: keyed by a batch
    counter on the scheme, the second run drew other starts)."""

    import pandas as pd

    def endpoints(name, scheme):
        cfg = _hanna_run_config(tmp_path, name, stationary=stationary)
        _run_hanna(cfg, scheme)
        return pd.read_parquet(tmp_path / name / "endpoint_particles.parquet")[
            ["lon", "lat", "alt"]
        ].to_numpy()

    kw = {"meander_enabled": True, "meander_stationary_start": stationary}
    fresh = endpoints("fresh", HannaScheme(**kw))
    scheme = HannaScheme(**kw)
    np.testing.assert_array_equal(endpoints("first", scheme), fresh)
    np.testing.assert_array_equal(endpoints("second", scheme), fresh)
    # The meander moved the particles (σ_m 0.3 m/s over 30 min: about 0.5 km).
    assert float(fresh[:, 1].std()) > 1e-3


def _starts_by_release(tmp_path, name, release, max_per_batch) -> dict[int, np.ndarray]:
    """Each release's stored start ξ (u, v), as `_run` initialises its batches."""

    starts: dict[int, np.ndarray] = {}
    init = HannaScheme.initialize_state

    def recording(self, n_particles, *, device, dtype, release_idx=None):
        state = init(self, n_particles, device=device, dtype=dtype, release_idx=release_idx)
        assert release_idx is not None, "the runtime passes the release indices"
        rel = release_idx.cpu().numpy()
        xi = torch.stack([state["u_meander"], state["v_meander"]]).cpu().numpy()
        for r in np.unique(rel):
            starts[int(r)] = xi[:, rel == r]
        return state

    cfg = _hanna_run_config(
        tmp_path, name, stationary=True, release=release, max_per_batch=max_per_batch
    )
    HannaScheme.initialize_state = recording
    try:
        _run_hanna(cfg)
    finally:
        HannaScheme.initialize_state = init
    return starts


SAMPLES_RELEASE = {
    "kind": "samples",
    "n_particles_per_release": 200,
    "seed": 42,
    "samples": [
        {
            "name": f"s{i}",
            "lon": 0.0,
            "lat": 0.0,
            "start_time": datetime(2024, 1, 1, 12, 40 - 10 * (2 - i), tzinfo=UTC),
            "duration_seconds": 60,
            "alt_min_agl_m": 100.0,
            "alt_max_agl_m": 400.0,
        }
        for i in range(3)
    ],
}


def test_a_releases_start_does_not_depend_on_its_batch(tmp_path) -> None:
    """Three `samples` releases 10 min apart, run in one batch (the first two start
    late in it) and one per batch: each release's stored ξ are identical, and they
    are `meander_start_normals` of (run seed, release index, its particle count)."""

    from lpdm.turbulence.hanna import meander_start_normals

    together = _starts_by_release(tmp_path, "together", SAMPLES_RELEASE, 3)
    apart = _starts_by_release(tmp_path, "apart", SAMPLES_RELEASE, 1)
    assert sorted(together) == sorted(apart) == [0, 1, 2]
    for r in range(3):
        np.testing.assert_array_equal(together[r], apart[r])
        expected = meander_start_normals(42, r, 200).astype(np.float32)
        np.testing.assert_array_equal(together[r], expected)
    assert not np.array_equal(together[0], together[1])


def test_the_start_of_a_release_alone_and_among_others_is_the_same() -> None:
    """`initialize_state` with release indices: a release's ξ do not depend on its
    companions, its place in the batch or the batch size."""

    scheme = HannaScheme(meander_enabled=True, meander_stationary_start=True)
    torch.manual_seed(5)

    def xi(rel: list[int]) -> np.ndarray:
        idx = torch.as_tensor(rel, dtype=torch.int64)
        s = scheme.initialize_state(len(rel), device="cpu", dtype=torch.float64, release_idx=idx)
        return torch.stack([s["u_meander"], s["v_meander"]]).numpy()

    alone = xi([7] * 300)
    among = xi([3] * 100 + [7] * 300 + [9] * 50)
    np.testing.assert_array_equal(among[:, 100:400], alone)
    np.testing.assert_array_equal(xi([7] * 300), alone)  # and again: nothing kept on the scheme
    assert not np.array_equal(among[:, :100], alone[:, :100])
