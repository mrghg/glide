"""Random starting velocities for released particles (decision 0037).

A released particle's u′, v′, w′ are drawn from the local Eulerian distribution,
N(0, σ²) with σ at the particle when it first moves, through the step's own σ
carry (`HannaScheme.initialize_state`, `_carry_velocities`). Over one very short
step the velocities barely relax, so after it u′/σ_u, v′/σ_v and w′/σ_w (σ at the
end position, ``sigma_last``) must be N(0, 1) in every height band; with the old
zero start (`_zero_start`, the planted fault) their variance is near 0.
"""

from __future__ import annotations

import pytest
import torch
from test_near_surface_well_mixed import REGIMES, _met

from lpdm.gpu_engine import GPUEngine
from lpdm.turbulence import HannaScheme

N = 40_000
DT_S = 0.6  # 32 sub-steps of 0.019 s: far below every T_L, so w′ barely relaxes


def _released(regime: str, *, zero_start: bool, static: bool, frame: str = "wind", seed: int = 7):
    blh, ustar, shf = REGIMES[regime]
    scheme = HannaScheme(meander_enabled=False, static_substeps=static, horizontal_frame=frame)
    scheme._zero_start = zero_start
    engine = GPUEngine(device="cpu")
    met = _met(blh, ustar, shf)
    gen = torch.Generator().manual_seed(seed + 1000)  # not the draws' stream
    particles = torch.zeros(N, 4, dtype=torch.float32)
    particles[:, 1] = 45.0
    particles[:, 2] = 5.0 + torch.rand(N, generator=gen) * (0.9 * blh - 5.0)
    particles[:, 3] = 1.0 / N
    torch.manual_seed(seed)
    state = scheme.initialize_state(N, device=torch.device("cpu"), dtype=torch.float32)
    active = torch.ones(N, dtype=torch.bool)
    particles, state = scheme.step(
        particles, state, met, t_alpha=0.5, dt_seconds=DT_S, active_mask=active, engine=engine
    )
    return particles, state, blh


def _normalised_by_band(particles, state, blh, n_bands: int = 5):
    sig = state["sigma_last"]
    norm = torch.stack(
        [state["u_prime"] / sig[:, 0], state["v_prime"] / sig[:, 1], state["w_prime"] / sig[:, 2]],
        dim=1,
    )
    band = (particles[:, 2] / (0.9 * blh) * n_bands).floor().clamp(0, n_bands - 1).long()
    return [norm[band == b] for b in range(n_bands)]


@pytest.mark.parametrize("regime", ["stable", "convective"])
@pytest.mark.parametrize("frame", ["wind", "grid"])
def test_released_velocities_are_the_local_eulerian_distribution(regime: str, frame: str) -> None:
    """u′/σ_u, v′/σ_v, w′/σ_w of just-released particles: mean 0 and variance 1 in
    each of five height bands (about 8,000 particles each: the sampling s.d. of
    the variance is about 0.016, of the mean about 0.011)."""

    particles, state, blh = _released(regime, zero_start=False, static=False, frame=frame)
    for b, x in enumerate(_normalised_by_band(particles, state, blh)):
        assert x.shape[0] > 5_000
        mean, var = x.mean(dim=0), x.var(dim=0)
        assert mean.abs().max() < 0.06, (regime, b, mean)
        assert (var - 1.0).abs().max() < 0.08, (regime, b, var)


@pytest.mark.parametrize("regime", ["stable", "convective"])
def test_a_zero_start_fails_the_check(regime: str) -> None:
    """The planted fault: particles released at u′ = v′ = w′ = 0 (before decision
    0037) have almost no turbulent velocity after a short step."""

    particles, state, blh = _released(regime, zero_start=True, static=False)
    for x in _normalised_by_band(particles, state, blh):
        assert x.var(dim=0).max() < 0.5


def test_random_start_static_and_dynamic_paths_agree() -> None:
    """The draws happen in `initialize_state`, outside the step, so the static
    (mask-gated, full-buffer) and dynamic paths start from the same velocities and,
    with every particle active, give the same step."""

    p_dyn, s_dyn, _ = _released("convective", zero_start=False, static=False)
    p_sta, s_sta, _ = _released("convective", zero_start=False, static=True)
    torch.testing.assert_close(p_sta, p_dyn, rtol=0, atol=1e-5)
    for key in ("u_prime", "v_prime", "w_prime", "sigma_last"):
        torch.testing.assert_close(s_sta[key], s_dyn[key], rtol=1e-6, atol=1e-6)


def test_a_late_release_keeps_its_draw_until_it_moves() -> None:
    """A particle inactive in the first step keeps its standard-normal draw and
    ``sigma_last`` = 1, on the static path too, and is N(0, σ²) once released."""

    blh, ustar, shf = REGIMES["neutral"]
    scheme = HannaScheme(meander_enabled=False, static_substeps=True)
    engine = GPUEngine(device="cpu")
    met = _met(blh, ustar, shf)
    particles = torch.zeros(N, 4, dtype=torch.float32)
    particles[:, 1] = 45.0
    particles[:, 2] = torch.linspace(5.0, 0.9 * blh, N)
    particles[:, 3] = 1.0 / N
    torch.manual_seed(3)
    state = scheme.initialize_state(N, device=torch.device("cpu"), dtype=torch.float32)
    xi = state["w_prime"].clone()
    late = torch.arange(N) % 2 == 1
    particles, state = scheme.step(
        particles, state, met, t_alpha=0.5, dt_seconds=DT_S, active_mask=~late, engine=engine
    )
    assert torch.equal(state["w_prime"][late], xi[late])
    assert torch.equal(state["sigma_last"][late], torch.ones_like(state["sigma_last"][late]))
    particles, state = scheme.step(
        particles,
        state,
        met,
        t_alpha=0.5,
        dt_seconds=DT_S,
        active_mask=torch.ones(N, dtype=torch.bool),
        engine=engine,
    )
    w_norm = state["w_prime"][late] / state["sigma_last"][late, 2]
    assert abs(float(w_norm.var()) - 1.0) < 0.05
