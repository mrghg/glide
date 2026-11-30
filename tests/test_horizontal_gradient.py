"""Vertical-gradient correction for the horizontal turbulent velocities (decision 0035).

For Gaussian u′ independent of w′, Thomson's (1987) well-mixed condition adds
u′w′·∂ln σ_u/∂z to du′/dt (and likewise for v′). Along a displacement dz = w′dt it
integrates exactly to u′ → u′·σ_u(z_new)/σ_u(z_old), in either time direction.
GLIDE applies that rescale after every sub-step's displacement; before 0035 u′
and v′ carried their value into heights with a different σ, and near a stable
top u′²/σ_u² drifted to about 2 within an hour (decision 0032, ROT review).

The private switch ``HannaScheme._no_horizontal_gradient_correction`` restores
the old behaviour for A/B tests.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

import lpdm.turbulence.hanna as H
from lpdm.gpu_engine import GPUEngine
from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata
from lpdm.turbulence import HannaScheme

STABLE = (400.0, 0.3, -20.0)  # h (m), u* (m/s), sensible heat flux (W m-2)
# Neutral σ_u ∝ exp(−3fz/u*) and σ_v ∝ exp(−2fz/u*) (Hanna 1982): at 55° N, u* = 0.3 m/s,
# h = 800 m they fall to 0.38 and 0.53 of their surface values at h; at the equator
# they are flat.
NEUTRAL = (800.0, 0.3, 0.0)
LAT0 = 55.0
WIND = (3.0, 4.0)  # along-wind (0.6, 0.8): the wind frame is not the grid's
N_COLUMN = 20_000
STEPS = 60  # 1 h of 60 s steps


def _met(regime, *, wind=WIND, half_deg: float = 2.0, n: int = 5) -> HourlyMetTensors:
    """Horizontally uniform meteorology centred on ``LAT0``: the regime's h, u*,
    sensible heat flux; T 280 K and a uniform wind at every level."""

    blh, ustar, shf = regime
    n_lev = 11
    shape = (n_lev, n, n)
    level = np.linspace(0.0, 4000.0, n_lev)

    def field(x: float) -> torch.Tensor:
        return torch.full(shape, float(x), dtype=torch.float32)

    ch = {
        "u": field(wind[0]),
        "v": field(wind[1]),
        "w": field(0.0),
        "blh": field(blh),
        "sp": field(101325.0),
        "t": field(280.0),
        "ustar": field(ustar),
        "shf": field(shf),
    }
    start = torch.stack(list(ch.values()))
    t0 = datetime(2024, 1, 1, 0, tzinfo=UTC)
    md = MetFieldMetadata(
        lon=np.linspace(-half_deg, half_deg, n),
        lat=np.linspace(LAT0 - half_deg, LAT0 + half_deg, n),
        level=level,
        pressure_level_hpa=np.linspace(1000.0, 600.0, n_lev),
        time_start=t0,
        time_end=t0 + timedelta(hours=1),
        variable_units=dict.fromkeys(ch, "1"),
    )
    height = torch.as_tensor(level, dtype=torch.float32).view(n_lev, 1, 1).expand(shape)
    return HourlyMetTensors(
        hour_start=start,
        hour_end=start.clone(),
        metadata=md,
        channel_names=tuple(ch),
        height_agl_m=height.contiguous(),
    )


def _equilibrium_start(scheme: HannaScheme, regime, n: int, *, frame: str, seed: int = 3):
    """Particles in [10 m, 0.95 h] (lon 0, lat ``LAT0``) with u′, v′, w′ drawn from
    the Eulerian distribution at their height and ``sigma_last`` set to match (so
    the first step's carry is the identity). u′, v′ are returned east/north (the
    carried state); in the wind frame they are drawn along/cross and rotated."""

    blh, ustar, shf = regime
    z0 = torch.linspace(10.0, 0.95 * blh, n)
    one = torch.ones(n)
    obukhov = H.obukhov_length(ustar * one, shf * one, 280.0 * one, 101325.0 * one)
    su, sv, sw, *_ = H.in_bl_sigma_TL(
        z0, blh * one, ustar * one, 0 * one, blh / obukhov, LAT0 * one
    )
    sig0 = torch.stack([su, sv, sw], dim=1).clamp(min=H.SIGMA_MIN_M_S)
    gen = torch.Generator().manual_seed(seed)
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    state["sigma_last"] = sig0
    for i, key in enumerate(("u_prime", "v_prime", "w_prime")):
        state[key] = sig0[:, i] * torch.randn(n, generator=gen)
    if frame == "wind":
        state["u_prime"], state["v_prime"] = HannaScheme._wind_to_grid(
            state["u_prime"], state["v_prime"], _axes(n)
        )
    p = torch.zeros(n, 4, dtype=torch.float32)
    p[:, 1] = LAT0
    p[:, 2] = z0
    p[:, 3] = 1.0
    return p, state


def _axes(n: int) -> torch.Tensor:
    speed = math.hypot(*WIND)
    return torch.tensor([[WIND[0] / speed], [WIND[1] / speed]]).expand(2, n)


def _run(scheme, met, p, state, *, steps, seed=7, record=None, static=False):
    engine = GPUEngine(device="cpu")
    torch.manual_seed(seed)
    active = torch.ones(p.shape[0], dtype=torch.bool)
    for k in range(steps):
        p, state = scheme.step(p, state, met, 0.5, 60.0, active, engine)
        if record is not None:
            record(k, p, state)
    return p, state


# Bands of z/h for the normalised variance; the last is the free troposphere.
BANDS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 10.0))
MIN_BAND = 1_000  # particles in a band for it to be checked


def _normalised_variances(p, state, frame: str, blh: float):
    """Per band: (particles, ⟨u′²/σ_u²⟩, ⟨v′²/σ_v²⟩), with u′, v′ along/cross in
    the wind frame and σ at the particle (``sigma_last``: σ at the end position)."""

    sig = state["sigma_last"]
    u, v = state["u_prime"], state["v_prime"]
    if frame == "wind":
        u, v = HannaScheme._grid_to_wind(u, v, _axes(u.shape[0]))
    nu = (u / sig[:, 0]).pow(2)
    nv = (v / sig[:, 1]).pow(2)
    z = p[:, 2]
    rows = []
    for lo, hi in BANDS:
        m = (z >= lo * blh) & (z < hi * blh)
        k = int(m.sum())
        rows.append((k, float(nu[m].mean()) if k else math.nan, float(nv[m].mean()) if k else 0))
    rows.append((z.numel(), float(nu.mean()), float(nv.mean())))
    return rows


def _column(
    regime, *, frame: str, legacy: bool, n: int = N_COLUMN, steps: int = STEPS, seeds=(3, 7)
):
    """1 h in the column; the normalised variances at every step's end. ``seeds``:
    the start velocities' and the run's."""

    scheme = HannaScheme(horizontal_frame=frame, static_substeps=False)
    scheme._no_horizontal_gradient_correction = legacy
    p, state = _equilibrium_start(scheme, regime, n, frame=frame, seed=seeds[0])
    history = []
    _run(
        scheme,
        _met(regime),
        p,
        state,
        steps=steps,
        seed=seeds[1],
        record=lambda k, p, st: history.append(_normalised_variances(p, st, frame, regime[0])),
    )
    return history


def _worst_z(history) -> tuple[float, tuple]:
    """Largest |⟨u′²/σ²⟩ − 1| / SE over steps, bands and both components, with
    SE = √(2/k) the standard error of the mean of a χ²₁ variable over k particles."""

    worst = (0.0, ())
    for step, rows in enumerate(history):
        for band, (k, nu, nv) in enumerate(rows):
            if k < MIN_BAND:
                continue
            se = math.sqrt(2.0 / k)
            for comp, val in (("u", nu), ("v", nv)):
                zscore = abs(val - 1.0) / se
                if zscore > worst[0]:
                    worst = (zscore, (step, band, comp, k, val))
    return worst


@pytest.mark.parametrize("frame", ["grid", "wind"])
@pytest.mark.parametrize("regime", [STABLE, NEUTRAL], ids=["stable", "neutral"])
def test_normalised_horizontal_variance_stays_one_in_a_sheared_sigma_column(
    regime, frame: str
) -> None:
    """Particles start in equilibrium in [10 m, 0.95 h] of a horizontally uniform
    column whose σ_u, σ_v vary with height (stable: 2u*(1 − z/h) and 1.3u*(1 − z/h);
    neutral at 55° N: ∝ exp(−3fz/u*) and exp(−2fz/u*)) and run 1 h with the top open. With the
    correction, ⟨u′²/σ_u²⟩ and ⟨v′²/σ_v²⟩ at every step's end, over all particles and
    in each z/h band with ≥ 1,000 particles (the free troposphere included), stay at
    1 within 6 standard errors. In the wind frame the components are along/cross.
    Calibration (``scripts/validation/hturb/column_seeds.py``, 8 seeds per regime,
    grid frame): the worst of the ~600 correlated checks per run was 3.0–4.2 SE
    (stable) and 3.0–4.2 SE (neutral); the uncorrected code reaches 66 SE (stable).

    Derived: the rescale maps N(0, σ(z_old)²) onto N(0, σ(z_new)²) for any
    displacement, the OU update at fixed z preserves it, and in a horizontally
    uniform column nothing else changes σ, so u′/σ_u stays N(0, 1) exactly (up to
    the 4σ clip, a 6e-5 tail)."""

    worst, where = _worst_z(_column(regime, frame=frame, legacy=False))
    assert worst < 6.0, where


def test_the_uncorrected_velocities_fail_the_column_test() -> None:
    """The A/B switch (the behaviour before decision 0035) fails the test above in
    the stable column: measured ⟨u′²/σ_u²⟩ 2.28 and ⟨v′²/σ_v²⟩ 1.98 in the top
    quarter of the boundary layer after 1 h (``scripts/validation/hturb/probe_column.py``).
    The neutral column's gradient is too weak against T_Lu (a few minutes) to show
    a drift there (measured within noise)."""

    history = _column(STABLE, frame="grid", legacy=True)
    worst, where = _worst_z(history)
    assert worst > 20.0, where
    k, nu, nv = history[-1][3]  # 0.75 h … h at the end
    assert nu > 1.8 and nv > 1.5, (k, nu, nv)


@pytest.mark.parametrize("frame", ["grid", "wind"])
def test_vertical_motion_does_not_depend_on_the_correction(
    frame: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """u′ and v′ do not enter the vertical update, the interface draw or the ground
    reflection; they reach z only through the horizontal position at which the
    next step samples the meteorology. With the horizontal turbulent displacement
    switched off, the heights and w′ are therefore bit-identical with and without
    the correction while u′, v′ differ: the well-mixed gates on z (near-surface,
    boundary-layer top), which run in horizontally uniform columns, cannot see it.
    (With the displacement on, a horizontally uniform field sampled at another x, y
    differs by rounding only.)"""

    from lpdm.gpu_engine import GPUEngine as Engine

    monkeypatch.setattr(Engine, "apply_horizontal_turbulence", lambda self, xyz, *a, **k: xyz)
    out = {}
    for legacy in (False, True):
        scheme = HannaScheme(horizontal_frame=frame, static_substeps=False)
        scheme._no_horizontal_gradient_correction = legacy
        p, state = _equilibrium_start(scheme, STABLE, 4096, frame=frame)
        p[:, 2] = torch.linspace(5.0, 600.0, 4096)  # some start above h
        out[legacy] = _run(scheme, _met(STABLE), p, state, steps=5)
    (p_new, s_new), (p_old, s_old) = out[False], out[True]
    assert torch.equal(p_new, p_old)
    assert torch.equal(s_new["w_prime"], s_old["w_prime"])
    assert not torch.equal(s_new["u_prime"], s_old["u_prime"])
    assert not torch.equal(s_new["v_prime"], s_old["v_prime"])


@pytest.mark.parametrize("frame", ["grid", "wind"])
@pytest.mark.parametrize("legacy", [False, True], ids=["corrected", "uncorrected"])
def test_rescale_telescopes_over_a_step_and_does_not_double_count_at_h(
    legacy: bool, frame: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the OU update replaced by the identity (no relaxation, no noise, no
    drift: particles fly ballistically with their start velocities), one step's
    rescales must telescope: u′_end/u′_start = σ_u(z_end)/σ_u(z_start) for every
    particle, and v′ likewise, including those that crossed h (transmitted or
    reflected) or hit the ground. A second scaling at h by the interface rule's
    σ_B(h)/σ_A(h) would break the identity for the transmitted particles. Without
    the correction u′, v′ change only on transmission through h."""

    from lpdm.gpu_engine import GPUEngine as Engine

    monkeypatch.setattr(Engine, "update_langevin_velocity", lambda self, w, **_: w)
    n = 4096
    scheme = HannaScheme(horizontal_frame=frame, static_substeps=False)
    scheme._no_horizontal_gradient_correction = legacy
    p, state = _equilibrium_start(scheme, NEUTRAL, n, frame=frame)
    p[:, 2] = torch.linspace(700.0, 900.0, n)  # straddling h = 800 m
    state["sigma_last"].zero_()  # no carry: u′ enters the sub-steps as given
    # Fast vertical motion (clipped to 4σ_w), so many particles cross h in the step.
    state["w_prime"] = torch.where(torch.arange(n) % 2 == 0, 1.5, -1.5)
    # Below the σ floor, so the 4σ clip never binds (on either side of h).
    gen = torch.Generator().manual_seed(5)
    state["u_prime"] = 1e-4 * torch.randn(n, generator=gen).clamp(-3.0, 3.0)
    state["v_prime"] = 1e-4 * torch.randn(n, generator=gen).clamp(-3.0, 3.0)
    u0, v0 = (
        c.clone()  # the step writes the state in place
        for c in HannaScheme._grid_to_wind(
            state["u_prime"], state["v_prime"], _wind_or_none(frame, n)
        )
    )

    seen = {}
    original = HannaScheme._vertical_coefficients

    def spy(self, z, *a, **kw):
        out = original(self, z, *a, **kw)
        seen.setdefault("start", (out[0].clone(), out[1].clone()))
        return out

    monkeypatch.setattr(HannaScheme, "_vertical_coefficients", spy)
    z_start = p[:, 2].clone()
    p, state = _run(scheme, _met(NEUTRAL), p, state, steps=1)
    u1, v1 = HannaScheme._grid_to_wind(state["u_prime"], state["v_prime"], _wind_or_none(frame, n))
    su0, sv0 = seen["start"]
    su1, sv1 = state["sigma_last"][:, 0], state["sigma_last"][:, 1]
    crossed = (z_start > NEUTRAL[0]) != (p[:, 2] > NEUTRAL[0])
    assert int(crossed.sum()) > 100  # the test exercises the interface
    if legacy:
        stay = (z_start > NEUTRAL[0]) == (p[:, 2] > NEUTRAL[0])
        torch.testing.assert_close(u1[stay], u0[stay], rtol=1e-5, atol=1e-7)
        assert not torch.allclose(u1[crossed], u0[crossed] * su1[crossed] / su0[crossed])
    else:
        torch.testing.assert_close(u1, u0 * su1 / su0, rtol=1e-4, atol=1e-7)
        torch.testing.assert_close(v1, v0 * sv1 / sv0, rtol=1e-4, atol=1e-7)


def _wind_or_none(frame: str, n: int) -> torch.Tensor | None:
    return _axes(n) if frame == "wind" else None


@pytest.mark.parametrize("frame", ["grid", "wind"])
@pytest.mark.parametrize("legacy", [False, True], ids=["corrected", "uncorrected"])
def test_static_and_dynamic_paths_bit_identical_with_a_sigma_gradient(
    legacy: bool, frame: str
) -> None:
    """With every particle active and no mean wind (the static path's folded
    advection is then the identity; the wind frame falls back to the grid axes),
    the static (CUDA-graph) and dynamic paths give bit-identical particles, u′, v′,
    w′ and ``sigma_last`` over several steps of the stable column, particles above
    and below h, with and without the correction. The wind frame with a real wind
    is covered by ``tests/test_horizontal_frame.py``
    (``test_static_and_dynamic_paths_agree_in_the_wind_frame``)."""

    met = _met(STABLE, wind=(0.0, 0.0))
    out = []
    for static in (False, True):
        scheme = HannaScheme(horizontal_frame=frame, static_substeps=static)
        scheme._no_horizontal_gradient_correction = legacy
        p, state = _equilibrium_start(scheme, STABLE, 2048, frame="grid")
        p[:, 2] = torch.linspace(5.0, 600.0, 2048)
        out.append(_run(scheme, met, p, state, steps=4, seed=11))
    (p_d, s_d), (p_s, s_s) = out
    assert torch.equal(p_d, p_s)
    for key in ("u_prime", "v_prime", "w_prime", "sigma_last"):
        assert torch.equal(s_d[key], s_s[key]), key
