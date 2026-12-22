"""The option ``convection.emanuel.cloud_level_assignment`` (task CLOUDHT).

``first_above`` (the default) builds the mass-flux matrix from whole cells: cells below the
first level above the LCL entrain, and the index-linear detrainment runs over the levels
i_lcl..i_lnb. ``interpolated`` puts the base and top at fractional level indices (the LCL
from its pressure, the top at the first zero of the interpolated buoyancy) and lets the
cells either side entrain and detrain the part of them below the base or inside the cloud.

What is tested, each with an assertion that a wrong design would fail:
- configuration (default off, validated, passed to the scheme, recorded);
- the fractional geometry against a quadrature reference;
- mass conservation (non-divergence) and row sums for random columns, both directions,
  every application, with ``mass_consistent_layers`` on and off;
- a well-mixed ensemble stays well mixed (exact, through the scheme's own matrices, host
  rule and placement), synthetic and real columns;
- continuity as the LCL crosses a level, end to end through ``column_state``, and as the
  buoyancy crossing moves past a level: the new rule passes; the present rule is shown to
  jump (a positive assertion of the defect, not an expected failure);
- convergence toward the present rule as the grid is refined;
- the updraft's sources and destinations lie in the cells that overlap the sub-cloud
  layer and the cloud.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from lpdm.config import EmanuelConvectionConfig
from lpdm.convection.emanuel import (
    FRACTIONAL_MIN_DEPTH,
    GRAVITY_M_S2,
    R_DRY_AIR_J_KG_K,
    EmanuelReducedConvection,
    _cell_masses_per_area,
    _cell_overlap_fraction,
    _layer_masses_per_area,
    backward_transition_matrices,
    backward_transition_matrices_exponential,
    compute_mass_flux_matrices,
    fractional_cloud_extent_columns,
    fractional_detrainment_shares,
    generator_exponential,
    rate_generator,
)
from lpdm.vertical_grid import apply_agl_regrid, compute_agl_regrid_weights, stretched_agl_levels

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_convection_mass_layers import (  # noqa: E402
    FIXTURE,
    TOL_PER_EVENT,
    _reader_like_column,
    _window,
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "grid_sensitivity")
)
import analysis as wm  # noqa: E402

CPU = torch.device("cpu")
N_EVENTS = 5
# The two option values that build partial cells (`interpolated` starts the top search at
# the base; `interpolated_skip` keeps the default's search from i_lcl + 1).
FRACTIONAL = ("interpolated", "interpolated_skip")


def _fixture_columns(grid: str) -> list[dict[str, np.ndarray]]:
    d = np.load(FIXTURE)
    return [
        {
            "height": d[f"{grid}_height_m"][i],
            "t": d[f"{grid}_t"][i],
            "q": d[f"{grid}_q"][i],
            "p": d[f"{grid}_pressure_pa"][i],
            "sp": d[f"{grid}_sp_pa"][i],
        }
        for i in range(d["column_index"].size)
    ]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_option_is_off_by_default_validated_and_passed_to_the_scheme() -> None:
    from lpdm.main import _convection_scheme_kwargs

    assert EmanuelConvectionConfig().cloud_level_assignment == "first_above"
    assert EmanuelReducedConvection().cloud_level_assignment == "first_above"
    with pytest.raises(ValueError):
        EmanuelConvectionConfig(cloud_level_assignment="nearest")
    with pytest.raises(ValueError):
        EmanuelReducedConvection(cloud_level_assignment="nearest")

    class _Cfg:
        convection = type(
            "C",
            (),
            {
                "scheme": "emanuel_reduced",
                "emanuel": EmanuelConvectionConfig(cloud_level_assignment="interpolated"),
            },
        )()

    kwargs = _convection_scheme_kwargs(_Cfg())
    assert kwargs["cloud_level_assignment"] == "interpolated"
    scheme = EmanuelReducedConvection(**kwargs)
    assert scheme.run_diagnostics()["cloud_level_assignment"] == "interpolated"
    assert EmanuelReducedConvection().run_diagnostics()["cloud_level_assignment"] == "first_above"
    for rule in FRACTIONAL:
        assert EmanuelConvectionConfig(cloud_level_assignment=rule).cloud_level_assignment == rule
        assert EmanuelReducedConvection(cloud_level_assignment=rule).cloud_level_assignment == rule


def test_off_leaves_the_column_state_and_matrices_as_before() -> None:
    """With the option off the column state carries no fractional extent, and the
    matrices equal those of the call without the new keywords (the call is the same)."""

    window = _window(_fixture_columns("L40"))
    for mcl in (False, True):
        scheme = EmanuelReducedConvection(mass_consistent_layers=mcl)
        c = scheme.column_state(window, t_alpha=0.5, device=CPU, dtype=torch.float32)
        assert c.xi_base is None and c.xi_top is None
        idx = torch.arange(c.fires.numel())
        p = c.pressure_pa.double()
        m = scheme._layer_masses(c, c.layer_pressure_pa if mcl else c.pressure_pa).clamp(min=1e-6)
        extra = {"layer_mass": m.double()} if mcl else {}
        rate = compute_mass_flux_matrices(
            p, c.i_lcl, c.i_lnb, c.m_b.double(), cfl_max_outflux_frac=None, **extra
        )
        want = backward_transition_matrices_exponential(rate, m.double(), c.interval_s)
        got = scheme.transition_matrices(c, idx)
        assert torch.equal(got, want.to(got.dtype))


# ---------------------------------------------------------------------------
# The fractional geometry
# ---------------------------------------------------------------------------


def _quadrature_shares(n_lev: int, xb: float, xt: float, n: int = 400_001) -> np.ndarray:
    """Detrainment shares by brute-force quadrature of the linear profile over each cell."""

    depth = max(xt - xb, FRACTIONAL_MIN_DEPTH)
    xi = np.linspace(xb, xb + depth, n)
    w = (xb + depth - xi) / depth
    cell = np.clip(np.floor(xi + 0.5).astype(int), 0, n_lev - 1)
    out = np.bincount(cell, weights=w, minlength=n_lev)
    return out / out.sum()


@pytest.mark.parametrize(
    ("xb", "xt"), [(3.2, 9.7), (3.5, 3.5), (3.49, 3.9), (0.3, 12.0), (7.0, 8.0), (10.2, 10.6)]
)
def test_detrainment_shares_match_a_quadrature_of_the_linear_profile(xb: float, xt: float) -> None:
    n_lev = 14
    got = fractional_detrainment_shares(
        n_lev, torch.tensor([xb], dtype=torch.float64), torch.tensor([xt], dtype=torch.float64)
    )[0].numpy()
    np.testing.assert_allclose(got, _quadrature_shares(n_lev, xb, xt), rtol=0, atol=2e-5)
    assert got.sum() == pytest.approx(1.0, abs=1e-14)


def test_interior_shares_equal_the_present_point_weights() -> None:
    """With integer base and top and a cell wholly inside the cloud, the share is the
    present rule's point weight 1 - (k - i_b)/(i_t - i_b), up to the normalisation."""

    n_lev, ib, it = 30, 6, 16
    got = fractional_detrainment_shares(
        n_lev, torch.tensor([float(ib)]), torch.tensor([float(it)])
    )[0].numpy()
    k = np.arange(ib + 1, it)  # interior cells
    w = 1.0 - (k - ib) / (it - ib)
    np.testing.assert_allclose(got[k] / got[k].sum(), w / w.sum(), rtol=1e-12)


@pytest.mark.parametrize("rule", FRACTIONAL)
@pytest.mark.parametrize("grid", ["L40", "L240"])
def test_extent_is_at_the_lcl_and_the_zero_of_the_interpolated_buoyancy(
    rule: str, grid: str
) -> None:
    """On real columns: the height at ξ_b is the LCL (ln p interpolation of its
    pressure), and the buoyancy interpolated at ξ_t is zero where a crossing exists.
    `interpolated_skip` keeps the default's top search, so its top lies in the segment
    below the default's top level, [i_lnb - 1, i_lnb], and sits at i_lnb - 1 = i_lcl
    (not at a zero) where B at i_lcl is not positive."""

    window = _window(_fixture_columns(grid))
    scheme = EmanuelReducedConvection(cloud_level_assignment=rule)
    c = scheme.column_state(window, t_alpha=0.5, device=CPU, dtype=torch.float32)
    from lpdm.convection.emanuel import compute_lcl_lnb_cape_columns

    *_, extra = compute_lcl_lnb_cape_columns(c.t, c.q, c.pressure_pa, return_extra=True)
    lp = torch.log(c.pressure_pa.double())
    b = extra["buoyancy"].double()
    for i in range(c.fires.numel()):
        xb, xt = float(c.xi_base[i]), float(c.xi_top[i])
        k = int(np.floor(xb))
        lp_b = float(lp[i, k] + (xb - k) * (lp[i, k + 1] - lp[i, k]))
        assert lp_b == pytest.approx(float(torch.log(extra["p_lcl"][i].double())), abs=1e-9)
        if rule == "interpolated_skip" and xt < b.shape[1] - 1:
            lcl, lnb = int(c.i_lcl[i]), int(c.i_lnb[i])
            assert lnb - 1 <= xt <= lnb
            if float(b[i, lcl]) <= 0.0 and lnb == lcl + 1:
                assert xt == pytest.approx(max(float(lcl), xb), abs=1e-12)
                continue
        if xb < xt < b.shape[1] - 1:
            j = min(int(np.floor(xt)), b.shape[1] - 2)
            b_t = float(b[i, j] + (xt - j) * (b[i, j + 1] - b[i, j]))
            assert abs(b_t) < 1e-9
            assert int(np.ceil(xt)) <= int(c.i_lnb[i])  # never above the present top


def _random_geometry(n_col: int, n_lev: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    xb = 1.0 + torch.rand(n_col, generator=g, dtype=torch.float64) * (n_lev - 6)
    depth = torch.rand(n_col, generator=g, dtype=torch.float64) ** 2 * (n_lev - 2 - xb)
    depth[: n_col // 8] = 0.0  # zero-depth clouds
    xt = xb + depth
    p = (
        101300.0
        * torch.exp(-torch.linspace(0, 2.0, n_lev, dtype=torch.float64)).expand(n_col, n_lev)
        * (1.0 + 0.05 * torch.rand(n_col, 1, generator=g, dtype=torch.float64))
    )
    i_lcl = torch.ceil(xb).long().clamp(min=1)
    i_lnb = torch.minimum(torch.maximum(torch.ceil(xt).long(), i_lcl + 1), torch.tensor(n_lev - 1))
    m_b = 0.001 + 0.05 * torch.rand(n_col, generator=g, dtype=torch.float64)
    return p.contiguous(), i_lcl, i_lnb, m_b, xb, xt


@pytest.mark.parametrize("mcl", [False, True])
def test_mass_conservation_and_row_sums_for_random_columns(mcl: bool) -> None:
    n_col, n_lev = 400, 40
    p, i_lcl, i_lnb, m_b, xb, xt = _random_geometry(n_col, n_lev, 3)
    m = _cell_masses_per_area(p) if mcl else _layer_masses_per_area(p)
    rate = compute_mass_flux_matrices(
        p, i_lcl, i_lnb, m_b, cfl_max_outflux_frac=None, layer_mass=m, xi_base=xb, xi_top=xt
    )
    assert float(rate.min()) >= 0.0
    out, inn = rate.sum(dim=2), rate.sum(dim=1)
    torch.testing.assert_close(out, inn, rtol=0, atol=1e-15)  # non-divergent
    assert torch.diagonal(rate, dim1=1, dim2=2).abs().max() == 0.0
    # The updraft carries M_b, less the base cell's dropped self-transfer e_c d_c / M_b.
    up = rate - torch.diag_embed(torch.diagonal(rate, offset=-1, dim1=1, dim2=2), offset=-1)
    below = _cell_overlap_fraction(n_lev, torch.zeros_like(xb), xb) * m
    e = m_b.unsqueeze(1) * below / below.sum(dim=1, keepdim=True)
    d = m_b.unsqueeze(1) * fractional_detrainment_shares(n_lev, xb, xt)
    torch.testing.assert_close(
        up.sum(dim=(1, 2)), m_b - (e * d).sum(dim=1) / m_b, rtol=1e-12, atol=1e-18
    )
    for backward in (True, False):
        prob = generator_exponential(rate_generator(rate, m, backward=backward), 3600.0)
        assert float(prob.min()) >= 0.0
        torch.testing.assert_close(prob.sum(dim=2), torch.ones(n_col, n_lev, dtype=torch.float64))
        stat = (m.unsqueeze(2) * prob).sum(dim=1)
        torch.testing.assert_close(stat, m, rtol=1e-10, atol=0)
    # The legacy one-step application too (CFL-scaled), backward.
    fmass = compute_mass_flux_matrices(
        p, i_lcl, i_lnb, m_b * 3600.0, layer_mass=m, xi_base=xb, xi_top=xt
    )
    step = backward_transition_matrices(fmass, m)
    torch.testing.assert_close(step.sum(dim=2), torch.ones(n_col, n_lev, dtype=torch.float64))
    torch.testing.assert_close((m.unsqueeze(2) * step).sum(dim=1), m, rtol=1e-10, atol=0)


def test_updraft_sources_and_destinations_are_the_cells_overlapping_the_cloud() -> None:
    """No updraft mass leaves a cell that lies wholly above the base, and none is
    deposited in a cell outside [ξ_b, max(ξ_t, ξ_b + one cell)]; the subsidence moves
    one cell down only. (Within a destination cell a mover is placed uniformly by mass, as
    for every move, so a mover can land below z_LCL in the cell that holds it, as under
    the present rule, whose base cell extends half a cell below z_LCL.)"""

    n_col, n_lev = 300, 40
    p, i_lcl, i_lnb, m_b, xb, xt = _random_geometry(n_col, n_lev, 7)
    m = _cell_masses_per_area(p)
    rate = compute_mass_flux_matrices(
        p, i_lcl, i_lnb, m_b, cfl_max_outflux_frac=None, layer_mass=m, xi_base=xb, xi_top=xt
    )
    k = torch.arange(n_lev, dtype=torch.float64)
    lb, ub = (k - 0.5).clamp(min=0), (k + 0.5).clamp(max=n_lev - 1)
    xt_eff = torch.maximum(xt, xb + FRACTIONAL_MIN_DEPTH)
    for c in range(n_col):
        f = rate[c].clone()
        sub = torch.diagonal(f, offset=-1).clone()
        f -= torch.diag_embed(sub, offset=-1)
        src = f.sum(dim=1) > 0
        dst = f.sum(dim=0) > 0
        assert bool((lb[src] < xb[c]).all())
        assert bool((ub[dst] > xb[c]).all()) and bool((lb[dst] < xt_eff[c]).all())
        assert int(dst.sum()) >= 1 and int(src.sum()) >= 1


# ---------------------------------------------------------------------------
# Well-mixed (exact, through the scheme's matrices, host rule and placement)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", FRACTIONAL)
@pytest.mark.parametrize("grid", ["L40", "L240"])
@pytest.mark.parametrize("backward", [True, False])
def test_real_january_columns_stay_well_mixed(grid: str, backward: bool, rule: str) -> None:
    """The eight firing columns of the CONVFIX fixture with their own diagnosed clouds,
    option on with `mass_consistent_layers`: the same test and tolerance as
    `test_convection_mass_layers` (reference above 20 m is the column's own pressure)."""

    cols = _fixture_columns(grid)
    window = _window(cols)
    scheme = EmanuelReducedConvection(mass_consistent_layers=True, cloud_level_assignment=rule)
    c = scheme.column_state(window, t_alpha=0.5, device=CPU, dtype=torch.float32)
    assert bool(c.fires.all())
    prob = scheme.transition_matrices(c, torch.arange(len(cols)), backward=backward).double()
    worst = 0.0
    for i, col in enumerate(cols):
        h = col["height"].astype(np.float64)
        p_ref = wm.reference_pressure(h, col["p"].astype(np.float64))
        lp = c.layer_pressure_pa[i].double().numpy()
        res = wm.column_test(h, prob[i].numpy(), lp, h, p_ref, n_events=N_EVENTS)
        for k in range(N_EVENTS):
            assert np.abs(res[k]).max() <= TOL_PER_EVENT * (k + 1), (i, k, res[k])
        worst = max(worst, float(np.abs(res[0]).max()))
    print(
        f"\n{rule} {grid} {'backward' if backward else 'forward'}: worst bin, 1 event "
        f"{100 * worst:.4f}%"
    )


@pytest.mark.parametrize("n_levels", [40, 240])
@pytest.mark.parametrize("backward", [True, False])
def test_synthetic_column_stays_well_mixed(n_levels: int, backward: bool) -> None:
    """A prescribed deep cloud on the reader-like synthetic column (hydrostatic truth
    as the reference), base and top at non-integer positions."""

    col = _reader_like_column(n_levels)
    h = col["height"]
    scheme = EmanuelReducedConvection(
        mass_consistent_layers=True, cloud_level_assignment="interpolated"
    )
    c = scheme.column_state(_window([col]), t_alpha=0.5, device=CPU, dtype=torch.float32)
    xi = np.interp([900.0, 6000.0], h, np.arange(h.size))
    c = c._replace(
        i_lcl=torch.tensor([int(np.ceil(xi[0]))]),
        i_lnb=torch.tensor([int(np.ceil(xi[1]))]),
        m_b=torch.tensor([0.03], dtype=torch.float64),
        fires=torch.tensor([True]),
        xi_base=torch.tensor([xi[0]], dtype=torch.float64),
        xi_top=torch.tensor([xi[1]], dtype=torch.float64),
    )
    prob = scheme.transition_matrices(c, torch.tensor([0]), backward=backward)[0].double()
    res = wm.column_test(
        h,
        prob.numpy(),
        c.layer_pressure_pa[0].double().numpy(),
        col["z_fine"],
        col["p_fine"],
        n_events=N_EVENTS,
    )
    for k in range(N_EVENTS):
        assert np.abs(res[k]).max() <= TOL_PER_EVENT * (k + 1), (k, res[k])


def _deep_cloud_column(n_levels: int) -> dict[str, np.ndarray]:
    """The reader-like synthetic column (`test_convection_mass_layers._reader_like_column`,
    regridded the same way) with a moister (+40% at the ground) and warmer (+3 K)
    boundary layer, both tapering to nothing at 1.5 km, and its pressure integrated
    hydrostatically from that profile: the scheme's own diagnosis gives a deep cloud, base
    about 270 m, top about 9.1 km, on 40 and 240 levels and under both fractional rules
    (measured when the test was written). (Changing T and q without the pressure breaks
    the hydrostatic balance the reference assumes: the first version did, and failed
    under `first_above` too, by 0.36% in 0-40 m.)"""

    z_fine = np.arange(0.0, 17000.0, 0.5)
    w_f = np.clip(1.0 - z_fine / 1500.0, 0.0, 1.0)
    t_f = np.maximum(290.0 - 0.0065 * z_fine, 216.0) + 3.0 * w_f
    q_f = 0.009 * np.exp(-z_fine / 2000.0) * (1.0 + 0.4 * w_f)
    tv = t_f * (1.0 + 0.6077 * q_f)
    dlnp = -GRAVITY_M_S2 / (R_DRY_AIR_J_KG_K * 0.5 * (tv[1:] + tv[:-1])) * np.diff(z_fine)
    p_f = 101300.0 * np.exp(np.concatenate([[0.0], np.cumsum(dlnp)]))
    z_ml = [10.0]
    dz = 20.0
    while z_ml[-1] < 16500.0:
        z_ml.append(z_ml[-1] + dz)
        dz = min(dz * 1.12, 300.0)
    z_ml = np.asarray(z_ml)
    fields = np.stack([np.interp(z_ml, z_fine, f) for f in (t_f, q_f, p_f)])
    agl = stretched_agl_levels(n_levels, 15000.0)
    wts = compute_agl_regrid_weights(z_ml.reshape(-1, 1, 1), agl)
    reg = apply_agl_regrid(fields.reshape(1, 3, -1, 1, 1)[0], wts)[:, :, 0, 0]
    return {
        "height": agl,
        "t": reg[0],
        "q": reg[1],
        "p": reg[2],
        "sp": np.array(p_f[0]),
        "z_fine": z_fine,
        "p_fine": p_f,
    }


@pytest.mark.parametrize("rule", FRACTIONAL)
@pytest.mark.parametrize("n_levels", [40, 240])
@pytest.mark.parametrize("backward", [True, False])
def test_diagnosed_deep_cloud_stays_well_mixed(n_levels: int, backward: bool, rule: str) -> None:
    """A deep cloud that the option itself diagnoses and builds (nothing prescribed but
    M_b): the synthetic well-mixed tests of `test_convection_mass_layers` prescribe
    i_lcl/i_lnb, which the option does not read, so forced on there they test the column's
    own one-cell cloud. Hydrostatic truth as the reference, the same tolerance."""

    col = _deep_cloud_column(n_levels)
    h = col["height"]
    scheme = EmanuelReducedConvection(mass_consistent_layers=True, cloud_level_assignment=rule)
    c = scheme.column_state(_window([col]), t_alpha=0.5, device=CPU, dtype=torch.float32)
    assert bool(c.fires[0])
    z_b, z_t = np.interp([float(c.xi_base[0]), float(c.xi_top[0])], np.arange(h.size), h)
    assert 150.0 < z_b < 500.0 and z_t > 8000.0, (z_b, z_t)  # deep, not one cell
    c = c._replace(m_b=torch.tensor([0.03], dtype=torch.float64))
    prob = scheme.transition_matrices(c, torch.tensor([0]), backward=backward)[0].double()
    res = wm.column_test(
        h,
        prob.numpy(),
        c.layer_pressure_pa[0].double().numpy(),
        col["z_fine"],
        col["p_fine"],
        n_events=N_EVENTS,
    )
    for k in range(N_EVENTS):
        assert np.abs(res[k]).max() <= TOL_PER_EVENT * (k + 1), (k, res[k])


# ---------------------------------------------------------------------------
# Continuity
# ---------------------------------------------------------------------------

# No step change may exceed this multiple of the median step change. Set from the
# prototype sweeps (1.7 and 1.8 on 40 and 240 levels) with margin; a jump at a level
# crossing is two orders of magnitude above the median (the present rule's sweeps).
CONTINUITY_RATIO = 3.0


def _lcl_sweep(n_levels: int, rule: str, n: int = 400) -> tuple[np.ndarray, torch.Tensor]:
    """The surface humidity of the synthetic column raised in ``n`` steps, so the LCL
    moves down through several levels; the trigger and M_b are held fixed so that only
    the geometry changes. Returns the per-step jumps max|ΔP| and the LCL indices."""

    base = _reader_like_column(n_levels)
    cols = []
    for f in np.linspace(0.85, 1.05, n):
        q = base["q"].copy()
        q[0] *= f
        cols.append(dict(base, q=q))
    scheme = EmanuelReducedConvection(mass_consistent_layers=True, cloud_level_assignment=rule)
    c = scheme.column_state(_window(cols), t_alpha=0.5, device=CPU, dtype=torch.float32)
    c = c._replace(
        fires=torch.ones(n, dtype=torch.bool), m_b=torch.full((n,), 0.02, dtype=torch.float64)
    )
    prob = scheme.transition_matrices(c, torch.arange(n), backward=True).double()
    jumps = (prob[1:] - prob[:-1]).abs().amax(dim=(1, 2)).numpy()
    return jumps, c.i_lcl


@pytest.mark.parametrize("rule", FRACTIONAL)
@pytest.mark.parametrize("n_levels", [40, 240])
def test_matrix_is_continuous_as_the_lcl_crosses_a_level(n_levels: int, rule: str) -> None:
    """(For `interpolated_skip` this holds because B on this column is positive at the
    levels where the search start moves; its search start still moves a level as the LCL
    crosses one, as the default's does.)"""

    jumps, i_lcl = _lcl_sweep(n_levels, rule)
    assert len(set(i_lcl.tolist())) >= 3  # the LCL crossed at least two levels
    ratio = jumps.max() / np.median(jumps)
    print(f"\n{n_levels} levels, {rule}: max step {jumps.max():.2e}, ratio {ratio:.2f}")
    assert ratio <= CONTINUITY_RATIO


@pytest.mark.parametrize("n_levels", [40, 240])
def test_present_rule_jumps_as_the_lcl_crosses_a_level(n_levels: int) -> None:
    """The defect the option removes, asserted as a fact of the present rule: the matrix
    is piecewise constant in this sweep and jumps when i_lcl changes, by far more than
    the new rule's largest step."""

    jumps, i_lcl = _lcl_sweep(n_levels, "first_above")
    new, _ = _lcl_sweep(n_levels, "interpolated")
    print(
        f"\n{n_levels} levels, first_above: max step {jumps.max():.2e} (interpolated {new.max():.2e})"
    )
    assert np.median(jumps) == 0.0
    assert jumps.max() > 5.0 * new.max()
    changes = np.flatnonzero(np.diff(i_lcl.numpy()) != 0)
    assert np.all(jumps[changes] > 5.0 * new.max())


@pytest.mark.parametrize("skip", [False, True])
def test_matrix_is_continuous_as_the_buoyancy_crossing_moves_past_levels(skip: bool) -> None:
    """A buoyancy profile that falls linearly in ξ, shifted in small steps so that its
    zero moves across three levels: the new rule's top and matrix change smoothly; the
    present rule's top index jumps."""

    n_lev, n = 40, 300
    col = _reader_like_column(n_lev)
    p = torch.as_tensor(col["p"], dtype=torch.float64).expand(n, n_lev).contiguous()
    k = torch.arange(n_lev, dtype=torch.float64)
    shift = torch.linspace(0.0, 3.0, n, dtype=torch.float64)
    b = (0.01 * (21.3 + shift.unsqueeze(1) - k)).contiguous()  # zero at ξ = 21.3 + shift
    p_lcl = torch.exp(0.6 * torch.log(p[:, 12]) + 0.4 * torch.log(p[:, 13]))
    i_lcl = torch.full((n,), 13, dtype=torch.long)
    xb, xt = fractional_cloud_extent_columns(p, p_lcl, i_lcl, b, skip_first_level=skip)
    torch.testing.assert_close(xb, torch.full((n,), 12.4, dtype=torch.float64))
    torch.testing.assert_close(xt, 21.3 + shift)
    m = _cell_masses_per_area(p)
    m_b = torch.full((n,), 0.02, dtype=torch.float64)
    i_lnb_present = ((b <= 0) & (k > 13)).to(torch.int8).argmax(dim=1)
    probs = {}
    for name, geom in (("new", {"xi_base": xb, "xi_top": xt}), ("present", {})):
        lnb = i_lnb_present
        rate = compute_mass_flux_matrices(
            p, i_lcl, lnb, m_b, cfl_max_outflux_frac=None, layer_mass=m, **geom
        )
        probs[name] = backward_transition_matrices_exponential(rate, m, 3600.0)
    jumps = {k_: (v[1:] - v[:-1]).abs().amax(dim=(1, 2)).numpy() for k_, v in probs.items()}
    ratio = jumps["new"].max() / np.median(jumps["new"])
    print(
        f"\ntop sweep: new max {jumps['new'].max():.2e} ratio {ratio:.2f}; present max {jumps['present'].max():.2e}"
    )
    assert len(set(i_lnb_present.tolist())) >= 3
    assert ratio <= CONTINUITY_RATIO
    assert np.median(jumps["present"]) == 0.0 and jumps["present"].max() > 5.0 * jumps["new"].max()


def _base_buoyancy_sweep(rule: str, n_lev: int = 40, n: int = 400) -> np.ndarray:
    """Buoyancy at the LCL (800 m) swept from +6e-4 to -6e-4 (as a fraction, B = ΔT_v/T),
    rising above it by 4e-3 per km and returning to zero near 5 km; base, trigger and M_b
    fixed. Returns the per-step jumps max|ΔP| of the backward hourly matrix (the
    review's sweep, `physics_probe.py sweep`)."""

    col = _reader_like_column(n_lev)
    h = torch.as_tensor(col["height"], dtype=torch.float64)
    p = torch.as_tensor(col["p"], dtype=torch.float64).expand(n, n_lev).contiguous()
    b0 = torch.linspace(6e-4, -6e-4, n, dtype=torch.float64).unsqueeze(1)
    dz = (h - 800.0).unsqueeze(0) / 1000.0
    b = (b0 + 4e-3 * dz * (1.0 - dz / 4.2)).contiguous()
    i_lcl = torch.full((n,), int(np.searchsorted(col["height"], 800.0)), dtype=torch.long)
    k = int(i_lcl[0])
    lp = torch.log(p[0])
    w = float((800.0 - h[k - 1]) / (h[k] - h[k - 1]))
    p_lcl = torch.exp(lp[k - 1] + w * (lp[k] - lp[k - 1])).expand(n).contiguous()
    xb, xt = fractional_cloud_extent_columns(
        p, p_lcl, i_lcl, b, skip_first_level=rule == "interpolated_skip"
    )
    m = _cell_masses_per_area(p)
    i_lnb = ((b <= 0) & (torch.arange(n_lev) > k)).to(torch.int8).argmax(dim=1)
    rate = compute_mass_flux_matrices(
        p,
        i_lcl,
        i_lnb,
        torch.full((n,), 0.02, dtype=torch.float64),
        cfl_max_outflux_frac=None,
        layer_mass=m,
        xi_base=xb,
        xi_top=xt,
    )
    prob = backward_transition_matrices_exponential(rate, m, 3600.0)
    return (prob[1:] - prob[:-1]).abs().amax(dim=(1, 2)).numpy()


def _assert_continuous(jumps: np.ndarray) -> float:
    med = float(np.median(jumps))
    ratio = float(jumps.max()) / med if med > 0.0 else float("inf")
    assert ratio <= CONTINUITY_RATIO, (jumps.max(), ratio)
    return ratio


def test_matrix_is_continuous_as_the_buoyancy_at_the_base_crosses_zero() -> None:
    """`interpolated_skip` on 40 levels: the matrix changes smoothly as B at the LCL
    changes sign, because its top search, like the default's, starts at the first level
    above the LCL level (here about 150 m higher, where B stays positive). On 240 levels
    that level is about 20 m above the LCL, B there changes sign within the sweep, and the
    variant switches too, as the default does (not asserted)."""

    jumps = _base_buoyancy_sweep("interpolated_skip")
    ratio = _assert_continuous(jumps)
    print(f"\nB(base) sweep, interpolated_skip: max step {jumps.max():.2e}, ratio {ratio:.2f}")


def test_interpolated_jumps_as_the_buoyancy_at_the_base_crosses_zero() -> None:
    """The switch `interpolated` adds, asserted as a fact: its top search includes B at
    the base, so the cloud falls from about 5 km deep to zero depth (one cell) as B(ξ_b)
    crosses zero, and the continuity check above fails for it (the review measured
    max|ΔP| 0.28 per step on 40 levels)."""

    jumps = _base_buoyancy_sweep("interpolated")
    with pytest.raises(AssertionError):
        _assert_continuous(jumps)
    skip = _base_buoyancy_sweep("interpolated_skip")
    print(f"\nB(base) sweep, interpolated: max step {jumps.max():.2e} (skip {skip.max():.2e})")
    assert jumps.max() > 0.1 and jumps.max() > 20.0 * skip.max()


# ---------------------------------------------------------------------------
# Convergence toward the present rule on a fine grid
# ---------------------------------------------------------------------------

BINS = (0.0, 40.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 15000.0)


def _binned_operator(h: np.ndarray, m: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """The bin-to-bin backward transition of a well-mixed ensemble on fixed height bins
    (cells uniform in height, a fine-grid approximation adequate for a comparison)."""

    bounds = np.concatenate([[h[0]], 0.5 * (h[:-1] + h[1:]), [h[-1]]])
    w = np.zeros((h.size, len(BINS) - 1))
    for j in range(len(BINS) - 1):
        lo = np.maximum(bounds[:-1], BINS[j])
        hi = np.minimum(bounds[1:], BINS[j + 1])
        w[:, j] = np.clip(hi - lo, 0, None) / (bounds[1:] - bounds[:-1])
    mass_bin = (m[:, None] * w).sum(axis=0)
    flow = (m[:, None] * w).T @ prob @ w  # [bins, bins]
    return flow / mass_bin[:, None]


def test_new_rule_converges_to_the_present_rule_as_the_grid_is_refined() -> None:
    """A deep cloud between 830 m and 5.3 km on 40, 120, 360 and 960 levels: the
    largest difference between the two rules' bin-to-bin operators falls at every
    refinement (the two rules share a continuum limit), and by at least a factor 4 from
    40 to 960 levels. The largest difference sits next to the base (200-500 m to
    500-1000 m), where these stretched grids (10 m first layer) refine the cell only
    about tenfold (about 120, 50, 19 and 12 m), not 24-fold; first order in that cell
    gives about 10, and the present rule's sawtooth (where 830 m falls in its cell)
    scatters it. Measured: 2.35e-3, 1.06e-3, 6.0e-4, 4.3e-4. (The first version of this
    test asked for a factor 8, from the level count; its premise was wrong.)"""

    diffs = []
    for n_lev in (40, 120, 360, 960):
        h = stretched_agl_levels(n_lev, 15000.0)
        scale = 287.05 * 260.0 / 9.80665
        p = torch.as_tensor(101300.0 * np.exp(-h / scale)).unsqueeze(0)
        m = _cell_masses_per_area(p)
        xi = np.interp([830.0, 5300.0], h, np.arange(n_lev))
        i_lcl = torch.tensor([int(np.ceil(xi[0]))])
        i_lnb = torch.tensor([int(np.ceil(xi[1]))])
        m_b = torch.tensor([0.02], dtype=torch.float64)
        out = {}
        for name, geom in (
            ("present", {}),
            (
                "new",
                {
                    "xi_base": torch.tensor([xi[0]], dtype=torch.float64),
                    "xi_top": torch.tensor([xi[1]], dtype=torch.float64),
                },
            ),
        ):
            rate = compute_mass_flux_matrices(
                p, i_lcl, i_lnb, m_b, cfl_max_outflux_frac=None, layer_mass=m, **geom
            )
            prob = backward_transition_matrices_exponential(rate, m, 3600.0)[0].numpy()
            out[name] = _binned_operator(h, m[0].numpy(), prob)
        diffs.append(float(np.abs(out["new"] - out["present"]).max()))
    print(f"\nmax |binned operator difference| on 40/120/360/960 levels: {np.round(diffs, 5)}")
    assert all(b < a for a, b in zip(diffs, diffs[1:], strict=False))
    assert diffs[-1] < diffs[0] / 4.0


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", FRACTIONAL)
@pytest.mark.parametrize("mcl", [False, True])
def test_maybe_convect_with_the_option_conserves_particles(mcl: bool, rule: str) -> None:
    from lpdm.convection import ConvectionState
    from lpdm.gpu_engine import GPUEngine

    cols = _fixture_columns("L40")
    met = _window(cols)
    top = float(met.height_agl_m.max())
    n = 20000
    g = torch.Generator().manual_seed(5)
    particles = torch.zeros(n, 4)
    particles[:, 0] = torch.rand(n, generator=g) * 2.0 - 1.0
    particles[:, 1] = 52.0
    particles[:, 2] = torch.rand(n, generator=g) * 3000.0
    particles[:, 3] = 1.0
    outs = {}
    for r in ("first_above", rule):
        scheme = EmanuelReducedConvection(mass_consistent_layers=mcl, cloud_level_assignment=r)
        out, _ = scheme.maybe_convect(
            particles,
            ConvectionState(),
            met,
            t_alpha=0.5,
            dt_seconds=60.0,
            active_mask=torch.ones(n, dtype=torch.bool),
            engine=GPUEngine(device="cpu"),
            generator=torch.Generator().manual_seed(9),
        )
        assert out.shape == particles.shape
        assert torch.equal(out[:, [0, 1, 3]], particles[:, [0, 1, 3]])
        assert float(out[:, 2].min()) >= 0.0 and float(out[:, 2].max()) <= top
        outs[r] = out
        assert int((out[:, 2] != particles[:, 2]).sum()) > 100
    assert not torch.equal(outs["first_above"], outs[rule])


# Tolerances on the fractional extent, in level-index units. float64: rounding only. float32:
# the buoyancy is float32, and near its zero (slope about 1e-4 to 1e-3 per level) a rounding
# of about 1e-7 in B moves the zero by about 1e-4 to 1e-3 of a level. The first version
# asked 1e-4 in float32 and failed on CUDA by 1.2e-4 (ξ_t about 26, relative 4.6e-6), set
# before that derivation; recorded in docs/validation/grid-sensitivity.md §8.
XI_TOL = {torch.float64: 1e-9, torch.float32: 1e-3}
PROB_TOL = {torch.float64: (1e-6, 1e-9), torch.float32: (1e-4, 1e-6)}  # float32: mcl's test


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("rule", FRACTIONAL)
def test_cpu_and_cuda_agree_with_the_option(rule: str, dtype: torch.dtype) -> None:
    """The fractional extent and the matrices from the scheme's own diagnosis on the
    CONVFIX fixture columns (40 levels, mcl on) agree between CPU and CUDA: to rounding
    in float64; in float32 with mcl's matrix tolerances (`test_convection_mass_layers`)."""

    out = {}
    for dev in ("cpu", "cuda"):
        scheme = EmanuelReducedConvection(mass_consistent_layers=True, cloud_level_assignment=rule)
        c = scheme.column_state(
            _window(_fixture_columns("L40")), t_alpha=0.5, device=torch.device(dev), dtype=dtype
        )
        n = c.fires.numel()
        prob = scheme.transition_matrices(c, torch.arange(n, device=dev))
        out[dev] = (c.xi_base.cpu(), c.xi_top.cpu(), prob.cpu(), c.fires.cpu())
    d = [float((out["cpu"][j] - out["cuda"][j]).abs().max()) for j in range(3)]
    print(f"\n{rule} {dtype}: max |Δξ_b| {d[0]:.2e}, |Δξ_t| {d[1]:.2e}, |ΔP| {d[2]:.2e}")
    assert torch.equal(out["cpu"][3], out["cuda"][3])
    torch.testing.assert_close(out["cpu"][0], out["cuda"][0], rtol=0, atol=XI_TOL[dtype])
    torch.testing.assert_close(out["cpu"][1], out["cuda"][1], rtol=0, atol=XI_TOL[dtype])
    rtol, atol = PROB_TOL[dtype]
    torch.testing.assert_close(out["cpu"][2], out["cuda"][2], rtol=rtol, atol=atol)
