"""Forward–backward reciprocity (Tier 0; docs/validation-plan.md §3, task A6).

The backward footprint of a receptor must equal the concentration a forward run
puts at that receptor from a unit source in each cell (Flesch, Wilson & Yee
1995; docs/physics.md §4). GLIDE runs backward; this file adds the forward run
through the production scheme with a private flag (``HannaScheme._forward_in_time``:
the drift unnegated, displacements and advection +dt; reflection, the
boundary-layer-top interface of decision 0028 and the velocity carry
unchanged), which no configuration can set.

**Set-up.** A steady, horizontally uniform column (``reciprocity_met``): the
Hanna profile below h (σ_w strongly height-dependent, so the drift terms
matter), the free-troposphere closure above it (N = 0.015 s⁻¹), a hydrostatic
air density (about 10% per km, so the density drift matters too) and a
westerly wind sheared from 3 m s⁻¹ at the ground to 6 m s⁻¹ at h. Cells are
rows h/10 deep up to 1.3 h and columns 3 km long along the wind; a receptor
is one cell of the section (integrated across the wind). Particles start
uniformly in their cell with velocities drawn from the Eulerian Gaussian
(the theorem's premise; production starts at w' = 0), and both directions
count ``dt / ρ_d`` (``ParticleDryAirDensity``, as the gridder) for 2 h at the
shipped 60 s step and 16 sub-steps.

**Procedure** (validation plan §3, Tier 0): two selection runs, one backward
and one forward, each with its own seeds, keep the cells at least 50 different
particles pass through in both; each map is bootstrapped over its own
particles; the test passes if at least 90% of the tested cells agree within
their 95% noise range and the sum over the tested cells does too. Counts are
per case in ``CASES``.

**What it tests.** In this steady, horizontally uniform column the backward
step is, bit for bit, the forward step with w′ → −w′
(``test_backward_step_is_the_forward_step_with_the_velocity_negated``). So
beyond the sign construction the comparison tests the transfer symmetry of the
scheme both directions share; it cannot assign an error to one direction. The
test of the backward formulation itself, with time-varying meteorology and a
moving h, is ``tests/test_reciprocity_moving_h.py``. The row-level diagnostic
at the end of this file (``row_transfer``; no asserting test) sees the
boundary-layer source rows that the cell-level stable above-h case drops.

**Results at the defaults** (seed 0, ``scripts/validation/reciprocity/run_cases.py``;
outputs/agents/A6/revise/main/; docs/VALIDATION.md §3): the slow cases are an
explicit release check and do not all pass. Convective surface receptor 0.882
of the tested cells agree, sum 1.016 (fails); convective, just above h, 0.938
and 0.998 (passes); stable surface 0.769 and 0.978, just below h 0.852 and
1.011 (fail); stable, just above h, 0.922 and 1.004 (passes, but the forward
rule leaves no boundary-layer cell to test). Near the ground the difference is
the scheme's near-surface well-mixed error; near a stable h it is the drift
defect at the σ_w floor (decision 0030, PR #75). A6 stays open against the
plan's criterion; nothing here is tuned to make the cases pass.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine
from lpdm.local_frame import DEGREES, HorizontalFrame
from lpdm.main import _advect_active_particles, _advection_alpha_wind_mean
from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata
from lpdm.turbulence import HannaScheme
from lpdm.turbulence.base import STEP_SPLITTING_DEFAULT, advection_legs
from lpdm.turbulence.hanna import (
    N_SUBSTEPS_DEFAULT,
    USTAR_MIN_M_S,
    convective_velocity,
    obukhov_length,
)

GRAVITY = 9.80665
R_D = 287.05
CP = 1004.6
KAPPA = R_D / CP
P0_PA = 100_000.0
THETA0_K = 285.0
FT_N = 0.015  # free-troposphere buoyancy frequency, s-1 (as tests/test_bl_top_well_mixed.py)
LAT0 = 45.0
LON0 = 0.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))
T0 = datetime(2024, 1, 1, 12, tzinfo=UTC)

REGIMES = {
    # name: (h m, u* m/s, sensible heat flux W m-2), as the well-mixed gates
    "stable": (400.0, 0.25, -20.0),
    "convective": (1500.0, 0.3, 200.0),
}


def reciprocity_met(
    blh_m: float, ustar: float, shf: float, *, u_surface: float = 3.0, u_top: float = 6.0
) -> HourlyMetTensors:
    """Steady, horizontally uniform window.

    θ is constant (THETA0_K) in the boundary layer and rises with N = FT_N above
    h; pressure and temperature are hydrostatic (Exner function), so the air
    density falls by about 10% per km and its drift term is exercised. The wind
    is westerly, rising linearly from ``u_surface`` at the ground to ``u_top``
    at h and constant above."""

    top = max(4000.0, 3.0 * blh_m)
    level = np.unique(
        np.concatenate([np.linspace(0.0, 1.5 * blh_m, 61), np.linspace(1.5 * blh_m, top, 21)])
    )
    n_lev, n_lat, n_lon = level.size, 4, 5
    dtheta_dz = FT_N**2 * THETA0_K / GRAVITY
    theta = THETA0_K + dtheta_dz * np.clip(level - blh_m, 0.0, None)
    # Exner: dπ/dz = -g / (cp θ), π(0) = (sp / P0)^κ; trapezoid on the fine grid.
    zf = np.linspace(0.0, top, 20001)
    th_f = THETA0_K + dtheta_dz * np.clip(zf - blh_m, 0.0, None)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (1 / th_f[1:] + 1 / th_f[:-1]) * np.diff(zf))])
    pi = 1.0 - GRAVITY / CP * np.interp(level, zf, integ)
    t_k = theta * pi
    p_hpa = P0_PA * pi ** (1.0 / KAPPA) / 100.0
    u = u_surface + (u_top - u_surface) * np.clip(level / blh_m, 0.0, 1.0)

    shape = (n_lev, n_lat, n_lon)

    def col(v):
        return torch.as_tensor(v, dtype=torch.float32).view(n_lev, 1, 1).expand(shape).contiguous()

    zeros = torch.zeros(shape, dtype=torch.float32)
    chans = {
        "u": col(u),
        "v": zeros,
        "w": zeros,
        "blh": torch.full(shape, blh_m),
        "sp": torch.full(shape, P0_PA),
        "t": col(t_k),
        "q": zeros,
        "ustar": torch.full(shape, ustar),
        "shf": torch.full(shape, shf),
    }
    names = tuple(chans)
    fields = torch.stack([chans[k] for k in names], dim=0)
    md = MetFieldMetadata(
        lon=np.linspace(-3.0, 3.0, n_lon),
        lat=np.linspace(LAT0 - 2.0, LAT0 + 2.0, n_lat),
        level=level,
        pressure_level_hpa=p_hpa,
        time_start=T0,
        time_end=T0 + timedelta(hours=1),
        variable_units=dict.fromkeys(names, "1"),
    )
    return HourlyMetTensors(
        hour_start=fields,
        hour_end=fields,
        metadata=md,
        channel_names=names,
        height_agl_m=col(level),
    )


def _negated_wind(met: HourlyMetTensors) -> HourlyMetTensors:
    """The same window with (u, v, w) negated: the backward RK2 step of
    ``main._advect_active_particles`` on it is the forward RK2 step on ``met``."""

    idx = [met.channel_names.index(c) for c in ("u", "v", "w")]
    start = met.hour_start.clone()
    end = met.hour_end.clone()
    start[idx] = -start[idx]
    end[idx] = -end[idx]
    return replace(met, hour_start=start, hour_end=end)


def eulerian_sigmas(
    scheme: HannaScheme,
    met: HourlyMetTensors,
    xyz: torch.Tensor,
    engine: GPUEngine,
    t_alpha: float = 0.5,
) -> torch.Tensor:
    """(σ_u, σ_v, σ_w) of the scheme's profile at each particle, [N, 3], with the
    column inputs gathered as ``HannaScheme.step`` gathers them (dynamic path),
    at time ``t_alpha`` of the window."""

    device, dtype, frame = engine.device, engine.dtype, engine.frame
    # Horizontal position in the engine's frame; latitude in degrees for Coriolis.
    x, y = xyz[:, 0], xyz[:, 1]
    lat = frame.lat_from_y(y)

    def surf(name):
        return scheme._interp_surface_field(met, name, t_alpha, x, y, device, dtype, frame=frame)

    blh = scheme._limit_blh(surf("blh"))
    sp = surf("sp")
    ustar = surf("ustar").clamp(min=USTAR_MIN_M_S)
    shf = surf("shf")
    t_surface = scheme._interp_t_at_lowest_level(met, t_alpha, x, y, device, dtype, frame=frame)
    L = obukhov_length(ustar, shf, t_surface, sp)
    w_star = convective_velocity(blh, shf, t_surface, sp, blh_min_m=scheme.blh_min_m)
    ft_fields, grid_bounds = scheme._free_trop_fields(met, device, dtype, frame=frame)
    return scheme._sigmas_at(
        xyz[:, 2],
        blh=blh,
        ustar=ustar,
        w_star=w_star,
        h_over_L=blh / L,
        L=L,
        lat=lat,
        x=x,
        y=y,
        ft_fields=ft_fields,
        grid_bounds=grid_bounds,
        engine=engine,
    )


@dataclass(frozen=True)
class Grid:
    """Cells of the (x, z) section: rows ``z_edges`` (m) and columns of width
    ``dx_m`` along the wind, indexed by the separation k (receptor cell minus
    source cell, in columns): k > 0 is a source upwind of the receptor."""

    z_edges: tuple[float, ...]
    dx_m: float
    k_min: int
    k_max: int

    @property
    def n_rows(self) -> int:
        return len(self.z_edges) - 1

    @property
    def n_k(self) -> int:
        return self.k_max - self.k_min + 1

    @property
    def dz(self) -> np.ndarray:
        return np.diff(np.asarray(self.z_edges))


def run_particles(
    scheme: HannaScheme,
    met: HourlyMetTensors,
    z0: torch.Tensor,
    *,
    forward: bool,
    grid: Grid,
    n_steps: int,
    dt: float,
    seed: int,
    eulerian_start: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate particles released uniformly over the column x in [0, dx] at
    heights ``z0``, forward or backward in time, through the production step
    (``main._advect_active_particles`` then ``HannaScheme.step``, the dynamic
    path's order; with the scheme's ``step_splitting`` the runtime's other orders,
    ``lpdm.turbulence.base.advection_legs``), and count each one's residence ``dt / ρ_d`` (ρ_d from
    ``ParticleDryAirDensity``, as the gridder) in every cell after every step.

    Returns ``(contrib [N, n_rows, n_k] float64, visited [N, n_rows, n_k] bool)``.
    A cell's column index is the separation k: ``floor(x / dx)`` forward (the
    particle is a source's tracer, the cell a receptor) and ``-floor(x / dx)``
    backward (the cell is a source of the receptor's particle)."""

    torch.manual_seed(seed)
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    scheme._forward_in_time = forward
    n = z0.numel()
    dlon = grid.dx_m / M_PER_DEG_LON
    particles = torch.zeros(n, 4, dtype=torch.float32)
    particles[:, 0] = LON0 + torch.rand(n) * dlon
    particles[:, 1] = LAT0
    particles[:, 2] = z0
    particles[:, 3] = 1.0 / n
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    if eulerian_start:
        sig = eulerian_sigmas(scheme, met, particles[:, :3], engine)
        state["u_prime"] = sig[:, 0] * torch.randn(n)
        state["v_prime"] = sig[:, 1] * torch.randn(n)
        state["w_prime"] = sig[:, 2] * torch.randn(n)
        state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    advect_met = _negated_wind(met) if forward else met
    density = ParticleDryAirDensity("cpu")
    z_edges = torch.as_tensor(grid.z_edges, dtype=torch.float32)
    contrib = torch.zeros(n * grid.n_rows * grid.n_k, dtype=torch.float64)
    visited = torch.zeros(n * grid.n_rows * grid.n_k, dtype=torch.bool)
    pid = torch.arange(n)
    t_cursor = T0 + timedelta(minutes=30)
    # The order of the advection and the turbulence step (task SPLITORDER), as the
    # runtime's dynamic path applies it; "advect_first" is the code as before.
    split = getattr(scheme, "step_splitting", STEP_SPLITTING_DEFAULT)
    legs_before, legs_after = advection_legs(split, t_cursor, dt)
    t_alpha = _advection_alpha_wind_mean(
        advect_met, t_cursor, dt, engine.device, torch.float32
    )[0]  # fmt: skip
    for _ in range(n_steps):
        assert not scheme.step_includes_advection(engine)
        if split == "advect_first":
            adv, t_alpha, _ = _advect_active_particles(
                engine, engine.device, particles, advect_met, t_cursor, dt, torch.float32
            )
            particles = adv
        else:
            for upper, seconds in legs_before:
                particles = _advect_active_particles(
                    engine, engine.device, particles, advect_met, upper, seconds, torch.float32
                )[0]  # fmt: skip
        particles, state = scheme.step(
            particles=particles,
            state=state,
            met_window=met,
            t_alpha=t_alpha,
            dt_seconds=dt,
            active_mask=active,
            engine=engine,
        )
        for upper, seconds in legs_after:
            particles = _advect_active_particles(
                engine, engine.device, particles, advect_met, upper, seconds, torch.float32
            )[0]  # fmt: skip
        if legs_after:
            particles, state = scheme.ground_after_advection(particles, state, active, engine)
        inv_rho = density.inverse_density(particles[:, :3], met, t_alpha, engine)
        z = particles[:, 2].contiguous()
        row = torch.bucketize(z, z_edges, right=True) - 1
        col = torch.floor((particles[:, 0] - LON0) / dlon).to(torch.int64)
        k = col if forward else -col
        ok = (row >= 0) & (row < grid.n_rows) & (k >= grid.k_min) & (k <= grid.k_max)
        flat = (pid[ok] * grid.n_rows + row[ok]) * grid.n_k + (k[ok] - grid.k_min)
        contrib.index_add_(0, flat, (dt * inv_rho[ok]).to(torch.float64))
        visited[flat] = True
    scheme._forward_in_time = False
    shape = (n, grid.n_rows, grid.n_k)
    return contrib.view(shape), visited.view(shape)


# ---------------------------------------------------------------------------
# mutations for the teeth
# ---------------------------------------------------------------------------


class NoBackwardSignFlip(HannaScheme):
    """Backward drift with the forward sign: the sign flip of docs/physics.md §4
    removed (forward runs are unaffected)."""

    def _vertical_coefficients(self, z_agl, density_fields, **ck):
        out = list(super()._vertical_coefficients(z_agl, density_fields, **ck))
        if not self._forward_in_time:
            out[7], out[8] = -out[7], -out[8]
        return tuple(out)


class NoInterface(HannaScheme):
    """The boundary-layer-top crossing rule disabled: a particle crossing h keeps
    its velocity and position (decision 0028 reverted in part)."""

    def _cross_interface(self, z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas):
        return xyz, w_p, u_p, v_p


class StraddlingStencil(HannaScheme):
    """The drift's ±1 m stencil allowed to straddle h again (the pre-0028
    stencil; ``NoStencil`` of scripts/validation/wm_near_surface/interface_study.py),
    with the sign of the current time direction."""

    def _vertical_coefficients(self, z_agl, density_fields, **ck):
        out = list(super()._vertical_coefficients(z_agl, density_fields, **ck))
        z_eval = z_agl.clamp(min=self.z_ubl_m)
        z_hi = z_eval + self.DRIFT_FD_DELTA_M
        z_lo = (z_eval - self.DRIFT_FD_DELTA_M).clamp(min=self.z_ubl_m)
        sw_hi = self._column_sigma_w(z_hi, **ck)
        sw_lo = self._column_sigma_w(z_lo, **ck)
        g = (sw_hi.pow(2) - sw_lo.pow(2)) / (z_hi - z_lo).clamp(min=self.DRIFT_FD_DELTA_M)
        out[7] = (0.5 if self._forward_in_time else -0.5) * g
        return tuple(out)


VARIANTS: dict[str, type[HannaScheme]] = {
    "production": HannaScheme,
    "no_backward_sign_flip": NoBackwardSignFlip,
    "no_interface": NoInterface,
    "straddling_stencil": StraddlingStencil,
}


# ---------------------------------------------------------------------------
# the comparison (docs/validation-plan.md §3, Tier 0, reciprocity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One receptor in one regime. Rows are ``h / rows_per_h`` deep up to 1.3 h;
    the receptor is row ``receptor_row``; columns ``dx_m`` wide."""

    regime: str
    receptor_row: int
    n_back: int
    n_fwd: int  # per source row
    n_steps: int = 120
    dt: float = 60.0
    n_substeps: int = N_SUBSTEPS_DEFAULT
    rows_per_h: int = 10
    dx_m: float = 3000.0
    k_min: int = -2
    k_max: int = 20
    seed: int = 0

    @property
    def grid(self) -> Grid:
        h = REGIMES[self.regime][0]
        dz = h / self.rows_per_h
        edges = tuple(float(v) for v in np.arange(0.0, 1.3 * h + 1e-6, dz))
        return Grid(edges, self.dx_m, self.k_min, self.k_max)


# Minimum coverage for a verdict (PROVISIONAL: to be agreed before release
# validation; docs/VALIDATION.md §3, docs/validation-plan.md §3). A comparison
# with less coverage is "insufficient": neither a pass nor a detected fault.
# - MIN_TESTED_CELLS: the plan's rule (>= 90% of cells inside their 95% range)
#   only tolerates chance failures when it allows more than one cell outside.
#   With N cells it allows floor(0.1 N); under an exact null N·0.05 cells fall
#   outside on average. At N >= 20 the rule allows at least two cells outside,
#   twice the null expectation, and the chance of a null failure by the cell
#   rule is about 8% (binomial; derived). Below 10 cells it allows none, so a
#   single edge cell decides the verdict.
# - MAX_EXCLUDED_SENSITIVITY: the forward-50 rule drops cells that too few
#   forward particles reach. For a PASS the cells it drops must not carry more
#   than 10% of the backward sensitivity of the backward-selected set, so the
#   scored cells (and the sum criterion) represent at least 90% of the footprint
#   the backward run assigns, and a transport error that stops forward
#   particles reaching the receptor from part of the domain cannot hide more
#   than that behind a pass. It does not gate a FAIL: a disagreement found on
#   at least MIN_TESTED_CELLS adequately sampled cells is evidence whatever was
#   excluded, and dropping cells cannot manufacture one. (A large excluded
#   fraction is itself either a discrepancy or under-sampling; it can only make
#   a comparison that otherwise passes "insufficient".)
MIN_TESTED_CELLS = 20
MAX_EXCLUDED_SENSITIVITY = 0.10


class CoverageVerdict:
    """The plan's criteria with a coverage check first, shared by the steady
    (``Result``) and moving-h (``test_reciprocity_moving_h.MovingResult``)
    comparisons. Needs the attributes ``backward``, ``forward``, ``tested``,
    ``tested_backward``, ``lo``, ``hi``, ``sum_lo`` and ``sum_hi``."""

    @property
    def diff(self) -> np.ndarray:
        return self.backward - self.forward

    @property
    def agree(self) -> np.ndarray:
        return (self.diff >= self.lo) & (self.diff <= self.hi)

    @property
    def frac_agree(self) -> float:
        return float(self.agree[self.tested].mean()) if self.tested.any() else float("nan")

    @property
    def sum_diff(self) -> float:
        return float(self.diff[self.tested].sum())

    @property
    def sum_ok(self) -> bool:
        return self.sum_lo <= self.sum_diff <= self.sum_hi

    @property
    def sum_ratio(self) -> float:
        t = self.tested
        f = float(self.forward[t].sum())
        return float(self.backward[t].sum()) / f if f > 0 else float("nan")

    @property
    def sum_ratio_backward_selected(self) -> float:
        """Backward/forward summed over every backward-selected cell (descriptive:
        some of these cells have too few forward particles for the formal test)."""

        t = self.tested_backward
        f = float(self.forward[t].sum())
        return float(self.backward[t].sum()) / f if f > 0 else float("nan")

    @property
    def n_tested(self) -> int:
        return int(self.tested.sum())

    @property
    def excluded_fraction(self) -> float:
        """Fraction of the backward sensitivity on the backward-selected cells
        that the forward-50 rule leaves untested (NaN if there is none)."""

        sel = self.tested_backward
        total = float(self.backward[sel].sum())
        if not total > 0.0:
            return float("nan")
        return float(self.backward[sel & ~self.tested].sum()) / total

    @property
    def coverage_ok(self) -> bool:
        return (self.n_tested >= MIN_TESTED_CELLS
                and self.excluded_fraction <= MAX_EXCLUDED_SENSITIVITY)  # fmt: skip

    @property
    def verdict(self) -> str:
        """ "insufficient" if fewer than MIN_TESTED_CELLS cells are tested
        (checked first, before any scoring); otherwise "fail" if the plan's
        criteria are not met; otherwise "pass" if the forward rule excluded at
        most MAX_EXCLUDED_SENSITIVITY of the backward-selected sensitivity, and
        "insufficient" if it excluded more."""

        if self.n_tested < MIN_TESTED_CELLS:
            return "insufficient"
        if not (self.frac_agree >= 0.90 and self.sum_ok):
            return "fail"
        return "pass" if self.coverage_ok else "insufficient"

    @property
    def passes(self) -> bool:
        return self.verdict == "pass"

    @property
    def detects_fault(self) -> bool:
        """A planted fault counts as detected only on an adequately sampled
        comparison that fails the criteria."""

        return self.verdict == "fail"

    def coverage_by_row(self) -> list[dict]:
        """Per source row: backward-selected cells, jointly selected (tested)
        cells, and the fraction of the row's backward-selected sensitivity the
        forward-50 rule excludes."""

        out = []
        for r in range(self.tested.shape[0]):
            sel = self.tested_backward[r]
            total = float(self.backward[r, sel].sum())
            excl = float(self.backward[r, sel & ~self.tested[r]].sum())
            out.append(dict(row=r, n_backward_selected=int(sel.sum()),
                            n_tested=int(self.tested[r].sum()),
                            excluded_fraction=round(excl / total, 4) if total > 0 else None))  # fmt: skip
        return out


@dataclass
class Result(CoverageVerdict):
    case: Case
    backward: np.ndarray  # [rows, k]: footprint of source cell (row, k) at the receptor
    forward: np.ndarray  # [rows, k]: forward concentration, scaled by dz_S / dz_R
    tested: np.ndarray  # [rows, k] bool: both selection runs pass the cell
    lo: np.ndarray  # 95% range of the difference under particle noise alone
    hi: np.ndarray
    sum_lo: float
    sum_hi: float
    n_boot: int
    tested_backward: np.ndarray  # [rows, k] bool: >= 50 particles of the backward selection run
    tested_forward: np.ndarray  # [rows, k] bool: >= 50 particles of the forward selection run

    def summary(self) -> dict:
        t = self.tested
        f = self.forward[t].sum()
        return dict(
            regime=self.case.regime,
            receptor_z_m=self.case.grid.z_edges[
                self.case.receptor_row : self.case.receptor_row + 2
            ],
            verdict=self.verdict,
            n_tested=self.n_tested,
            n_selected_backward=int(self.tested_backward.sum()),
            n_selected_forward=int(self.tested_forward.sum()),
            excluded_fraction=round(self.excluded_fraction, 4),
            frac_agree=round(self.frac_agree, 4),
            sum_ratio=round(self.sum_ratio, 5),
            sum_ratio_backward_selected=round(self.sum_ratio_backward_selected, 5),
            sum_range_rel=(round(self.sum_lo / f, 5), round(self.sum_hi / f, 5)) if f > 0 else None,
            sum_ok=self.sum_ok,
            coverage_by_row=self.coverage_by_row(),
        )


def _release_heights(edges: tuple[float, ...], rows: range, n: int, gen: torch.Generator):
    return torch.cat(
        [edges[r] + (edges[r + 1] - edges[r]) * torch.rand(n, generator=gen) for r in rows]
    )


_FORWARD_CACHE: dict[tuple, torch.Tensor] = {}


def forward_contributions(case: Case, variant: str) -> torch.Tensor:
    """Forward runs from a unit source in every row (``n_fwd`` particles each,
    uniform over column 0 of the row), as ``[source row, particle, receptor row,
    k]`` float32. One forward run per row serves every column of that row: the
    meteorology is horizontally uniform, so the concentration in receptor column
    k from a source in column 0 is that in column 0 from a source k columns
    upwind. Cached per regime, grid, counts and variant (every receptor of a
    regime shares it)."""

    grid = case.grid
    key = (case.regime, grid, case.n_fwd, case.n_steps, case.dt, case.n_substeps, case.seed,
           variant)  # fmt: skip
    if key not in _FORWARD_CACHE:
        gen = torch.Generator().manual_seed(1000 + case.seed)
        z0 = _release_heights(grid.z_edges, range(grid.n_rows), case.n_fwd, gen)
        contrib, _ = run_particles(
            VARIANTS[variant](n_substeps=case.n_substeps, static_substeps=False),
            reciprocity_met(*REGIMES[case.regime]),
            z0,
            forward=True,
            grid=grid,
            n_steps=case.n_steps,
            dt=case.dt,
            seed=11 + case.seed,
        )
        _FORWARD_CACHE[key] = contrib.view(grid.n_rows, case.n_fwd, grid.n_rows, grid.n_k).float()
    return _FORWARD_CACHE[key]


_FORWARD_SELECTION_CACHE: dict[tuple, np.ndarray] = {}


def forward_selection(case: Case, variant: str) -> np.ndarray:
    """The forward selection run: a second set of forward runs, with their own
    seeds, used only to choose cells. Returns ``[source row, receptor row, k]``,
    the number of different particles from a unit source in the source row
    (``n_fwd`` of them) that pass through each receptor cell. Cached as
    ``forward_contributions``."""

    grid = case.grid
    key = (case.regime, grid, case.n_fwd, case.n_steps, case.dt, case.n_substeps, case.seed,
           variant)  # fmt: skip
    if key not in _FORWARD_SELECTION_CACHE:
        gen = torch.Generator().manual_seed(3000 + case.seed)
        z0 = _release_heights(grid.z_edges, range(grid.n_rows), case.n_fwd, gen)
        _, visited = run_particles(
            VARIANTS[variant](n_substeps=case.n_substeps, static_substeps=False),
            reciprocity_met(*REGIMES[case.regime]),
            z0,
            forward=True,
            grid=grid,
            n_steps=case.n_steps,
            dt=case.dt,
            seed=41 + case.seed,
        )
        counts = visited.view(grid.n_rows, case.n_fwd, grid.n_rows, grid.n_k).sum(1)
        _FORWARD_SELECTION_CACHE[key] = counts.numpy()
    return _FORWARD_SELECTION_CACHE[key]


def _bootstrap_deviation(contrib: torch.Tensor, n_boot: int, rng: np.random.Generator):
    """Bootstrap resamples of a particle mean minus the mean itself, ``[B, ...]``:
    ``contrib`` is ``[N, ...]``, one row per particle."""

    n = contrib.shape[0]
    flat = contrib.reshape(n, -1).float()
    w = torch.as_tensor(rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot), dtype=torch.float32)
    boot = (w @ flat) / n - flat.mean(0)
    return boot.double().numpy().reshape(n_boot, *contrib.shape[1:])


def reciprocity(case: Case, *, backward_variant: str = "production",
                forward_variant: str | None = None, n_boot: int = 400) -> Result:  # fmt: skip
    """The four steps of docs/validation-plan.md §3 (Tier 0, reciprocity) for one
    receptor: (1) two selection runs, one backward and one forward, each with its
    own seeds, pick the cells at least 50 different particles pass through in
    both (the plan states the rule for a backward selection run; it is applied
    to the forward map too, whose noise is as hard to estimate from a handful of
    particles); (2) each map is bootstrapped over
    its own particles, giving each tested cell's 95% range of the difference
    under particle noise alone; (3) and (4) are read off the returned ``Result``
    (``frac_agree``, ``sum_ok``).

    The backward map is the footprint of each source cell at the receptor row,
    released uniformly over column 0; the forward map the receptor's
    concentration from a unit source spread uniformly over each source cell.
    Reciprocity (Flesch, Wilson & Yee 1995, with the velocities started from the
    Eulerian distribution at both ends) makes ``backward · dz_R`` equal
    ``forward · dz_S`` when both count ``dt / ρ``."""

    forward_variant = forward_variant or (
        "production" if backward_variant == "no_backward_sign_flip" else backward_variant
    )
    key = (case, backward_variant, forward_variant, n_boot)
    if key not in _RESULT_CACHE:
        _RESULT_CACHE[key] = _reciprocity(case, backward_variant, forward_variant, n_boot)
    return _RESULT_CACHE[key]


_RESULT_CACHE: dict[tuple, Result] = {}


def _reciprocity(case: Case, backward_variant: str, forward_variant: str, n_boot: int) -> Result:
    grid = case.grid
    met = reciprocity_met(*REGIMES[case.regime])
    rr = case.receptor_row
    cf = forward_contributions(case, forward_variant)[:, :, rr, :]  # [S row, particle, k]

    def backward_run(seed: int):
        gen = torch.Generator().manual_seed(2000 + seed)
        z0 = _release_heights(grid.z_edges, range(rr, rr + 1), case.n_back, gen)
        return run_particles(
            VARIANTS[backward_variant](n_substeps=case.n_substeps, static_substeps=False),
            met, z0, forward=False, grid=grid, n_steps=case.n_steps, dt=case.dt, seed=seed,
        )  # fmt: skip

    cb, _ = backward_run(21 + case.seed)
    _, visited = backward_run(31 + case.seed)  # the backward selection run
    tested_backward = (visited.sum(0) >= 50).numpy()
    del visited
    tested_forward = forward_selection(case, forward_variant)[:, rr, :] >= 50
    tested = tested_backward & tested_forward

    scale = (grid.dz / grid.dz[rr])[:, None]  # dz_S / dz_R
    backward = cb.mean(0).numpy()
    forward = cf.double().mean(1).numpy() * scale

    rng = np.random.default_rng(7 + case.seed)
    dev = _bootstrap_deviation(cb, n_boot, rng)
    for r in range(grid.n_rows):
        dev[:, r] -= _bootstrap_deviation(cf[r], n_boot, rng) * scale[r]
    lo, hi = np.percentile(dev, [2.5, 97.5], axis=0)
    sum_lo, sum_hi = np.percentile(dev[:, tested].sum(axis=1), [2.5, 97.5])
    return Result(case, backward, forward, tested, lo, hi, float(sum_lo), float(sum_hi), n_boot,
                  tested_backward, tested_forward)  # fmt: skip


# ---------------------------------------------------------------------------
# the forward mode itself
# ---------------------------------------------------------------------------


def test_forward_mode_is_private_and_off_by_default() -> None:
    """No configuration can reach the forward mode: it is not a constructor
    argument (``main._scheme_kwargs`` builds the scheme from the constructor's
    keywords), and a new scheme runs backward."""

    import inspect

    assert "forward" not in " ".join(inspect.signature(HannaScheme).parameters)
    assert HannaScheme()._forward_in_time is False


def test_forward_step_static_and_dynamic_paths_agree() -> None:
    """Forward in time, the static path (advection folded into the step, the
    CUDA-graph code) and the dynamic path (``main._advect_active_particles`` on
    the wind-negated window, then the step) give bit-identical heights,
    latitudes and velocities, with a sheared wind and particles on both sides of
    h. Longitudes differ in the last bits (at most 9e-10 degrees here): the two
    paths' RK2 round differently, backward as much (1.9e-9 degrees on the same
    case; the backward identity test in test_hanna.py has no wind)."""

    met = reciprocity_met(*REGIMES["convective"])
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    results = []
    for static in (False, True):
        torch.manual_seed(3)
        scheme = HannaScheme(n_substeps=4, static_substeps=static)
        scheme._forward_in_time = True
        n = 2000
        particles = torch.zeros(n, 4)
        particles[:, 1] = LAT0
        particles[:, 2] = torch.rand(n) * 2500.0
        particles[:, 3] = 1.0 / n
        state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        active = torch.ones(n, dtype=torch.bool)
        for _ in range(4):
            if not scheme.step_includes_advection(engine):
                particles = _advect_active_particles(
                    engine, engine.device, particles, _negated_wind(met),
                    T0 + timedelta(minutes=30), 60.0, torch.float32,
                )[0]  # fmt: skip
            particles, state = scheme.step(
                particles, state, met, t_alpha=0.5, dt_seconds=60.0, active_mask=active,
                engine=engine,
            )  # fmt: skip
        results.append((particles, state))
    (p_dyn, s_dyn), (p_stat, s_stat) = results
    assert torch.equal(p_dyn[:, 1:], p_stat[:, 1:])
    torch.testing.assert_close(p_dyn[:, 0], p_stat[:, 0], rtol=0.0, atol=1e-8)
    for key in ("u_prime", "v_prime", "w_prime", "sigma_last"):
        assert torch.equal(s_dyn[key], s_stat[key])
    # The wind carried them east (forward), by 4 min at 3-6 m/s.
    assert float(p_dyn[:, 0].mean()) * M_PER_DEG_LON > 500.0


def test_forward_mode_flips_the_drift_and_the_displacement_only() -> None:
    """The coefficients forward are the backward ones with the two drift pieces
    negated and nothing else changed (docs/physics.md §4)."""

    met = reciprocity_met(*REGIMES["convective"])
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    scheme = HannaScheme()
    n = 500
    xyz = torch.zeros(n, 3)
    xyz[:, 1] = LAT0
    xyz[:, 2] = torch.linspace(0.0, 2500.0, n)
    captured = {}
    orig = scheme._vertical_coefficients

    def spy(z, d, **ck):
        out = orig(z, d, **ck)
        captured.setdefault(scheme._forward_in_time, out)
        return out

    scheme._vertical_coefficients = spy  # type: ignore[method-assign]
    for fwd in (False, True):
        scheme._forward_in_time = fwd
        p = torch.cat([xyz, torch.full((n, 1), 1.0 / n)], dim=1)
        st = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        scheme.step(p, st, met, 0.5, 60.0, torch.ones(n, dtype=torch.bool), engine)
    back, fwd = captured[False], captured[True]
    for i in range(7):
        assert torch.equal(back[i], fwd[i])
    assert torch.equal(back[7], -fwd[7]) and torch.equal(back[8], -fwd[8])
    assert float(back[7].abs().max()) > 0 and float(back[8].abs().max()) > 0


# ---------------------------------------------------------------------------
# the backward sign construction, pathwise (exact, default suite)
# ---------------------------------------------------------------------------


class _NegatedNoiseEngine(GPUEngine):
    """Every Gaussian draw of the Langevin update negated. The draws consume the
    global generator exactly as the plain engine's do, so the interface rule's
    uniform draws stay the same."""

    def update_langevin_velocity(self, w_prime, t_lagrangian, sigma_w2, dt_seconds,
                                 noise=None, drift=0.0):  # fmt: skip
        if noise is None:
            noise = -torch.randn_like(w_prime)
        return super().update_langevin_velocity(
            w_prime, t_lagrangian, sigma_w2, dt_seconds, noise=noise, drift=drift
        )


def _pathwise_frame(kind: str) -> HorizontalFrame:
    """The degrees frame, or the runtime's local metric frame of the
    reciprocity window's domain (task A4)."""

    if kind == "degrees":
        return DEGREES
    md = reciprocity_met(*REGIMES["stable"]).metadata
    return HorizontalFrame.local_metric((md.lon[0], md.lon[-1]), (md.lat[0], md.lat[-1]))


def _pathwise_run(
    regime: str, scheme_cls: type[HannaScheme], *, forward: bool, static: bool,
    n: int = 4000, n_steps: int = 30, frame: HorizontalFrame = DEGREES,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:  # fmt: skip
    """Particles through ``n_steps`` production steps in a still, steady,
    horizontally uniform column, backward with the noise η and the Eulerian
    start velocities, or forward with −η and the start velocities negated.
    Positions are held in ``frame``. Returns the heights after every step
    ``[n_steps, n]`` and the final state (with the final particles, in the
    frame, under ``"particles"``)."""

    met = reciprocity_met(*REGIMES[regime], u_surface=0.0, u_top=0.0)
    h = REGIMES[regime][0]
    engine = (_NegatedNoiseEngine if forward else GPUEngine)(
        device="cpu", dtype=torch.float32, frame=frame
    )
    scheme = scheme_cls(n_substeps=N_SUBSTEPS_DEFAULT, static_substeps=static)
    scheme._forward_in_time = forward
    gen = torch.Generator().manual_seed(5)
    particles = torch.zeros(n, 4)
    particles[:, 0] = LON0 + 0.1 * torch.rand(n, generator=gen)
    particles[:, 1] = LAT0 + 0.1 * torch.rand(n, generator=gen)
    particles[:, 2] = 1.3 * h * torch.rand(n, generator=gen)
    particles[:, 3] = 1.0 / n
    particles = frame.to_frame(particles)
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    sig = eulerian_sigmas(scheme, met, particles[:, :3], engine)
    eta0 = torch.randn(n, 3, generator=gen)
    sign = -1.0 if forward else 1.0
    for i, key in enumerate(("u_prime", "v_prime", "w_prime")):
        state[key] = sign * sig[:, i] * eta0[:, i]
    state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    torch.manual_seed(11)
    heights = []
    for _ in range(n_steps):
        particles, state = scheme.step(particles, state, met, 0.5, 60.0, active, engine)
        heights.append(particles[:, 2].clone())
    state = dict(state, particles=particles)
    return torch.stack(heights), state


@pytest.mark.parametrize("frame_kind", ["degrees", "local_metric"])
@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize("regime", list(REGIMES))
def test_backward_step_is_the_forward_step_with_the_velocity_negated(
    regime: str, static: bool, frame_kind: str
) -> None:
    """The backward sign construction (docs/physics.md §4), exactly. In a steady,
    horizontally uniform column, a backward run with the noise η is, bit for bit,
    the forward run with −η and the start velocities negated: the same
    positions after every step and w′ of opposite sign. Over 30 steps at 16
    sub-steps particles reflect at the ground and cross h (the interface rule's
    uniform draws are shared), on both step paths. With the backward sign flip
    removed the identity breaks.

    So in such a column the backward run is the forward process with w′ → −w′,
    and the slow reciprocity cases below test the shared scheme's transfer
    symmetry (ρ-weighted detailed balance between cells), not a separate
    backward error. The review measured the same identity at 20,000 particles
    and 120 steps (outputs/agents/A6/review/pathwise.log). The identity holds
    with positions in the degrees frame and in the runtime's local metric frame
    (task A4)."""

    h = REGIMES[regime][0]
    frame = _pathwise_frame(frame_kind)
    zb, sb = _pathwise_run(regime, HannaScheme, forward=False, static=static, frame=frame)
    zf, sf = _pathwise_run(regime, HannaScheme, forward=True, static=static, frame=frame)
    assert torch.equal(sb["particles"], sf["particles"])
    assert torch.equal(zb, zf)
    for key in ("u_prime", "v_prime", "w_prime"):
        assert torch.equal(sb[key], -sf[key]), key
    # Both boundaries were exercised: h is crossed between steps (9 times in the stable
    # column, 108 in the convective one) and particles come within 5% of h of the ground.
    side = zb > h
    assert int((side[1:] != side[:-1]).sum()) > 0
    assert float(zb.min()) < 0.05 * h
    # Teeth: the backward drift with the forward sign is a different process.
    zm, _ = _pathwise_run(regime, NoBackwardSignFlip, forward=False, static=static, frame=frame)
    assert float((zm - zf).abs().max()) > 0.05 * h


# ---------------------------------------------------------------------------
# reciprocity: the plan's criteria (slow; GLIDE_SLOW_TESTS=1). An explicit
# release check, not part of the default suite. At the defaults the five cases
# do not all pass, and A6 stays open against the plan's criterion
# (docs/VALIDATION.md §3); nothing here is tuned to make them pass.
# ---------------------------------------------------------------------------

SLOW = os.environ.get("GLIDE_SLOW_TESTS", "") not in ("", "0", "false", "False")
slow = pytest.mark.skipif(
    not SLOW,
    reason="release check, minutes on CPU: set GLIDE_SLOW_TESTS=1 (docs/VALIDATION.md §3)",
)

N_BACK = 40_000
N_FWD = 10_000  # per source row; 13 rows
CASES: dict[str, Case] = {
    "convective_surface": Case("convective", 0, n_back=N_BACK, n_fwd=N_FWD),
    "convective_above_h": Case("convective", 10, n_back=N_BACK, n_fwd=N_FWD),
    "stable_surface": Case("stable", 0, n_back=N_BACK, n_fwd=N_FWD),
    "stable_below_h": Case("stable", 9, n_back=N_BACK, n_fwd=N_FWD),
    "stable_above_h": Case("stable", 10, n_back=N_BACK, n_fwd=N_FWD),
}
SIGN_TEETH_CASE = "convective_surface"
TEETH_CASES = {
    "no_backward_sign_flip": "convective_surface",
    "no_interface": "convective_above_h",
    "straddling_stencil": "convective_above_h",
}


def _passes(res: Result) -> bool:
    """The plan's criteria met on an adequately covered comparison (verdict
    "pass"; ``CoverageVerdict``)."""

    return res.passes


QUICK_CASE = Case("convective", 0, n_back=10_000, n_fwd=2_500, n_steps=60)


def test_removing_the_backward_sign_flip_breaks_reciprocity_quick() -> None:
    """A quick companion for the default suite (about 55 s on 8 CPU threads):
    a surface receptor in a convective boundary layer, 1 h, 10,000 backward and
    2,500 forward particles per source row. With the backward drift's sign flip
    removed, the per-cell agreement collapses; the production construction keeps
    most cells. Measured with both selection runs at seeds 0, 1, 2 (63-64 cells
    tested): production 0.89, 0.95, 0.89 of the tested cells agree, the mutant
    0.08, 0.06, 0.05 (outputs/agents/A6/revise/logs/main_quick_seeds.log). The
    bounds below (0.8 and 0.3) are this smoke check's own, not the plan's
    acceptance criterion, which the slow tests apply; the production sum is not
    asserted here because at the default 16 sub-steps it carries the scheme's
    near-surface well-mixed error (docs/VALIDATION.md §3). The exact check of
    the sign construction is
    ``test_backward_step_is_the_forward_step_with_the_velocity_negated``."""

    prod = reciprocity(QUICK_CASE)
    mutant = reciprocity(QUICK_CASE, backward_variant="no_backward_sign_flip")
    assert prod.tested.sum() >= 50 and mutant.tested.sum() >= 50
    assert prod.frac_agree >= 0.8, prod.summary()
    assert mutant.frac_agree <= 0.3, mutant.summary()


@slow
@pytest.mark.parametrize("name", list(CASES))
def test_backward_footprint_equals_forward_concentration(name: str) -> None:
    """Validation plan §3, Tier 0: at least 90% of the tested cells agree
    within their 95% noise range, and so does the sum over them, on an
    adequately covered comparison (``CoverageVerdict``): insufficient coverage
    fails."""

    res = reciprocity(CASES[name])
    print(name, res.summary())
    assert res.verdict != "insufficient", f"insufficient coverage: {res.summary()}"
    assert res.verdict == "pass", res.summary()


@slow
@pytest.mark.parametrize("variant", list(TEETH_CASES))
def test_reciprocity_fails_when_the_physics_is_broken(variant: str) -> None:
    """The companions: the same procedure fails with the backward drift's sign
    flip removed (validation plan §3), with the boundary-layer-top crossing
    rule disabled, and with the drift stencil straddling h (decision 0028). A
    companion counts as failing only on an adequately sampled comparison
    (verdict "fail"); insufficient coverage fails this test too."""

    res = reciprocity(CASES[TEETH_CASES[variant]], backward_variant=variant)
    print(variant, res.summary())
    assert res.verdict != "insufficient", f"insufficient coverage: {res.summary()}"
    assert res.detects_fault, res.summary()


def test_steady_result_with_an_empty_selection_is_insufficient() -> None:
    """The steady ``Result`` (its own fields, the shared ``CoverageVerdict``):
    an empty selection, and a single agreeing cell, are "insufficient", neither
    a pass nor a detected fault, so a companion cannot succeed on no
    comparison. Deterministic, no particles."""

    shape = (13, 23)
    ones = np.ones(shape)
    none = np.zeros(shape, dtype=bool)
    one = none.copy()
    one[0, 0] = True

    def result(tested_backward, tested):
        return Result(CASES["convective_surface"], ones, ones.copy(), tested, -0.1 * ones,
                      0.1 * ones, -1.0, 1.0, 1, tested_backward, tested)  # fmt: skip

    for res in (result(np.ones(shape, dtype=bool), none), result(none, none), result(one, one)):
        assert res.verdict == "insufficient"
        assert not res.passes and not res.detects_fault and not _passes(res)
        res.summary()
    full = np.zeros(shape, dtype=bool)
    full.flat[:MIN_TESTED_CELLS] = True
    assert result(full, full).verdict == "pass"


# ---------------------------------------------------------------------------
# row-level reciprocity across a stable h: sees the boundary-layer source rows
# ---------------------------------------------------------------------------
#
# The cell-level stable above-h case keeps only cells that >= 50 forward
# particles reach, and few forward particles from the boundary layer cross a
# stable h: the forward rule drops every boundary-layer source row, so that case
# cannot see the exchange across h. Summed over the columns, a source row has
# thousands of particles. For a receptor row R just above h and the
# boundary-layer rows S below it, reciprocity requires
# b(S)·dz_R = f(S → R)·dz_S for each row (the cell relation summed over k). In
# this steady column backward is the mirrored forward process, so the pooled
# ratio over the boundary-layer rows is the downward/upward transfer ratio of
# decision 0030, here with the forward mode for the upward leg.
#
# A diagnostic, not a test: it characterises the same quantity in the same
# column as ``test_sigma_floor_gradient.py::test_exchange_across_a_stable_top_is_symmetric``
# (decision 0030's default-suite gate), so a band calibrated on this code would
# duplicate that gate (and be circular). Its use is the per-row breakdown,
# which the pooled gate does not show (docs/VALIDATION.md §3). Run it with
# ``scripts/validation/reciprocity/run_moving_h.py --rows``.

ROW_COLUMNS = {
    # name: (h m, u* m/s, H W m-2): the reciprocity cases' stable column (floor
    # layer 1.23 m) and decision 0030's thin-floor column (0.68 m, under the stencil)
    "stable": REGIMES["stable"],
    "stable_thin_floor": (400.0, 0.45, -60.0),
}
ROW_RECEPTOR = 10  # h ... h + 40 m
ROW_SOURCES = range(6, 10)  # h − 160 ... h, the boundary-layer rows below it


@dataclass(frozen=True)
class RowCase:
    column: str
    n_back: int
    n_fwd: int  # per boundary-layer source row
    n_steps: int = 120
    dt: float = 60.0
    n_substeps: int = N_SUBSTEPS_DEFAULT
    seed: int = 0

    @property
    def grid(self) -> Grid:
        # Rows h/10 deep up to 1.3 h; one column wider than any trajectory (no k).
        # Particles then start spread far beyond the met grid in longitude; the
        # column is horizontally uniform and every field is sampled at the grid's
        # border outside it, so they see the same column (checked: σ and 1/ρ
        # identical at 0° and 5000° E).
        h = ROW_COLUMNS[self.column][0]
        edges = tuple(float(v) for v in np.arange(0.0, 1.3 * h + 1e-6, h / 10))
        return Grid(edges, 1.0e9, 0, 0)


def row_transfer(case: RowCase, *, fd_drift_gradient_only: bool = False) -> dict:
    """Row-level reciprocity across h: backward from the receptor row (h … h+40),
    forward from each boundary-layer row h−160 … h, both counting ``dt/ρ`` for
    ``n_steps`` (the cell-level procedure's counting, summed over columns).
    Returns, per source row and pooled over them, the ratio
    ``b(S)·dz_R / (f(S → R)·dz_S)`` (1 for exact reciprocity) with its standard
    error (independent particles, delta method). ``fd_drift_gradient_only``
    restores the drift gradient before decision 0030 in both directions."""

    grid = case.grid
    met = reciprocity_met(*ROW_COLUMNS[case.column])

    def scheme() -> HannaScheme:
        s = HannaScheme(n_substeps=case.n_substeps, static_substeps=False)
        s._fd_drift_gradient_only = fd_drift_gradient_only
        return s

    gen = torch.Generator().manual_seed(5000 + case.seed)
    zb = _release_heights(grid.z_edges, range(ROW_RECEPTOR, ROW_RECEPTOR + 1), case.n_back, gen)
    zf = _release_heights(grid.z_edges, ROW_SOURCES, case.n_fwd, gen)
    cb, _ = run_particles(scheme(), met, zb, forward=False, grid=grid, n_steps=case.n_steps,
                          dt=case.dt, seed=51 + case.seed)  # fmt: skip
    cf, _ = run_particles(scheme(), met, zf, forward=True, grid=grid, n_steps=case.n_steps,
                          dt=case.dt, seed=61 + case.seed)  # fmt: skip
    dz = grid.dz
    sources = list(ROW_SOURCES)
    b = cb[:, sources, 0] * dz[ROW_RECEPTOR]  # [N_b, S]
    f = cf[:, ROW_RECEPTOR, 0].view(len(sources), case.n_fwd)  # [S, N_f]
    f = f * torch.as_tensor(dz[sources], dtype=f.dtype)[:, None]

    def ratio(num: torch.Tensor, den: torch.Tensor) -> tuple[float, float]:
        r = float(num.mean() / den.mean())
        rel = (float(num.var() / num.numel()) / float(num.mean()) ** 2
               + float(den.var() / den.numel()) / float(den.mean()) ** 2) ** 0.5  # fmt: skip
        return r, r * rel

    rows = {s: ratio(b[:, i], f[i]) for i, s in enumerate(sources)}
    # Pooled: Σ_S b(S) over Σ_S f(S → R). The forward rows are independent sets of
    # n_fwd particles, so the sum of their means is the mean of row sums taken
    # across them (one particle from each row), with the right variance.
    pooled = ratio(b.sum(1), f.sum(0))
    return {"pooled": pooled, "rows": rows, "column": case.column, "seed": case.seed,
            "n_substeps": case.n_substeps, "fd_drift_gradient_only": fd_drift_gradient_only}  # fmt: skip
