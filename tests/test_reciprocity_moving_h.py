"""Forward–backward reciprocity with a moving boundary-layer top (Tier 0; task A6).

``tests/test_reciprocity.py`` compares GLIDE's backward footprint with a forward
run in a *steady*, horizontally uniform column. There the backward step is, bit
for bit, the forward step with w′ → −w′, so the comparison tests the sign
construction and the transfer symmetry the two directions share, not the
backward formulation. Here the meteorology varies in time: the boundary-layer
depth h, u*, the heat flux, the wind and the free-troposphere shear change
from hour to hour, so σ_u, σ_v, σ_w change in time on both sides of h and h
moves past fixed heights. A backward run from t_r sees that meteorology in
reverse order, so it is no longer the mirror of the forward run from t_s
(``test_backward_is_not_the_mirror_of_forward_when_h_moves``), and reciprocity
tests the time reversal of the time-varying met and the velocity carry across
a moving h (decision 0028 item 3).

**What reciprocity requires when the met varies in time** (derived). Let p be
the forward transition density of the (position, velocity) process and
P_a(x, u, t) = ρ(x) g(u; x, t) the well-mixed state, g Gaussian with the local
σ(x, t). The well-mixed condition with its non-stationary term (Thomson 1987;
in GLIDE the carry, ``_carry_velocities``) makes P_a a solution of the forward
Kolmogorov equation for all t; this needs ρ steady (no mean vertical motion
here), which the column keeps by holding temperature and pressure fixed while
h, u*, H and the wind move. The backward model is the time reversal of the
forward process about P_a, with kernel
q(x_s, u_s, t_s | x_r, u_r, t_r) = p(x_r, u_r, t_r | x_s, u_s, t_s) P_a(x_s, u_s, t_s) / P_a(x_r, u_r, t_r)
(Flesch, Wilson & Yee 1995, whose derivation never uses stationarity).
Integrating over velocities drawn from g at each start (g(·; t_s) forward,
g(·; t_r) backward):

    V_R · E_b[ 1{X(t_s) ∈ S} / ρ(X(t_s)) ] = V_S · E_f[ 1{X(t_r) ∈ R} / ρ(X(t_r)) ]

where the backward particles start uniform in the receptor cell R at t_r and the
forward ones uniform in the source cell S at t_s, and V are the cell volumes
(here row depths). It relates *one source time and one receptor time*: a
forward run fixes t_s and a backward run fixes t_r, so with time-varying met
residence times summed over many t_r (forward) and many t_s (backward) are no
longer comparable, as they are in the steady case. The maps here are
therefore snapshots, the positions at the other end time. Each direction steps
the same met: the step between t and t + Δt uses the met at t + Δt/2 in both
directions (the production backward runtime evaluates the met at the step's
midpoint, ``main._advection_alpha_wind_mean``), so the backward run steps the
same piecewise met in reverse order.

**Procedure**: as ``tests/test_reciprocity.py`` (validation plan §3, Tier 0):
selection runs in both directions with their own seeds keep the cells at least
50 different particles reach in both, each map is bootstrapped over its own
particles, and the case passes if at least 90% of the tested cells agree within
their 95% noise range and so does the sum. Results are in docs/VALIDATION.md §3
and ``scripts/validation/reciprocity/run_moving_h.py``.

**Results** (40,000 backward and 10,000 forward particles per row, 3 seeds;
outputs/agents/A6/v2/moving_h/; measured): at 64 sub-steps 5 of 6 runs pass
(the sixth one cell short); at the default 16 the entrained receptor passes in
2 of 3 seeds and the surface receptor in none, its sum 1–3% high, as in the
same procedure with the met held steady (the near-surface well-mixed error is
the leading explanation; a smaller time-handling error is not excluded).
Without the carry 0.38 of the cells agree; with the met read in the wrong
order 0.12. The slow tests are a release check, like those of
``test_reciprocity.py``; nothing is tuned to make them pass.

**Coverage.** The verdict (``MovingResult.verdict``) is "insufficient" when
too few cells survive both selection rules (MIN_TESTED_CELLS), and a pass
also needs the forward rule to have excluded at most MAX_EXCLUDED_SENSITIVITY
of the backward-selected sensitivity; insufficient coverage fails both the
production cases and the planted-fault checks. The constants are
provisional (docs/VALIDATION.md §3).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import pytest
import torch
from test_reciprocity import (
    CP,
    GRAVITY,
    KAPPA,
    LAT0,
    LON0,
    M_PER_DEG_LON,
    P0_PA,
    T0,
    THETA0_K,
    Grid,
    _negated_wind,
    _release_heights,
    eulerian_sigmas,
)

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _advect_active_particles, _step_window_time
from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata
from lpdm.turbulence import HannaScheme
from lpdm.turbulence.hanna import N_SUBSTEPS_DEFAULT

FT_N = 0.01  # s-1, above the mixed layer (steady)
FT_SHEAR_BASE_M = 1400.0  # base of the sheared layer (fixed, above every h)
Z_MIXED_M = 300.0  # θ constant below this (steady): below every h of the profile


@dataclass(frozen=True)
class MetProfile:
    """Hour-boundary values of a horizontally uniform column; linear in time
    within each hour (the window's start and end fields). ``ft_shear`` is the
    wind shear (s-1) in a fixed layer 1400-1700 m, above every h of the
    profile: with N = 0.01 s-1 the free-troposphere closure there is at its
    floor for shear under 0.02 s-1 (the critical Richardson number 0.25) and
    turbulent above it, so σ above h changes from window to window too (the
    closure is evaluated at each window's midpoint)."""

    blh: tuple[float, ...] = (450.0, 650.0, 1050.0, 1350.0)
    ustar: tuple[float, ...] = (0.2, 0.3, 0.35, 0.4)
    shf: tuple[float, ...] = (40.0, 120.0, 200.0, 220.0)
    u_surface: tuple[float, ...] = (2.0, 3.0, 3.0, 4.0)
    u_top: tuple[float, ...] = (4.0, 5.0, 6.0, 7.0)
    ft_shear: tuple[float, ...] = (0.0, 0.04, 0.045, 0.03)

    @property
    def hours(self) -> int:
        return len(self.blh) - 1


MORNING = MetProfile()
STEADY = MetProfile(  # the same column held at its t_r values: for comparison only
    blh=(1350.0,) * 4, ustar=(0.4,) * 4, shf=(220.0,) * 4, u_surface=(4.0,) * 4,
    u_top=(7.0,) * 4, ft_shear=(0.03,) * 4,
)  # fmt: skip


def _levels() -> np.ndarray:
    return np.unique(np.concatenate([np.arange(0.0, 2000.0 + 1e-6, 20.0),
                                     np.linspace(2000.0, 4000.0, 11)]))  # fmt: skip


def _thermo(level: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steady hydrostatic temperature (K) and pressure (hPa) at ``level``: θ
    constant up to Z_MIXED_M, buoyancy frequency FT_N above (so ρ is steady)."""

    dtheta_dz = FT_N**2 * THETA0_K / GRAVITY
    top = float(level[-1])
    zf = np.linspace(0.0, top, 20001)
    th_f = THETA0_K + dtheta_dz * np.clip(zf - Z_MIXED_M, 0.0, None)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (1 / th_f[1:] + 1 / th_f[:-1]) * np.diff(zf))])
    pi = 1.0 - GRAVITY / CP * np.interp(level, zf, integ)
    theta = THETA0_K + dtheta_dz * np.clip(level - Z_MIXED_M, 0.0, None)
    return theta * pi, P0_PA * pi ** (1.0 / KAPPA) / 100.0


def _fields_at(prof: MetProfile, i: int, level: np.ndarray, t_k: np.ndarray) -> torch.Tensor:
    """The channel stack ``[C, Z, Y, X]`` at hour boundary ``i``."""

    h = prof.blh[i]
    u = (prof.u_surface[i] + (prof.u_top[i] - prof.u_surface[i]) * np.clip(level / h, 0.0, 1.0)
         + prof.ft_shear[i] * np.clip(level - FT_SHEAR_BASE_M, 0.0, 300.0))  # fmt: skip
    shape = (level.size, 4, 5)

    def col(v):
        return torch.as_tensor(v, dtype=torch.float32).view(-1, 1, 1).expand(shape).contiguous()

    zeros = torch.zeros(shape, dtype=torch.float32)
    chans = [col(u), zeros, zeros, torch.full(shape, h), torch.full(shape, P0_PA), col(t_k),
             zeros, torch.full(shape, prof.ustar[i]), torch.full(shape, prof.shf[i])]  # fmt: skip
    return torch.stack(chans, dim=0)


CHANNELS = ("u", "v", "w", "blh", "sp", "t", "q", "ustar", "shf")


def moving_h_windows(prof: MetProfile = MORNING) -> list[HourlyMetTensors]:
    """One hourly window per hour of ``prof``, starting at T0, as the runtime
    reads them: window k holds the fields at hours k and k + 1."""

    level = _levels()
    t_k, p_hpa = _thermo(level)
    fields = [_fields_at(prof, i, level, t_k) for i in range(prof.hours + 1)]
    height = torch.as_tensor(level, dtype=torch.float32).view(-1, 1, 1).expand(level.size, 4, 5)
    out = []
    for k in range(prof.hours):
        md = MetFieldMetadata(
            lon=np.linspace(-3.0, 3.0, 5),
            lat=np.linspace(LAT0 - 2.0, LAT0 + 2.0, 4),
            level=level,
            pressure_level_hpa=p_hpa,
            time_start=T0 + timedelta(hours=k),
            time_end=T0 + timedelta(hours=k + 1),
            variable_units=dict.fromkeys(CHANNELS, "1"),
        )
        out.append(HourlyMetTensors(hour_start=fields[k], hour_end=fields[k + 1], metadata=md,
                                    channel_names=CHANNELS, height_agl_m=height.contiguous()))  # fmt: skip
    return out


def _window_at(windows: list[HourlyMetTensors], t_s: float) -> tuple[int, float]:
    """Window index and time weight of ``t_s`` seconds after T0."""

    k = min(int(t_s // 3600.0), len(windows) - 1)
    return k, (t_s - 3600.0 * k) / 3600.0


def run_snapshot(
    scheme: HannaScheme,
    windows: list[HourlyMetTensors],
    z0: torch.Tensor,
    *,
    forward: bool,
    grid: Grid,
    n_steps: int,
    dt: float,
    seed: int,
    met_time_reversed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integrate particles released uniformly over x in [0, dx] at heights ``z0``
    from t_s = T0 forward, or from t_r = T0 + n_steps·dt backward, to the other
    end, through the production step (``main._advect_active_particles`` then
    ``HannaScheme.step``); the step over [t, t + dt] uses the met at t + dt/2 in
    either direction. Velocities start from the Eulerian Gaussian at the start
    time and position (``sigma_last`` = that σ, so the first step's carry takes
    them to the first step's met).

    ``met_time_reversed`` (planted fault, backward only): step i of the backward
    run uses the met of forward step i, i.e. the meteorology's time axis runs
    the wrong way.

    Returns, per particle, the flat cell index ``row · n_k + (k − k_min)`` of its
    end position (−1 outside the grid) and its ``1/ρ_d`` there; k is
    ``floor(x/dx)`` forward and ``−floor(x/dx)`` backward, as in
    ``test_reciprocity.run_particles``."""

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
    t_total = n_steps * dt
    advect_windows = [_negated_wind(w) for w in windows] if forward else windows

    def met_time(i: int) -> float:  # seconds after T0 of step i's met
        fwd_time = (i + 0.5) * dt
        return fwd_time if (forward or met_time_reversed) else t_total - fwd_time

    start_k, start_a = _window_at(windows, 0.0 if forward else t_total)
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    sig = eulerian_sigmas(scheme, windows[start_k], particles[:, :3], engine, t_alpha=start_a)
    state["u_prime"] = sig[:, 0] * torch.randn(n)
    state["v_prime"] = sig[:, 1] * torch.randn(n)
    state["w_prime"] = sig[:, 2] * torch.randn(n)
    state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    for i in range(n_steps):
        # The step's later end: the production runtime picks the window with
        # `main._step_window_time` and the time weight in `_advect_active_particles`
        # (both at the step's midpoint, t_cursor − dt/2; pinned for the runtime in
        # tests/test_main_runtime.py).
        t_cursor = T0 + timedelta(seconds=met_time(i) + 0.5 * dt)
        t_window = (_step_window_time(t_cursor, dt) - T0).total_seconds()
        k, _ = _window_at(windows, t_window)
        particles, t_alpha, _ = _advect_active_particles(
            engine, engine.device, particles, advect_windows[k], t_cursor, dt, torch.float32
        )
        particles, state = scheme.step(
            particles=particles, state=state, met_window=windows[k], t_alpha=t_alpha,
            dt_seconds=dt, active_mask=active, engine=engine,
        )  # fmt: skip
    scheme._forward_in_time = False
    inv_rho = ParticleDryAirDensity("cpu").inverse_density(
        particles[:, :3], windows[0], 0.0, engine
    )
    z_edges = torch.as_tensor(grid.z_edges, dtype=torch.float32)
    row = torch.bucketize(particles[:, 2].contiguous(), z_edges, right=True) - 1
    col = torch.floor((particles[:, 0] - LON0) / dlon).to(torch.int64)
    k = col if forward else -col
    ok = (row >= 0) & (row < grid.n_rows) & (k >= grid.k_min) & (k <= grid.k_max)
    cell = torch.where(ok, row * grid.n_k + (k - grid.k_min), torch.full_like(row, -1))
    return cell, inv_rho.double()


# ---------------------------------------------------------------------------
# mutations for the teeth
# ---------------------------------------------------------------------------


class NoCarry(HannaScheme):
    """The velocity carry across outer steps removed (decision 0028 item 3): u′,
    v′, w′ are kept as they are when σ at the particle changes between steps."""

    @staticmethod
    def _carry_velocities(u_p, v_p, w_p, sigma_last, sigma_u, sigma_v, sigma_w):
        return u_p, v_p, w_p


VARIANTS: dict[str, type[HannaScheme]] = {"production": HannaScheme, "no_carry": NoCarry}


# ---------------------------------------------------------------------------
# the comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MovingCase:
    """One receptor row at t_r = T0 + n_steps·dt, sources at t_s = T0."""

    receptor_row: int
    n_back: int
    n_fwd: int  # per source row
    profile: MetProfile = MORNING
    n_steps: int = 180
    dt: float = 60.0
    n_substeps: int = N_SUBSTEPS_DEFAULT
    row_m: float = 100.0
    top_m: float = 1700.0
    dx_m: float = 6000.0
    k_min: int = -1
    k_max: int = 20
    seed: int = 0

    @property
    def grid(self) -> Grid:
        edges = tuple(float(v) for v in np.arange(0.0, self.top_m + 1e-6, self.row_m))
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


@dataclass
class MovingResult:
    case: MovingCase
    backward: np.ndarray  # [rows, k]: V_R · E_b[1{X(t_s) in S} / ρ] for source cell (row, k)
    forward: np.ndarray  # [rows, k]: V_S · E_f[1{X(t_r) in R} / ρ] from source cell (row, k)
    tested: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    sum_lo: float
    sum_hi: float
    tested_backward: np.ndarray
    tested_forward: np.ndarray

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

    def row_ratios(self) -> list[float | None]:
        """Backward / forward summed over each source row's tested cells."""

        out = []
        for r in range(self.tested.shape[0]):
            t = self.tested[r]
            out.append(round(float(self.backward[r, t].sum() / self.forward[r, t].sum()), 4)
                       if t.any() else None)  # fmt: skip
        return out

    def summary(self) -> dict:
        f = self.forward[self.tested].sum()
        rel = (round(self.sum_lo / f, 5), round(self.sum_hi / f, 5)) if f > 0 else None
        return dict(
            receptor_row=self.case.receptor_row,
            n_substeps=self.case.n_substeps,
            verdict=self.verdict,
            n_tested=self.n_tested,
            excluded_fraction=round(self.excluded_fraction, 4),
            sum_ratio_backward_selected=round(self.sum_ratio_backward_selected, 5),
            n_selected_backward=int(self.tested_backward.sum()),
            n_selected_forward=int(self.tested_forward.sum()),
            frac_agree=round(self.frac_agree, 4),
            sum_ratio=round(self.sum_ratio, 5),
            sum_range_rel=rel,
            sum_ok=self.sum_ok,
            passes=self.passes,
            row_ratios=self.row_ratios(),
            coverage_by_row=self.coverage_by_row(),
        )


def _boot_dev(cell: torch.Tensor, weight: torch.Tensor, n_cells: int, n_boot: int,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Mean over particles of ``weight · 1{cell}`` per cell, and bootstrap
    resamples of it minus the mean, ``[B, n_cells]`` (each particle is in one
    cell, so a resample is an ``index_add`` of its multinomial counts)."""

    n = cell.numel()
    ok = cell >= 0
    mean = torch.zeros(n_cells, dtype=torch.float64).index_add_(0, cell[ok], weight[ok]) / n
    w = torch.as_tensor(rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot), dtype=torch.float64)
    boot = torch.zeros(n_boot, n_cells, dtype=torch.float64)
    boot.index_add_(1, cell[ok], w[:, ok] * weight[ok])
    return mean.numpy(), (boot / n - mean).numpy()


_FWD_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _forward_runs(case: MovingCase, variant: str, selection: bool):
    """Forward runs from every source row at t_s (``n_fwd`` particles per row),
    cached: one run serves every receptor row. Returns ``(cell, 1/ρ)`` per
    particle, rows of sources in blocks of ``n_fwd``."""

    key = (replace(case, receptor_row=0), variant, selection)
    if key not in _FWD_CACHE:
        grid = case.grid
        gen = torch.Generator().manual_seed((3000 if selection else 1000) + case.seed)
        z0 = _release_heights(grid.z_edges, range(grid.n_rows), case.n_fwd, gen)
        _FWD_CACHE[key] = run_snapshot(
            VARIANTS[variant](n_substeps=case.n_substeps, static_substeps=False),
            moving_h_windows(case.profile), z0, forward=True, grid=grid,
            n_steps=case.n_steps, dt=case.dt, seed=(41 if selection else 11) + case.seed,
        )  # fmt: skip
    return _FWD_CACHE[key]


def moving_reciprocity(case: MovingCase, *, variant: str = "production",
                       met_time_reversed: bool = False, n_boot: int = 400) -> MovingResult:  # fmt: skip
    """The validation plan's four steps for one receptor row of a moving-h
    case. ``variant`` applies to both directions (the carry is part of the
    physics both share); ``met_time_reversed`` to the backward runs only."""

    grid = case.grid
    windows = moving_h_windows(case.profile)
    rr, nk, nrow = case.receptor_row, grid.n_k, grid.n_rows
    n_cells = nrow * nk

    def backward(seed: int):
        gen = torch.Generator().manual_seed(2000 + seed)
        z0 = _release_heights(grid.z_edges, range(rr, rr + 1), case.n_back, gen)
        return run_snapshot(
            VARIANTS[variant](n_substeps=case.n_substeps, static_substeps=False), windows, z0,
            forward=False, grid=grid, n_steps=case.n_steps, dt=case.dt, seed=seed,
            met_time_reversed=met_time_reversed,
        )  # fmt: skip

    rng = np.random.default_rng(7 + case.seed)
    cb, wb = backward(21 + case.seed)
    b_mean, b_dev = _boot_dev(cb, wb, n_cells, n_boot, rng)
    cs, _ = backward(31 + case.seed)
    ok = cs >= 0
    tested_backward = (np.bincount(cs[ok].numpy(), minlength=n_cells) >= 50).reshape(nrow, nk)

    # Forward: from source row S, keep the particles that end in receptor row rr;
    # their cell index becomes the column k.
    cf, wf = _forward_runs(case, variant, selection=False)
    cfs, _ = _forward_runs(case, variant, selection=True)
    scale = grid.dz / grid.dz[rr]  # V_S / V_R
    forward = np.zeros((nrow, nk))
    f_dev = np.zeros((n_boot, nrow, nk))
    tested_forward = np.zeros((nrow, nk), dtype=bool)
    for s in range(nrow):
        sl = slice(s * case.n_fwd, (s + 1) * case.n_fwd)
        c = cf[sl]
        c = torch.where((c >= rr * nk) & (c < (rr + 1) * nk), c - rr * nk, torch.full_like(c, -1))
        m, d = _boot_dev(c, wf[sl], nk, n_boot, rng)
        forward[s], f_dev[:, s] = m * scale[s], d * scale[s]
        c = cfs[sl]
        sel = (c >= rr * nk) & (c < (rr + 1) * nk)
        tested_forward[s] = np.bincount((c[sel] - rr * nk).numpy(), minlength=nk) >= 50
    backward_map = b_mean.reshape(nrow, nk)
    dev = b_dev.reshape(n_boot, nrow, nk) - f_dev
    tested = tested_backward & tested_forward
    lo, hi = np.percentile(dev, [2.5, 97.5], axis=0)
    sum_lo, sum_hi = np.percentile(dev[:, tested].sum(axis=1), [2.5, 97.5])
    return MovingResult(case, backward_map, forward, tested, lo, hi, float(sum_lo),
                        float(sum_hi), tested_backward, tested_forward)  # fmt: skip


# ---------------------------------------------------------------------------
# default suite
# ---------------------------------------------------------------------------


def _mirror_heights(prof: MetProfile, *, forward: bool, n: int = 2000, n_steps: int = 20):
    """Heights after ``n_steps`` from the same start, backward with noise η and
    forward with −η and negated start velocities (the pathwise construction of
    ``test_reciprocity``), in a still column with the time-varying met."""

    windows = [_still(w) for w in moving_h_windows(prof)]
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    if forward:

        class _Neg(GPUEngine):
            def update_langevin_velocity(self, w_prime, t_lagrangian, sigma_w2, dt_seconds,
                                         noise=None, drift=0.0):  # fmt: skip
                if noise is None:
                    noise = -torch.randn_like(w_prime)
                return super().update_langevin_velocity(
                    w_prime, t_lagrangian, sigma_w2, dt_seconds, noise=noise, drift=drift
                )

        engine = _Neg(device="cpu", dtype=torch.float32)
    scheme = HannaScheme(n_substeps=N_SUBSTEPS_DEFAULT, static_substeps=False)
    scheme._forward_in_time = forward
    gen = torch.Generator().manual_seed(5)
    p = torch.zeros(n, 4)
    p[:, 1] = LAT0
    p[:, 2] = 1500.0 * torch.rand(n, generator=gen)
    p[:, 3] = 1.0 / n
    # Start both at the same met time (the start of the run each direction steps
    # first), so only the order of the later met differs.
    t_total = prof.hours * 3600.0
    t0 = 0.0 if forward else t_total
    k0, a0 = _window_at(windows, t0)
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    sig = eulerian_sigmas(scheme, windows[k0], p[:, :3], engine, t_alpha=a0)
    eta0 = torch.randn(n, 3, generator=gen)
    sign = -1.0 if forward else 1.0
    for i, key in enumerate(("u_prime", "v_prime", "w_prime")):
        state[key] = sign * sig[:, i] * eta0[:, i]
    state["sigma_last"] = sig.clone()
    torch.manual_seed(11)
    for i in range(n_steps):
        t = (i + 0.5) * 60.0 if forward else t_total - (i + 0.5) * 60.0
        k, a = _window_at(windows, t)
        p, state = scheme.step(p, state, windows[k], a, 60.0, torch.ones(n, dtype=torch.bool),
                               engine)  # fmt: skip
    return p[:, 2].clone()


def _still(met: HourlyMetTensors) -> HourlyMetTensors:
    idx = [met.channel_names.index(c) for c in ("u", "v", "w")]
    s, e = met.hour_start.clone(), met.hour_end.clone()
    s[idx] = 0.0
    e[idx] = 0.0
    return replace(met, hour_start=s, hour_end=e)


def test_backward_is_not_the_mirror_of_forward_when_h_moves() -> None:
    """In a steady column backward is the forward process with w′ → −w′, bit for
    bit (``test_reciprocity``). With the met varying in time it is not: from the
    same start, the backward run (met from t_r back) and the mirrored forward run
    (met from t_s on) part ways, so the moving-h reciprocity case tests more
    than the sign construction. The control: with the meteorology held steady
    the same two runs agree exactly."""

    zb = _mirror_heights(STEADY, forward=False)
    zf = _mirror_heights(STEADY, forward=True)
    assert torch.equal(zb, zf)
    zb = _mirror_heights(MORNING, forward=False)
    zf = _mirror_heights(MORNING, forward=True)
    assert float((zb - zf).abs().median()) > 10.0


# ---------------------------------------------------------------------------
# slow: the plan's criteria (GLIDE_SLOW_TESTS=1)
# ---------------------------------------------------------------------------

SLOW = os.environ.get("GLIDE_SLOW_TESTS", "") not in ("", "0", "false", "False")
slow = pytest.mark.skipif(
    not SLOW,
    reason="release check, minutes on CPU: set GLIDE_SLOW_TESTS=1 (docs/VALIDATION.md §3)",
)

N_BACK = 40_000
N_FWD = 10_000
MOVING_CASES: dict[str, MovingCase] = {
    "moving_h_surface": MovingCase(0, n_back=N_BACK, n_fwd=N_FWD),
    "moving_h_entrained": MovingCase(7, n_back=N_BACK, n_fwd=N_FWD),
}
FAULT_CASE = "moving_h_entrained"
# Expected failures at the default 16 sub-steps, with their regression bound.
# Measured (outputs/agents/A6/v2/moving_h/, seeds 0-2): surface 0.882-0.912 of
# the cells agree, sum ratio 1.011-1.026 (the steady control: 1.028); at 64
# sub-steps 0.996-1.010. The band contains 1 and the measured values.
EXPECTED_FAIL_AT_16 = {
    "moving_h_surface": "sum 1-3% high at 16 sub-steps: the near-surface well-mixed error, "
    "also in the steady control (docs/VALIDATION.md §3)",
}
SURFACE_SUM_BAND = (0.99, 1.05)


@slow
@pytest.mark.parametrize("name", list(MOVING_CASES))
def test_moving_h_backward_footprint_equals_forward_concentration(name: str) -> None:
    """Validation plan §3, Tier 0, on the moving-h column at the default 16
    sub-steps: at least 90% of the tested cells agree within their 95% noise
    range, and so does the sum.

    The surface receptor is an expected failure at 16 sub-steps: its sum is
    1–3% high, as in the same procedure with the met held steady (the
    near-surface well-mixed error, module docstring). It is marked xfail
    imperatively (``pytest.xfail``, non-strict: a pass is a pass, so a lucky
    seed cannot flake as XPASS) only after a regression bound in the style of
    ``test_reciprocity.QUICK_CASE`` has been asserted: at least 0.8 of the
    cells agree and the sum ratio lies in SURFACE_SUM_BAND. A marker-style
    ``xfail`` would also swallow a failure of that bound. Insufficient
    coverage (MIN_TESTED_CELLS, MAX_EXCLUDED_SENSITIVITY) fails, never xfails.
    Release reporting must list the surface receptor's expected failure
    explicitly (docs/VALIDATION.md §3, release checklist)."""

    res = moving_reciprocity(MOVING_CASES[name])
    print(name, res.summary())
    assert res.verdict != "insufficient", f"insufficient coverage: {res.summary()}"
    if name in EXPECTED_FAIL_AT_16:
        assert res.frac_agree >= 0.8, res.summary()
        assert SURFACE_SUM_BAND[0] <= res.sum_ratio <= SURFACE_SUM_BAND[1], res.summary()
        if res.verdict == "fail":
            pytest.xfail(EXPECTED_FAIL_AT_16[name])
    assert res.verdict == "pass", res.summary()


@slow
@pytest.mark.parametrize("fault", ["no_carry", "met_time_reversed"])
def test_moving_h_reciprocity_fails_when_the_time_handling_is_broken(fault: str) -> None:
    """The same procedure fails without the velocity carry (both directions) and
    with the backward run reading the met in forward order. A fault counts as
    detected only on an adequately sampled comparison: insufficient coverage
    fails this test too."""

    case = MOVING_CASES["moving_h_entrained"]
    if fault == "no_carry":
        res = moving_reciprocity(case, variant="no_carry")
    else:
        res = moving_reciprocity(case, met_time_reversed=True)
    print(fault, res.summary())
    assert res.verdict != "insufficient", f"insufficient coverage: {res.summary()}"
    assert res.detects_fault, res.summary()


# ---------------------------------------------------------------------------
# the verdict logic itself (default suite, deterministic, no particles)
# ---------------------------------------------------------------------------


def _synthetic_result(tested_backward: np.ndarray, tested: np.ndarray, *,
                      disagree: np.ndarray | None = None, sum_ok: bool = True) -> MovingResult:  # fmt: skip
    """A ``MovingResult`` with unit maps: every cell's 95% range is ±0.1 and the
    backward map equals the forward one except at ``disagree`` (+0.5)."""

    shape = tested.shape
    forward = np.ones(shape)
    backward = np.ones(shape)
    if disagree is not None:
        backward[disagree] += 0.5
    # The sum's 95% range: wide, or excluding the (zero) difference.
    sum_lo, sum_hi = (-1e9, 1e9) if sum_ok else (1.0, 2.0)
    return MovingResult(
        MovingCase(0, n_back=1, n_fwd=1), backward, forward, tested, -0.1 * forward,
        0.1 * forward, sum_lo, sum_hi, tested_backward, tested,
    )  # fmt: skip


def test_empty_selection_is_insufficient_not_a_detected_fault() -> None:
    """With no tested cell the agreement fraction is undefined: the verdict is
    "insufficient", which is neither a pass nor a detected fault."""

    none = np.zeros((4, 10), dtype=bool)
    res = _synthetic_result(np.ones((4, 10), dtype=bool), none)
    assert res.verdict == "insufficient"
    assert not res.passes and not res.detects_fault
    res = _synthetic_result(none, none)
    assert res.verdict == "insufficient" and not res.detects_fault
    res.summary()  # does not raise on an empty selection


def test_one_surviving_cell_is_insufficient_even_if_it_agrees() -> None:
    sel = np.zeros((4, 10), dtype=bool)
    sel[0, 0] = True
    res = _synthetic_result(sel, sel)
    assert res.frac_agree == 1.0 and res.sum_ok
    assert res.verdict == "insufficient" and not res.passes


def test_verdict_needs_cells_and_sensitivity_coverage() -> None:
    """At MIN_TESTED_CELLS agreeing cells the verdict is a pass, one fewer is
    insufficient (even with disagreement); with enough cells but more than
    MAX_EXCLUDED_SENSITIVITY of the backward-selected sensitivity dropped by
    the forward rule an agreeing comparison is insufficient, a disagreeing one
    a detected fault."""

    sel = np.zeros((4, 10), dtype=bool)
    sel.flat[:MIN_TESTED_CELLS] = True
    assert _synthetic_result(sel, sel).verdict == "pass"
    fewer = sel.copy()
    fewer.flat[MIN_TESTED_CELLS - 1] = False
    assert _synthetic_result(fewer, fewer).verdict == "insufficient"
    assert _synthetic_result(fewer, fewer, sum_ok=False).verdict == "insufficient"
    wide = np.ones((4, 10), dtype=bool)  # 40 backward-selected cells, 20 tested: 50% excluded
    res = _synthetic_result(wide, sel)
    assert res.excluded_fraction == 0.5 and res.verdict == "insufficient"
    # ... but a disagreement on 20 adequately sampled cells is a detection
    # whatever was excluded.
    res = _synthetic_result(wide, sel, sum_ok=False)
    assert res.verdict == "fail" and res.detects_fault
    bad = np.zeros((4, 10), dtype=bool)
    bad.flat[:3] = True  # 3 of 20 outside: 85% agree
    res = _synthetic_result(sel, sel, disagree=bad)
    assert res.verdict == "fail" and res.detects_fault
    assert _synthetic_result(sel, sel, sum_ok=False).verdict == "fail"
    rows = _synthetic_result(wide, sel).coverage_by_row()
    assert [r["n_tested"] for r in rows] == [10, 10, 0, 0]
    assert [r["excluded_fraction"] for r in rows] == [0.0, 0.0, 1.0, 1.0]
