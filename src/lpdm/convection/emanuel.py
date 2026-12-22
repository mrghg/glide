"""Reduced port of FLEXPART's Emanuel & Živković-Rothman (1999) convection.

This is a SIMPLIFIED faithful version of the FLEXPART scheme described in
Forster, Stohl & Seibert (2007, J. Appl. Meteorol. Climatol. 46, 403-422) and
Stohl et al. (2005, ACP 5, 2461-2474) §4.6. The full Emanuel scheme in
``convect43c.f`` is ~3000 FORTRAN lines; this version captures the key physics
in pure torch at a higher level of abstraction:

1. **Trigger** (decision 0034). FLEXPART 11's cloud-base test, without its
   memory: the surface parcel, lifted to the first level above the LCL (ICB),
   must not be 0.9 K or more *colder* than the environment there
   (``T_v_parcel(ICB) > T_v_env(ICB) − 0.9 K``, FLEXPART ``convect``
   ``TVP(ICB) <= TV(ICB) - DTMAX``), the buoyancy closure's DTMIN must be
   positive, and FLEXPART's other skip conditions apply
   (`flexpart_cloud_base_trigger_columns`). There is no CAPE floor and no
   cloud-depth check. The trigger before 0034 (``trigger="glide"``: the parcel
   at least ``trigger_dtv_k`` = 0.9 K *warmer* at ICB + 1, CAPE ≥ 50 J/kg and
   a cloud ≥ 500 m deep) stays selectable for A/B. It is GLIDE's own form:
   FLEXPART's code has the opposite sign and level, and the attribution to
   Forster et al. (2007) Eq. 34 in earlier versions could not be checked.

2. **Cloud extent.** Surface parcel continues moist-adiabatically until it
   becomes neutrally buoyant — Level of Neutral Buoyancy (LNB). The cloud
   layer is [LCL, LNB].

3. **Mass-flux matrix `fmass[i, j]`.** A NON-DIVERGENT circulation: a coherent
   boundary-layer → cloud updraft plus compensating environmental subsidence,
   so mass leaving every layer equals mass entering it. The updraft entrains
   from the BL (mass-weighted, total ``M_b``) and detrains across the cloud
   [LCL, LNB] with a linear profile; subsidence returns the same interface flux
   downward. See ``compute_mass_flux_matrix``. The cloud-base mass flux ``M_b``
   (kg m⁻² s⁻¹) closes the scheme with FLEXPART's steady-state buoyancy closure
   (decision 0033): ``M_b = 0.00833 · max(DTMIN, 0)``, with DTMIN the parcel's
   virtual-temperature excess at the LCL + 0.9 K + its mean excess below cloud.
   The matrix is a RATE, and the transition over the met interval is the exact
   ``exp(Δt·Q)`` of its generator (`generator_exponential`), so the transport per
   unit time depends on neither the vertical grid nor the cadence. The closure
   before decision 0033 (`closure="cape_velocity"`, one CFL-scaled transfer,
   `application="cfl_scaled"`) stays selectable for A/B.

4. **Particle redistribution.** FLEXPART ``calcmatrix``/``redist``: apply the
   diagonal closure (each row of ``fmassfrac`` sums to the layer air mass), then
   sample a destination level per particle from the transition matrix — the row
   for forward runs, the transposed COLUMN for backward runs. Drawn via
   cumulative sum + uniform random. Because ``fmass`` is non-divergent, both are
   valid probability distributions and leave a mass-proportional ensemble
   invariant (the well-mixed criterion). See ``_redistribute_particles``.

5. **Backward.** GLIDE runs backward, so the destination is sampled from the
   matrix COLUMN (FLEXPART ``redist`` ``ldirect=-1``) — the adjoint of the
   forward updraft: a particle that is aloft *now* is traced back to the BL air
   it came from. Non-divergence guarantees the well-mixed criterion holds in
   this direction too (Forster 2007 §3).

Documented departures from full Emanuel:
- **Detrainment profile is linear** (``_detrainment_weights``), not the Emanuel
  buoyancy-sorting spectrum (Forster 2007 Eq 35-36). This sets only WHERE the
  updraft deposits mass, not the mass-conservation structure; non-divergence is
  guaranteed by the compensating subsidence regardless of the profile shape.
- **No explicit saturated-downdraft branch** (Emanuel 1991 §4.b); the
  environmental subsidence carries the compensating return flux. Few-percent
  effect on the redistribution profile for deep cumulus.
- The closure is the steady state of FLEXPART's relaxed cloud-base mass flux,
  without its memory between calls (decision 0033), on GLIDE's surface parcel
  rather than FLEXPART's parcel-origin level NK.

Columns (task A02, decision 0023): every (lon, lat) column of the met window is
diagnosed at once (`compute_lcl_lnb_cape_columns`, `compute_mass_flux_matrices`,
[columns, levels] tensors), and each particle is moved with the matrix of its
nearest column. The single-column functions (`compute_lcl_lnb_cape`,
`compute_mass_flux_matrix`) are the reference the batched ones are tested against.
"""

from __future__ import annotations

import logging
from typing import ClassVar, NamedTuple

import numpy as np
import torch

from lpdm.convection.base import (
    ConvectionScheme,
    ConvectionState,
    register_scheme,
)
from lpdm.gpu_engine import GPUEngine
from lpdm.met_reader import HourlyMetTensors
from lpdm.phase_timers import phase

LOGGER = logging.getLogger(__name__)


# Physical constants (mirroring lpdm.turbulence.hanna to avoid drift).
GRAVITY_M_S2 = 9.80665
R_DRY_AIR_J_KG_K = 287.05
R_VAPOR_J_KG_K = 461.5
EPSILON_RD_RV = R_DRY_AIR_J_KG_K / R_VAPOR_J_KG_K  # ≈ 0.622
C_P_DRY_AIR_J_KG_K = 1005.0
L_V_J_KG = 2.5e6  # latent heat of vapourisation at 0 °C
P0_PA = 100000.0
KAPPA_POISSON = R_DRY_AIR_J_KG_K / C_P_DRY_AIR_J_KG_K  # ≈ 0.2854

# Thresholds of the trigger 'glide' (the default before decision 0034, kept for
# A/B). GLIDE's own: FLEXPART's test has the opposite sign and level (the parcel
# may be up to 0.9 K colder at ICB), and no CAPE floor or depth check.
TRIGGER_DELTA_TV_K = 0.9  # parcel at least this much warmer at LCL+1 (trigger 'glide')
MIN_CAPE_J_KG = 50.0  # CAPE floor (trigger 'glide')
CLOUD_TOP_MIN_DEPTH_M = 500.0  # minimum cloud depth (trigger 'glide')

# Mass-flux closure (Emanuel 1991, simplified). M_b = CLOSURE_C · ρ_LCL · w_buoy
# where w_buoy = √(2 · CAPE_partial). The Emanuel paper gives much more
# elaborate quasi-equilibrium closures; this is the order-of-magnitude
# approximation that gives M_b ~ 0.01–0.1 kg/m²/s for typical CAPE values.
MASS_FLUX_CLOSURE_C = 0.03
# Cap on the effective updraft velocity used in the closure (m/s). Without a
# cap, CAPE > ~500 J/kg gives w_buoy > 30 m/s and an unrealistic M_b ≫ FLEXPART's
# 0.05–0.5 kg/m²/s. Real updraft peaks are 5–15 m/s. We cap at 5 m/s (a
# representative MEAN-cell peak rather than the rare ~15 m/s extreme).
UPDRAFT_W_MAX_M_S = 5.0

# Closure options (decision 0033). `cape_velocity` is the closure above (the
# default before 0033, kept for A/B); `buoyancy` (the default) is FLEXPART's (Emanuel 4.3c as FLEXPART sets it): the cloud-base mass
# flux relaxes, each call, as CBMF <- (1 - DAMPS)·CBMF + 0.1·ALPHA·DTMIN with
# ALPHA = 0.025 and DAMPS = 0.3 (FLEXPART fixes DELT0 = DELT/3, so DAMPS does not
# depend on its time step). Its steady state is CBMF = (0.1·ALPHA/DAMPS)·DTMIN.
# DTMIN (K) is the parcel's virtual-temperature excess at the LCL, plus DTMAX
# (0.9 K), plus the mass-weighted mean excess over the sub-cloud layers.
CLOSURES = ("cape_velocity", "buoyancy")
FLEXPART_ALPHA = 0.025
FLEXPART_DAMPS = 0.3
BUOYANCY_MASS_FLUX_PER_K = 0.1 * FLEXPART_ALPHA / FLEXPART_DAMPS  # 0.00833 kg m-2 s-1 K-1
BUOYANCY_DTMAX_K = 0.9

# Trigger options (decision 0034). `glide` (the default before 0034): ΔT_v ≥
# trigger_dtv_k at the level LCL+1 (or trigger_height_above_lcl_m above the LCL),
# CAPE ≥ min_cape_j_kg, cloud depth ≥ min_cloud_depth_m. `flexpart_cloud_base`
# (the default): FLEXPART 11 `convect` without memory
# (CBMF of the previous call = 0, decision 0033): skip if the parcel at the first
# level above the LCL (ICB, GLIDE's i_lcl) is at least DTMAX = 0.9 K colder than
# the environment, if the buoyancy closure's M_b is not positive (DTMIN <= 0), or
# on FLEXPART's other skip conditions as GLIDE's columns allow them: parcel-level
# T < 250 K or q <= 0 (GLIDE's parcel is the surface level), moist static energy
# with no minimum below the top two levels (IHMIN = NL - 1), PLCL outside
# 200-2000 hPa, ICB >= NL - 1. No CAPE floor and no cloud-depth check (FLEXPART has
# neither); `trigger_dtv_k`, `min_cape_j_kg`, `min_cloud_depth_m` and
# `trigger_height_above_lcl_m` apply to `glide` only.
TRIGGERS = ("glide", "flexpart_cloud_base")
GLIDE_TRIGGER_OPTIONS = (
    "trigger_dtv_k",
    "min_cape_j_kg",
    "min_cloud_depth_m",
    "trigger_height_above_lcl_m",
)
FLEXPART_TRIGGER_DTMAX_K = 0.9
FLEXPART_PARCEL_T_MIN_K = 250.0
FLEXPART_PLCL_MIN_PA = 20000.0
FLEXPART_PLCL_MAX_PA = 200000.0
# FLEXPART `convect` constants for its moist static energy HM.
FLEXPART_CPD = 1005.7
FLEXPART_CL = 2500.0
FLEXPART_CPV = 1870.0
FLEXPART_LV0 = 2.501e6

# How the matrix is applied over the convection interval Δt (decision 0033):
# - `exponential` (default): the matrix is a rate (kg m-2 s-1) and the transition
#   over Δt is the exact exp(Δt·Q) of the rate generator Q, with no CFL scale;
# - `cfl_scaled`: one transfer of M_b·Δt, the whole matrix scaled down so no layer
#   sheds more than CFL_MAX_OUTFLUX_FRAC (the behaviour before decision 0033);
# - `substeps`: `n_substeps` transfers of M_b·Δt/n, each CFL-capped (FLEXPART's
#   900 s cadence at n = 4 on hourly meteorology).
APPLICATIONS = ("cfl_scaled", "exponential", "substeps")

# How the cloud base and top enter the mass-flux matrix (task CLOUDHT):
# - `first_above` (default, the behaviour before it): base = the first level above the
#   LCL (i_lcl), top = the first level above it with B <= 0 (i_lnb); cells 0..i_lcl-1
#   entrain, cells i_lcl..i_lnb carry the index-linear detrainment weights;
# - `interpolated`: base and top at fractional level indices (`fractional_cloud_extent_columns`),
#   and each cell entrains or detrains the part of it below the base or inside the cloud
#   (`compute_mass_flux_matrices`), so the matrix is continuous as they cross a level.
#   The top search starts at the base and includes B there (a cloud of zero depth where
#   B(base) <= 0), which is a second change: the matrix jumps as B at the base crosses 0;
# - `interpolated_skip`: the same partial cells, with the default's top search, which starts
#   at the first level above the LCL level (FLEXPART's ICB + 1, decisions 0031/0034) and
#   does not read B at the base or at i_lcl.
CLOUD_LEVEL_ASSIGNMENTS = ("first_above", "interpolated", "interpolated_skip")
FRACTIONAL_ASSIGNMENTS = ("interpolated", "interpolated_skip")
# Least depth of the detrainment profile for `interpolated`, in level-index units (one
# cell). A cloud whose parcel is not buoyant just above the LCL has zero depth; deposited
# at a point, its detrainment would jump from one cell to the next as the base crosses a
# cell bound (a whole cell's entrainment changes destination at once). Spread over one
# cell above the base, it changes linearly instead. The present rule's least cloud is one
# layer too, and the floor vanishes as the grid is refined.
FRACTIONAL_MIN_DEPTH = 1.0

# Matrix exponential of a rate generator (`generator_exponential`): scaling and
# squaring with the scaled generator's diagonal bounded by EXPM_THETA, a Taylor
# series of EXPM_TAYLOR_DEGREE terms on the non-negative shifted matrix
# (uniformisation), and at most EXPM_MAX_SQUARINGS squarings: enough for a
# Courant number Δt·(outflux/mass) up to EXPM_COURANT_MAX = EXPM_THETA·2^12 =
# 2048. Beyond it the result stays non-negative and stochastic but loses
# accuracy (1e-8 to 1e-3 at Courant 3e3–5e5, review of task CONV); such columns
# are counted (`run_diagnostics`) and logged. The buoyancy closure gives at
# most 5.6 on ERA5 over Europe (23–80 levels), the old nominal M_b at most 108.
EXPM_THETA = 0.5
EXPM_TAYLOR_DEGREE = 12
EXPM_MAX_SQUARINGS = 12
EXPM_COURANT_MAX = EXPM_THETA * 2.0**EXPM_MAX_SQUARINGS

# Column chunking of the transition matrices (task CONVMEM). Building them holds
# about ten float64 [U, Z, Z] temporaries at once (measured on the GH200; nine
# since `rate` is released early), so the columns are processed in chunks of
# at most TRANSITION_CHUNK_ELEMENTS // Z**2: 256 MiB per temporary and ~2.5 GiB in all,
# whatever U is (20,971 columns at Z = 40, 5,242 at 80, 1,787 at 137).
TRANSITION_CHUNK_ELEMENTS = 2**25


def transition_chunk_columns(n_lev: int) -> int:
    """Columns per chunk of `EmanuelReducedConvection.transition_matrices`."""

    return max(1, TRANSITION_CHUNK_ELEMENTS // (n_lev * n_lev))


# Numerical floors / ceilings.
P_MIN_PA = 1.0
T_MIN_K = 150.0
Q_MIN_KG_KG = 0.0

# CFL-style cap on the convective mass-flux matrix: no layer may shed more than
# this fraction of its air mass in a single convection event. Keeps the
# diagonal (stay) probability of the redistribution non-negative. Because the
# whole flux matrix is scaled by a single factor, non-divergence (hence the
# well-mixed property) is preserved. FLEXPART has no counterpart: convect sets
# IFLAG = 4 when its own CFL test fails, but calcmatrix accepts IFLAG = 4 and
# updates fmassfrac anyway, and it is called every lsynctime (900 s by default)
# rather than once per met window. With the `cape_velocity` closure this scale
# binds in almost every firing column, at the layer just below the LCL (decision
# 0031), which is why decision 0033 replaced it as the default.
CFL_MAX_OUTFLUX_FRAC = 0.9


# ---------------------------------------------------------------------------
# Free-function physics (testable in isolation)
# ---------------------------------------------------------------------------


def saturation_vapor_pressure(t_kelvin: torch.Tensor) -> torch.Tensor:
    """Saturation water-vapour pressure (Pa) using Bolton (1980) Eq. 10.

    Valid roughly between -35 and +35 °C; sufficient for parcel-lift CAPE in
    the lower / mid troposphere where convection initiates.
    """

    t_c = t_kelvin - 273.15
    return 611.2 * torch.exp(17.67 * t_c / (t_c + 243.5))


def specific_humidity_to_vapor_pressure(q: torch.Tensor, p_pa: torch.Tensor) -> torch.Tensor:
    """Convert specific humidity (kg/kg) to vapour pressure (Pa).

    ``e = q·p / (ε + (1−ε)·q)`` with ``ε = R_d/R_v ≈ 0.622``. Inverted from
    the standard ``q = ε·e / (p − (1−ε)·e)``.
    """

    return q * p_pa / (EPSILON_RD_RV + (1.0 - EPSILON_RD_RV) * q)


def vapor_pressure_to_specific_humidity(e_pa: torch.Tensor, p_pa: torch.Tensor) -> torch.Tensor:
    """Convert vapour pressure (Pa) to specific humidity (kg/kg)."""

    return EPSILON_RD_RV * e_pa / (p_pa.clamp(min=P_MIN_PA) - (1.0 - EPSILON_RD_RV) * e_pa)


def virtual_temperature(t_kelvin: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Virtual temperature ``T_v = T · (1 + (1/ε − 1)·q)`` (Wallace & Hobbs Eq 3.59)."""

    return t_kelvin * (1.0 + (1.0 / EPSILON_RD_RV - 1.0) * q)


def lcl_temperature_bolton(
    t_kelvin: torch.Tensor,
    q: torch.Tensor,
    p_pa: torch.Tensor,
) -> torch.Tensor:
    """Lifting condensation level temperature, Bolton (1980) Eq. 22.

    ``T_LCL = 2840 / (3.5·ln T − ln e − 4.805) + 55``, ``e`` in hPa.
    """

    e_pa = specific_humidity_to_vapor_pressure(q, p_pa).clamp(min=1.0)
    e_hpa = e_pa / 100.0
    denom = 3.5 * torch.log(t_kelvin) - torch.log(e_hpa) - 4.805
    return 2840.0 / denom.clamp(min=1e-3) + 55.0


def lcl_pressure_poisson(
    t_kelvin: torch.Tensor,
    t_lcl: torch.Tensor,
    p_pa: torch.Tensor,
) -> torch.Tensor:
    """Pressure at the LCL via Poisson: ``p_LCL = p · (T_LCL / T)^(c_p/R_d)``."""

    exponent = C_P_DRY_AIR_J_KG_K / R_DRY_AIR_J_KG_K
    return p_pa * (t_lcl / t_kelvin.clamp(min=T_MIN_K)).pow(exponent)


def potential_temperature(t_kelvin: torch.Tensor, p_pa: torch.Tensor) -> torch.Tensor:
    """Dry potential temperature ``θ = T·(p0/p)^κ``."""

    return t_kelvin * (P0_PA / p_pa.clamp(min=P_MIN_PA)).pow(KAPPA_POISSON)


def equivalent_potential_temperature(
    t_kelvin: torch.Tensor,
    q: torch.Tensor,
    p_pa: torch.Tensor,
) -> torch.Tensor:
    """Equivalent potential temperature ``θ_e ≈ θ · exp(L_v · q_sat / (c_p · T_LCL))``.

    Approximation: q at the parcel level equals q_sat at the LCL temperature
    (valid for a parcel lifted dry-adiabatically to its LCL). Sufficient for
    the parcel-lift CAPE used by the trigger and matrix here; the full Bolton
    (1980) Eq 43 adds higher-order corrections we omit (~1 K error).
    """

    t_lcl = lcl_temperature_bolton(t_kelvin, q, p_pa)
    theta = potential_temperature(t_kelvin, p_pa)
    return theta * torch.exp(L_V_J_KG * q / (C_P_DRY_AIR_J_KG_K * t_lcl.clamp(min=T_MIN_K)))


def saturation_specific_humidity(t_kelvin: torch.Tensor, p_pa: torch.Tensor) -> torch.Tensor:
    """Specific humidity at saturation: ``q_sat = ε·e_sat(T) / (p − (1−ε)·e_sat(T))``."""

    e_sat = saturation_vapor_pressure(t_kelvin)
    return vapor_pressure_to_specific_humidity(e_sat, p_pa)


def lift_parcel_moist_pseudo_adiabatic(
    theta_e_const: torch.Tensor,
    p_target_pa: torch.Tensor,
    *,
    max_iter: int = 30,
    tol_k: float = 0.01,
    t_min_k: float = 180.0,
    t_max_k: float = 350.0,
) -> torch.Tensor:
    """Solve for the temperature at ``p_target`` along the moist (pseudo-)adiabat
    with conserved θ_e.

    θ_e of a parcel at (T, p) is preserved along its moist adiabat: find ``T``
    such that ``θ_e(T, q_sat(T, p), p) == theta_e_const``. Bisection on T in
    [t_min_k, t_max_k] — robust under Clausius-Clapeyron's strong nonlinearity
    (fixed-point and Newton both fail to converge near deep-convection
    temperatures because dθ_e/dT amplifies rapidly with T).

    The default bracket [180, 350] K covers everything from polar-tropopause
    to tropical-surface; 30 bisection halvings shrink it to 170/2^30 ≈ 1.6e-7 K,
    far below `tol_k`. `theta_e_const` broadcasts against `p_target_pa`, so this
    lifts a WHOLE column (or any batch) in one call.

    The loop runs a FIXED `max_iter` iterations with NO per-iteration convergence
    check: that check was a device->host sync every iteration, and called per level
    inside `compute_lcl_lnb_cape` it dominated the convection cost on GPU (~n_lev x
    max_iter syncs per call). A fixed count is sync-free and, at 30 halvings, more
    than converged. `tol_k` is retained only for API compatibility.
    """

    del tol_k  # no early-exit convergence check (it was a per-iteration host sync)
    t_lo = torch.full_like(p_target_pa, t_min_k)
    t_hi = torch.full_like(p_target_pa, t_max_k)
    for _ in range(max_iter):
        t_mid = 0.5 * (t_lo + t_hi)
        q_sat = saturation_specific_humidity(t_mid, p_target_pa)
        theta_e_mid = equivalent_potential_temperature(t_mid, q_sat, p_target_pa)
        too_high = theta_e_mid > theta_e_const
        t_hi = torch.where(too_high, t_mid, t_hi)
        t_lo = torch.where(too_high, t_lo, t_mid)
    return 0.5 * (t_lo + t_hi)


# ---------------------------------------------------------------------------
# Mass-flux matrix (Forster 2007 Eq 35-36)
# ---------------------------------------------------------------------------


def _layer_masses_per_area(
    pressure_pa: torch.Tensor,
) -> torch.Tensor:
    """Mass per unit area for each pressure layer: m_i = (p_bot − p_top) / g.

    ``pressure_pa`` is the per-level pressure [..., Z] (one column [Z], or a
    batch of columns [C, Z]). Layer i is centred on level i: it runs between the
    pressure midpoints to its neighbouring levels (a half-bracket), so its mass
    is `|p_{i+1} - p_{i-1}|·0.5 / g` for interior levels, and the bottom (top)
    layer is the half-layer from level 0 (Z-1) to the midpoint with its
    neighbour. Returns the shape of ``pressure_pa``.

    Known issues with the option ``mass_consistent_layers`` off (the default;
    task A5A-GRID and its review): the particle placement in
    ``_redistribute_particles`` uses the interval between levels dest-1 and
    dest, not this centred layer; and the per-column pressure on the AGL grid is
    constant-extrapolated below ERA5's lowest model level, so p_0 ≈ p_1 there
    and the bottom layer's mass is near zero (the next about half its true
    value). The option replaces this function by `_cell_masses_per_area` on
    `surface_consistent_pressure` (task CONVFIX). See docs/convection.md §6.
    """

    p = pressure_pa
    dp = torch.zeros_like(p)
    dp[..., 1:-1] = 0.5 * (p[..., :-2] - p[..., 2:]).abs()
    dp[..., 0] = (p[..., 0] - p[..., 1]).abs() * 0.5
    dp[..., -1] = (p[..., -2] - p[..., -1]).abs() * 0.5
    return dp / GRAVITY_M_S2


def _cell_interface_pressure(pressure_pa: torch.Tensor) -> torch.Tensor:
    """Pressure at the bounds of each level's host cell, [..., Z + 1] (task CONVFIX).

    A particle's host layer is its nearest level, so level i's cell runs between
    the height midpoints to its neighbours; level 0's cell starts at level 0 (the
    ground) and the top level's ends at the top level. With ln p linear in height
    between levels, the pressure at a height midpoint is the geometric mean
    √(p_i p_{i+1}). Element i is the cell's lower bound (higher pressure) of
    level i, element i + 1 its upper bound.
    """

    p = pressure_pa
    mid = torch.sqrt(p[..., :-1] * p[..., 1:])
    return torch.cat([p[..., :1], mid, p[..., -1:]], dim=-1)


def _cell_masses_per_area(pressure_pa: torch.Tensor) -> torch.Tensor:
    """Air mass per unit area of each level's host cell, [..., Z] (task CONVFIX).

    ``(p(lower bound) − p(upper bound)) / g`` over the cells of
    `_cell_interface_pressure`: the mass of the cell a particle is assigned to
    and placed in, so a mass-proportional (well-mixed) ensemble of particles is
    the stationary distribution of the transition matrices. Used with the option
    ``mass_consistent_layers``, on `surface_consistent_pressure`.
    """

    pi = _cell_interface_pressure(pressure_pa)
    return (pi[..., :-1] - pi[..., 1:]).clamp(min=0.0) / GRAVITY_M_S2


def surface_consistent_pressure(
    pressure_pa: torch.Tensor,
    height_m: torch.Tensor,
    t_kelvin: torch.Tensor,
    q: torch.Tensor,
    surface_pressure_pa: torch.Tensor,
) -> torch.Tensor:
    """Per-column pressure [C, Z] with the levels below the lowest model level rebuilt.

    The reader regrids the model-level pressure onto the height grid and holds
    it constant below each column's lowest model level (about 10 m on ERA5;
    `compute_agl_regrid_weights`), so p(level 0) is the lowest model level's
    pressure, not the surface pressure. Here the levels below that model level
    get ``sp·exp(−g z / (R_d T_v))`` with level 0's T_v (itself the lowest model
    level's, by the same constant extrapolation). That is exactly the reader's
    own first segment of `model_level_pressure_pa`, from the surface to the
    lowest model level, so the profile is continuous there. The lowest model
    level's height is recovered from the same relation,
    ``z* = R_d T_v ln(sp / p_0) / g``; levels at or above it are unchanged.

    ``pressure_pa``, ``height_m``, ``t_kelvin``, ``q`` are [C, Z] with the
    surface at level 0; ``surface_pressure_pa`` is [C]. Computed in float64 and
    returned in the dtype of ``pressure_pa``. Task CONVFIX; used only inside
    convection, with the option ``mass_consistent_layers``.
    """

    p64 = pressure_pa.double()
    z64 = height_m.double()
    tv0 = virtual_temperature(t_kelvin[:, :1].double(), q[:, :1].double())  # [C, 1]
    sp = surface_pressure_pa.double().unsqueeze(1)  # [C, 1]
    scale = R_DRY_AIR_J_KG_K * tv0 / GRAVITY_M_S2  # scale height, m
    z_star = scale * torch.log((sp / p64[:, :1].clamp(min=P_MIN_PA)).clamp(min=1.0))  # [C, 1]
    p_hyd = sp * torch.exp(-z64 / scale)
    return torch.where(z64 < z_star, p_hyd, p64).to(pressure_pa.dtype)


def compute_lcl_lnb_cape(
    t_env: torch.Tensor,
    q_env: torch.Tensor,
    pressure_pa: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identify LCL and LNB indices for a surface-parcel lift, plus CAPE.

    Inputs are 1-D column profiles [Z]. Index 0 is assumed to be the SURFACE
    level (the parcel's starting state). The function returns:

    - ``i_lcl``: level index above which the parcel is saturated. ``-1`` if
      the parcel never reaches saturation within the column.
    - ``i_lnb``: level index at which the buoyant parcel becomes neutrally
      buoyant again (i.e. the cloud top, also called LFC / LNB depending on
      convention). ``-1`` if no neutral level found.
    - ``cape``: integrated buoyancy from LFC to LNB, in J/kg.
    - ``parcel_minus_env_tv_at_lcl_plus_1``: ``T_v_parcel − T_v_env`` at level
      LCL+1. Drives the trigger 'glide' (GLIDE's own form, decision 0034).

    Uses θ_e conservation along the moist adiabat: at every level above LCL
    we solve `lift_parcel_moist_pseudo_adiabatic` for the parcel temperature.
    """

    device, dtype = t_env.device, t_env.dtype
    n_lev = t_env.numel()

    # Parcel state at the surface (level 0).
    t_sfc = t_env[0]
    q_sfc = q_env[0]
    p_sfc = pressure_pa[0]

    t_lcl = lcl_temperature_bolton(
        t_sfc.unsqueeze(0), q_sfc.unsqueeze(0), p_sfc.unsqueeze(0)
    ).squeeze(0)
    p_lcl = lcl_pressure_poisson(
        t_sfc.unsqueeze(0), t_lcl.unsqueeze(0), p_sfc.unsqueeze(0)
    ).squeeze(0)

    # θ_e of the parcel (conserved along the moist adiabat).
    theta_e_parcel = equivalent_potential_temperature(
        t_sfc.unsqueeze(0),
        q_sfc.unsqueeze(0),
        p_sfc.unsqueeze(0),
    ).squeeze(0)

    # Lift the parcel through every level, VECTORISED (no per-level Python loop /
    # per-iteration host sync — that was the dominant convection cost on GPU).
    # Dry adiabat at/below LCL (θ_parcel = θ_sfc); moist adiabat above (θ_e
    # conserved). The moist lift is evaluated for the whole column at once
    # (`theta_e_parcel` broadcasts against `pressure_pa`) and discarded below the
    # LCL by the mask — cheap vs the ~n_lev × bisection-iter syncs it replaces.
    theta_sfc = potential_temperature(t_sfc.unsqueeze(0), p_sfc.unsqueeze(0)).squeeze(0)
    dry_t = theta_sfc * (pressure_pa / P0_PA).pow(KAPPA_POISSON)
    moist_t = lift_parcel_moist_pseudo_adiabatic(theta_e_parcel, pressure_pa)
    t_parcel = torch.where(pressure_pa >= p_lcl, dry_t, moist_t)

    # Virtual temperatures (parcel uses its own q_sat above LCL; environment
    # uses its actual q).
    tv_env = virtual_temperature(t_env, q_env)
    q_parcel = torch.where(
        pressure_pa >= p_lcl,
        torch.full_like(t_parcel, float(q_sfc)),
        saturation_specific_humidity(t_parcel, pressure_pa),
    )
    tv_parcel = virtual_temperature(t_parcel, q_parcel)

    buoyancy = (tv_parcel - tv_env) / tv_env.clamp(min=T_MIN_K)

    # LCL index: smallest k with p_k < p_lcl.
    below_lcl_mask = pressure_pa >= p_lcl
    if not bool((~below_lcl_mask).any()):
        i_lcl = torch.tensor(-1, dtype=torch.long, device=device)
    else:
        i_lcl = int((~below_lcl_mask).nonzero()[0].item())
        i_lcl = torch.tensor(i_lcl, dtype=torch.long, device=device)

    # Trigger diagnostic: T_v_parcel − T_v_env at level LCL+1.
    if int(i_lcl) >= 0 and int(i_lcl) + 1 < n_lev:
        i_test = int(i_lcl) + 1
        dtv_lcl_plus_1 = tv_parcel[i_test] - tv_env[i_test]
    else:
        dtv_lcl_plus_1 = torch.tensor(-1.0, device=device, dtype=dtype)

    # LNB: first level above LCL where buoyancy crosses zero from positive.
    if int(i_lcl) < 0:
        i_lnb = torch.tensor(-1, dtype=torch.long, device=device)
        cape = torch.tensor(0.0, device=device, dtype=dtype)
    else:
        i_lcl_int = int(i_lcl)
        # CAPE integration: ∫_LFC^LNB g · buoyancy dz, approximated as a sum of
        # positive buoyancy over the levels [LCL, LNB]. Between them B > 0 at
        # every level except possibly the LCL level itself, so the sum starts at
        # the LFC and negative buoyancy (CIN) is left out, not subtracted.
        # Use AGL height differences for dz; we don't have them here, so use
        # the hypsometric estimate: dz ≈ R_d·T̄·d(ln p)/g.
        dz = torch.zeros(n_lev, device=device, dtype=dtype)
        dz[1:] = (
            R_DRY_AIR_J_KG_K
            * 0.5
            * (t_env[:-1] + t_env[1:])
            * (
                torch.log(pressure_pa[:-1].clamp(min=P_MIN_PA))
                - torch.log(pressure_pa[1:].clamp(min=P_MIN_PA))
            )
            / GRAVITY_M_S2
        )
        # LNB = first level above LCL where buoyancy goes ≤ 0.
        above_lcl_neg = (buoyancy <= 0.0) & (torch.arange(n_lev, device=device) > i_lcl_int)
        if bool(above_lcl_neg.any()):
            i_lnb = int(above_lcl_neg.nonzero()[0].item())
            i_lnb = torch.tensor(i_lnb, dtype=torch.long, device=device)
        else:
            # Parcel remains buoyant through the top of the column; cap at top.
            i_lnb = torch.tensor(n_lev - 1, dtype=torch.long, device=device)
        # Positive buoyancy of the cloud [LCL, LNB] only (decision 0031): a
        # buoyant layer above the cloud top is not this cloud's energy.
        positive = buoyancy.clamp(min=0.0)
        positive[:i_lcl_int] = 0.0
        positive[int(i_lnb) + 1 :] = 0.0
        cape = (GRAVITY_M_S2 * positive * dz).sum()

    return i_lcl, i_lnb, cape, dtv_lcl_plus_1


def _detrainment_weights(
    i_lcl: int,
    i_lnb: int,
    n_lev: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Relative detrainment weight per cloud level [LCL, LNB], linear decay from
    the cloud base to the cloud top (1 at LCL → 0 at LNB).

    The full Emanuel scheme detrains according to a buoyancy-sorting spectrum
    (Forster 2007 Eq 35-36); we use the documented linear ``M``-profile
    simplification (departure #4). It sets only WHERE the coherent updraft
    deposits mass, not the mass-conservation structure — non-divergence (hence
    the well-mixed property) is guaranteed by the compensating subsidence added
    in ``compute_mass_flux_matrix`` regardless of this profile's shape.
    """

    w = torch.zeros(n_lev, device=device, dtype=dtype)
    depth = i_lnb - i_lcl
    if depth <= 0:
        return w
    for k in range(i_lcl, i_lnb + 1):
        w[k] = 1.0 - (k - i_lcl) / depth
    return w


def compute_mass_flux_matrix(
    t_env: torch.Tensor,
    q_env: torch.Tensor,
    pressure_pa: torch.Tensor,
    i_lcl: int,
    i_lnb: int,
    m_b: float,
) -> torch.Tensor:
    """Non-divergent convective mass-flux matrix ``fmass[i, j]`` (off-diagonal
    mass transported from layer ``i`` to layer ``j`` per convection event).

    Built as a coherent boundary-layer → cloud updraft plus **compensating
    environmental subsidence**, so that the total mass leaving every layer equals
    the total entering it (``Σ_j fmass[i,j] == Σ_j fmass[j,i]``). That
    non-divergence is what makes the particle redistribution preserve a
    mass-proportional (well-mixed) distribution in BOTH time directions — the
    pre-2026-07-02 matrix had updraft only (no subsidence) and violated it
    (Finding 2 of the physics review).

    Construction (levels ascending, surface at index 0; cloud = [LCL, LNB]):

    - **Entrainment** ``e[i]``: the boundary layer ``[0, LCL)`` feeds the updraft,
      shared across BL layers by air mass so the TOTAL entrained = ``m_b`` (the
      cloud-base flux). Fixes Finding 3 — previously each BL layer sourced the
      full ``m_b``, over-venting the BL by a factor of the layer count.
    - **Detrainment** ``d[j]``: the updraft deposits mass across the cloud with a
      linear-decay profile (``_detrainment_weights``), TOTAL = ``m_b``.
    - **Direct updraft** ``U[i,j] = e[i]·d[j]/m_b`` (BL source → cloud, non-local:
      this is the coherent deep-lofting transport).
    - **Compensating subsidence**: the net upward flux across the interface below
      layer ``k+1`` is ``Φ[k] = Σ_{i≤k} e[i] − Σ_{j≤k} d[j]`` (≥ 0); the
      environment sinks at the same rate, moving mass from layer ``k+1`` down to
      ``k`` (``fmass[k+1, k] += Φ[k]``).

    ``m_b`` is the cloud-base mass flux already multiplied by the event interval
    (units kg/m²). The whole matrix is finally scaled down if any layer would
    shed more than ``CFL_MAX_OUTFLUX_FRAC`` of its mass (a single scalar → keeps
    non-divergence). Returns zeros (no transport) when there is no cloud.

    The caller (``_redistribute_particles``) applies the FLEXPART diagonal
    closure and samples destinations from the matrix row (forward) or column
    (backward) — GLIDE runs backward.
    """

    device, dtype = t_env.device, t_env.dtype
    n_lev = t_env.numel()
    fmass = torch.zeros((n_lev, n_lev), device=device, dtype=dtype)

    if i_lcl < 0 or i_lnb <= i_lcl or m_b <= 0.0:
        return fmass

    m = _layer_masses_per_area(pressure_pa)  # [Z] layer air mass per unit area

    # Entrainment: BL [0, LCL) mass-weighted so Σ e = m_b (Finding 3).
    e = torch.zeros(n_lev, device=device, dtype=dtype)
    bl_total = m[:i_lcl].sum().clamp(min=1e-12)
    e[:i_lcl] = m_b * m[:i_lcl] / bl_total

    # Detrainment: cloud [LCL, LNB] linear profile so Σ d = m_b.
    w = _detrainment_weights(i_lcl, i_lnb, n_lev, device, dtype)
    w_total = w.sum().clamp(min=1e-12)
    d = m_b * w / w_total

    # Coherent updraft transfers (BL source -> cloud detrainment). row_i sum = e[i],
    # col_j sum = d[j].
    fmass = fmass + torch.outer(e, d) / m_b

    # Compensating subsidence on the sub-diagonal: Φ[k] from layer k+1 down to k.
    phi = (torch.cumsum(e, dim=0) - torch.cumsum(d, dim=0))[:-1].clamp(min=0.0)
    fmass = fmass + torch.diag(phi, -1)

    # CFL: cap the per-layer outflux fraction (single scalar scale -> preserves
    # non-divergence and keeps the redistribution's stay-probability >= 0).
    max_out_frac = (fmass.sum(dim=1) / m.clamp(min=1e-12)).max()
    if float(max_out_frac) > CFL_MAX_OUTFLUX_FRAC:
        fmass = fmass * (CFL_MAX_OUTFLUX_FRAC / max_out_frac)

    return fmass


# ---------------------------------------------------------------------------
# Every column at once (task A02)
# ---------------------------------------------------------------------------
#
# The functions below are the column-batched forms of `compute_lcl_lnb_cape`,
# the closure in `EmanuelReducedConvection` and `compute_mass_flux_matrix`.
# They take profiles of shape [C, Z] (C columns, Z levels ascending from the
# surface) and do the same arithmetic, element by element, with no Python loop
# over columns or levels. The single-column functions above stay as the
# reference: the tests check that every column of the batched result equals
# them.


def cloud_base_buoyancy_excess_columns(
    tv_parcel: torch.Tensor,
    tv_env: torch.Tensor,
    pressure_pa: torch.Tensor,
    p_lcl: torch.Tensor,
    i_lcl: torch.Tensor,
    dtmax_k: float = BUOYANCY_DTMAX_K,
) -> torch.Tensor:
    """FLEXPART's ``DTMIN`` (K) per column, [C], in GLIDE's parcel and levels.

    ``DTMIN = ΔT_v(LCL) + DTMAX + ΔT_v,PBL`` (Emanuel 4.3c as in FLEXPART's
    ``convect``): ``ΔT_v(LCL)`` is the parcel-minus-environment virtual
    temperature interpolated linearly in pressure to the LCL, between the last
    level below it (``i_lcl - 1``) and the first above (``i_lcl``);
    ``ΔT_v,PBL`` is its layer-mass-weighted mean over the sub-cloud levels
    ``[0, i_lcl)``. FLEXPART interpolates the two sides separately and
    extrapolates the environment with the parcel's lapse rate; the linear
    interpolation of the difference is the same to first order. Columns without
    an LCL (or with ``i_lcl == 0``) get ``dtmax_k + ΔT_v(level 0)``; the caller
    masks columns that do not fire.
    """

    n_col, n_lev = tv_env.shape
    k = torch.arange(n_lev, device=tv_env.device)
    dtv = tv_parcel - tv_env
    hi = i_lcl.clamp(min=1, max=n_lev - 1).unsqueeze(1)
    lo = hi - 1
    p_hi = pressure_pa.gather(1, hi).squeeze(1)
    p_lo = pressure_pa.gather(1, lo).squeeze(1)
    d_hi = dtv.gather(1, hi).squeeze(1)
    d_lo = dtv.gather(1, lo).squeeze(1)
    frac = ((p_lo - p_lcl) / (p_lo - p_hi).clamp(min=1e-6)).clamp(0.0, 1.0)
    dtv_lcl = d_lo + frac * (d_hi - d_lo)
    m = _layer_masses_per_area(pressure_pa)
    sub_cloud = k.unsqueeze(0) < i_lcl.clamp(min=1).unsqueeze(1)
    m_sub = torch.where(sub_cloud, m, torch.zeros_like(m))
    dtv_pbl = (m_sub * dtv).sum(dim=1) / m_sub.sum(dim=1).clamp(min=1e-12)
    return dtv_lcl + dtmax_k + dtv_pbl


def trigger_dtv_at_height_above_lcl(
    dtv: torch.Tensor,
    height_m: torch.Tensor,
    pressure_pa: torch.Tensor,
    p_lcl: torch.Tensor,
    i_lcl: torch.Tensor,
    dz_m: float,
) -> torch.Tensor:
    """Parcel-minus-environment ``T_v`` at ``dz_m`` above the LCL, [C] (task CONV).

    The LCL height is interpolated linearly in ``ln p`` between the levels
    bracketing ``p_lcl`` (``i_lcl - 1`` and ``i_lcl``); ``dtv`` [C, Z] is then
    interpolated linearly in height at ``z_LCL + dz_m``. Columns without an LCL,
    or whose target lies above the column top, get -1 K (no trigger), the
    convention of ``dtv_lcl_plus_1``. Static shapes, no host synchronisation.
    """

    n_col, n_lev = dtv.shape
    hi = i_lcl.clamp(min=1, max=n_lev - 1).unsqueeze(1)
    lo = hi - 1
    lp = torch.log(pressure_pa.clamp(min=P_MIN_PA))
    lp_hi, lp_lo = lp.gather(1, hi).squeeze(1), lp.gather(1, lo).squeeze(1)
    z_hi, z_lo = height_m.gather(1, hi).squeeze(1), height_m.gather(1, lo).squeeze(1)
    w = ((lp_lo - torch.log(p_lcl.clamp(min=P_MIN_PA))) / (lp_lo - lp_hi).clamp(min=1e-9)).clamp(
        0.0, 1.0
    )
    z_target = (z_lo + w * (z_hi - z_lo) + dz_m).to(height_m.dtype)
    j = torch.searchsorted(height_m.contiguous(), z_target.unsqueeze(1)).clamp(1, n_lev - 1)
    za, zb = height_m.gather(1, j - 1).squeeze(1), height_m.gather(1, j).squeeze(1)
    da, db = dtv.gather(1, j - 1).squeeze(1), dtv.gather(1, j).squeeze(1)
    f = ((z_target - za) / (zb - za).clamp(min=1e-6)).clamp(0.0, 1.0)
    out = da + f * (db - da)
    ok = (i_lcl >= 0) & (z_target <= height_m[:, -1])
    return torch.where(ok, out, torch.full_like(out, -1.0))


def flexpart_cloud_base_trigger_columns(
    t_env: torch.Tensor,
    q_env: torch.Tensor,
    height_m: torch.Tensor,
    p_lcl: torch.Tensor,
    i_lcl: torch.Tensor,
    dtv: torch.Tensor,
    dtmin: torch.Tensor,
    dtmax_k: float = FLEXPART_TRIGGER_DTMAX_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FLEXPART 11's convection trigger without memory, on GLIDE's columns: (pass, ΔT_v(ICB)), [C].

    FLEXPART ``convect`` (conv_mod.f90) with the previous call's CBMF = 0, as in
    GLIDE's steady-state closure (decision 0033). A column passes unless:

    - the parcel level has ``T < 250 K`` or ``q <= 0`` (GLIDE's parcel is level 0);
    - the moist static energy ``HM`` has no minimum below the top two levels:
      FLEXPART's ``IHMIN`` (the lowest ``HM`` among levels where it decreases,
      from the second level up) is missing or ``>= NL - 1``. ``HM`` uses
      FLEXPART's constants, ``g·z`` from the level heights, and its own
      reference temperature (level 0);
    - ``PLCL`` is outside 200-2000 hPa;
    - there is no first level above the LCL, or it is ``ICB >= NL - 1``;
    - the parcel is at least ``dtmax_k`` colder than the environment at ICB,
      ``ΔT_v(ICB) <= -dtmax_k`` (``TVP(ICB) <= TV(ICB) - DTMAX``);
    - ``DTMIN <= 0``, so the closure's ``M_b = 0.1·ALPHA·DTMIN`` is not positive.

    FLEXPART's levels ``1..NL+1`` map to GLIDE's ``0..Z-1``, so ``NL - 1`` is
    ``Z - 3``. ICB is GLIDE's ``i_lcl`` (first level with ``p < p_lcl``).
    ``dtv`` [C, Z] is the parcel-minus-environment ``T_v``. Static shapes, no host
    synchronisation.
    """

    n_lev = t_env.shape[1]
    q = q_env
    lv = FLEXPART_LV0 - (FLEXPART_CL - FLEXPART_CPV) * (t_env - 273.15)
    hm = (
        (FLEXPART_CPD * (1.0 - q) + FLEXPART_CL * q) * (t_env - t_env[:, :1])
        + lv * q
        + GRAVITY_M_S2 * (height_m - height_m[:, :1])
    )
    decreasing = torch.zeros_like(hm, dtype=torch.bool)
    decreasing[:, 1:] = hm[:, 1:] < hm[:, :-1]
    big = torch.full_like(hm, float("inf"))
    ihmin = torch.where(decreasing, hm, big).argmin(dim=1)
    top = n_lev - 3  # FLEXPART's NL - 1
    hm_ok = decreasing.any(dim=1) & (ihmin < top)
    parcel_ok = (t_env[:, 0] >= FLEXPART_PARCEL_T_MIN_K) & (q_env[:, 0] > 0.0)
    plcl_ok = (p_lcl >= FLEXPART_PLCL_MIN_PA) & (p_lcl < FLEXPART_PLCL_MAX_PA)
    icb_ok = (i_lcl >= 0) & (i_lcl < top)
    icb = i_lcl.clamp(min=0, max=n_lev - 1).unsqueeze(1)
    dtv_icb = dtv.gather(1, icb).squeeze(1)
    dtv_icb = torch.where(icb_ok, dtv_icb, torch.full_like(dtv_icb, -1.0e3))
    buoyant_enough = dtv_icb.double() > -float(dtmax_k)
    passes = parcel_ok & hm_ok & plcl_ok & icb_ok & buoyant_enough & (dtmin.double() > 0.0)
    return passes, dtv_icb


def compute_lcl_lnb_cape_columns(
    t_env: torch.Tensor,
    q_env: torch.Tensor,
    pressure_pa: torch.Tensor,
    *,
    return_extra: bool = False,
) -> tuple:
    """`compute_lcl_lnb_cape` for C columns at once.

    Inputs are [C, Z] profiles with the surface at level index 0. Returns
    ``(i_lcl, i_lnb, cape, dtv_lcl_plus_1)``, each of shape [C], with the same
    meaning and the same ``-1`` conventions as the single-column function. With
    ``return_extra`` a fifth element follows, a dict with FLEXPART's cloud-base
    buoyancy excess ``dtmin`` [C] (`cloud_base_buoyancy_excess_columns`), the
    LCL pressure ``p_lcl`` [C] and the parcel-minus-environment virtual
    temperature profile ``dtv`` [C, Z] (task CONV).
    """

    n_col, n_lev = t_env.shape
    device = t_env.device
    k = torch.arange(n_lev, device=device)

    t_sfc = t_env[:, 0]
    q_sfc = q_env[:, 0]
    p_sfc = pressure_pa[:, 0]

    t_lcl = lcl_temperature_bolton(t_sfc, q_sfc, p_sfc)
    p_lcl = lcl_pressure_poisson(t_sfc, t_lcl, p_sfc)
    theta_e_parcel = equivalent_potential_temperature(t_sfc, q_sfc, p_sfc)

    # Dry adiabat at/below the LCL, moist (θ_e conserved) above; the moist lift
    # is solved for every level of every column in one bisection.
    theta_sfc = potential_temperature(t_sfc, p_sfc)
    dry_t = theta_sfc.unsqueeze(1) * (pressure_pa / P0_PA).pow(KAPPA_POISSON)
    moist_t = lift_parcel_moist_pseudo_adiabatic(theta_e_parcel.unsqueeze(1), pressure_pa)
    below_lcl_mask = pressure_pa >= p_lcl.unsqueeze(1)
    t_parcel = torch.where(below_lcl_mask, dry_t, moist_t)

    tv_env = virtual_temperature(t_env, q_env)
    q_parcel = torch.where(
        below_lcl_mask,
        q_sfc.unsqueeze(1).expand_as(t_parcel),
        saturation_specific_humidity(t_parcel, pressure_pa),
    )
    tv_parcel = virtual_temperature(t_parcel, q_parcel)
    buoyancy = (tv_parcel - tv_env) / tv_env.clamp(min=T_MIN_K)

    # LCL index: first level with p < p_lcl (argmax returns the first maximum).
    above_lcl = ~below_lcl_mask
    has_lcl = above_lcl.any(dim=1)
    i_lcl = torch.where(
        has_lcl,
        above_lcl.to(torch.int8).argmax(dim=1),
        torch.full((n_col,), -1, dtype=torch.long, device=device),
    )

    # Trigger diagnostic at LCL+1 (-1 K when it does not exist).
    i_test = (i_lcl + 1).clamp(min=0, max=n_lev - 1).unsqueeze(1)
    dtv_at_test = (tv_parcel.gather(1, i_test) - tv_env.gather(1, i_test)).squeeze(1)
    has_test = (i_lcl >= 0) & (i_lcl + 1 < n_lev)
    dtv_lcl_plus_1 = torch.where(has_test, dtv_at_test, torch.full_like(dtv_at_test, -1.0))

    # LNB: first level above the LCL with B <= 0; the column top if none.
    above_lcl_neg = (buoyancy <= 0.0) & (k.unsqueeze(0) > i_lcl.unsqueeze(1))
    i_lnb = torch.where(
        above_lcl_neg.any(dim=1),
        above_lcl_neg.to(torch.int8).argmax(dim=1),
        torch.full((n_col,), n_lev - 1, dtype=torch.long, device=device),
    )
    i_lnb = torch.where(has_lcl, i_lnb, torch.full_like(i_lnb, -1))

    # CAPE: Σ g·max(B, 0)·dz over the cloud's levels [LCL, LNB] (decision 0031),
    # with the hypsometric layer thickness (same expression as the single column).
    dz = torch.zeros_like(t_env)
    dz[:, 1:] = (
        R_DRY_AIR_J_KG_K
        * 0.5
        * (t_env[:, :-1] + t_env[:, 1:])
        * (
            torch.log(pressure_pa[:, :-1].clamp(min=P_MIN_PA))
            - torch.log(pressure_pa[:, 1:].clamp(min=P_MIN_PA))
        )
        / GRAVITY_M_S2
    )
    positive = buoyancy.clamp(min=0.0)
    in_cloud = (k.unsqueeze(0) >= i_lcl.unsqueeze(1)) & (k.unsqueeze(0) <= i_lnb.unsqueeze(1))
    positive = torch.where(in_cloud, positive, 0.0)
    cape = (GRAVITY_M_S2 * positive * dz).sum(dim=1)
    cape = torch.where(has_lcl, cape, torch.zeros_like(cape))
    if return_extra:
        extra = {
            "dtmin": cloud_base_buoyancy_excess_columns(
                tv_parcel, tv_env, pressure_pa, p_lcl, i_lcl
            ),
            "p_lcl": p_lcl,
            "dtv": tv_parcel - tv_env,
            "buoyancy": buoyancy,
        }
        return i_lcl, i_lnb, cape, dtv_lcl_plus_1, extra
    return i_lcl, i_lnb, cape, dtv_lcl_plus_1


def fractional_cloud_extent_columns(
    pressure_pa: torch.Tensor,
    p_lcl: torch.Tensor,
    i_lcl: torch.Tensor,
    buoyancy: torch.Tensor,
    skip_first_level: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cloud base and top as fractional level indices, ``(xi_base, xi_top)``, float64 [C].

    Option ``cloud_level_assignment: interpolated`` (task CLOUDHT). ξ is the level index
    made continuous by interpolating linearly between levels (linear in height within a
    segment), so the host cell of level k is ``[k - 1/2, k + 1/2]`` in ξ.

    - ``xi_base``: the LCL, at ``p_lcl`` interpolated linearly in ln p between the levels
      either side of it (``i_lcl - 1`` and ``i_lcl``, the same profile the LCL index was
      found on); 0 when ``i_lcl == 0``. It is continuous as the LCL crosses a level.
    - ``xi_top``: the first downward zero of the buoyancy ``B`` interpolated linearly in ξ,
      searched upward from ``xi_base`` (B there interpolated between the same two levels),
      including the first level above the LCL, which `compute_lcl_lnb_cape_columns`'s top
      search skips. ``xi_top = xi_base`` where B at the base is not positive (a cloud of
      zero depth, which detrains at the base), the column top where B stays positive.

    The first-zero definition itself still jumps where a buoyancy minimum touches zero (the
    first-LNB choice, decision 0031), but not where the base or the crossing moves past a
    level. Including B at the base adds one more switch: the top falls from the first zero
    above to the base as B(ξ_b) crosses 0.

    ``skip_first_level`` (option value ``interpolated_skip``): the search for the first
    level with B <= 0 starts at ``i_lcl + 1``, as `compute_lcl_lnb_cape_columns`'s does, and
    B at the base sets no zero depth; the crossing is interpolated between that level and
    the one below it (``i_lcl``; at ``i_lcl`` itself when B there is not positive). The base
    is the same. It keeps the default's switches (the search start moves a level as the
    LCL crosses one; a minimum touching zero above), not the one at B(ξ_b) = 0. ``pressure_pa`` and ``buoyancy`` are [C, Z] with the surface at level 0;
    ``p_lcl`` and ``i_lcl`` [C]. Columns with ``i_lcl < 0`` get 0 (the caller masks them).
    Static shapes, no host synchronisation.
    """

    n_col, n_lev = buoyancy.shape
    k = torch.arange(n_lev, device=buoyancy.device)
    b = buoyancy.double()
    lp = torch.log(pressure_pa.double().clamp(min=P_MIN_PA))
    hi = i_lcl.clamp(min=1, max=n_lev - 1).unsqueeze(1)
    lo = hi - 1
    lp_lo, lp_hi = lp.gather(1, lo).squeeze(1), lp.gather(1, hi).squeeze(1)
    w = (
        (lp_lo - torch.log(p_lcl.double().clamp(min=P_MIN_PA))) / (lp_lo - lp_hi).clamp(min=1e-12)
    ).clamp(0.0, 1.0)
    b_lo, b_hi = b.gather(1, lo).squeeze(1), b.gather(1, hi).squeeze(1)
    at_ground = i_lcl <= 0
    xi_base = torch.where(at_ground, torch.zeros_like(w), lo.squeeze(1).double() + w)
    b_base = torch.where(at_ground, b[:, 0], b_lo + w * (b_hi - b_lo))

    # First level at or above i_lcl with B <= 0; the zero lies between it and the point
    # before it (the base itself when that level is i_lcl).
    start = (i_lcl.clamp(min=0) + (1 if skip_first_level else 0)).unsqueeze(1)
    neg = (b <= 0.0) & (k.unsqueeze(0) >= start)
    has_neg = neg.any(dim=1)
    first = neg.to(torch.int8).argmax(dim=1)
    first_c = first.unsqueeze(1)
    from_base = first <= i_lcl.clamp(min=0)
    prev_xi = torch.where(from_base, xi_base, (first - 1).double())
    prev_b = torch.where(from_base, b_base, b.gather(1, (first_c - 1).clamp(min=0)).squeeze(1))
    b_first = b.gather(1, first_c).squeeze(1)
    frac = (prev_b / (prev_b - b_first).clamp(min=1e-300)).clamp(0.0, 1.0)
    crossing = prev_xi + frac * (first.double() - prev_xi)
    xi_top = torch.where(has_neg, crossing, torch.full_like(crossing, float(n_lev - 1)))
    if not skip_first_level:
        xi_top = torch.where(b_base <= 0.0, xi_base, xi_top)
    valid = i_lcl >= 0
    zero = torch.zeros_like(xi_base)
    return torch.where(valid, xi_base, zero), torch.where(valid, xi_top.clamp(min=xi_base), zero)


def _cell_overlap_fraction(n_lev: int, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Fraction of each level's host cell ``[k - 1/2, k + 1/2]`` (clipped to ``[0, Z-1]``,
    so the end cells are half cells) that lies inside ``[lo, hi]`` in fractional level
    index, [C, Z] float64; ``lo``, ``hi`` are [C] (task CLOUDHT)."""

    k = torch.arange(n_lev, device=lo.device, dtype=torch.float64)
    lb = (k - 0.5).clamp(min=0.0).unsqueeze(0)
    ub = (k + 0.5).clamp(max=float(n_lev - 1)).unsqueeze(0)
    a = torch.maximum(lb, lo.double().unsqueeze(1))
    b = torch.minimum(ub, hi.double().unsqueeze(1))
    return (b - a).clamp(min=0.0) / (ub - lb)


def fractional_detrainment_shares(
    n_lev: int, xi_base: torch.Tensor, xi_top: torch.Tensor
) -> torch.Tensor:
    """Share of the detrainment in each cell, [C, Z] float64, summing to 1 (task CLOUDHT).

    The profile is the present one, linear from 1 at the base to 0 at the top, but in the
    continuous index ξ: cell k receives ∫ (ξ_t − ξ) dξ over its part of ``[ξ_b, ξ_t]``,
    divided by the whole integral ``(ξ_t − ξ_b)² / 2``. A cell wholly inside the cloud
    receives the present point weight ``1 − (k − ξ_b)/(ξ_t − ξ_b)`` (the midpoint rule is
    exact for a linear profile); the cells holding the base and the top receive their
    part. The profile's depth is floored at `FRACTIONAL_MIN_DEPTH` (one cell), so a
    cloud shallower than that detrains over the cell above its base, and the shares stay
    continuous (with a bounded slope) as the base crosses a cell bound.
    """

    k = torch.arange(n_lev, device=xi_base.device, dtype=torch.float64)
    xb = xi_base.double().unsqueeze(1)
    xt = torch.maximum(xi_top.double(), xi_base.double() + FRACTIONAL_MIN_DEPTH).unsqueeze(1)
    lb = (k - 0.5).clamp(min=0.0).unsqueeze(0)
    ub = (k + 0.5).clamp(max=float(n_lev - 1)).unsqueeze(0)
    a = torch.minimum(torch.maximum(lb, xb), xt)
    b = torch.minimum(torch.maximum(ub, xb), xt)
    share = (b - a) * (2.0 * xt - a - b)  # 2 ∫_a^b (ξ_t − ξ) dξ
    return share / share.sum(dim=1, keepdim=True).clamp(min=1e-300)


def cloud_base_mass_flux_columns(
    t_env: torch.Tensor,
    pressure_pa: torch.Tensor,
    i_lcl: torch.Tensor,
    cape: torch.Tensor,
    closure_c: float,
    w_max_m_s: float = UPDRAFT_W_MAX_M_S,
) -> torch.Tensor:
    """Cloud-base mass flux ``M_b = c·ρ_LCL·min(√(2·CAPE), w_max)`` per column,
    kg m⁻² s⁻¹, shape [C], in float64 (the closure was evaluated in Python
    floats before A02; float64 keeps the batched result identical).

    ``ρ_LCL`` uses the environment's temperature and pressure at the LCL level.
    Columns without an LCL get the value at level 0; the caller masks them.
    """

    idx = i_lcl.clamp(min=0).unsqueeze(1)
    t_lcl = t_env.gather(1, idx).squeeze(1)
    p_lcl = pressure_pa.gather(1, idx).squeeze(1)
    rho_lcl = p_lcl / (R_DRY_AIR_J_KG_K * t_lcl.clamp(min=T_MIN_K))
    w_buoy = torch.sqrt(2.0 * cape.double().clamp(min=0.0)).clamp(max=w_max_m_s)
    return closure_c * rho_lcl.double() * w_buoy


def compute_mass_flux_matrices(
    pressure_pa: torch.Tensor,
    i_lcl: torch.Tensor,
    i_lnb: torch.Tensor,
    m_b: torch.Tensor,
    cfl_max_outflux_frac: float | None = CFL_MAX_OUTFLUX_FRAC,
    layer_mass: torch.Tensor | None = None,
    xi_base: torch.Tensor | None = None,
    xi_top: torch.Tensor | None = None,
) -> torch.Tensor:
    """`compute_mass_flux_matrix` for C columns at once: returns [C, Z, Z].

    ``layer_mass`` [C, Z] (kg m⁻²) replaces the layer masses
    `_layer_masses_per_area` would take from ``pressure_pa`` (the option
    ``mass_consistent_layers`` passes the host-cell masses, task CONVFIX).

    ``xi_base``, ``xi_top`` [C] (option ``cloud_level_assignment: interpolated``, task
    CLOUDHT; `fractional_cloud_extent_columns`) replace the whole-cell geometry: cell k
    entrains in proportion to its mass times the fraction of it below ``xi_base``, and
    detrains its share of the linear profile over ``[xi_base, xi_top]``
    (`fractional_detrainment_shares`). The cell holding the base may do both; its
    self-transfer is dropped from the matrix (it moves nothing, and the matrix stays
    non-divergent). ``i_lcl``, ``i_lnb`` still decide which columns are valid.

    ``pressure_pa`` is [C, Z] (ascending from the surface); ``i_lcl``, ``i_lnb``
    are [C] level indices and ``m_b`` [C] the cloud-base mass flux already
    multiplied by the event interval (kg/m²). A column with no cloud
    (``i_lcl < 0`` or ``i_lnb <= i_lcl``) or ``m_b <= 0`` gets a zero matrix.
    Same construction as the single column: mass-weighted boundary-layer
    entrainment, linear detrainment over [LCL, LNB], their outer product, the
    compensating subsidence on the sub-diagonal, and one CFL scale per column.

    With ``cfl_max_outflux_frac=None`` there is no CFL scale: ``m_b`` may then
    be a rate (kg m⁻² s⁻¹) and the result is the rate matrix of
    `generator_exponential` (task CONV).
    """

    n_col, n_lev = pressure_pa.shape
    device, dtype = pressure_pa.device, pressure_pa.dtype
    k = torch.arange(n_lev, device=device)

    m_b = m_b.to(dtype)
    valid = (i_lcl >= 0) & (i_lnb > i_lcl) & (m_b > 0.0)
    lcl = i_lcl.clamp(min=0).unsqueeze(1)
    lnb = i_lnb.unsqueeze(1)
    mb = torch.where(valid, m_b, torch.ones_like(m_b)).unsqueeze(1)  # [C, 1]

    m = _layer_masses_per_area(pressure_pa) if layer_mass is None else layer_mass.to(dtype)

    fractional = xi_base is not None
    if fractional != (xi_top is not None):
        raise ValueError("xi_base and xi_top must be given together")
    if not fractional:
        # Entrainment: BL [0, LCL), mass-weighted so Σ e = m_b.
        in_bl = (k.unsqueeze(0) < lcl) & valid.unsqueeze(1)
        m_bl = torch.where(in_bl, m, torch.zeros_like(m))
        bl_total = m_bl.sum(dim=1, keepdim=True).clamp(min=1e-12)
        e = mb * m_bl / bl_total

        # Detrainment: linear 1 → 0 over [LCL, LNB], Σ d = m_b. The weight is
        # formed in float64, as the single-column loop formed it in Python floats.
        depth = (lnb - lcl).clamp(min=1).double()
        w64 = 1.0 - (k.unsqueeze(0) - lcl).double() / depth
        in_cloud = (k.unsqueeze(0) >= lcl) & (k.unsqueeze(0) <= lnb) & valid.unsqueeze(1)
        w = torch.where(in_cloud, w64.to(dtype), torch.zeros((), dtype=dtype, device=device))
        w_total = w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        d = mb * w / w_total
    else:
        # Option `cloud_level_assignment: interpolated` (task CLOUDHT): the part of each
        # cell below the base entrains, by mass; the part inside [xi_base, xi_top]
        # detrains its share of the linear profile.
        below = _cell_overlap_fraction(n_lev, torch.zeros_like(xi_base.double()), xi_base)
        m_bl = torch.where(valid.unsqueeze(1), m * below.to(dtype), torch.zeros_like(m))
        bl_total = m_bl.sum(dim=1, keepdim=True).clamp(min=1e-12)
        e = mb * m_bl / bl_total
        share = fractional_detrainment_shares(n_lev, xi_base, xi_top)
        d = mb * torch.where(valid.unsqueeze(1), share.to(dtype), torch.zeros_like(m))

    # Coherent updraft (BL source → cloud) and compensating subsidence.
    fmass = e.unsqueeze(2) * d.unsqueeze(1) / mb.unsqueeze(2)
    if fractional:  # the base cell's self-transfer moves nothing
        eye = torch.eye(n_lev, dtype=torch.bool, device=device)
        fmass = torch.where(eye, torch.zeros((), dtype=dtype, device=device), fmass)
    phi = (torch.cumsum(e, dim=1) - torch.cumsum(d, dim=1))[:, :-1].clamp(min=0.0)
    fmass = fmass + torch.diag_embed(phi, offset=-1)

    if cfl_max_outflux_frac is None:
        return fmass * valid.to(dtype).view(n_col, 1, 1)

    # CFL: one scale per column (keeps each column non-divergent).
    max_out_frac = (fmass.sum(dim=2) / m.clamp(min=1e-12)).max(dim=1).values
    scale = torch.where(
        max_out_frac.double() > cfl_max_outflux_frac,
        max_out_frac.reciprocal() * cfl_max_outflux_frac,
        torch.ones_like(max_out_frac),
    )
    scale = torch.where(valid, scale, torch.zeros_like(scale))
    return fmass * scale.view(n_col, 1, 1)


def rate_generator(
    fmass_rate: torch.Tensor, layer_mass: torch.Tensor, *, backward: bool
) -> torch.Tensor:
    """Generator ``Q`` [C, Z, Z] (s⁻¹) of the convective Markov chain on layers.

    ``fmass_rate[i, j]`` (kg m⁻² s⁻¹) is the mass flux from layer i to layer j,
    non-divergent. Forward: ``Q[i, j] = fmass_rate[i, j] / m_i`` off the
    diagonal; backward (the adjoint, FLEXPART ``ldirect=-1``):
    ``Q[i, j] = fmass_rate[j, i] / m_i``. The diagonal makes each row sum to
    zero. Because ``fmass_rate`` is non-divergent, ``mᵀQ = 0`` in both
    directions, so the layer-mass vector is stationary under ``exp(Δt·Q)``.
    """

    f = fmass_rate.transpose(1, 2) if backward else fmass_rate
    n_lev = f.shape[-1]
    eye = torch.eye(n_lev, dtype=torch.bool, device=f.device)
    off = torch.where(eye, torch.zeros((), dtype=f.dtype, device=f.device), f)
    q = off / layer_mass.clamp(min=1e-12).unsqueeze(2)
    return q - torch.diag_embed(q.sum(dim=2))


def generator_exponential(
    q: torch.Tensor,
    dt_s: float,
    *,
    theta: float = EXPM_THETA,
    taylor_degree: int = EXPM_TAYLOR_DEGREE,
    max_squarings: int = EXPM_MAX_SQUARINGS,
) -> torch.Tensor:
    """``exp(dt·Q)`` for a batch of rate generators ``Q`` [C, Z, Z], in float64.

    ``Q`` has non-negative off-diagonal entries and rows summing to zero
    (`rate_generator`), so ``exp(dt·Q)`` is a stochastic matrix. It is computed
    so that the result is non-negative and row-stochastic by construction, with
    static shapes and no host synchronisation (``torch.linalg.matrix_exp`` reads
    the matrix norms back to the host to choose its degree):

    1. Per column, ``s = ceil(log2(c / theta))`` (clamped to
       ``[0, max_squarings]``) where ``c = dt·max_i |Q_ii|``, the column's
       Courant number; ``B = dt·Q / 2^s``.
    2. Uniformisation: ``N = B + c_s·I`` with ``c_s = max_i |B_ii|`` is
       non-negative with rows summing to ``c_s``, and
       ``exp(B) = e^(-c_s)·Σ_k N^k/k!``. The truncated series has only
       non-negative terms; its rows are renormalised to 1 (the truncation error
       is a Poisson tail, below 1e-11 at the defaults).
    3. ``max_squarings`` squarings, each applied only to the columns that need
       it (``torch.where``), so every column gets exactly ``s`` of them.

    A column with ``Q = 0`` gets the identity.
    """

    q64 = q.double() * float(dt_s)
    n_col, n_lev, _ = q64.shape
    eye = torch.eye(n_lev, dtype=torch.float64, device=q.device).expand(n_col, n_lev, n_lev)
    rate = (-torch.diagonal(q64, dim1=1, dim2=2)).clamp(min=0.0).amax(dim=1)  # [C]
    s = torch.ceil(torch.log2((rate / theta).clamp(min=1.0))).clamp(0, max_squarings)
    b = q64 / torch.pow(2.0, s).view(n_col, 1, 1)
    c = (-torch.diagonal(b, dim1=1, dim2=2)).clamp(min=0.0).amax(dim=1).view(n_col, 1, 1)
    n_mat = (b + c * eye).clamp(min=0.0)
    term = eye.clone()
    total = eye.clone()
    for k in range(1, taylor_degree + 1):
        term = torch.bmm(term, n_mat) / float(k)
        total = total + term
    p = total / total.sum(dim=2, keepdim=True)
    for step in range(max_squarings):
        p = torch.where((s > step).view(n_col, 1, 1), torch.bmm(p, p), p)
    return p


def generator_courant(q: torch.Tensor, dt_s: float) -> torch.Tensor:
    """Courant number of each generator over ``dt_s``, [C]: ``dt·max_i |Q_ii|``,
    the largest fraction of a layer's mass exchanged per interval at the initial
    rate. `generator_exponential` is accurate up to ``EXPM_COURANT_MAX``."""

    return (-torch.diagonal(q.double(), dim1=1, dim2=2)).clamp(min=0.0).amax(dim=1) * float(dt_s)


def backward_transition_matrices_exponential(
    fmass_rate: torch.Tensor, layer_mass: torch.Tensor, dt_s: float
) -> torch.Tensor:
    """Backward transition over ``dt_s`` from a RATE matrix, [C, Z, Z], float64.

    The exact-in-time counterpart of `backward_transition_matrices`:
    ``exp(dt·Q_back)`` with ``Q_back`` the adjoint generator of `rate_generator`.
    It equals ``D⁻¹·exp(dt·Q_fwd)ᵀ·D`` (``D = diag(m)``), the time reversal of
    the forward transition, so the backward and forward chains stay adjoint as
    the Euler matrices are; no CFL scale is needed (task CONV).
    """

    q = rate_generator(fmass_rate.double(), layer_mass.double(), backward=True)
    return generator_exponential(q, dt_s)


def backward_transition_matrices(fmass: torch.Tensor, layer_mass: torch.Tensor) -> torch.Tensor:
    """Per-column transition probabilities for GLIDE's backward runs, [C, Z, Z].

    FLEXPART ``calcmatrix``/``redist`` with ``ldirect=-1``: the diagonal closure
    makes each row of ``fmassfrac`` sum to the layer mass, and a particle in
    layer i moves to layer j with probability ``fmassfrac[j, i] / m_i`` (the
    matrix column). ``layer_mass`` is [C, Z].
    """

    fmassfrac = fmass + torch.diag_embed((layer_mass - fmass.sum(dim=2)).clamp(min=0.0))
    trans = fmassfrac.transpose(1, 2)
    return (trans / layer_mass.clamp(min=1e-12).unsqueeze(2)).clamp(min=0.0)


def nearest_column_index(
    lon: torch.Tensor,
    lat: torch.Tensor,
    grid_lon: np.ndarray,
    grid_lat: np.ndarray,
) -> torch.Tensor:
    """Flat index ``iy * n_lon + ix`` of the meteorology column nearest each
    particle, on the regular grid the advection interpolates on (either axis may
    be descending). Particles beyond the edge get the edge column."""

    def nearest(vals: torch.Tensor, grid: np.ndarray) -> torch.Tensor:
        n = int(grid.size)
        if n == 1:
            return torch.zeros(vals.shape, dtype=torch.long, device=vals.device)
        first, last = float(grid[0]), float(grid[-1])
        frac = (vals.double() - first) / (last - first) * (n - 1)
        return torch.round(frac).clamp(0, n - 1).to(torch.long)

    ix = nearest(lon, np.asarray(grid_lon))
    iy = nearest(lat, np.asarray(grid_lat))
    return iy * int(np.asarray(grid_lon).size) + ix


class ColumnConvection(NamedTuple):
    """Per-column convection diagnosis for one met window (task A02).

    Profiles are [C, Z] with the surface at level 0; per-column values are [C].
    ``m_b`` is the cloud-base mass flux in kg m⁻² s⁻¹ (float64, zero where the
    column does not fire); one event moves ``m_b · interval_s`` per unit area.
    """

    t: torch.Tensor
    q: torch.Tensor
    pressure_pa: torch.Tensor
    height_m: torch.Tensor
    ascending: bool
    i_lcl: torch.Tensor
    i_lnb: torch.Tensor
    cape: torch.Tensor
    dtv_lcl_plus_1: torch.Tensor
    cloud_depth_m: torch.Tensor
    fires: torch.Tensor
    m_b: torch.Tensor
    interval_s: float
    dtmin_k: torch.Tensor | None = None  # FLEXPART's DTMIN, K (task CONV)
    # Pressure the layer masses and the placement use, Pa, [C, Z]: with the option
    # `mass_consistent_layers`, `surface_consistent_pressure` (task CONVFIX); None
    # otherwise (the layers then use `pressure_pa`, as the diagnosis does).
    layer_pressure_pa: torch.Tensor | None = None
    # Cloud base and top as fractional level indices, float64 [C], with the option
    # `cloud_level_assignment: interpolated` (task CLOUDHT,
    # `fractional_cloud_extent_columns`); None otherwise (whole cells, i_lcl and i_lnb).
    xi_base: torch.Tensor | None = None
    xi_top: torch.Tensor | None = None


def convection_interval_seconds(met_window: HourlyMetTensors) -> float:
    """Seconds between convection events: the met window's width.

    The runtime fires convection once per met window, and the reader makes
    every window one source time step wide (``reader.met_interval_seconds``:
    3,600 s on hourly ERA5, 10,800 s on a 3-hourly store), so this follows the
    store's cadence rather than assuming an hour.
    """

    interval_s = (met_window.metadata.time_end - met_window.metadata.time_start).total_seconds()
    if interval_s <= 0:
        raise ValueError(
            "Met window has non-positive duration "
            f"({met_window.metadata.time_start} -> {met_window.metadata.time_end}); "
            "cannot scale the convective mass flux."
        )
    return float(interval_s)


# ---------------------------------------------------------------------------
# Scheme class
# ---------------------------------------------------------------------------


@register_scheme
class EmanuelReducedConvection(ConvectionScheme):
    """Reduced port of FLEXPART's Emanuel & Živković-Rothman convection scheme.

    See module docstring for the algorithm and documented departures from the
    full Emanuel implementation. Configure via the ``HannaScheme``-style
    constructor kwargs (`closure_c`, `trigger_dtv_k`, etc.) wired through
    ``ConvectionConfig``.
    """

    name: ClassVar[str] = "emanuel_reduced"

    def __init__(
        self,
        *,
        closure_c: float = MASS_FLUX_CLOSURE_C,
        trigger_dtv_k: float = TRIGGER_DELTA_TV_K,
        min_cape_j_kg: float = MIN_CAPE_J_KG,
        min_cloud_depth_m: float = CLOUD_TOP_MIN_DEPTH_M,
        closure: str = "buoyancy",
        application: str = "exponential",
        n_substeps: int = 4,
        buoyancy_mass_flux_per_k: float = BUOYANCY_MASS_FLUX_PER_K,
        updraft_w_max_m_s: float = UPDRAFT_W_MAX_M_S,
        trigger_height_above_lcl_m: float | None = None,
        trigger: str = "flexpart_cloud_base",
        mass_consistent_layers: bool = False,
        cloud_level_assignment: str = "first_above",
    ) -> None:
        """Construct the scheme.

        Args:
                closure_c: cloud-base mass-flux closure constant. Higher values →
                        more aggressive convective redistribution. Default 0.03 gives
                        `M_b ~ 0.01–0.1 kg/m²/s` for typical CAPE.
                trigger_dtv_k: trigger ``glide`` only: buoyancy excess (K) at
                        LCL+1 required to fire. Default 0.9 K. GLIDE's own form:
                        FLEXPART lets the parcel be up to 0.9 K *colder* at ICB.
                min_cape_j_kg: trigger ``glide`` only: CAPE floor (J/kg).
                        Default 50 J/kg.
                min_cloud_depth_m: trigger ``glide`` only: minimum cloud depth.
                        Default 500 m.
                closure: cloud-base mass flux. ``buoyancy`` (default, decision
                        0033): FLEXPART's steady state,
                        ``buoyancy_mass_flux_per_k·max(DTMIN, 0)``.
                        ``cape_velocity`` (before 0033; ``closure_c`` and
                        ``updraft_w_max_m_s`` apply only to it):
                        ``closure_c·ρ_LCL·min(√(2·CAPE), updraft_w_max_m_s)``.
                application: ``exponential`` (default, exact ``exp(Δt·Q)`` of
                        the rate matrix), ``cfl_scaled`` (before 0033: one
                        CFL-scaled transfer per interval) or ``substeps``
                        (``n_substeps`` CFL-capped transfers per interval).
                trigger: ``flexpart_cloud_base`` (default, decision 0034:
                        FLEXPART's tests without memory,
                        `flexpart_cloud_base_trigger_columns`; it ignores
                        ``trigger_dtv_k``, ``min_cape_j_kg``,
                        ``min_cloud_depth_m`` and ``trigger_height_above_lcl_m``,
                        which FLEXPART does not have, and needs closure
                        ``buoyancy``) or ``glide`` (before 0034:
                        ``trigger_dtv_k`` at LCL+1 or at
                        ``trigger_height_above_lcl_m``, ``min_cape_j_kg`` and
                        ``min_cloud_depth_m``).
                mass_consistent_layers: task CONVFIX, default False (the
                        behaviour before it). True makes the convective layers the
                        host cells (the cells between height midpoints around each
                        level): their masses come from the pressure with the levels
                        below the lowest model level rebuilt from the surface
                        pressure (`surface_consistent_pressure`, inside convection
                        only) and interpolated in ln p to the cell bounds
                        (`_cell_masses_per_area`), and a mover is placed uniformly
                        in air mass within its destination cell. The cloud
                        diagnosis (lift, trigger, closure) is unchanged.
                cloud_level_assignment: task CLOUDHT, default ``first_above`` (the
                        behaviour before it: whole cells below the first level above
                        the LCL entrain, the index-linear detrainment runs over the
                        levels i_lcl..i_lnb). ``interpolated``: base and top at
                        fractional level indices (`fractional_cloud_extent_columns`)
                        and partial cells (`compute_mass_flux_matrices`), so the matrix
                        is continuous as they cross a level; the top search starts at the
                        base. ``interpolated_skip``: the same partial cells with the
                        default's top search (from i_lcl + 1). Trigger and M_b unchanged.
        """

        if closure_c <= 0:
            raise ValueError("closure_c must be > 0")
        if trigger_dtv_k < 0:
            raise ValueError("trigger_dtv_k must be >= 0")
        if min_cape_j_kg < 0:
            raise ValueError("min_cape_j_kg must be >= 0")
        if min_cloud_depth_m < 0:
            raise ValueError("min_cloud_depth_m must be >= 0")
        if closure not in CLOSURES:
            raise ValueError(f"closure must be one of {CLOSURES}, got {closure!r}")
        if application not in APPLICATIONS:
            raise ValueError(f"application must be one of {APPLICATIONS}, got {application!r}")
        if n_substeps < 1:
            raise ValueError("n_substeps must be >= 1")
        if buoyancy_mass_flux_per_k <= 0:
            raise ValueError("buoyancy_mass_flux_per_k must be > 0")
        if updraft_w_max_m_s <= 0:
            raise ValueError("updraft_w_max_m_s must be > 0")
        if trigger_height_above_lcl_m is not None and trigger_height_above_lcl_m <= 0:
            raise ValueError("trigger_height_above_lcl_m must be > 0 (or None)")
        if trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {TRIGGERS}, got {trigger!r}")
        if trigger != "glide" and closure != "buoyancy":
            raise ValueError(
                "trigger 'flexpart_cloud_base' (the default, decision 0034) needs closure "
                "'buoyancy' (its DTMIN > 0 test is the closure's M_b > 0); for closure "
                "'cape_velocity' set trigger 'glide'"
            )
        if not isinstance(mass_consistent_layers, bool):
            raise ValueError(
                f"mass_consistent_layers must be a bool, got {mass_consistent_layers!r}"
            )
        self.mass_consistent_layers = mass_consistent_layers
        if cloud_level_assignment not in CLOUD_LEVEL_ASSIGNMENTS:
            raise ValueError(
                f"cloud_level_assignment must be one of {CLOUD_LEVEL_ASSIGNMENTS}, "
                f"got {cloud_level_assignment!r}"
            )
        self.cloud_level_assignment = cloud_level_assignment
        self.trigger = trigger
        self.trigger_height_above_lcl_m = (
            None if trigger_height_above_lcl_m is None else float(trigger_height_above_lcl_m)
        )
        self.closure = closure
        self.application = application
        # Run totals for `run_diagnostics`, kept on the device (no host sync per
        # event): events with transition matrices, matrices built, the largest
        # Courant number and the column-events beyond EXPM_COURANT_MAX. They
        # accumulate over the scheme instance's life: the runtime builds one
        # instance per run, so they are run totals; a reused instance (tests,
        # scripts) keeps adding to them.
        self._diag: dict[str, torch.Tensor] | None = None
        self.n_substeps = int(n_substeps)
        self.buoyancy_mass_flux_per_k = float(buoyancy_mass_flux_per_k)
        self.updraft_w_max_m_s = float(updraft_w_max_m_s)
        self.closure_c = float(closure_c)
        self.trigger_dtv_k = float(trigger_dtv_k)
        self.min_cape_j_kg = float(min_cape_j_kg)
        self.min_cloud_depth_m = float(min_cloud_depth_m)
        # Per-instance state for logging (avoid spamming the log).
        self._last_log_t_alpha: float | None = None
        # Columns per chunk of `transition_matrices` (>= 1; values below 1 raise
        # there); None: `transition_chunk_columns` of the level count.
        self.chunk_columns: int | None = None

    def required_met_keys(self) -> tuple[str, ...]:
        # Specific humidity is the only key not in the baseline already (t/sp
        # are baseline and z/z_sfc come from the reader's derivation set).
        return ("t", "q")

    # ----- Public API -----

    def column_state(
        self,
        met_window: HourlyMetTensors,
        *,
        t_alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ColumnConvection:
        """Parcel lift, trigger and closure for every (lon, lat) column of the window.

        Profiles are the window's own columns, time-interpolated at ``t_alpha``
        (temperature, humidity and, when the reader supplies it, pressure),
        reordered so level 0 is the surface. No Python loop over columns.
        """

        if met_window.height_agl_m is None:
            raise ValueError(
                "EmanuelReducedConvection requires HourlyMetTensors.height_agl_m "
                "(3D geopotential height). The met reader provides it; synthetic "
                "readers must too."
            )
        interval_s = convection_interval_seconds(met_window)

        def columns(field: torch.Tensor) -> torch.Tensor:
            # [Z, Y, X] -> [C, Z], column index c = iy * n_lon + ix.
            n_lev = field.shape[0]
            return field.reshape(n_lev, -1).transpose(0, 1)

        sp_col: torch.Tensor | None = None
        if self.mass_consistent_layers and met_window.pressure_hpa is not None:
            # Per-column pressure from the reader: rebuild its levels below the
            # lowest model level from the surface pressure (task CONVFIX). Without
            # per-column pressure (synthetic windows) the level pressures are used
            # as they are.
            if "sp" not in met_window.channel_names:
                raise ValueError(
                    "convection.emanuel.mass_consistent_layers needs the surface "
                    "pressure channel 'sp' in the met window"
                )
            sp_start, sp_end = met_window.channel("sp")  # [Z, Y, X], z-broadcast
            sp_col = (
                sp_start[0].to(device=device, dtype=dtype) * (1.0 - t_alpha)
                + sp_end[0].to(device=device, dtype=dtype) * t_alpha
            ).reshape(-1)

        t_start, t_end = met_window.channel("t")
        q_start, q_end = met_window.channel("q")
        t_field = (
            t_start.to(device=device, dtype=dtype) * (1.0 - t_alpha)
            + t_end.to(device=device, dtype=dtype) * t_alpha
        )
        q_field = (
            q_start.to(device=device, dtype=dtype) * (1.0 - t_alpha)
            + q_end.to(device=device, dtype=dtype) * t_alpha
        )
        p_start, p_end = met_window.column_pressure_hpa()
        if met_window.pressure_hpa is None:
            # Level pressures, the same in every column and both hours.
            p_field = p_start.to(device=device, dtype=dtype)
        else:
            p_field = (
                p_start.to(device=device, dtype=dtype) * (1.0 - t_alpha)
                + p_end.to(device=device, dtype=dtype) * t_alpha
            )
        height_field = met_window.height_agl_m.to(device=device, dtype=dtype)

        t_col = columns(t_field)
        q_col = columns(q_field).clamp(min=Q_MIN_KG_KG)
        pressure_pa = columns(p_field) * 100.0
        height_col = columns(height_field)

        # Surface at index 0. The level order is the same in every column.
        ascending = bool(height_col[:, -1].mean() > height_col[:, 0].mean())
        if not ascending:
            t_col = t_col.flip(1)
            q_col = q_col.flip(1)
            pressure_pa = pressure_pa.flip(1)
            height_col = height_col.flip(1)
        t_col = t_col.contiguous()
        q_col = q_col.contiguous()
        pressure_pa = pressure_pa.contiguous()
        height_col = height_col.contiguous()
        layer_pressure_pa: torch.Tensor | None = None
        if self.mass_consistent_layers:
            layer_pressure_pa = (
                pressure_pa
                if sp_col is None
                else surface_consistent_pressure(pressure_pa, height_col, t_col, q_col, sp_col)
            )

        with phase("convection.lift"):
            i_lcl, i_lnb, cape, dtv, extra = compute_lcl_lnb_cape_columns(
                t_col, q_col, pressure_pa, return_extra=True
            )
        dtmin = extra["dtmin"]
        if self.trigger == "glide" and self.trigger_height_above_lcl_m is not None:
            # Grid-independent trigger level (task CONV): ΔT_v at a fixed height
            # above the LCL instead of at the level LCL + 1.
            dtv = trigger_dtv_at_height_above_lcl(
                extra["dtv"],
                height_col,
                pressure_pa,
                extra["p_lcl"],
                i_lcl,
                self.trigger_height_above_lcl_m,
            )

        # Trigger (decision 0034). Thresholds are compared in float64, as the
        # single-column code compared Python floats.
        n_lev = t_col.shape[1]
        cloud_depth_m = (
            height_col.gather(1, i_lnb.clamp(min=0, max=n_lev - 1).unsqueeze(1))
            - height_col.gather(1, i_lcl.clamp(min=0, max=n_lev - 1).unsqueeze(1))
        ).squeeze(1)
        if self.trigger == "glide":
            fires = (
                (i_lcl >= 0)
                & (i_lnb > i_lcl)
                & (cape.double() >= self.min_cape_j_kg)
                & (dtv.double() >= self.trigger_dtv_k)
                & (cloud_depth_m.double() >= self.min_cloud_depth_m)
            )
        else:
            # FLEXPART's cloud-base trigger (decision 0034): no CAPE floor;
            # `dtv` becomes ΔT_v at ICB, the first level above the LCL.
            passes, dtv = flexpart_cloud_base_trigger_columns(
                t_col, q_col, height_col, extra["p_lcl"], i_lcl, extra["dtv"], dtmin
            )
            # FLEXPART has no cloud-depth or CAPE floor; GLIDE's first-LNB depth
            # check would make this trigger depend on the vertical grid (study).
            fires = passes & (i_lnb > i_lcl)
        if self.closure == "buoyancy":
            m_b = self.buoyancy_mass_flux_per_k * dtmin.double().clamp(min=0.0)
        else:
            m_b = cloud_base_mass_flux_columns(
                t_col, pressure_pa, i_lcl, cape, self.closure_c, self.updraft_w_max_m_s
            )
        m_b = torch.where(fires, m_b, torch.zeros_like(m_b))
        xi_base: torch.Tensor | None = None
        xi_top: torch.Tensor | None = None
        if self.cloud_level_assignment in FRACTIONAL_ASSIGNMENTS:  # task CLOUDHT
            xi_base, xi_top = fractional_cloud_extent_columns(
                pressure_pa,
                extra["p_lcl"],
                i_lcl,
                extra["buoyancy"],
                skip_first_level=self.cloud_level_assignment == "interpolated_skip",
            )
        return ColumnConvection(
            t=t_col,
            q=q_col,
            pressure_pa=pressure_pa,
            height_m=height_col,
            ascending=ascending,
            i_lcl=i_lcl,
            i_lnb=i_lnb,
            cape=cape,
            dtv_lcl_plus_1=dtv,
            cloud_depth_m=cloud_depth_m,
            fires=fires,
            m_b=m_b,
            interval_s=interval_s,
            dtmin_k=dtmin,
            layer_pressure_pa=layer_pressure_pa,
            xi_base=xi_base,
            xi_top=xi_top,
        )

    @staticmethod
    def _layer_masses(cols: ColumnConvection, p_layer: torch.Tensor) -> torch.Tensor:
        """Layer masses [U, Z] for the layer pressures ``p_layer`` of some columns:
        the host-cell masses with the option ``mass_consistent_layers`` (when
        ``cols.layer_pressure_pa`` is set), else the centred half-brackets."""

        if cols.layer_pressure_pa is None:
            return _layer_masses_per_area(p_layer)
        return _cell_masses_per_area(p_layer.double()).to(p_layer.dtype)

    def column_mass_flux_matrices(self, cols: ColumnConvection) -> torch.Tensor:
        """The LEGACY CFL-scaled mass-flux matrix of every column, [C, Z, Z]
        (kg m⁻² per event: ``m_b · interval`` with the CFL scale of
        `compute_mass_flux_matrices`; zeros where no convection fires), whatever
        ``application`` is selected. For diagnostics and tests; the runtime builds
        only the columns that fire and hold active particles, with
        `transition_matrices`."""

        layer_mass = None
        if cols.layer_pressure_pa is not None:
            layer_mass = self._layer_masses(cols, cols.layer_pressure_pa)
        extra = {}
        if cols.xi_base is not None:  # option `cloud_level_assignment` (task CLOUDHT)
            extra = {"xi_base": cols.xi_base, "xi_top": cols.xi_top}
        return compute_mass_flux_matrices(
            cols.pressure_pa,
            cols.i_lcl,
            cols.i_lnb,
            (cols.m_b * cols.interval_s).to(cols.pressure_pa.dtype),
            layer_mass=layer_mass,
            **extra,
        )

    def transition_matrices(
        self,
        cols: ColumnConvection,
        idx: torch.Tensor,
        *,
        interval_s: float | None = None,
        backward: bool = True,
    ) -> torch.Tensor:
        """Transition probabilities over one convection interval for the columns
        ``idx``, [U, Z, Z], in the pressure dtype (``float64`` intermediates for
        ``exponential``). Row i is the destination distribution of a particle in
        layer i: backward (the runtime) or forward (diagnostics). ``interval_s``
        overrides the met interval (diagnostics of cadence).

        Built in chunks of at most ``chunk_columns`` columns
        (`transition_chunk_columns` when it is None) so the float64 temporaries
        stay bounded however many columns fire; the last chunk is shorter. ``U``
        is already known on the host, so chunking adds no synchronisation. Each
        matrix depends only on its own column, so the result equals the
        unchunked one."""

        n_use = int(idx.numel())
        n_lev = cols.pressure_pa.shape[1]
        chunk = self.chunk_columns
        if chunk is None:
            chunk = transition_chunk_columns(n_lev)
        elif chunk < 1:
            raise ValueError(f"chunk_columns must be None or >= 1, got {chunk}")
        if n_use <= chunk:
            return self._transition_matrices(cols, idx, interval_s=interval_s, backward=backward)
        out = torch.empty(
            (n_use, n_lev, n_lev), dtype=cols.pressure_pa.dtype, device=cols.pressure_pa.device
        )
        courant: list[torch.Tensor] = []
        for lo in range(0, n_use, chunk):
            out[lo : lo + chunk] = self._transition_matrices(
                cols,
                idx[lo : lo + chunk],
                interval_s=interval_s,
                backward=backward,
                courant_out=courant,
            )
        if courant:
            self._record_courant(torch.cat(courant))
        return out

    def _transition_matrices(
        self,
        cols: ColumnConvection,
        idx: torch.Tensor,
        *,
        interval_s: float | None,
        backward: bool,
        courant_out: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`transition_matrices` for one batch of columns, unchunked. The
        exponential path's Courant numbers go to ``courant_out`` when it is given
        (the chunked caller records them once per event), else to the run
        diagnostics directly."""

        dt = cols.interval_s if interval_s is None else float(interval_s)
        p = cols.pressure_pa[idx]
        lcl, lnb, mb = cols.i_lcl[idx], cols.i_lnb[idx], cols.m_b[idx]
        if cols.layer_pressure_pa is None:
            layer_mass = _layer_masses_per_area(p).clamp(min=1e-6)
            m_entrain = None  # `compute_mass_flux_matrices` takes them from `p`
        else:  # option `mass_consistent_layers` (task CONVFIX)
            layer_mass = self._layer_masses(cols, cols.layer_pressure_pa[idx]).clamp(min=1e-6)
            m_entrain = layer_mass
        dtype = p.dtype
        # The cloud extent keywords only with the option (task CLOUDHT), so the call is
        # the same as before it without.
        geom = (
            {}
            if cols.xi_base is None
            else {"xi_base": cols.xi_base[idx], "xi_top": cols.xi_top[idx]}
        )
        if self.application == "exponential":
            # The layer-mass keyword only with the option, so the call is the
            # same as before task CONVFIX without it.
            extra = {} if m_entrain is None else {"layer_mass": m_entrain.double()}
            rate = compute_mass_flux_matrices(
                p.double(), lcl, lnb, mb.double(), cfl_max_outflux_frac=None, **extra, **geom
            )
            q = rate_generator(rate, layer_mass.double(), backward=backward)
            del rate
            if backward:
                courant = generator_courant(q, dt)
                if courant_out is None:
                    self._record_courant(courant)
                else:
                    courant_out.append(courant)
            return generator_exponential(q, dt).to(dtype)
        n = self.n_substeps if self.application == "substeps" else 1
        extra = {} if m_entrain is None else {"layer_mass": m_entrain}
        fmass = compute_mass_flux_matrices(p, lcl, lnb, (mb * (dt / n)).to(dtype), **extra, **geom)
        if backward:
            step = backward_transition_matrices(fmass, layer_mass)
        else:
            fmassfrac = fmass + torch.diag_embed((layer_mass - fmass.sum(dim=2)).clamp(min=0.0))
            step = (fmassfrac / layer_mass.unsqueeze(2)).clamp(min=0.0)
        out = step
        for _ in range(n - 1):
            out = torch.bmm(out, step)
        return out

    def _record_courant(self, courant: torch.Tensor) -> None:
        """Accumulate the run's exponential-path diagnostics on the device."""

        if self._diag is None:
            zero = torch.zeros((), dtype=torch.float64, device=courant.device)
            self._diag = {
                "events": zero.clone(),
                "matrices": zero.clone(),
                "courant_max": zero.clone(),
                "beyond_cap": zero.clone(),
            }
        d = self._diag
        d["events"] += 1.0
        d["matrices"] += float(courant.numel())
        if courant.numel() > 0:
            d["courant_max"] = torch.maximum(d["courant_max"], courant.max())
            d["beyond_cap"] += (courant > EXPM_COURANT_MAX).sum().double()

    def run_diagnostics(self) -> dict[str, object] | None:
        """Run totals of the convective transition for run_metadata.json (decision
        0033): events and matrices built with the exponential, the largest Courant
        number met and how many column-events (one column in one convection
        event; a column firing in several events counts once per event) exceeded
        ``EXPM_COURANT_MAX`` (accurate only to ~1e-3 beyond it). One host read per call; ``None`` if no
        exponential transition was built."""

        out: dict[str, object] = {
            "closure": self.closure,
            "trigger": self.trigger,
            "application": self.application,
            "mass_consistent_layers": self.mass_consistent_layers,
            "cloud_level_assignment": self.cloud_level_assignment,
            "expm_courant_max": EXPM_COURANT_MAX,
        }
        if self._diag is None:
            return out
        d = {k: float(v) for k, v in self._diag.items()}
        out.update(
            {
                "exponential_events": int(d["events"]),
                "exponential_matrices": int(d["matrices"]),
                "courant_max": d["courant_max"],
                "columns_beyond_courant_cap": int(d["beyond_cap"]),
            }
        )
        if d["beyond_cap"] > 0:
            LOGGER.warning(
                "convection: %d column-events had a Courant number above %.0f (max %.0f); "
                "their exponential is accurate only to ~1e-3",
                int(d["beyond_cap"]),
                EXPM_COURANT_MAX,
                d["courant_max"],
            )
        return out

    def maybe_convect(
        self,
        particles: torch.Tensor,
        state: ConvectionState,
        met_window: HourlyMetTensors,
        *,
        t_alpha: float,
        dt_seconds: float,
        active_mask: torch.Tensor,
        engine: GPUEngine,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, ConvectionState]:
        if not bool(torch.any(active_mask)):
            return particles, state
        device, dtype = engine.device, engine.dtype

        # 1-3) Parcel lift, trigger and closure in every column. The `convection.*`
        # sub-phases are charged to the run's phase timers when those are on.
        with phase("convection.columns"):
            cols = self.column_state(met_window, t_alpha=t_alpha, device=device, dtype=dtype)
            fire_idx = cols.fires.nonzero().squeeze(1)
            n_fire = int(fire_idx.numel())
        if n_fire == 0:
            return particles, state

        # 4) The columns the active particles are in. Matrices are built only for
        # columns that fire and hold at least one active particle: a matrix is
        # [Z, Z] (137 x 137 on ERA5 model levels), so building one for every
        # firing column of a summer EUROPE window (~150,000 columns) would take
        # tens of GB for columns no particle uses. Each particle's matrix is the
        # same as when every firing column's was built (the construction is
        # column by column).
        with phase("convection.matrices"):
            n_col = cols.fires.numel()
            # Particle and grid positions in the engine's horizontal frame (task A4;
            # affine in lon and lat, so the nearest column is the same column).
            frame = engine.frame
            particle_col = nearest_column_index(
                particles[:, 0],
                particles[:, 1],
                frame.x_from_lon(np.asarray(met_window.metadata.lon, dtype=np.float64)),
                frame.y_from_lat(np.asarray(met_window.metadata.lat, dtype=np.float64)),
            )
            occupied = torch.zeros(n_col, dtype=torch.bool, device=device)
            occupied[particle_col[active_mask]] = True
            use_idx = (cols.fires & occupied).nonzero().squeeze(1)
            n_use = int(use_idx.numel())

            # 5) Mass-flux matrices of the occupied firing columns (kg/m² per event:
            # the flux times the met interval, which follows the store's cadence).
            if n_use > 0:
                # [U, Z, Z]; `application` picks the exact exponential of the
                # rate (the default), one CFL-scaled transfer, or sub-steps.
                prob = self.transition_matrices(cols, use_idx)
            else:
                # No active particle under convection: nothing moves, and (as when
                # no particle is eligible) no random number is drawn.
                prob = torch.zeros((0, 0, 0), dtype=dtype, device=device)

        with phase("convection.redistribute"):
            # 6) Each particle is moved with the matrix of the column it is in.
            col_slot = torch.full((n_col,), -1, dtype=torch.long, device=device)
            col_slot[use_idx] = torch.arange(n_use, device=device)
            particle_slot = col_slot[particle_col]
            particles_out, n_displaced = self._redistribute_particles(
                particles=particles,
                eligible=active_mask & (particle_slot >= 0),
                particle_col=particle_col,
                particle_slot=particle_slot,
                height_col=cols.height_m,
                prob=prob,
                generator=generator,
                device=device,
                dtype=dtype,
                layer_pressure_col=cols.layer_pressure_pa,
            )

        with phase("convection.log"):
            if LOGGER.isEnabledFor(logging.INFO):
                fired_cape = cols.cape[fire_idx]
                LOGGER.info(
                    "Emanuel convection at %s: fires in %d / %d columns "
                    "(CAPE median %.0f, max %.0f J/kg; M_b max %.3f kg/m²/s; interval %.0f s); "
                    "%d hold active particles. Displaced %d / %d active particles.",
                    met_window.metadata.time_start,
                    n_fire,
                    n_col,
                    float(fired_cape.median()),
                    float(fired_cape.max()),
                    float(cols.m_b.max()),
                    cols.interval_s,
                    n_use,
                    n_displaced,
                    int(active_mask.sum().item()),
                )
        return particles_out, state

    # ----- Particle redistribution -----

    @staticmethod
    def _redistribute_particles(
        *,
        particles: torch.Tensor,
        eligible: torch.Tensor,
        particle_col: torch.Tensor,
        particle_slot: torch.Tensor,
        height_col: torch.Tensor,
        prob: torch.Tensor,
        generator: torch.Generator | None,
        device: torch.device,
        dtype: torch.dtype,
        layer_pressure_col: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Redistribute eligible particles, each with its own column's transition matrix.

        Follows FLEXPART ``calcmatrix`` / ``redist`` (backward, ``ldirect=-1``):
        ``prob[s, i, j]`` is the probability that a particle in layer ``i`` of
        firing column ``s`` moves to layer ``j`` (`backward_transition_matrices`).
        A particle's host layer is its column's level nearest its height; it
        draws a destination from that row by cumulative sum and a uniform number.
        Particles that draw their own layer keep their position. Only altitude
        changes; lon/lat/weight are untouched.

        Where a mover lands:

        - ``layer_pressure_col`` None (the default, the behaviour before task
          CONVFIX): uniformly in height between levels ``dest - 1`` and
          ``dest``, the interval below the destination level (at exactly the
          ground when ``dest`` is 0). This is not the cell the layer masses and
          the host rule describe (task A5A-GRID).
        - ``layer_pressure_col`` [C, Z] given (option ``mass_consistent_layers``):
          uniformly in air mass within the destination level's host cell, between
          the height midpoints to its neighbours (level 0: from the ground to the
          midpoint; the top level: from the midpoint to the top level). The
          pressure at a cell bound is the geometric mean of the levels' (ln p
          linear in height, `_cell_interface_pressure`), the drawn pressure is
          mapped to height by ln-p interpolation, and the cell's mass is
          `_cell_masses_per_area` of the same pressures, so a mass-proportional
          ensemble stays mass-proportional. One uniform per mover either way.

        ``eligible`` marks active particles in a firing column; ``particle_slot``
        maps each particle to its column's index in ``prob`` (-1: no matrix);
        ``height_col`` is [C, Z], ascending.
        """

        n = particles.shape[0]
        n_lev = height_col.shape[1]
        out = particles.clone()

        sel = eligible.nonzero().squeeze(1)
        if int(sel.numel()) == 0:
            return out, 0

        # Host level: nearest level of the particle's own column.
        heights = height_col[particle_col[sel]]  # [S, Z]
        z_particles = out[sel, 2].contiguous()
        idx_upper = (
            torch.searchsorted(heights, z_particles.unsqueeze(1))
            .squeeze(1)
            .clamp(min=1, max=n_lev - 1)
        )
        idx_lower = idx_upper - 1
        z_lo = heights.gather(1, idx_lower.unsqueeze(1)).squeeze(1)
        z_hi = heights.gather(1, idx_upper.unsqueeze(1)).squeeze(1)
        host = torch.where((z_particles - z_lo) < (z_hi - z_particles), idx_lower, idx_upper)

        # Destination distribution (includes the stay-diagonal).
        probs = prob[particle_slot[sel], host]  # [S, Z]
        probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
        cum = probs.cumsum(dim=1)

        # One uniform per particle (all N, so the random stream does not depend
        # on which columns fire).
        u = (
            torch.rand(n, generator=generator, device=device, dtype=dtype)
            if generator is not None
            else torch.rand(n, device=device, dtype=dtype)
        )
        dest = torch.searchsorted(cum, u[sel].unsqueeze(1)).squeeze(1).clamp(max=n_lev - 1)

        moved = dest != host
        n_moved = int(moved.sum().item())
        if n_moved > 0:
            u_within = (
                torch.rand(n, generator=generator, device=device, dtype=dtype)
                if generator is not None
                else torch.rand(n, device=device, dtype=dtype)
            )
            if layer_pressure_col is None:
                z_lo_d = heights.gather(1, (dest - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
                z_hi_d = heights.gather(1, dest.unsqueeze(1)).squeeze(1)
                z_new = z_lo_d + u_within[sel] * (z_hi_d - z_lo_d)
            else:
                z_new = EmanuelReducedConvection._place_in_cell_by_mass(
                    heights, layer_pressure_col, particle_col[sel], dest, u_within[sel]
                ).to(dtype)
            out[sel, 2] = torch.where(moved, z_new, z_particles)

        return out, n_moved

    @staticmethod
    def _place_in_cell_by_mass(
        heights: torch.Tensor,
        layer_pressure_col: torch.Tensor,
        col: torch.Tensor,
        dest: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """Heights [S] drawn uniformly in air mass within each destination cell.

        ``heights`` [S, Z] are the particles' column heights, ``layer_pressure_col``
        [C, Z] the layer pressures of all columns, ``col`` [S] each particle's
        column, ``dest`` [S] its destination level and ``u`` [S] uniforms in
        [0, 1). The cell of level d runs from pressure √(p_{d-1} p_d) (p_0 for
        d = 0) down to √(p_d p_{d+1}) (p_top for the top level); the drawn
        pressure is mapped to height by ln-p interpolation in the half cell it
        falls in, so the result stays within [z_{d-1/2}, z_{d+1/2}]. Float64
        intermediates; no host synchronisation (task CONVFIX).
        """

        n_lev = heights.shape[1]
        flat = layer_pressure_col.reshape(-1)
        base = col * n_lev
        dm1 = (dest - 1).clamp(min=0)
        dp1 = (dest + 1).clamp(max=n_lev - 1)

        def _lnp(idx: torch.Tensor) -> torch.Tensor:
            # Gather first, then take the log: only the movers' values.
            return torch.log(flat[idx].double().clamp(min=P_MIN_PA))

        lp_m, lp_d, lp_p = _lnp(base + dm1), _lnp(base + dest), _lnp(base + dp1)
        z_m = heights.gather(1, dm1.unsqueeze(1)).squeeze(1).double()
        z_d = heights.gather(1, dest.unsqueeze(1)).squeeze(1).double()
        z_p = heights.gather(1, dp1.unsqueeze(1)).squeeze(1).double()
        # Cell bounds in pressure (Pa); dm1 == dest at level 0 and dp1 == dest at
        # the top, so the bound collapses onto the level there.
        p_bot = torch.exp(0.5 * (lp_m + lp_d))
        p_top = torch.exp(0.5 * (lp_d + lp_p))
        p_new = p_bot - u.double() * (p_bot - p_top)
        lp_new = torch.log(p_new.clamp(min=P_MIN_PA))
        tiny = 1e-12
        # Lower half cell (p_new above p_d): between level d-1 and d.
        f_lo = ((lp_new - lp_d) / (lp_m - lp_d).clamp(min=tiny)).clamp(0.0, 0.5)
        # Upper half cell: between level d and d+1.
        f_hi = ((lp_d - lp_new) / (lp_d - lp_p).clamp(min=tiny)).clamp(0.0, 0.5)
        return torch.where(lp_new > lp_d, z_d - f_lo * (z_d - z_m), z_d + f_hi * (z_p - z_d))
