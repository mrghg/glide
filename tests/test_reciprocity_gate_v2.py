"""A proposed reciprocity gate (task RECIPGATE; docs/validation/reciprocity-gate.md).

A PROPOSAL alongside ``tests/test_reciprocity.py``, which it does not change:
the present gate's cases, criterion, tolerances and markers are untouched, and
nothing here alters what that gate reports. Whether to adopt this gate is the
human's decision (dev/decisions/0046, proposed); task A6 stays open.

**What changes against the present gate.**

- *The true mirror.* The forward reference runs in the step arrangement whose
  time reverse is the backward run's (``simulation.step_splitting``, decision
  0044 proposed): backward ``advect_first`` against forward
  ``turbulence_first``, ``symmetric`` against ``symmetric``. The present test
  runs both in the same order, which differ along the wind by
  Δt·[U(z_source) − U(z_receptor)] (docs/validation/step-splitting.md §2).
- *A statistic with an analytic null, pooled over seeds.* The section is cut
  into 20 fixed blocks (row groups × column groups, ``BLOCK_ROWS`` and
  ``BLOCK_COLS``). Per block the backward-minus-forward difference ``d`` is
  pooled over the seeds' particles, its covariance ``Σ`` estimated from the same
  particles (backward: over the backward particles; forward: within each source
  row, rows independent), and ``T² = dᵀ Σ⁻¹ d`` is set against χ²(B) on the
  blocks both arms sample (at least ``MIN_CONTRIBUTORS`` particles each). The
  total over every cell is a two-sided z. No selection runs.
- *A coverage rule with no blind side.* A block that one arm samples and the
  other does not gets a one-sided presence test: each particle's contribution to
  a block is bounded (``c_max``, the whole run's residence), so under
  reciprocity the sparse arm's count of contributing particles is at least
  Poisson with mean N·m/c_max, m the dense arm's block mass (less two standard
  errors); too few rejects. Blocks neither arm samples must hold at most
  ``MAX_UNTESTED_MASS`` of either arm's total, else the verdict is
  "insufficient".
- *Pathwise identities with sheared wind* (default suite, exact): the sign
  construction of the whole step in every arrangement, and the time reversal of
  the advection along recorded turbulent paths in the mirror arrangement.

The family false-positive rate is ``ALPHA_CASE`` = 0.2% per case (block χ²
0.1%, total 0.05%, presence 0.05%), at most 1% for the five cases (union
bound). Calibration, power against planted faults and the run time are in
docs/validation/reciprocity-gate.md.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import pytest
import torch
from test_reciprocity import (
    CASES,
    LAT0,
    LON0,
    M_PER_DEG_LON,
    REGIMES,
    T0,
    Case,
    HannaScheme,
    NoBackwardSignFlip,
    NoInterface,
    StraddlingStencil,
    _bootstrap_deviation,
    _negated_wind,
    _NegatedNoiseEngine,
    _release_heights,
    eulerian_sigmas,
    reciprocity_met,
    run_particles,
)

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _advect_active_particles
from lpdm.turbulence.base import advection_legs
from lpdm.turbulence.hanna import N_SUBSTEPS_DEFAULT

# ---------------------------------------------------------------------------
# configurations and test-local faults (nothing here reaches src/ behaviour)
# ---------------------------------------------------------------------------

SPLITS = {"AV": "advect_first", "TF": "turbulence_first", "SYM": "symmetric"}
MIRROR = {"AV": "TF", "TF": "AV", "SYM": "SYM"}


class DriftError(HannaScheme):
    """Both backward drift pieces (−½∂σ_w²/∂z and −(σ_w²/ρ)∂ρ/∂z) scaled by
    ``1 + drift_error``; forward runs unchanged. A mis-scaled backward term."""

    drift_error = 0.0

    def _vertical_coefficients(self, z_agl, density_fields, **ck):
        out = list(super()._vertical_coefficients(z_agl, density_fields, **ck))
        if not self._forward_in_time:
            out[7] = out[7] * (1.0 + self.drift_error)
            out[8] = out[8] * (1.0 + self.drift_error)
        return tuple(out)


class Valve(HannaScheme):
    """The boundary-layer top as a partial one-way valve, in both directions: a
    crossing of h from below to above in the run's own time direction that the
    production rule transmits is reflected instead (z → 2h − z, w′ → −w′) with
    probability ``valve_p``. Its draws come from a private generator, so the
    global stream (and every path up to the first valve event) is unchanged."""

    valve_p = 0.0
    valve_seed = 0

    def _cross_interface(self, z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas):
        out, w_out, u_out, v_out = super()._cross_interface(
            z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas
        )
        if not hasattr(self, "_valve_gen"):
            self._valve_gen = torch.Generator().manual_seed(self.valve_seed)
        z_to = xyz[:, 2]
        up = (z_from.clamp(min=self.z_ubl_m) <= blh) & (out[:, 2].clamp(min=self.z_ubl_m) > blh)
        hit = up & (torch.rand(z_to.shape, generator=self._valve_gen) < self.valve_p)
        out = out.clone()
        out[:, 2] = torch.where(hit, torch.minimum(2.0 * blh - z_to, blh), out[:, 2])
        return (out, torch.where(hit, -w_p, w_out), torch.where(hit, u_p, u_out),
                torch.where(hit, v_p, v_out))  # fmt: skip


@dataclass(frozen=True)
class Config:
    """One run's physics: the drift displacement (``half`` or ``full``), the step
    arrangement (``AV``, ``TF``, ``SYM``) and a test-local fault (``none``,
    ``signflip``, ``drift<eps>``, ``count``, ``nointerface``, ``straddling``,
    ``valve<p>``)."""

    kick: str = "half"
    split: str = "AV"
    fault: str = "none"

    @property
    def name(self) -> str:
        return f"{self.kick}_{self.split}" + ("" if self.fault == "none" else f"_{self.fault}")

    @classmethod
    def parse(cls, s: str) -> Config:
        parts = s.split("_")
        return cls(parts[0], parts[1], parts[2] if len(parts) > 2 else "none")

    def scheme(self, n_substeps: int = N_SUBSTEPS_DEFAULT, seed: int = 0) -> HannaScheme:
        f = self.fault
        if f in ("none", "count"):
            cls: type[HannaScheme] = HannaScheme
        elif f == "signflip":
            cls = NoBackwardSignFlip
        elif f == "nointerface":
            cls = NoInterface
        elif f == "straddling":
            cls = StraddlingStencil
        elif f.startswith("drift"):
            cls = type("DriftErrorX", (DriftError,), {"drift_error": float(f[5:])})
        elif f.startswith("valve"):
            cls = type("ValveX", (Valve,), {"valve_p": float(f[5:]), "valve_seed": 900 + seed})
        else:
            raise ValueError(f"unknown fault {f!r}")
        return cls(n_substeps=n_substeps, static_substeps=False,
                   drift_displacement=self.kick, step_splitting=SPLITS[self.split])  # fmt: skip


# ---------------------------------------------------------------------------
# blocks, runs and per-particle block sums
# ---------------------------------------------------------------------------

# Row groups (rows h/10 deep): lower, middle, upper boundary layer, above h.
BLOCK_ROWS = ((0, 3), (3, 7), (7, 10), (10, 13))
# Column groups by separation k (columns of 3 km upwind), as [lo, hi).
BLOCK_COLS = ((-2, 1), (1, 3), (3, 6), (6, 10), (10, 21))
# The stored resolution: every row, these column groups (k = 10-12 kept apart).
FINE_COLS = ((-2, 1), (1, 3), (3, 6), (6, 10), (10, 13), (13, 21))
N_BOOT = 400


def _fine(contrib: torch.Tensor, k_min: int) -> torch.Tensor:
    """Sum the last axis (k) of ``contrib`` into ``FINE_COLS`` groups (float64)."""

    c = contrib.double()
    return torch.stack([c[..., lo - k_min : hi - k_min].sum(-1) for lo, hi in FINE_COLS], -1)


@dataclass
class Arm:
    """One direction's map for one receptor and seed. ``fine`` holds the
    per-particle sums over every row × ``FINE_COLS`` group: backward
    ``[N, rows, 6]``; forward ``[source row, N per row, 6]`` (each forward particle
    counts in its own source row only). ``mean`` and ``count`` (contributing
    particles) are per cell ``[rows, k]``; ``dev`` the bootstrap deviations of
    ``mean`` ``[N_BOOT, rows, k]`` for the present criterion."""

    kind: str
    fine: np.ndarray
    mean: np.ndarray
    count: np.ndarray
    dev: np.ndarray
    c_max: float  # bound on one particle's contribution to any block


def _inv_rho_max(case: Case) -> float:
    """The largest 1/ρ_d over the section's rows (at its top): bounds one
    particle's contribution per second counted."""

    met = reciprocity_met(*REGIMES[case.regime])
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    z = torch.linspace(0.0, case.grid.z_edges[-1], 200)
    xyz = torch.stack([torch.full_like(z, LON0), torch.full_like(z, LAT0), z], 1)
    inv = ParticleDryAirDensity("cpu").inverse_density(xyz, met, 0.5, engine)
    return float(inv.max())


# Seeds. "inherited" is the existing test's scheme (backward generator
# 2000 + 21 + s and run seed 21 + s for every case; forward generator 1000 + s and
# run seed 11 + s for every regime): the cases of one regime share their backward
# seeds, and backward seed s and forward seed s + 10 share a torch seed. The
# study's records (scripts/validation/reciprocity/run_gate.py) were made with it.
# "independent", the default here and in the slow tests: every case has its own
# backward seed base (1,000 apart, so seeds 0-999 never collide), every regime its
# own forward base, and no backward run shares a torch seed or a generator seed
# with any forward run. The forward run of a regime still serves all its receptor
# rows (one run per regime and seed, as in the existing test).
SEED_SCHEME = "independent"
_CASE_INDEX = {(c.regime, c.receptor_row): i for i, c in enumerate(CASES.values())}
_REGIME_INDEX = {"convective": 0, "stable": 1}


def seeds_for(kind: str, case: Case, scheme: str | None = None) -> tuple[int, int]:
    """``(generator seed, run seed)`` of a backward (``kind`` "backward") or
    forward run of ``case`` at its ``seed``, under ``scheme``."""

    scheme = scheme or SEED_SCHEME
    s = case.seed
    if scheme == "inherited":
        return (2000 + 21 + s, 21 + s) if kind == "backward" else (1000 + s, 11 + s)
    if scheme != "independent":
        raise ValueError(scheme)
    if kind == "backward":
        i = _CASE_INDEX[(case.regime, case.receptor_row)]
        return 200_000 + 1000 * i + s, 100_000 + 1000 * i + s
    j = _REGIME_INDEX[case.regime]
    return 400_000 + 1000 * j + s, 300_000 + 1000 * j + s


def backward_arm(case: Case, cfg: Config, *, n_boot: int = N_BOOT, seeds: str | None = None) -> Arm:
    """The backward map of ``case`` under ``cfg``, with the seeds of ``seeds_for``
    (under "inherited" the map equals ``test_reciprocity.reciprocity``'s for the
    same physics). ``count`` adds the release node's half step (½ dt/ρ at the
    release cell) for the counting fault."""

    grid, rr = case.grid, case.receptor_row
    gseed, seed = seeds_for("backward", case, seeds)
    met = reciprocity_met(*REGIMES[case.regime])
    gen = torch.Generator().manual_seed(gseed)
    z0 = _release_heights(grid.z_edges, range(rr, rr + 1), case.n_back, gen)
    valve_seed = case.seed if (seeds or SEED_SCHEME) == "inherited" else seed
    contrib, visited = run_particles(
        cfg.scheme(case.n_substeps, valve_seed), met, z0, forward=False, grid=grid,
        n_steps=case.n_steps, dt=case.dt, seed=seed,
    )  # fmt: skip
    if cfg.fault == "count":
        engine = GPUEngine(device="cpu", dtype=torch.float32)
        xyz = torch.stack([torch.full_like(z0, LON0), torch.full_like(z0, LAT0), z0], 1)
        inv = ParticleDryAirDensity("cpu").inverse_density(xyz, met, 0.5, engine)
        contrib[:, rr, -grid.k_min] += 0.5 * case.dt * inv.double()
    count = visited.sum(0).numpy()
    del visited
    rng = np.random.default_rng(70_000 + case.seed)
    dev = _bootstrap_deviation(contrib, n_boot, rng).astype(np.float32)
    c_max = case.n_steps * case.dt * _inv_rho_max(case)
    return Arm("backward", _fine(contrib, grid.k_min).float().numpy(), contrib.mean(0).numpy(),
               count, dev, c_max)  # fmt: skip


def forward_arms(case: Case, cfg: Config, receptor_rows, *, n_boot: int = N_BOOT,
                 seeds: str | None = None) -> dict:  # fmt: skip
    """The forward maps of ``case``'s regime under ``cfg`` for each receptor row,
    from one forward run (``n_fwd`` particles per source row; the seeds of
    ``seeds_for``). Returns ``{row: Arm}``."""

    grid, seed = case.grid, case.seed
    gseed, run_seed = seeds_for("forward", case, seeds)
    gen = torch.Generator().manual_seed(gseed)
    z0 = _release_heights(grid.z_edges, range(grid.n_rows), case.n_fwd, gen)
    valve_seed = case.seed if (seeds or SEED_SCHEME) == "inherited" else run_seed
    contrib, visited = run_particles(
        cfg.scheme(case.n_substeps, valve_seed), reciprocity_met(*REGIMES[case.regime]), z0,
        forward=True, grid=grid, n_steps=case.n_steps, dt=case.dt, seed=run_seed,
    )  # fmt: skip
    shape = (grid.n_rows, case.n_fwd, grid.n_rows, grid.n_k)
    cf_all = contrib.view(shape).float()
    vis = visited.view(shape)
    out = {}
    c_max = case.n_steps * case.dt * _inv_rho_max(case)
    for rr in receptor_rows:
        scale = (grid.dz / grid.dz[rr])[:, None]  # dz_S / dz_R
        cf = cf_all[:, :, rr, :]  # [S, particle, k]
        rng = np.random.default_rng(80_000 + 100 * seed + rr)
        dev = np.stack([_bootstrap_deviation(cf[r], n_boot, rng) * scale[r]
                        for r in range(grid.n_rows)], 1).astype(np.float32)  # fmt: skip
        fine = _fine(cf, grid.k_min).numpy() * np.asarray(grid.dz / grid.dz[rr])[:, None, None]
        out[rr] = Arm("forward", fine.astype(np.float32), cf.double().mean(1).numpy() * scale,
                      vis[:, :, rr, :].sum(1).numpy(), dev,
                      c_max * float(np.max(grid.dz / grid.dz[rr])))  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# the proposed statistic
# ---------------------------------------------------------------------------

MIN_CONTRIBUTORS = 50
MAX_UNTESTED_MASS = 0.10
ALPHA_BLOCKS = 0.001
ALPHA_TOTAL = 0.0005
ALPHA_PRESENCE = 0.0005
ALPHA_CASE = ALPHA_BLOCKS + ALPHA_TOTAL + ALPHA_PRESENCE


def _coarse_backward(fine: np.ndarray) -> np.ndarray:
    """``[N, rows, 6]`` → ``[N, 20]`` block sums (``BLOCK_ROWS`` × ``BLOCK_COLS``)."""

    f = fine.astype(np.float64)
    cols = np.concatenate([f[..., :4], f[..., 4:].sum(-1, keepdims=True)], -1)  # [N, R, 5]
    return np.stack([cols[:, lo:hi].sum(1) for lo, hi in BLOCK_ROWS], 1).reshape(f.shape[0], -1)


def _row_group(r: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BLOCK_ROWS) if lo <= r < hi)


def _chi2_sf(x: float, k: int) -> float:
    return float(torch.special.gammaincc(torch.tensor(k / 2.0, dtype=torch.float64),
                                         torch.tensor(x / 2.0, dtype=torch.float64)))  # fmt: skip


def _norm_sf2(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _poisson_cdf(n: int, lam: float) -> float:
    if lam <= 0.0:
        return 1.0
    return float(torch.special.gammaincc(torch.tensor(n + 1.0, dtype=torch.float64),
                                         torch.tensor(lam, dtype=torch.float64)))  # fmt: skip


@dataclass
class BlockArm:
    """An arm reduced to the 20 blocks: per-block mean, covariance of the mean,
    contributing particles, the number of particles that could contribute
    (backward: all; forward: per source row), and the per-particle bound."""

    mean: np.ndarray
    cov: np.ndarray
    n_contrib: np.ndarray
    n_eff: float
    c_max: float
    total: float


def block_arm(arms: list[Arm]) -> BlockArm:
    """Pool the particles of ``arms`` (one per seed, the same receptor and
    physics) and reduce them to blocks."""

    nb = len(BLOCK_ROWS) * len(BLOCK_COLS)
    if arms[0].kind == "backward":
        y = np.concatenate([_coarse_backward(a.fine) for a in arms], 0)
        n = y.shape[0]
        return BlockArm(y.mean(0), np.cov(y, rowvar=False) / n, (y > 0).sum(0), float(n),
                        arms[0].c_max, float(sum(a.mean.sum() for a in arms) / len(arms)))  # fmt: skip
    mean = np.zeros(nb)
    cov = np.zeros((nb, nb))
    ncon = np.zeros(nb, dtype=np.int64)
    n_rows = arms[0].fine.shape[0]
    n_per_row = 0
    for s in range(n_rows):
        f = np.concatenate([a.fine[s] for a in arms], 0).astype(np.float64)  # [N, 6]
        y = np.concatenate([f[:, :4], f[:, 4:].sum(1, keepdims=True)], 1)  # [N, 5]
        g = _row_group(s)
        sl = slice(5 * g, 5 * g + 5)
        n_per_row = y.shape[0]
        mean[sl] += y.mean(0)
        cov[sl, sl] += np.cov(y, rowvar=False) / y.shape[0]
        ncon[sl] += (y > 0).sum(0)
    return BlockArm(mean, cov, ncon, float(n_per_row), arms[0].c_max,
                    float(sum(a.mean.sum() for a in arms) / len(arms)))  # fmt: skip


@dataclass
class GateResult:
    """The proposed gate on one comparison (one receptor, k pooled seeds)."""

    t2: float
    n_blocks: int
    p_blocks: float
    z_total: float
    p_total: float
    total_ratio: float
    p_presence: float  # Bonferroni-adjusted minimum over the presence-tested blocks
    n_presence: int
    untested_mass: float  # max over the arms of the mass share in blocks neither samples
    p_structured: float
    coefficients: tuple[float, ...]

    @property
    def verdict(self) -> str:
        if (self.p_blocks < ALPHA_BLOCKS or self.p_total < ALPHA_TOTAL
                or self.p_presence < ALPHA_PRESENCE):  # fmt: skip
            return "fail"
        return "pass" if self.untested_mass <= MAX_UNTESTED_MASS else "insufficient"

    def summary(self) -> dict:
        return dict(verdict=self.verdict, t2=round(self.t2, 2), n_blocks=self.n_blocks,
                    p_blocks=self.p_blocks, z_total=round(self.z_total, 3), p_total=self.p_total,
                    total_ratio=round(self.total_ratio, 5), p_presence=self.p_presence,
                    n_presence=self.n_presence, untested_mass=round(self.untested_mass, 4),
                    p_structured=self.p_structured,
                    coefficients=[round(c, 3) for c in self.coefficients])  # fmt: skip


def _block_centres() -> tuple[np.ndarray, np.ndarray]:
    zc = np.array([0.5 * (lo + hi) for lo, hi in BLOCK_ROWS]) / 13.0
    kc = np.array([0.5 * (lo + hi - 1) for lo, hi in BLOCK_COLS]) / 20.0
    zz, kk = np.meshgrid(zc, kc, indexing="ij")
    return kk.ravel(), zz.ravel()


def gate(a: BlockArm, b: BlockArm) -> GateResult:
    """The proposed gate on arm ``a`` (one direction) against arm ``b`` (the other,
    or an independent half of the same direction for a null): block χ², total,
    presence and coverage, and the structured χ²(4) (reported, not in the verdict)."""

    d = a.mean - b.mean
    cov = a.cov + b.cov
    ok_a = a.n_contrib >= MIN_CONTRIBUTORS
    ok_b = b.n_contrib >= MIN_CONTRIBUTORS
    tested = ok_a & ok_b
    idx = np.flatnonzero(tested)
    if idx.size:
        ct = cov[np.ix_(idx, idx)]
        t2 = float(d[idx] @ np.linalg.solve(ct, d[idx]))
        p_blocks = _chi2_sf(t2, idx.size)
    else:
        t2, p_blocks = float("nan"), 1.0
    var_tot = float(cov.sum())
    z_total = float(d.sum() / math.sqrt(var_tot)) if var_tot > 0 else 0.0
    p_total = _norm_sf2(z_total)
    total_ratio = float(a.mean.sum() / b.mean.sum()) if b.mean.sum() > 0 else float("nan")
    # Presence: one arm samples the block, the other does not.
    ps = []
    for i in np.flatnonzero(ok_a ^ ok_b):
        dense, sparse = (a, b) if ok_a[i] else (b, a)
        m = dense.mean[i] - 2.0 * math.sqrt(max(dense.cov[i, i], 0.0))
        lam = sparse.n_eff * max(m, 0.0) / sparse.c_max
        ps.append(_poisson_cdf(int(sparse.n_contrib[i]), lam))
    p_presence = min(1.0, min(ps) * len(ps)) if ps else 1.0
    neither = ~(ok_a | ok_b)
    untested = max(
        float(arm.mean[neither].sum() / arm.mean.sum()) if arm.mean.sum() > 0 else 0.0
        for arm in (a, b)
    )
    # Structured: GLS of d on (1, k, z, k·z) over the tested blocks.
    p_struct, coef = 1.0, ()
    if idx.size >= 5:
        kc, zc = _block_centres()
        x = np.stack([np.ones_like(kc), kc, zc, kc * zc], 1)[idx]
        ci = np.linalg.inv(cov[np.ix_(idx, idx)])
        info = x.T @ ci @ x
        beta = np.linalg.solve(info, x.T @ ci @ d[idx])
        p_struct = _chi2_sf(float(beta @ info @ beta), 4)
        scale = float(np.abs(b.mean[idx]).mean()) or 1.0
        coef = tuple(float(v) / scale for v in beta)
    return GateResult(t2, int(idx.size), p_blocks, z_total, p_total, total_ratio, p_presence,
                      len(ps), untested, p_struct, coef)  # fmt: skip


def split_halves(arm: Arm) -> tuple[Arm, Arm]:
    """Two independent halves of one run's particles (even and odd index), for an
    exact null of the same direction against itself."""

    if arm.kind == "backward":
        parts = (arm.fine[0::2], arm.fine[1::2])
    else:
        parts = (arm.fine[:, 0::2], arm.fine[:, 1::2])
    return tuple(replace(arm, fine=p) for p in parts)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# candidate (c): pathwise identities with sheared wind (exact, default suite)
# ---------------------------------------------------------------------------


def _wind_at(z: torch.Tensor, regime: str) -> torch.Tensor:
    """The reciprocity column's westerly wind (m s⁻¹): 3 at the ground to 6 at h,
    constant above (linear between met levels, which include h, so the met
    reader's interpolation is exact)."""

    return 3.0 + 3.0 * (z / REGIMES[regime][0]).clamp(0.0, 1.0)


def _sheared_run(regime: str, cfg: Config, *, forward: bool, static: bool, n: int = 1500,
                 n_steps: int = 30, wind: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict]:  # fmt: skip
    """``n_steps`` production steps of ``cfg`` (its arrangement, kick and fault) in
    the sheared reciprocity column, backward with the noise η and the Eulerian
    start velocities, or forward with −η and the start velocities negated; the
    dynamic path takes the runtime's advection legs (forward on the wind-negated
    window), the static path the scheme's fold. Returns the start heights and
    the heights after every step ``[n_steps + 1, n]``, the final longitudes, and
    the final state. ``wind=False``: the same column with no wind."""

    met = reciprocity_met(*REGIMES[regime], **({} if wind else dict(u_surface=0.0, u_top=0.0)))
    h = REGIMES[regime][0]
    engine = (_NegatedNoiseEngine if forward else GPUEngine)(device="cpu", dtype=torch.float32)
    scheme = cfg.scheme()
    scheme._static_substeps = static
    scheme._forward_in_time = forward
    gen = torch.Generator().manual_seed(5)
    p = torch.zeros(n, 4)
    p[:, 0] = LON0 + 0.05 * torch.rand(n, generator=gen)
    p[:, 1] = LAT0
    p[:, 2] = 1.3 * h * torch.rand(n, generator=gen)
    p[:, 3] = 1.0 / n
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    sig = eulerian_sigmas(scheme, met, p[:, :3], engine)
    eta0 = torch.randn(n, 3, generator=gen)
    sign = -1.0 if forward else 1.0
    for i, key in enumerate(("u_prime", "v_prime", "w_prime")):
        state[key] = sign * sig[:, i] * eta0[:, i]
    state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    advect_met = _negated_wind(met) if forward else met
    t_cursor = T0 + timedelta(minutes=30)
    legs_before, legs_after = advection_legs(scheme.step_splitting, t_cursor, 60.0)
    torch.manual_seed(11)
    heights = [p[:, 2].clone()]
    for _ in range(n_steps):
        if not scheme.step_includes_advection(engine):
            for upper, seconds in legs_before:
                p = _advect_active_particles(engine, engine.device, p, advect_met, upper,
                                             seconds, torch.float32)[0]  # fmt: skip
        p, state = scheme.step(p, state, met, 0.5, 60.0, active, engine)
        if not scheme.step_includes_advection(engine):
            for upper, seconds in legs_after:
                p = _advect_active_particles(engine, engine.device, p, advect_met, upper,
                                             seconds, torch.float32)[0]  # fmt: skip
            if legs_after:
                p, state = scheme.ground_after_advection(p, state, active, engine)
        heights.append(p[:, 2].clone())
    scheme._forward_in_time = False
    return torch.stack(heights), p[:, 0].clone(), state


def _advection_sum_m(z: torch.Tensor, split: str, regime: str, dt: float = 60.0) -> torch.Tensor:
    """Δt Σ U over the steps of the heights ``z`` ``[n_steps + 1, n]``, at each
    step's start height (AV), end height (TF) or half of each (SYM)."""

    u = _wind_at(z, regime)
    w = {"AV": u[:-1], "TF": u[1:], "SYM": 0.5 * (u[:-1] + u[1:])}[split]
    return dt * w.sum(0)


SIGN_N = 300  # particles per run of the sign-construction test
SIGN_STEPS = 30  # outer steps of 60 s per run of the sign-construction test


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize("split", list(SPLITS))
@pytest.mark.parametrize("regime", list(REGIMES))
def test_sign_construction_holds_with_sheared_wind_in_every_arrangement(
    regime: str, split: str, static: bool
) -> None:
    """The backward sign construction of the whole step with a sheared wind
    (3 to 6 m s⁻¹), in each arrangement and on both step paths, with the half
    kick. The backward run with noise η and the forward run in the same
    arrangement with −η and negated start velocities:

    - give the same heights after every step, through crossings of h and
      reflections at the ground, and w′ of opposite sign. Not bit for bit, as
      without wind (``test_reciprocity.py``): the two runs read the uniform
      column at mirrored horizontal positions, whose interpolation rounds
      differently, so heights agree to millimetres (measured: at most 7 mm over
      30 steps at 1,500 particles; a rounding-flipped interface draw could separate one path, so
      99% of the particles are required);
    - are mirrored along the wind: each run's displacement less that of the same
      run without wind (the turbulent part, identical with and without wind in
      this column) is the advection, equal and opposite in the two runs, and it
      is the arrangement's Δt Σ U at the shared heights (start heights for
      ``advect_first``, end heights for ``turbulence_first``, half each for
      ``symmetric``; within 5 m of 11 km, where the other arrangements miss by
      70-180 m).

    Teeth: a backward drift scaled by 0.1% (``DriftError``; the statistical gate
    does not resolve 1% at 8 seeds, docs/validation/reciprocity-gate.md)
    separates most paths by more than 1 cm. An error shared by both directions
    keeps the construction exactly and passes this test; only the statistical
    gate can see it."""

    h = REGIMES[regime][0]
    cfg = Config("half", split)
    n = SIGN_N
    zb, xb, sb = _sheared_run(regime, cfg, forward=False, static=static, n=n, n_steps=SIGN_STEPS)
    zf, xf, sf = _sheared_run(regime, cfg, forward=True, static=static, n=n, n_steps=SIGN_STEPS)
    same = (zb - zf).abs().amax(0) < 0.01
    assert float(same.float().mean()) >= 0.99
    torch.testing.assert_close(sb["w_prime"][same], -sf["w_prime"][same], rtol=0.0, atol=1e-3)
    _, xb0, _ = _sheared_run(
        regime, cfg, forward=False, static=static, wind=False, n=n, n_steps=SIGN_STEPS
    )
    _, xf0, _ = _sheared_run(
        regime, cfg, forward=True, static=static, wind=False, n=n, n_steps=SIGN_STEPS
    )
    adv_b = -(xb - xb0)[same] * M_PER_DEG_LON
    adv_f = (xf - xf0)[same] * M_PER_DEG_LON
    assert float((adv_b - adv_f).abs().max()) < 0.5
    for other in SPLITS:
        err = (adv_f - _advection_sum_m(zb, other, regime)[same]).abs().max()
        if other == split:
            assert float(err) < 5.0, (other, float(err))
        else:
            assert float(err) > 50.0, (other, float(err))
    side = zb > h
    assert int((side[1:] != side[:-1]).sum()) > 0
    assert float(zb.min()) < 0.05 * h
    zm, _, _ = _sheared_run(regime, Config("half", split, "drift0.001"), forward=False,
                            static=static, n=n, n_steps=SIGN_STEPS)  # fmt: skip
    assert float(((zm - zf).abs().amax(0) > 0.01).float().mean()) > 0.5


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_mirror_arrangement_reverses_the_advection_along_turbulent_paths(static: bool) -> None:
    """The time reversal of the advection in the mirror arrangement, along
    vertical paths recorded from a production backward run (``advect_first``,
    half kick; convective column, 30 steps: the paths cross h and reflect at the
    ground). Each recorded path is replayed (``test_step_splitting``'s
    ``_PrescribedPathScheme``: the sub-step loop replaced by the recorded moves)
    backward under ``advect_first`` from the start, then in reverse through the
    forward run under ``turbulence_first``: every particle returns to its start
    along the wind, to float32 rounding. Forward under ``advect_first`` (the
    present test's arrangement) misses by exactly Δt·[U(z_n) − U(z_0)]. The
    recorded vertical path itself is not reproduced by any replay of the noise
    (the reversed velocity sequence needs different noise, and the sub-step's
    update-then-move order is not its own reverse), so its reversibility in law
    is what the statistical gate tests."""

    from test_step_splitting import _PrescribedPathScheme, _run

    regime = "convective"
    zb, _, _ = _sheared_run(regime, Config("half", "AV"), forward=False, static=False, n=500)
    n, n_steps = zb.shape[1], zb.shape[0] - 1
    h = REGIMES[regime][0]
    side = zb > h
    assert int((side[1:] != side[:-1]).sum()) > 0 and float(zb.min()) < 0.05 * h
    start = torch.zeros(n, 4)
    start[:, 0] = LON0 + 0.05 * torch.rand(n, generator=torch.Generator().manual_seed(5))
    start[:, 1] = LAT0
    start[:, 2] = zb[0]
    start[:, 3] = 1.0 / n
    back = _run(_PrescribedPathScheme(zb[1:] - zb[:-1], step_splitting="advect_first"), start,
                n_steps, 60.0, forward=False, static=static)  # fmt: skip
    assert torch.allclose(back[:, 2], zb[-1], atol=2e-3)
    inc = -(zb[1:] - zb[:-1]).flip(0)  # forward increments, z_n -> z_0
    for split in ("turbulence_first", "advect_first"):
        fwd = _run(_PrescribedPathScheme(inc, step_splitting=split), back, n_steps, 60.0,
                   forward=True, static=static)  # fmt: skip
        assert torch.allclose(fwd[:, 2], zb[0], atol=2e-3)
        miss_m = (fwd[:, 0] - start[:, 0]) * M_PER_DEG_LON
        if split == "turbulence_first":
            assert float(miss_m.abs().max()) < 0.2, float(miss_m.abs().max())
        else:
            expected = 60.0 * (_wind_at(zb[-1], regime) - _wind_at(zb[0], regime))
            assert torch.allclose(miss_m, expected, atol=0.2)
            assert float(miss_m.abs().max()) > 25.0


# ---------------------------------------------------------------------------
# the statistic itself: logic and calibration on synthetic particles (fast)
# ---------------------------------------------------------------------------


def _synthetic_arm(kind: str, rng: np.random.Generator, n: int, shift: np.ndarray | None = None):
    """Zero-inflated, skewed, correlated per-particle block sums of one direction's
    shape (backward: every particle in every row; forward: each particle in its own
    source row), with a known expectation: an exact null when two are drawn alike."""

    rows, cols = 13, len(FINE_COLS)
    p = np.exp(-np.abs(np.arange(rows)[:, None] - 4) / 4.0 - np.arange(cols)[None, :] / 3.0)
    p = 0.9 * p / p.max()
    if kind == "backward":
        factor = rng.exponential(1.0, (n, 1, 1))
        hit = rng.random((n, rows, cols)) < p
        fine = hit * rng.gamma(2.0, 30.0, (n, rows, cols)) * factor
    else:
        factor = rng.exponential(1.0, (rows, n, 1))
        hit = rng.random((rows, n, cols)) < p[:, None, :]
        fine = hit * rng.gamma(2.0, 30.0, (rows, n, cols)) * factor
    if shift is not None:
        fine = fine * shift
    return Arm(kind, fine.astype(np.float32), np.zeros((rows, 23)), np.zeros((rows, 23)),
               np.zeros((1, rows, 23), np.float32), 7200.0)  # fmt: skip


def test_gate_null_is_calibrated_on_synthetic_particles() -> None:
    """The block χ² and the total against their analytic nulls, on exact nulls of
    synthetic particles shaped like each direction's (zero-inflated, skewed,
    correlated across blocks; 200 replicates of each direction against itself):
    the rejection rate at 5% is within its binomial range and the p-values are
    uniform. Deterministic (seeded); a check of the statistic, not of the model."""

    from scipy import stats

    rng = np.random.default_rng(20261221)
    for kind, n in (("backward", 4000), ("forward", 1500)):
        pb, pt = [], []
        for _ in range(200):
            r = gate(block_arm([_synthetic_arm(kind, rng, n)]),
                     block_arm([_synthetic_arm(kind, rng, n)]))  # fmt: skip
            pb.append(r.p_blocks)
            pt.append(r.p_total)
            assert r.verdict != "insufficient"
        for p in (np.array(pb), np.array(pt)):
            assert 2 <= int((p < 0.05).sum()) <= 20, (kind, int((p < 0.05).sum()))
            assert stats.kstest(p, "uniform").pvalue > 0.001


def test_gate_detects_a_one_way_block_and_reports_insufficient_coverage() -> None:
    """The presence test and the coverage verdict, deterministically: (1) two
    alike arms pass; (2) the forward arm emptied in the boundary-layer row groups
    (a one-way valve: the backward run reaches them, forward particles from them
    never reach the receptor) fails through the presence test, where the present
    gate's joint selection would drop those cells and see nothing; (3) the same
    for the backward arm (the valve turned the other way, which the present
    coverage verdict does not count); (4) blocks that neither arm samples and that
    carry more than ``MAX_UNTESTED_MASS`` of the mass give "insufficient"."""

    rng = np.random.default_rng(7)
    b = _synthetic_arm("backward", rng, 4000)
    f = _synthetic_arm("forward", rng, 1500)
    assert gate(block_arm([b]), block_arm([f])).verdict == "pass"
    keep = np.ones((13, 1, 1), np.float32)
    keep[:10] = 0.0  # no forward particle from rows 0-9 reaches the receptor
    r = gate(block_arm([b]), block_arm([replace(f, fine=f.fine * keep)]))
    assert r.verdict == "fail" and r.p_presence < 1e-6 and r.n_presence > 0, r.summary()
    r = gate(block_arm([replace(b, fine=b.fine * keep.reshape(1, 13, 1))]), block_arm([f]))
    assert r.verdict == "fail" and r.p_presence < 1e-6, r.summary()
    # Both arms sparse outside the lowest row group: 10 particles per row carry
    # the mass there.
    sparse_b = b.fine.copy()
    sparse_b[10:, 3:] = 0.0
    sparse_b[:10, 3:] *= 400.0
    sparse_f = f.fine.copy()
    sparse_f[3:, 10:] = 0.0
    sparse_f[3:, :10] *= 150.0
    r = gate(block_arm([replace(b, fine=sparse_b)]), block_arm([replace(f, fine=sparse_f)]))
    assert r.verdict == "insufficient" and r.untested_mass > MAX_UNTESTED_MASS, r.summary()


# ---------------------------------------------------------------------------
# the proposed gate on the model (slow; GLIDE_SLOW_TESTS=1): a release check,
# at the configuration recommended for it, the half kick (decision 0042,
# proposed) with the true mirror. Configurations where the correct but
# first-order model is expected to fail are documented, not tested
# (docs/validation/reciprocity-gate.md).
# ---------------------------------------------------------------------------

SLOW = os.environ.get("GLIDE_SLOW_TESTS", "") not in ("", "0", "false", "False")
slow = pytest.mark.skipif(
    not SLOW,
    reason="release check, minutes on CPU: set GLIDE_SLOW_TESTS=1 "
    "(docs/validation/reciprocity-gate.md)",
)

K_SLOW = 4  # seeds pooled per case (docs/validation/reciprocity-gate.md)
BACKWARD_CFG = Config("half", "AV")
FORWARD_CFG = Config("half", MIRROR["AV"])
FAULT_CASES = {
    "signflip": ("convective_surface", "half_AV_signflip", "half_TF"),
    "nointerface": ("convective_above_h", "half_AV_nointerface", "half_TF_nointerface"),
    "straddling": ("convective_above_h", "half_AV_straddling", "half_TF_straddling"),
    "valve0.2": ("convective_above_h", "half_AV_valve0.2", "half_TF_valve0.2"),
}
_ARMS: dict[tuple, Arm] = {}


def _arm(kind: str, case: Case, cfg: Config) -> Arm:
    key = (kind, case.regime, case.receptor_row if kind == "backward" else None, case.seed,
           cfg)  # fmt: skip
    if key not in _ARMS:
        if kind == "backward":
            _ARMS[key] = backward_arm(case, cfg)
        else:
            rows = sorted({c.receptor_row for c in CASES.values() if c.regime == case.regime})
            for rr, arm in forward_arms(case, cfg, rows).items():
                _ARMS[("forward", case.regime, None, case.seed, cfg, rr)] = arm
            _ARMS[key] = True  # type: ignore[assignment]
    if kind == "forward":
        return _ARMS[("forward", case.regime, None, case.seed, cfg, case.receptor_row)]
    return _ARMS[key]


def proposed_gate(name: str, bcfg: Config, fcfg: Config, seeds) -> GateResult:
    """The proposed gate on case ``name`` of ``CASES``, the backward run under
    ``bcfg`` against the forward run under ``fcfg``, ``seeds`` pooled."""

    cases = [replace(CASES[name], seed=s) for s in seeds]
    return gate(block_arm([_arm("backward", c, bcfg) for c in cases]),
                block_arm([_arm("forward", c, fcfg) for c in cases]))  # fmt: skip


@slow
@pytest.mark.parametrize("name", list(CASES))
def test_proposed_gate_passes_with_the_true_mirror(name: str) -> None:
    """The proposed gate (block χ², total, presence and coverage; ``ALPHA_CASE``)
    on ``K_SLOW`` pooled seeds, the half kick, backward ``advect_first`` against
    forward ``turbulence_first``."""

    res = proposed_gate(name, BACKWARD_CFG, FORWARD_CFG, range(K_SLOW))
    print(name, res.summary())
    assert res.verdict == "pass", res.summary()


@slow
@pytest.mark.parametrize("fault", list(FAULT_CASES))
def test_proposed_gate_detects_the_planted_faults(fault: str) -> None:
    """The gross planted faults, each on one seed: the backward drift with the
    forward sign; no interface rule; the drift stencil straddling h; the
    boundary-layer top a one-way valve for 20% of the upward crossings (the last
    three in both directions). The straddling stencil, which the present gate
    cannot see, fails through the presence test."""

    name, b, f = FAULT_CASES[fault]
    res = proposed_gate(name, Config.parse(b), Config.parse(f), [0])
    print(fault, res.summary())
    assert res.verdict == "fail", res.summary()


QUICK_ABOVE_H = replace(CASES["convective_above_h"], n_back=10_000, n_fwd=2_500, n_steps=60)


@slow
def test_straddling_stencil_is_detected_quick() -> None:
    """A cut-down companion (slow tier; about 100 s on 4 CPU threads; the stencil
    itself has a direct default-suite test,
    ``test_hanna.py::test_drift_stencil_stays_on_the_particles_side_of_h``): the receptor just above a convective h, 1 h, 10,000 backward and
    2,500 forward particles per source row, the half kick and the true mirror.
    The correct model passes the proposed gate; with the drift stencil allowed
    to straddle h in both directions (``StraddlingStencil``, the present gate's
    companion, which that gate does not detect: its joint selection drops every
    boundary-layer cell) it fails, through the presence test and the total."""

    ok = gate(block_arm([backward_arm(QUICK_ABOVE_H, BACKWARD_CFG)]),
              block_arm([forward_arms(QUICK_ABOVE_H, FORWARD_CFG, (10,))[10]]))  # fmt: skip
    assert ok.verdict == "pass", ok.summary()
    bad_b, bad_f = Config("half", "AV", "straddling"), Config("half", "TF", "straddling")
    bad = gate(block_arm([backward_arm(QUICK_ABOVE_H, bad_b)]),
               block_arm([forward_arms(QUICK_ABOVE_H, bad_f, (10,))[10]]))  # fmt: skip
    assert bad.verdict == "fail" and bad.p_presence < ALPHA_PRESENCE, bad.summary()
