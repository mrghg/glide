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
from dataclasses import dataclass, replace

import numpy as np
import torch
from test_reciprocity import (
    LAT0,
    LON0,
    REGIMES,
    Case,
    HannaScheme,
    NoBackwardSignFlip,
    NoInterface,
    StraddlingStencil,
    _bootstrap_deviation,
    _release_heights,
    reciprocity_met,
    run_particles,
)

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine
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


def backward_arm(case: Case, cfg: Config, *, n_boot: int = N_BOOT) -> Arm:
    """The backward map of ``case`` under ``cfg``, with the test's seeds
    (generator 2000 + 21 + seed, run seed 21 + seed: the map equals
    ``test_reciprocity.reciprocity``'s for the same physics). ``count`` adds the
    release node's half step (½ dt/ρ at the release cell) for the counting
    fault."""

    grid, rr, seed = case.grid, case.receptor_row, 21 + case.seed
    met = reciprocity_met(*REGIMES[case.regime])
    gen = torch.Generator().manual_seed(2000 + seed)
    z0 = _release_heights(grid.z_edges, range(rr, rr + 1), case.n_back, gen)
    contrib, visited = run_particles(
        cfg.scheme(case.n_substeps, case.seed), met, z0, forward=False, grid=grid,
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


def forward_arms(case: Case, cfg: Config, receptor_rows, *, n_boot: int = N_BOOT) -> dict:
    """The forward maps of ``case``'s regime under ``cfg`` for each receptor row,
    from one forward run (``n_fwd`` particles per source row; the test's seeds,
    generator 1000 + seed, run seed 11 + seed). Returns ``{row: Arm}``."""

    grid, seed = case.grid, case.seed
    gen = torch.Generator().manual_seed(1000 + seed)
    z0 = _release_heights(grid.z_edges, range(grid.n_rows), case.n_fwd, gen)
    contrib, visited = run_particles(
        cfg.scheme(case.n_substeps, case.seed), reciprocity_met(*REGIMES[case.regime]), z0,
        forward=True, grid=grid, n_steps=case.n_steps, dt=case.dt, seed=11 + seed,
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
