"""Single-column forward/backward harness for task A5a items 1-3 (the stable-night
sub-step error): a horizontally uniform column whose meteorology is steady or
changes hour by hour, run backward from a receptor row and forward from a
source layer through the production ``HannaScheme.step`` (dynamic CPU path),
with the forward mode of task A6 (``HannaScheme._forward_in_time``).

It is the A6 harness (``tests/test_reciprocity.py``,
``tests/test_reciprocity_moving_h.py``) cut down to one column: the column is
horizontally uniform and has no mean vertical motion, so advection cannot change
a particle's height and is not run; the step's time weight is the one the
runtime uses (the step's midpoint, ``main._step_window_time``). Everything
vertical (the sub-step loop, the interface at h, the carry, the reflection, the
drift terms) is the production code. Particles start with velocities drawn from
the Eulerian Gaussian at their start (the theorem's premise; production's start
of decision 0037 is the same law).

Reciprocity (derived in ``tests/test_reciprocity_moving_h.py``):
``V_R · E_b[1{X(t_s) in S} / rho] = V_S · E_f[1{X(t_r) in R} / rho]`` for one
source time t_s and one receptor time t_r; in a steady column the same holds for
residence times summed over a run (time-translation invariance).

Nothing here is used by the model; the switches are private subclasses defined
in this file, so the production path is untouched (bit-identical by
construction).
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]

GRAVITY = 9.80665
R_D = 287.05
CP = 1004.6
KAPPA = R_D / CP
P0_PA = 100_000.0
THETA0_K = 273.7  # potential temperature at the ground (TAC, 06 UTC 17 Jan 2024: 273.8 K at 10 m)
LAT0 = 52.5  # the Tacolneston grid point (52.50 N, 1.25 E)
LON0 = 1.25
T0 = datetime(2024, 1, 16, 18, tzinfo=UTC)  # hour 0 of the TAC night profile
CHANNELS = ("u", "v", "w", "blh", "sp", "t", "q", "ustar", "shf")


def assert_worktree_lpdm() -> str:
    import lpdm

    path = str(Path(lpdm.__file__).resolve())
    if not path.startswith(str(REPO / "src")):
        raise RuntimeError(f"lpdm imported from {path}, not from {REPO / 'src'}: set PYTHONPATH")
    return path


# ---------------------------------------------------------------------------
# meteorology
# ---------------------------------------------------------------------------

# ERA5 at the Tacolneston grid point (52.50 N, 1.25 E), hourly from 16 Jan 2024
# 18 UTC to 17 Jan 07 UTC: boundary-layer height (m), u* (m/s) and the upward
# sensible heat flux GLIDE reads (W m-2 = -accumulated J m-2 / 3600), from
# outputs/agents/A5A-SUB/met/surface_series.csv (the store's surface fields).
TAC_NIGHT = {
    "blh": (
        428.9,
        433.1,
        439.1,
        496.0,
        510.9,
        422.6,
        376.6,
        377.5,
        330.5,
        276.9,
        228.8,
        195.5,
        168.1,
        152.9,
    ),  # fmt: skip
    "ustar": (
        0.502,
        0.547,
        0.553,
        0.588,
        0.615,
        0.563,
        0.515,
        0.490,
        0.446,
        0.391,
        0.327,
        0.279,
        0.237,
        0.225,
    ),  # fmt: skip
    "shf": (
        -48.7,
        -44.4,
        -44.3,
        -33.4,
        -39.6,
        -49.4,
        -51.4,
        -47.9,
        -38.9,
        -31.6,
        -24.8,
        -19.4,
        -12.1,
        0.4,
    ),  # fmt: skip
}


@dataclass(frozen=True)
class Column:
    """Hourly hour-boundary values of a horizontally uniform column (linear in
    time within an hour, as the runtime interpolates a window). One value per
    field means steady. Temperature and pressure are steady (θ rising with a
    uniform buoyancy frequency ``n_bv``, hydrostatic), so ρ is steady, as the
    moving-h reciprocity derivation needs. The wind rises linearly from
    ``u_surface`` at the ground to ``u_top`` at h and is constant above it, so
    the free-troposphere closure sees no shear just above h (Ri at its floor,
    K = 0.1 m2 s-1), as ERA5's levels give at TAC that night (Ri 10-25)."""

    blh: tuple[float, ...]
    ustar: tuple[float, ...]
    shf: tuple[float, ...]
    u_surface: float = 2.5
    u_top: float = 7.0
    n_bv: float = 0.02  # s-1; TAC 06 UTC: about 1.1-1.2 K per 100 m from 10 to 400 m
    ft_shear: float = 0.0  # s-1 above h + 300 m (0: no shear-driven free-troposphere mixing)

    @property
    def hours(self) -> int:
        return max(1, len(self.blh) - 1)

    def at(self, name: str, i: int) -> float:
        v = getattr(self, name)
        return float(v[min(i, len(v) - 1)])


def tac_steady(hour: int = 12) -> Column:
    """The TAC column held at one hour of the night (12 = 06 UTC)."""

    return Column(blh=(TAC_NIGHT["blh"][hour],), ustar=(TAC_NIGHT["ustar"][hour],),
                  shf=(TAC_NIGHT["shf"][hour],))  # fmt: skip


def tac_night(last_hour: int = 12) -> Column:
    """The TAC night from 18 UTC (hour 0) to ``last_hour`` (12 = 06 UTC)."""

    return Column(**{k: tuple(v[: last_hour + 1]) for k, v in TAC_NIGHT.items()})


def levels(top: float = 4000.0) -> np.ndarray:
    return np.unique(np.concatenate([np.arange(0.0, 1200.0 + 1e-6, 10.0),
                                     np.linspace(1200.0, top, 15)]))  # fmt: skip


def _thermo(level: np.ndarray, n_bv: float) -> tuple[np.ndarray, np.ndarray]:
    dtheta_dz = n_bv**2 * THETA0_K / GRAVITY
    zf = np.linspace(0.0, float(level[-1]), 40001)
    th_f = THETA0_K + dtheta_dz * zf
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (1 / th_f[1:] + 1 / th_f[:-1]) * np.diff(zf))])
    pi = 1.0 - GRAVITY / CP * np.interp(level, zf, integ)
    theta = THETA0_K + dtheta_dz * level
    return theta * pi, P0_PA * pi ** (1.0 / KAPPA) / 100.0


def windows(col: Column):
    """One hourly window per hour of ``col`` from T0, as the runtime reads them."""

    from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata

    level = levels()
    t_k, p_hpa = _thermo(level, col.n_bv)
    shape = (level.size, 4, 5)

    def colv(v):
        return torch.as_tensor(v, dtype=torch.float32).view(-1, 1, 1).expand(shape).contiguous()

    def fields(i):
        h = col.at("blh", i)
        u = (col.u_surface + (col.u_top - col.u_surface) * np.clip(level / h, 0.0, 1.0)
             + col.ft_shear * np.clip(level - h - 300.0, 0.0, None))  # fmt: skip
        zeros = torch.zeros(shape, dtype=torch.float32)
        chans = [colv(u), zeros, zeros, torch.full(shape, h), torch.full(shape, P0_PA),
                 colv(t_k), zeros, torch.full(shape, col.at("ustar", i)),
                 torch.full(shape, col.at("shf", i))]  # fmt: skip
        return torch.stack(chans, dim=0)

    height = colv(level)
    out = []
    for k in range(col.hours):
        md = MetFieldMetadata(
            lon=np.linspace(LON0 - 3.0, LON0 + 3.0, 5),
            lat=np.linspace(LAT0 - 2.0, LAT0 + 2.0, 4),
            level=level,
            pressure_level_hpa=p_hpa,
            time_start=T0 + timedelta(hours=k),
            time_end=T0 + timedelta(hours=k + 1),
            variable_units=dict.fromkeys(CHANNELS, "1"),
        )
        out.append(HourlyMetTensors(hour_start=fields(k), hour_end=fields(k + 1), metadata=md,
                                    channel_names=CHANNELS, height_agl_m=height))  # fmt: skip
    return out


def window_at(wins, t_s: float) -> tuple[int, float]:
    """Window index and time weight at ``t_s`` seconds after T0 (steady columns
    repeat their one window)."""

    if len(wins) == 1:
        return 0, 0.5
    k = min(max(int(t_s // 3600.0), 0), len(wins) - 1)
    return k, min(max((t_s - 3600.0 * k) / 3600.0, 0.0), 1.0)


def coupled_engine_class():
    """A ``GPUEngine`` whose OU noise is coupled across sub-step counts (multilevel
    Monte Carlo coupling; used to measure differences between counts with paired
    particles). In every outer step it draws, from a generator seeded by (seed,
    step), the standard normals a run at ``n_fine`` sub-steps would use, ``[n_fine,
    3, N]`` (sub-step, component u/v/w, particle); a run at ``n_sub`` sub-steps uses
    for sub-step i and component c the sum of the ``m = n_fine / n_sub`` fine draws
    of that sub-step, divided by √m. That is exactly N(0, 1), independent between
    sub-steps, components and particles, so each run has the production law; runs at
    different counts with the same seed see the same Brownian path. Only the three
    OU updates of each sub-step take this noise; the interface's uniform draw stays
    on the global generator (not coupled)."""

    from lpdm.gpu_engine import GPUEngine

    class CoupledEngine(GPUEngine):
        def __init__(self, *, seed: int, n_fine: int, n_sub: int, n: int, move_kick: float = 1.0,
                     **kw):  # fmt: skip
            super().__init__(**kw)
            # Diagnostic (item 2): the fraction of the current sub-step's drift kick Δ·D that
            # its own displacement carries. Production moves with the updated velocity, so
            # 1.0; 0.5 moves with w' − ½Δ·D (the exact drift displacement DΔ²/2 to this
            # order); 0.0 with w' − Δ·D. The kick stays in w' for later sub-steps.
            self.move_kick = float(move_kick)
            self._drift_dt = None
            if n_fine % n_sub:
                raise ValueError("n_fine must be a multiple of n_sub")
            self.seed, self.n_fine, self.n_sub, self.n = seed, n_fine, n_sub, n
            self.m = n_fine // n_sub
            self._agg = None
            self._calls = 0

        def begin_step(self, step: int) -> None:
            g = torch.Generator().manual_seed(1_000_003 * self.seed + step)
            block = torch.randn(self.n_fine, 3, self.n, generator=g)
            if self.m > 1:
                block = block.view(self.n_sub, self.m, 3, self.n).sum(1) / math.sqrt(self.m)
            self._agg = block
            self._calls = 0

        def update_langevin_velocity(self, w_prime, t_lagrangian, sigma_w2, dt_seconds,
                                     noise=None, drift=0.0):  # fmt: skip
            if noise is None and self._agg is not None:
                i, c = divmod(self._calls, 3)
                noise = self._agg[i, c]
                self._calls += 1
            if isinstance(drift, torch.Tensor):  # the w' update of the sub-step
                self._drift_dt = drift * torch.as_tensor(dt_seconds, dtype=drift.dtype)
            return super().update_langevin_velocity(w_prime, t_lagrangian, sigma_w2, dt_seconds,
                                                    noise=noise, drift=drift)  # fmt: skip

        def apply_vertical_turbulence(self, particles, w_prime, dt_seconds, *, backward=True):
            if self.move_kick != 1.0 and self._drift_dt is not None:
                w_prime = w_prime - (1.0 - self.move_kick) * self._drift_dt
            return super().apply_vertical_turbulence(particles, w_prime, dt_seconds,
                                                     backward=backward)  # fmt: skip

    return CoupledEngine


# ---------------------------------------------------------------------------
# switches (private subclasses; the production class is not modified)
# ---------------------------------------------------------------------------


def scheme_class(name: str):
    """The production scheme or one switch. Each switch keeps the number and order of
    random draws of the production step, so a run with a switch and the production run
    at the same seed and count are paired."""

    from lpdm.turbulence import HannaScheme

    if name == "production":
        return HannaScheme
    if "+" in name:
        # Several switches at once ("lid_interface+fd_drift_gradient"): each overrides a
        # different method and defers to super(), so they combine by inheritance.
        parts = [scheme_class(p) for p in name.split("+")]
        return type("Combined_" + name.replace("+", "_"), tuple(parts), {})

    class FreeInterface(HannaScheme):
        """h is not treated: a particle crossing h keeps its velocity and position
        (the TPM97 rule of decision 0028 off); the uniform draw is still made."""

        def _cross_interface(self, z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas):
            torch.rand_like(xyz[:, 2])
            return xyz, w_p, u_p, v_p

    class LidInterface(HannaScheme):
        """h is a perfect reflector from both sides (no exchange by the turbulence
        step); the uniform draw is still made."""

        def _cross_interface(self, z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas):
            torch.rand_like(xyz[:, 2])
            z_to = xyz[:, 2]
            from_ft = z_from.clamp(min=self.z_ubl_m) > blh
            to_ft = z_to.clamp(min=self.z_ubl_m) > blh
            cross = from_ft != to_ft
            out = xyz.clone()
            z_ref = 2.0 * blh - z_to
            z_ref = torch.where(
                from_ft, torch.maximum(z_ref, blh + 1e-2), torch.minimum(z_ref, blh)
            )
            out[:, 2] = torch.where(cross, z_ref, z_to)
            return out, torch.where(cross, -w_p, w_p), u_p, v_p

    class NoDensityDrift(HannaScheme):
        """The density term −(σ_w²/ρ)∂ρ/∂z of the drift set to zero."""

        def _vertical_coefficients(self, z_agl, density_fields, **ck):
            out = list(super()._vertical_coefficients(z_agl, density_fields, **ck))
            out[8] = torch.zeros_like(out[8])
            return tuple(out)

    class FdDriftGradient(HannaScheme):
        """Decision 0030 off: the ±1 m stencil for every particle."""

        _fd_drift_gradient_only = True

    class NoClip(HannaScheme):
        """The 4σ velocity clip of the sub-step loop removed (a clip at 1e6 σ)."""

        def _integrate_vertical_substeps(self, **kw):
            import lpdm.turbulence.hanna as hmod

            old = hmod.W_PRIME_SIGMA_RATIO_MAX
            hmod.W_PRIME_SIGMA_RATIO_MAX = 1.0e6
            try:
                return super()._integrate_vertical_substeps(**kw)
            finally:
                hmod.W_PRIME_SIGMA_RATIO_MAX = old

    class ConstantTLw(HannaScheme):
        """T_Lw held at 30 s (FLEXPART's floor) everywhere below h, so only σ varies with
        height in the boundary layer (diagnostic: separates the T_L profile from σ's)."""

        def _column_turbulence(self, z_query, **ck):
            su, sv, sw, tu, tv, tw = super()._column_turbulence(z_query, **ck)
            tw = torch.where(z_query > ck["blh"], tw, torch.full_like(tw, 30.0))
            return su, sv, sw, tu, tv, tw

    class NoTLFloor(HannaScheme):
        """FLEXPART's T_L floors off (the constructor's ``flexpart_tl_floors=False``)."""

        def __init__(self, **kw):
            super().__init__(**{**kw, "flexpart_tl_floors": False})

    return {
        "constant_tlw": ConstantTLw,
        "no_tl_floor": NoTLFloor,
        "free_interface": FreeInterface,
        "lid_interface": LidInterface,
        "no_density_drift": NoDensityDrift,
        "fd_drift_gradient": FdDriftGradient,
        "no_clip": NoClip,
    }[name]


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

Z_EDGES = (0.0, 10.0, 20.0, 40.0, 80.0, 120.0, 160.0, 200.0, 300.0, 400.0, 600.0, 1000.0, 1.0e5)


@dataclass
class RunSpec:
    column: str  # "steady:<hour>" or "night:<last_hour>"
    direction: str  # "backward" | "forward"
    z_lo: float  # release layer
    z_hi: float
    hours: float  # run length
    n_particles: int
    n_substeps: int
    seed: int
    dt: float = 60.0
    switch: str = "production"
    scheme_kwargs: dict = field(default_factory=dict)
    t_end_hour: float | None = None  # backward: start time (hour after T0); forward: end time
    target_lo: float = 0.0  # backward: the source layer S; forward: the receptor row R
    target_hi: float = 40.0
    snap_hours: tuple[float, ...] = (3.0, 6.0, 9.0, 12.0)  # backward: hours back
    threads: int = 1
    n_fine: int = 0  # > 0: couple the noise to a run at n_fine sub-steps (CoupledEngine)
    chunk: int = 0  # particle chunk: the same spec with another chunk is independent
    move_kick: float = 1.0  # diagnostic: share of a sub-step's drift kick in its own displacement


def column_of(spec: RunSpec) -> Column:
    kind, arg = spec.column.split(":")
    if kind == "fixed":  # "fixed:<h m>,<u* m/s>,<sensible heat flux W/m2 upward>", steady
        h, us, shf = (float(x) for x in arg.split(","))
        return Column(blh=(h,), ustar=(us,), shf=(shf,))
    return tac_steady(int(arg)) if kind == "steady" else tac_night(int(arg))


def run(spec: RunSpec) -> dict:
    """One run. Backward: particles uniform in [z_lo, z_hi] at t_r = ``t_end_hour``,
    integrated back ``hours``; per particle the residence dt/ρ in each Z_EDGES layer,
    in the target layer per hour of age, in the boundary layer and above it, the first
    age at which it is at or below h, and the snapshot 1{z in target}/ρ at
    ``snap_hours``. Forward: particles uniform in [z_lo, z_hi] at t_r − hours,
    integrated forward to t_r; per particle the snapshot 1{z in target}/ρ at the end
    and the residence in the target over the run."""

    torch.set_num_threads(spec.threads)
    from lpdm.air_density import ParticleDryAirDensity
    from lpdm.gpu_engine import GPUEngine

    col = column_of(spec)
    wins = windows(col)
    steady = len(wins) == 1
    forward = spec.direction == "forward"
    n = spec.n_particles
    n_steps = int(round(spec.hours * 3600.0 / spec.dt))
    t_r = 3600.0 * (spec.t_end_hour if spec.t_end_hour is not None else col.hours)
    t_start = t_r - n_steps * spec.dt if forward else t_r

    scheme = scheme_class(spec.switch)(n_substeps=spec.n_substeps, static_substeps=False,
                                        **spec.scheme_kwargs)  # fmt: skip
    seed = 1000 * spec.seed + spec.chunk
    if spec.n_fine:
        engine = coupled_engine_class()(seed=seed, n_fine=spec.n_fine, n_sub=spec.n_substeps,
                                        n=n, move_kick=spec.move_kick, device="cpu",
                                        dtype=torch.float32)  # fmt: skip
    else:
        if spec.move_kick != 1.0:  # the diagnostic lives in the coupled engine only
            raise ValueError("move_kick != 1 needs n_fine > 0 (use n_fine = n_substeps)")
        engine = GPUEngine(device="cpu", dtype=torch.float32)
    from test_reciprocity import eulerian_sigmas

    gen = torch.Generator().manual_seed(10_000 + seed)
    particles = torch.zeros(n, 4, dtype=torch.float32)
    particles[:, 0] = LON0
    particles[:, 1] = LAT0
    particles[:, 2] = spec.z_lo + (spec.z_hi - spec.z_lo) * torch.rand(n, generator=gen)
    particles[:, 3] = 1.0 / n
    k0, a0 = window_at(wins, t_start)
    scheme._forward_in_time = forward
    torch.manual_seed(seed)
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    sig = eulerian_sigmas(scheme, wins[k0], particles[:, :3], engine, t_alpha=a0)
    state["u_prime"] = sig[:, 0] * torch.randn(n)
    state["v_prime"] = sig[:, 1] * torch.randn(n)
    state["w_prime"] = sig[:, 2] * torch.randn(n)
    state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    density = ParticleDryAirDensity("cpu")
    z_edges = torch.as_tensor(Z_EDGES, dtype=torch.float32)
    n_layers = len(Z_EDGES) - 1
    n_age = int(math.ceil(spec.hours))
    res_layer = torch.zeros(n, n_layers, dtype=torch.float64)
    res_target_age = torch.zeros(n, n_age, dtype=torch.float64)
    res_bl = torch.zeros(n, dtype=torch.float64)
    res_ft = torch.zeros(n, dtype=torch.float64)
    first_bl_age = torch.full((n,), float("nan"), dtype=torch.float64)
    snaps = {}
    snap_steps = (
        {int(round(h * 3600.0 / spec.dt)): h for h in spec.snap_hours} if not forward else {}
    )
    pid = torch.arange(n)
    t0 = time.perf_counter()
    for i in range(n_steps):
        # Met at the step's midpoint, in either direction.
        t_mid = t_start + (i + 0.5) * spec.dt if forward else t_start - (i + 0.5) * spec.dt
        k, alpha = window_at(wins, t_mid)
        if spec.n_fine:
            engine.begin_step(i)
        particles, state = scheme.step(particles=particles, state=state, met_window=wins[k],
                                       t_alpha=alpha, dt_seconds=spec.dt, active_mask=active,
                                       engine=engine)  # fmt: skip
        z = particles[:, 2].contiguous()
        inv_rho = density.inverse_density(particles[:, :3], wins[k], alpha, engine).double()
        w = spec.dt * inv_rho
        layer = (torch.bucketize(z, z_edges, right=True) - 1).clamp(0, n_layers - 1)
        res_layer.index_put_((pid, layer), w, accumulate=True)
        in_t = (z >= spec.target_lo) & (z < spec.target_hi)
        age_bin = min(int((i * spec.dt) // 3600.0), n_age - 1)
        res_target_age[:, age_bin] += torch.where(in_t, w, torch.zeros_like(w))
        h_now = scheme._limit_blh(torch.tensor(
            (1 - alpha) * float(wins[k].hour_start[CHANNELS.index("blh"), 0, 0, 0])
            + alpha * float(wins[k].hour_end[CHANNELS.index("blh"), 0, 0, 0])))  # fmt: skip
        in_bl = z <= h_now
        res_bl += torch.where(in_bl, w, torch.zeros_like(w))
        res_ft += torch.where(in_bl, torch.zeros_like(w), w)
        newly = in_bl & torch.isnan(first_bl_age)
        first_bl_age[newly] = (i + 1) * spec.dt / 3600.0
        if (i + 1) in snap_steps:
            snaps[snap_steps[i + 1]] = torch.where(in_t, inv_rho, torch.zeros_like(inv_rho))
    wall = time.perf_counter() - t0
    scheme._forward_in_time = False
    out = {
        "spec": asdict(spec),
        "steady": steady,
        "wall_seconds": wall,
        "n_steps": n_steps,
        "z_edges": list(Z_EDGES),
        "res_layer": res_layer,
        "res_target_age": res_target_age,
        "res_bl": res_bl,
        "res_ft": res_ft,
        "first_bl_age": first_bl_age,
        "z_end": particles[:, 2].double(),
        "snap": snaps,
    }
    if forward:
        out["snap_end"] = torch.where(
            (particles[:, 2] >= spec.target_lo) & (particles[:, 2] < spec.target_hi),
            inv_rho, torch.zeros_like(inv_rho))  # fmt: skip
    return out


def summarise(rec: dict) -> dict:
    """Particle means and standard errors (independent particles) of the per-particle
    arrays, so a record is small."""

    def ms(x: torch.Tensor) -> list[float]:
        x = x.double()
        return [float(x.mean()), float(x.std(unbiased=True) / math.sqrt(x.numel()))]

    s = {k: rec[k] for k in ("spec", "steady", "wall_seconds", "n_steps", "z_edges")}
    s["res_layer"] = [ms(rec["res_layer"][:, j]) for j in range(rec["res_layer"].shape[1])]
    s["res_target"] = ms(rec["res_target_age"].sum(1))
    s["res_target_age"] = [ms(rec["res_target_age"][:, j])
                           for j in range(rec["res_target_age"].shape[1])]  # fmt: skip
    s["res_bl"] = ms(rec["res_bl"])
    s["res_ft"] = ms(rec["res_ft"])
    fb = rec["first_bl_age"]
    s["frac_reached_bl"] = float((~torch.isnan(fb)).double().mean())
    s["snap"] = {str(h): ms(v) for h, v in rec["snap"].items()}
    if "snap_end" in rec:
        s["snap_end"] = ms(rec["snap_end"])
    return s


def provenance() -> dict:
    import platform
    import subprocess

    import lpdm

    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO), *a], check=True, capture_output=True,
                                  text=True).stdout.strip()  # fmt: skip
        except (OSError, subprocess.CalledProcessError):
            return "unrecorded"

    return {"lpdm_file": str(Path(lpdm.__file__).resolve()), "head": git("rev-parse", "HEAD"),
            "src_tree": git("rev-parse", "HEAD:src/lpdm"),
            "src_dirty": bool(git("status", "--porcelain", "--", "src")),
            "torch": torch.__version__, "python": platform.python_version(),
            "host": platform.node(), "argv": sys.argv}  # fmt: skip


def main(argv=None) -> int:
    """Run one spec (JSON on the command line) and write the summary JSON to OUT and the
    per-particle arrays (.pt) to PARTICLES."""

    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("spec_json")
    ap.add_argument("out", type=Path)
    ap.add_argument("particles", type=Path)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO / "tests"))
    assert_worktree_lpdm()
    spec = RunSpec(**json.loads(a.spec_json))
    rec = run(spec)
    summ = summarise(rec)
    summ["provenance"] = provenance()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.particles.parent.mkdir(parents=True, exist_ok=True)
    keep = {k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in rec.items()
            if k in ("res_layer", "res_target_age", "res_bl", "res_ft", "first_bl_age", "z_end",
                     "snap_end")}  # fmt: skip
    keep["snap"] = {h: v.float() for h, v in rec["snap"].items()}
    torch.save(keep, a.particles)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(summ, indent=1))
    tmp.replace(a.out)
    print(a.out.name, f"wall {rec['wall_seconds']:.0f} s", "target", summ["res_target"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
