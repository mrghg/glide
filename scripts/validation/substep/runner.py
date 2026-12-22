"""The runner of the turbulence sub-step error study (tasks A5A-SUB and HALFKICK).

One file for every run of the study; the tables are made by ``analysis.py`` beside it. The
mechanism, the evidence and the results are in ``docs/validation/substep-error.md``.

    PYTHONPATH=src python scripts/validation/substep/runner.py <command> ...

Commands
- ``column SPEC_JSON OUT PARTICLES``: one run of the single-column harness (below): the
  production ``HannaScheme.step`` (dynamic CPU path) in a horizontally uniform column,
  backward or forward; summary JSON to OUT, per-particle arrays (.pt) to PARTICLES.
- ``specs SET``: the spec lines (JSONL, one ``RunSpec`` per line with its ``name``) of a named
  set (``SPEC_SETS``: A5A-SUB's ``item1``, ``item2``, ``item2b``, ``item2c``, ``item2d``, ...,
  and HALFKICK's ``wm``, ``transient``, ``interface``, ``recip``, ...).
- ``launch SPECS OUT PARTICLE_DIR [--jobs N] [--max-total N] [--skip-started]``: run a spec
  file, N at a time, one thread each; a spec whose summary exists is skipped (resumable);
  ``--skip-started`` also skips specs with a log, to replace a running launcher.
- ``night OUT --night YYYY-MM-DD [--release-hour 6] [--drift-displacement full|half]
  [run_realmet options]``: one real-meteorology run of the three receptors (Tacolneston 185 m
  and 10 m, Mace Head 10 m) released for an hour from ``--release-hour`` UTC on the given day
  (A5's ``run_realmet.py`` physics and observables, imported). ``--switch NAME`` (one of the
  column switches below, e.g. ``free_interface``) sets that switch's methods on the production
  class in the run's process: a diagnostic, tagged ``_NAME``.
- ``gpu OUT DAY HOUR COUNT [COUNT ...] [--drift-displacement half] [--switch NAME] [--seed S]
  [--timeout S]``: one GPU hold under the shared lock (``flock`` + ``timeout``), the counts
  run together, eager, logged to ``OUT/gpu_holds.log``.
- ``gpu-runs OUT DAY:HOUR:COUNT:SEED [...] [--slots 4] [--drift-displacement half]
  [--timeout S]`` (task HKLOOSE): one GPU hold for runs of different days, counts and seeds,
  at most ``--slots`` at once (longest first), one CPU thread each; otherwise as ``gpu``.
  A run may end in ``:full`` or ``:half`` to override ``--drift-displacement`` for itself.
  ``--label L`` (task SUBCOUNT) takes the hold through the shared ``gpu_hold.sh`` wrapper
  (fair queue, timeout at most 1500 s) instead of ``flock``; ``--in-order`` starts the runs
  in the order given (the interleaved timing runs); ``--cells-dir D`` keeps each release's
  0-40 m footprint per grid cell as ``D/<run>.npy`` (``night --cells-dir``).
- ``gate-values OUT.jsonl near_surface|sigma_floor REGIME N off|on SEED``: the value the
  near-surface or sigma-floor gate asserts on, from the gate's own harness (``tests/``), at any
  count, option and seed (appended to OUT.jsonl with the number of loops run with the option).
- ``check-halfkick``: shows that the production option reproduces A5A-SUB's harness diagnostic
  (``move_kick`` 0.5) bit for bit on a short column run.

Pytest plugin (replaces A5A-SUB's ``halfkick_plugin.py``): ``PYTHONPATH=src python
scripts/validation/substep/runner.py pytest [pytest args]`` runs pytest with this module as a
plugin: every ``HannaScheme`` the tests build gets ``drift_displacement="half"`` (forced, also
through ``lpdm.main``, which passes the config's value), and the summary prints, per test, how many sub-step loops and particle-sub-steps ran with the
option on (0 means the test never exercised it). (Not ``pytest -p runner``: that name is
pytest's own built-in ``_pytest.runner`` plugin, so the hooks here would silently not load.)

Old commands (A5A-SUB, 18-19 Dec 2026) and their replacements:
``column.py SPEC OUT P`` → ``runner.py column SPEC OUT P``; ``specs_item1.py`` (and
``specs_item2.py``, ``specs_item2b.py``, ``specs_item2c.py``) → ``runner.py specs item1``
(``item2``, ``item2b``, ``item2c``); ``specs_extra.py SET`` → ``runner.py specs SET``;
``launch.py ...`` → ``runner.py launch ...``; ``run_nights.py OUT --night D [--half-kick]`` →
``runner.py night OUT --night D [--drift-displacement half]``; ``gpu_queue.sh --hold OUT D C ...``
→ ``runner.py gpu OUT D 6 C ...``; ``pytest -p halfkick_plugin ...`` → ``runner.py pytest ...``. A spec
with ``move_kick`` 0.5 runs the production option (bit-identical to the old diagnostic); 0.0
("no kick") stays a harness-only diagnostic of the coupled engine.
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
            # Diagnostic (A5A-SUB item 2): the fraction of the current sub-step's drift kick
            # Δ·D that its own displacement carries. Production moves with the updated
            # velocity, so 1.0; 0.5 moves with w' − ½Δ·D (now the production option
            # drift_displacement "half", which run uses instead); 0.0 with w' − Δ·D.
            # The kick stays in w' for later sub-steps.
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

    scheme_kwargs = dict(spec.scheme_kwargs)
    move_kick = spec.move_kick
    if move_kick == 0.5:
        # A5A-SUB's harness diagnostic "half kick" is now the production option
        # (turbulence.drift_displacement: half; bit-identical, checked by
        # `runner.py check-halfkick`). Its old records reproduce through it.
        scheme_kwargs["drift_displacement"] = "half"
        move_kick = 1.0
    scheme = scheme_class(spec.switch)(n_substeps=spec.n_substeps, static_substeps=False,
                                        **scheme_kwargs)  # fmt: skip
    seed = 1000 * spec.seed + spec.chunk
    if spec.n_fine:
        engine = coupled_engine_class()(seed=seed, n_fine=spec.n_fine, n_sub=spec.n_substeps,
                                        n=n, move_kick=move_kick, device="cpu",
                                        dtype=torch.float32)  # fmt: skip
    else:
        if move_kick != 1.0:  # the remaining diagnostic (no kick) lives in the coupled engine
            raise ValueError("move_kick 0 needs n_fine > 0 (use n_fine = n_substeps)")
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
    snaps_z = {}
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
            snaps_z[snap_steps[i + 1]] = z.clone()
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
        "snap_z": snaps_z,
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
    s["snap_z"] = {str(h): [float(v.double().mean()), float(v.double().std())]
                   for h, v in rec.get("snap_z", {}).items()}  # fmt: skip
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


def column_main(argv=None) -> int:
    """Run one spec (JSON on the command line) and write the summary JSON to OUT and the
    per-particle arrays (.pt) to PARTICLES."""

    import argparse
    import json

    ap = argparse.ArgumentParser(prog="runner.py column")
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
    keep["snap_z"] = {h: v.float() for h, v in rec.get("snap_z", {}).items()}
    torch.save(keep, a.particles)
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(summ, indent=1))
    tmp.replace(a.out)
    print(a.out.name, f"wall {rec['wall_seconds']:.0f} s", "target", summ["res_target"], flush=True)
    return 0


# ---------------------------------------------------------------------------
# spec sets (JSONL; each line a RunSpec with its "name")
# ---------------------------------------------------------------------------

_R = dict(z_lo=175.0, z_hi=195.0)  # the 185 m inlet row
_S = dict(target_lo=0.0, target_hi=40.0)  # the 0-40 m source layer
ITEM1_STEADY_F = {32: 332, 128: 428}  # item 1's forward seeds (300 + count)


def _set_item1():
    """A5A-SUB item 1: steady and moving-h TAC columns, backward 16-256 coupled; forward
    references (was specs_item1.py)."""

    for chunk in range(4):
        for n in (16, 32, 64, 128, 256):
            yield dict(name=f"night_b_n{n:03d}_c{chunk}", column="night:12",
                       direction="backward", hours=12.0, n_particles=25_000, n_substeps=n,
                       seed=1, chunk=chunk, n_fine=256, **_R, **_S)  # fmt: skip
    for chunk in range(2):
        for n in (16, 32, 128):
            yield dict(name=f"steady_b_n{n:03d}_c{chunk}", column="steady:12",
                       direction="backward", hours=12.0, n_particles=25_000, n_substeps=n,
                       seed=2, chunk=chunk, n_fine=128, **_R, **_S)  # fmt: skip
    for t_s in (0, 3, 6, 9):
        for n in (128, 256):
            for chunk in range(2):
                yield dict(name=f"night_f_ts{t_s:02d}_n{n:03d}_c{chunk}", column="night:12",
                           direction="forward", z_lo=0.0, z_hi=40.0, hours=float(12 - t_s),
                           t_end_hour=12.0, target_lo=175.0, target_hi=195.0,
                           n_particles=25_000, n_substeps=n, seed=100 + n + t_s, chunk=chunk,
                           snap_hours=())  # fmt: skip
    for n in (32, 128):
        for chunk in range(2):
            yield _steady("forward", n, chunk)


def _set_item2():
    """A5A-SUB item 2: one switch at a time on the moving-h night, receptor heights, the
    steady 00 UTC column, the outer step at fixed sub-step lengths (was specs_item2.py)."""

    base = dict(column="night:12", direction="backward", hours=12.0, n_particles=25_000, seed=3)

    def add(tag, counts=(32, 128), n_fine=128, **kw):
        for chunk in range(4):
            for n in counts:
                d = {**base, **_R, **_S, "n_substeps": n, "chunk": chunk, "n_fine": n_fine, **kw}
                yield {"name": f"{tag}_n{n:03d}_c{chunk}", **d}

    yield from add("sw_production")
    for sw in ("free_interface", "lid_interface", "fd_drift_gradient", "no_density_drift",
               "no_clip"):  # fmt: skip
        yield from add(f"sw_{sw}", switch=sw)
    yield from add("sw_basal_zero_gradient", scheme_kwargs={"basal_zero_gradient": True})
    yield from add("sw_zubl10", scheme_kwargs={"z_ubl_m": 10.0})
    for lo in (40.0, 90.0, 140.0, 240.0, 390.0):
        yield from add(f"rz{int(lo + 10):03d}", z_lo=lo, z_hi=lo + 20.0)
    yield from add("steady00", column="steady:6")
    yield from add("dt030", counts=(16, 64), n_fine=64, dt=30.0)
    yield from add("dt120", counts=(64, 256), n_fine=256, dt=120.0)


def _closed(tag, column, h, n, chunk, seed, *, switch="lid_interface", counts_fine=128, **kw):
    """A closed column: lid at h (``lid_interface``), start uniform in [0, h], 6 h."""

    return dict(name=f"{tag}_n{n:03d}_c{chunk}", column=column, direction="backward", z_lo=0.0,
                z_hi=h, hours=6.0, n_particles=25_000, n_substeps=n, seed=seed, chunk=chunk,
                n_fine=counts_fine, switch=switch, target_lo=0.0, target_hi=40.0, snap_hours=[],
                **kw)  # fmt: skip


def _set_item2b():
    """A5A-SUB item 2b: closed columns at 00 and 03 UTC, with the switches not about h (was
    specs_item2b.py)."""

    for hour in (6, 9):
        h = TAC_NIGHT["blh"][hour]
        for sw, kw in (("production", {}), ("fd_drift_gradient", {}), ("no_density_drift", {}),
                       ("basal", {"scheme_kwargs": {"basal_zero_gradient": True}})):  # fmt: skip
            if hour == 9 and sw != "production":
                continue
            switch = "lid_interface" if sw in ("production", "basal") else "lid_interface+" + sw
            for chunk in range(2):
                for n in (16, 32, 128):
                    yield _closed(f"wm{hour:02d}_{sw}", f"steady:{hour}", h, n, chunk, 5,
                                  switch=switch, **kw)  # fmt: skip


def _set_item2c():
    """A5A-SUB item 2c: the closed 00 UTC column with T_Lw held at 30 s, the T_L floors off,
    no clip, a 10 m basal layer (was specs_item2c.py)."""

    h = TAC_NIGHT["blh"][6]
    for tag, kw in (("constant_tlw", {"switch": "lid_interface+constant_tlw"}),
                    ("no_tl_floor", {"switch": "lid_interface+no_tl_floor"}),
                    ("no_clip", {"switch": "lid_interface+no_clip"}),
                    ("zubl10", {"scheme_kwargs": {"z_ubl_m": 10.0}})):  # fmt: skip
        for chunk in range(2):
            for n in (16, 32, 128):
                yield _closed(f"wm06_{tag}", "steady:6", h, n, chunk, 5, **kw)


def _set_item2d():
    """A5A-SUB item 2d: half kick (move_kick 0.5, now the production option) and no kick (0.0)
    in the closed 00 UTC column; the half kick on the moving-h night (was specs_extra.py)."""

    for mk, tag in ((0.5, "halfkick"), (0.0, "nokick")):
        for chunk in range(2):
            for n in (16, 32, 128):
                yield _closed(f"wm06_{tag}", "steady:6", 376.6, n, chunk, 5, move_kick=mk)
    for chunk in range(4):
        for n in (32, 128):
            yield dict(name=f"sw_halfkick_n{n:03d}_c{chunk}", column="night:12",
                       direction="backward", hours=12.0, n_particles=25_000, n_substeps=n,
                       seed=3, chunk=chunk, n_fine=128, move_kick=0.5, **_R, **_S)  # fmt: skip


_CLOSED_COLUMNS = {"wmconv": ("fixed:1000,0.3,100", 1000.0), "wmneut": ("fixed:800,0.4,0.0", 800.0)}


def _set_item2e():
    """A5A-SUB item 2e: neutral and convective closed columns, production and half kick."""

    for tag, (col, h) in _CLOSED_COLUMNS.items():
        for mk, sw in ((1.0, "production"), (0.5, "halfkick")):
            for chunk in range(2):
                for n in (16, 32, 128):
                    yield _closed(f"{tag}_{sw}", col, h, n, chunk, 7, move_kick=mk)


def _steady(direction, n, chunk, **kw):
    if direction == "backward":
        d = dict(name=f"steady_b_n{n:03d}_c{chunk}", column="steady:12", direction="backward",
                 hours=12.0, n_particles=25_000, n_substeps=n, seed=2, chunk=chunk, n_fine=128,
                 **_R, **_S)  # fmt: skip
    else:
        d = dict(name=f"steady_f_n{n:03d}_c{chunk}", column="steady:12", direction="forward",
                 z_lo=0.0, z_hi=40.0, hours=12.0, t_end_hour=12.0, target_lo=175.0,
                 target_hi=195.0, n_particles=25_000, n_substeps=n,
                 seed=ITEM1_STEADY_F.get(n, 300 + n), chunk=chunk, snap_hours=[])  # fmt: skip
    d.update(kw)
    return d


def _set_item2f(forward_fixed=False):
    """A5A-SUB item 2f: the steady case with the half kick (item2f_forward: the forward lines
    as rerun with ``n_fine = n_substeps``)."""

    if not forward_fixed:
        for n in (32, 128):
            for c in (0, 1):
                d = _steady("backward", n, c, move_kick=0.5)
                yield dict(d, name=d["name"].replace("steady_", "steadyhk_"))
    for n in (32, 128):
        for c in range(4):
            d = _steady("forward", n, c, move_kick=0.5)
            if forward_fixed:
                d["n_fine"] = n
            yield dict(d, name=d["name"].replace("steady_", "steadyhk_"))


def _set_more_forward():
    for t_s in (3, 6):
        for chunk in range(2, 6):
            yield dict(name=f"night_f_ts{t_s:02d}_n256_c{chunk}", column="night:12",
                       direction="forward", z_lo=0.0, z_hi=40.0, hours=float(12 - t_s),
                       t_end_hour=12.0, target_lo=175.0, target_hi=195.0, n_particles=25_000,
                       n_substeps=256, seed=100 + 256 + t_s, chunk=chunk, snap_hours=[])  # fmt: skip


def _set_more_steady():
    for n in (32, 128):
        for c in (2, 3):
            yield _steady("forward", n, c)


def _set_rz010():
    for chunk in range(4):
        for n in (32, 128):
            yield dict(name=f"rz010_n{n:03d}_c{chunk}", column="night:12", direction="backward",
                       hours=12.0, n_particles=25_000, seed=3, z_lo=0.0, z_hi=20.0, n_substeps=n,
                       chunk=chunk, n_fine=128, **_S)  # fmt: skip


# --- HALFKICK sets (19 Dec 2026). The option rides in scheme_kwargs. ---------------------

_HALF = {"drift_displacement": "half"}
_WM_COUNTS = (4, 8, 16, 32, 64, 128)
_WM_COLUMNS = {
    "stable": ("steady:6", 376.6),  # TAC 00 UTC, 17 Jan 2024: h 377 m, u* 0.515, H -51 W m-2
    "neutral": ("fixed:800,0.4,0.0", 800.0),
    "convective": ("fixed:1000,0.3,100", 1000.0),
}


def _set_wm(chunks=4, seed=11):
    """Closed columns (lid at h), start well mixed, 6 h, option off and on, 4-128 sub-steps
    coupled to 128 (each option paired across counts and with the other option)."""

    for regime, (col, h) in _WM_COLUMNS.items():
        for opt, kw in (("off", {}), ("on", {"scheme_kwargs": _HALF})):
            for chunk in range(chunks):
                for n in _WM_COUNTS:
                    yield _closed(f"wm_{regime}_{opt}", col, h, n, chunk, seed, **kw)


def _set_wm_pilot():
    """One chunk at 32 of each closed column and option (the noise pilot for the tolerances)."""

    for d in _set_wm(chunks=1, seed=10):
        if d["n_substeps"] == 32:
            yield dict(d, name=d["name"].replace("wm_", "wmpilot_"))


_TRANSIENT_SNAPS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0)
_TRANSIENT_COUNTS = (8, 16, 32, 64, 256)


def _set_transient(chunks=2, seed=13):
    """The time-dependent spread of a release (backward, interface open): from the 185 m row
    in the stable 00 UTC column and the convective column, and from 0-10 m in the stable one;
    snapshots of the 0-40 m share and of z at ``_TRANSIENT_SNAPS`` hours; 3 h; option off and
    on at 8-64 sub-steps against 256 (coupled, so every count and option is paired)."""

    cases = {"trs185": ("steady:6", 175.0, 195.0), "trc185": ("fixed:1000,0.3,100", 175.0, 195.0),
             "trs005": ("steady:6", 0.0, 10.0)}  # fmt: skip
    for tag, (col, lo, hi) in cases.items():
        for opt, kw in (("off", {}), ("on", {"scheme_kwargs": _HALF})):
            for chunk in range(chunks):
                for n in _TRANSIENT_COUNTS:
                    yield dict(name=f"{tag}_{opt}_n{n:03d}_c{chunk}", column=col,
                               direction="backward", z_lo=lo, z_hi=hi, hours=3.0,
                               n_particles=25_000, n_substeps=n, seed=seed, chunk=chunk,
                               n_fine=256, target_lo=0.0, target_hi=40.0,
                               snap_hours=_TRANSIENT_SNAPS, **kw)  # fmt: skip


def _set_recip():
    """Steady stable column (A5A-SUB item 1's: TAC 06 UTC held, receptor row 175-195 m, 17 m
    above h): backward from the row and forward from 0-40 m, 12 h, with the option on at 32
    and 128 (4 backward and 8 forward chunks each) and at 256 (2 and 4), new seeds. The
    option-off values are A5A-SUB's records (``item1``, ``more_steady``)."""

    for n, b_chunks, f_chunks in ((32, 4, 8), (128, 4, 8), (256, 2, 4)):
        for c in range(b_chunks):
            d = _steady("backward", n, c, seed=21, n_fine=n, scheme_kwargs=_HALF)
            yield dict(d, name=f"recip_on_b_n{n:03d}_c{c}")
        for c in range(f_chunks):
            d = _steady("forward", n, c, seed=500 + n, scheme_kwargs=_HALF)
            yield dict(d, name=f"recip_on_f_n{n:03d}_c{c}")


def _set_recip_coupled():
    """HALFKICK item 3: the steady reciprocity column with the option on, 32 and 128 coupled
    (n_fine 128, same seed), backward and forward, 4 x 25,000 each, with the interface rule as
    in production and switched off (``free_interface``): the forward run's sub-step dependence
    paired by particle, and whether the interface rule carries it."""

    for sw in ("production", "free_interface"):
        tag = "prod" if sw == "production" else "free"
        for n in (32, 128):
            for c in range(4):
                d = _steady("backward", n, c, seed=31, n_fine=128, switch=sw, scheme_kwargs=_HALF)
                yield dict(d, name=f"recipc_{tag}_b_n{n:03d}_c{c}")
                d = _steady("forward", n, c, seed=41, n_fine=128, switch=sw, scheme_kwargs=_HALF)
                yield dict(d, name=f"recipc_{tag}_f_n{n:03d}_c{c}")


_NEIGHBOUR_COUNTS = (32, 48, 56, 64, 72, 80, 96, 128)


def _set_wm_counts(chunks=2, seed=51):
    """HKLOOSE: the stable closed column (as ``wm``) with the option on at 32-128 sub-steps
    including the counts beside 64, each count with its OWN noise (``n_fine`` 0: the CPU
    engine's default generator, seeded per chunk as every other set), so any count-specific
    departure from well mixed shows unpaired against the known answer 1."""

    col, h = _WM_COLUMNS["stable"]
    for chunk in range(chunks):
        for n in _NEIGHBOUR_COUNTS:
            yield _closed("wmn_stable_on", col, h, n, chunk, seed, counts_fine=0,
                          scheme_kwargs=_HALF)  # fmt: skip


# --- SUBCOUNT sets (21 Dec 2026): how few sub-steps suffice with the half kick. ----------

_SC_COUNTS = (4, 8, 16, 32, 64, 128)


def _set_wm_more(first=4, last=12, seed=11):
    """SUBCOUNT: HALFKICK's coupled closed columns (``wm``: seed 11, chunks 0-3), option on,
    extended by chunks 4-11 at 4-128 sub-steps. The names are the ``wm`` family's, so with
    HALFKICK's option-on records linked into the same directories ``analysis.py wm`` pools all
    twelve chunks (300,000 particles per count and regime, every count paired by particle)."""

    for regime, (col, h) in _WM_COLUMNS.items():
        for chunk in range(first, last):
            for n in _SC_COUNTS:
                yield _closed(f"wm_{regime}_on", col, h, n, chunk, seed, scheme_kwargs=_HALF)


def _set_wm_indep(chunks_short=8, chunks_long=4):
    """SUBCOUNT: the three closed columns, option on, each count with its OWN noise and its own
    seed (``n_fine`` 0, seed 700 + count): nothing is shared between counts, so each count's
    departure from well mixed (1) and from 128 is measured unpaired. 8 chunks at 8-32, 4 at 64
    and 128 (25,000 particles each)."""

    for regime, (col, h) in _WM_COLUMNS.items():
        for n in (8, 16, 32, 64, 128):
            for chunk in range(chunks_short if n <= 32 else chunks_long):
                yield _closed(f"wmi_{regime}_on", col, h, n, chunk, 700 + n, counts_fine=0,
                              scheme_kwargs=_HALF)  # fmt: skip


def _set_steep(chunks=2, seed=81):
    """SUBCOUNT: steep columns, where the sub-step reaches and passes T_Lw. The T_L floors are
    switched off (``no_tl_floor``; under the defaults T_Lw >= 30 s in the boundary layer, so
    Δ/T_Lw <= 0.25 at 8 sub-steps): the stable 00 UTC TAC column (unfloored T_Lw 0.86 s at
    2 m: Δ/T_Lw up to 8.8 at 8 sub-steps, 2.2 at 32) and a shallow stable column (h 30 m,
    u* 0.1, H -10 W m-2, h/L 3.3: T_Lw 2.8 s at 2 m, Δ/T_Lw up to 2.6 at 8), option on and
    off, coupled to 128; target layer 0-10% of h."""

    cols = {"stp_tac": ("steady:6", 376.6), "stp_shallow": ("fixed:30,0.1,-10", 30.0)}
    for tag, (col, h) in cols.items():
        for opt, kw in (("off", {}), ("on", {"scheme_kwargs": _HALF})):
            for chunk in range(chunks):
                for n in _SC_COUNTS:
                    d = _closed(f"{tag}_{opt}", col, h, n, chunk, seed,
                                switch="lid_interface+no_tl_floor", **kw)  # fmt: skip
                    d["target_hi"] = round(0.1 * h, 2)
                    yield d


def subcount_seed(day: str, hour: int) -> int:
    """SUBCOUNT's seed of a real-meteorology case: 600000 + 1000·day of month + 500 for a
    12 UTC release (06 UTC: + 0). Cases differ by at least 500, so their release streams
    (seed + 0..47) are disjoint and their device generators differ."""

    return 600_000 + 1000 * int(day[-2:]) + (500 if hour == 12 else 0)


SPEC_SETS = {
    "item1": _set_item1, "item2": _set_item2, "item2b": _set_item2b, "item2c": _set_item2c,
    "item2d": _set_item2d, "item2e": _set_item2e, "item2f": _set_item2f,
    "item2f_forward": lambda: _set_item2f(forward_fixed=True), "more_forward": _set_more_forward,
    "more_steady": _set_more_steady, "rz010": _set_rz010,
    "wm": _set_wm, "wm_pilot": _set_wm_pilot, "transient": _set_transient, "recip": _set_recip, "recip_coupled": _set_recip_coupled,
    "wm_counts": _set_wm_counts,
    "wm_more": _set_wm_more, "wm_indep": _set_wm_indep, "steep": _set_steep,
}  # fmt: skip


# ---------------------------------------------------------------------------
# launcher (was launch.py)
# ---------------------------------------------------------------------------


def _n_harness() -> int:
    """Column processes of this checkout now running (every launch, not only this one)."""

    import subprocess

    out = subprocess.run(["pgrep", "-f", f"{Path(__file__).resolve()} column"],
                         capture_output=True, text=True)  # fmt: skip
    return len(out.stdout.split())


def launch(specs: Path, out: Path, particles: Path, jobs: int, max_total: int = 0,
           skip_started: bool = False) -> int:  # fmt: skip
    import json
    import os
    import subprocess

    todo = []
    for line in specs.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        name = d.pop("name")
        if (out / f"{name}.json").exists():
            continue
        if skip_started and (out / "logs" / f"{name}.log").exists():
            continue  # started by an earlier launcher that is still running it
        todo.append((name, d))
    # Longest first (sub-steps x steps x particles), so the pool drains evenly.
    todo.sort(key=lambda t: -t[1]["n_substeps"] * t[1]["hours"] * t[1]["n_particles"])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    running: list[tuple[str, subprocess.Popen]] = []
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    while todo or running:
        while todo and len(running) < jobs and (not max_total or _n_harness() < max_total):
            name, d = todo.pop(0)
            log = open(logs / f"{name}.log", "w")  # noqa: SIM115 (closed with the process)
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "column",
                                  json.dumps(d), str(out / f"{name}.json"),
                                  str(particles / f"{name}.pt")],
                                 stdout=log, stderr=subprocess.STDOUT, env=env)  # fmt: skip
            print(f"start {name} pid {p.pid}", flush=True)
            running.append((name, p))
        time.sleep(5)
        for name, p in list(running):
            if p.poll() is not None:
                print(f"done {name} rc {p.returncode}", flush=True)
                running.remove((name, p))
    return 0


# ---------------------------------------------------------------------------
# real meteorology (was run_nights.py and gpu_queue.sh)
# ---------------------------------------------------------------------------

SITES = {
    "TAC185": {"lon": 1.1387, "lat": 52.5176, "z": 185.0},
    "TAC10": {"lon": 1.1387, "lat": 52.5176, "z": 10.0},
    "MHD10": {"lon": -9.9046, "lat": 53.3267, "z": 10.0},
}
STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
PY = "/home/u6za/chxmr.u6za/code/glide/.venv/bin/python"
GPU_LOCK = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock"
GPU_HOLD = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu_hold.sh"


def night(argv: list[str]) -> int:
    """One real-meteorology run: A5's ``run_realmet.py`` (imported, not copied) with this
    study's three receptors released ``--release-hour``:00-+1 h UTC on ``--night``. The tag is
    ``night<YYYYMMDD>`` for a 06 UTC release (A5A-SUB's records), ``day<YYYYMMDD>h<HH>``
    otherwise, with ``hk`` appended when ``--drift-displacement half``."""

    sys.path.insert(0, str(REPO / "scripts" / "validation" / "convergence"))
    import run_realmet

    argv = list(argv)

    def pop(flag, default=None):
        if flag not in argv:
            return default
        i = argv.index(flag)
        v = argv[i + 1]
        del argv[i : i + 2]
        return v

    day = pop("--night")
    if day is None:
        raise SystemExit("--night YYYY-MM-DD is required")
    hour = int(pop("--release-hour", "6"))
    drift = pop("--drift-displacement", "full")
    if drift not in ("full", "half"):
        raise SystemExit("--drift-displacement must be full or half")
    switch = pop("--switch", "production")
    cells_dir = pop("--cells-dir")
    if cells_dir is not None:
        # SUBCOUNT: also keep each release's 0-40 m footprint per grid cell (summed over the
        # time-ago bins), float32, as <cells_dir>/<run dir name>.npy [release, lat, lon], for
        # per-cell errors; the record's observables are unchanged apart from "cells_file".
        cells = Path(cells_dir)
        cells.mkdir(parents=True, exist_ok=True)
        base_obs = run_realmet.observables

        def observables_with_cells(store):
            import xarray as xr

            out = base_obs(store)
            ds = xr.open_zarr(store)
            k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
            fp = ds["footprint"].isel(z_bin=k0).sum("time_ago")
            arr = fp.transpose("release", "latitude", "longitude").values.astype(np.float32)
            path = cells / f"{Path(store).parent.name}.npy"
            np.save(path, arr)
            out["cells_file"] = str(path)
            return out

        run_realmet.observables = observables_with_cells
    if switch != "production":
        # Diagnostic only: the switch's methods are set on the production class in this
        # process (the scheme is built by run_realmet through the registry).
        from lpdm.turbulence import HannaScheme

        for name, fn in vars(scheme_class(switch)).items():
            if callable(fn) and not name.startswith("__"):
                setattr(HannaScheme, name, fn)
    run_realmet.STORE = STORE
    run_realmet.CASE = {k: {**v, "start": f"{day}T{hour:02d}:00:00Z"} for k, v in SITES.items()}
    build = run_realmet.build_config

    def build_with_option(args, out):
        cfg = build(args, out)
        if drift != "full":
            cfg["turbulence"]["drift_displacement"] = drift
        return cfg

    run_realmet.build_config = build_with_option
    if "--tag" not in argv:
        stem = "night" if hour == 6 else "day"
        tag = stem + day.replace("-", "") + ("" if hour == 6 else f"h{hour:02d}")
        tag += "hk" if drift == "half" else ""
        tag += "" if switch == "production" else "_" + switch
        if "--seed" in argv and argv[argv.index("--seed") + 1] != "42":
            tag += "_s" + argv[argv.index("--seed") + 1]
        argv += ["--tag", tag]
    if "--levels" not in argv:
        argv += ["--levels", "40"]
    return run_realmet.main(argv)


def gpu_hold(out: Path, day: str, hour: int, counts: list[int], drift: str, timeout_s: int,
             met_cache: Path, hours: int = 12, switch: str = "production",
             seed: int = 42) -> int:  # fmt: skip
    """One hold of the shared GPU: wait for the lock, then run ``counts`` together (eager),
    each a ``night`` run, under ``timeout``; start and end logged to OUT/gpu_holds.log."""

    what = f"{day} {hour:02d}h {drift} {switch} n={counts}" + (
        "" if seed == 42 else f" seed {seed}"
    )
    runs = [(day, hour, c, seed) for c in counts]
    return _hold(out, runs, drift, timeout_s, met_cache, hours, switch, len(runs), what, 2)


def _hold(out: Path, runs: list[tuple[str, int, int, int]], drift: str, timeout_s: int,
          met_cache: Path, hours: int, switch: str, slots: int, what: str,
          threads: int, label: str = "", in_order: bool = False,
          cells_dir: Path | None = None) -> int:  # fmt: skip
    """The GPU hold shared by ``gpu`` and ``gpu-runs``: ``runs`` of (day, hour, count, seed),
    at most ``slots`` at once (the longest first, or as given with ``in_order``), under the
    lock and ``timeout``; with ``label``, through the shared ``gpu_hold.sh`` wrapper."""

    import os
    import subprocess

    out.mkdir(parents=True, exist_ok=True)
    log = out / "gpu_holds.log"
    inner = [f'echo "$(date -u +%FT%T) hold start: {what}" >> {log}']
    for run in runs if in_order else sorted(runs, key=lambda r: -r[2]):
        day, hour, c, seed = run[:4]
        rdrift = run[4] if len(run) > 4 else drift  # SUBCOUNT: a run may carry its own kick
        tag = f"{day.replace('-', '')}h{hour:02d}{'hk' if rdrift == 'half' else ''}_{switch}_n{c}"
        tag += "" if seed == 42 else f"_s{seed}"
        if slots < len(runs):
            inner.append(f"while [ $(jobs -rp | wc -l) -ge {slots} ]; do wait -n; done")
        inner.append(
            f"{PY} {Path(__file__).resolve()} night {out} --night {day} --release-hour {hour} "
            f"--drift-displacement {rdrift} --switch {switch} --n-substeps {c} --hours {hours} "
            f"--device cuda --seed {seed} "
            f"--met-cache {met_cache}"
            + (f" --cells-dir {cells_dir}" if cells_dir else "")
            + f" > {out}/run_{tag}.log 2>&1 &"
        )
        if slots < len(runs):
            inner.append(f'echo "$(date -u +%FT%T) start {tag} pid $!" >> {log}')
    inner += [
        "wait",
        f'echo "$(date -u +%FT%T) hold end: {what}" >> {log}',
    ]
    script = "\n".join(inner)
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), OMP_NUM_THREADS=str(threads))
    env.pop("GLIDE_COMPILE", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with open(log, "a") as fh:
        fh.write(f"{datetime.now(UTC):%FT%T} waiting for lock: {what}\n")
    if label:
        # Task SUBCOUNT (21 Dec 2026): the shared wrapper queues fairly on a node-local lock,
        # applies the timeout (at most 1500 s) and logs to gpu_holds_all.log; agents no longer
        # take the lock with flock themselves.
        cmd = [GPU_HOLD, str(min(timeout_s, 1500)), label, "bash", "-c", script]
    else:
        cmd = ["flock", GPU_LOCK, "timeout", "-k", "30", str(timeout_s), "bash", "-c", script]
    rc = subprocess.run(cmd, env=env).returncode
    with open(log, "a") as fh:
        fh.write(f"{datetime.now(UTC):%FT%T} released (rc {rc}): {what}\n")
    return rc


# ---------------------------------------------------------------------------
# bit-identity of the production option with the old harness diagnostic
# ---------------------------------------------------------------------------


def check_halfkick() -> int:
    """A short closed-column run (stable 00 UTC, 2,000 particles, 20 min, 16 sub-steps) with
    A5A-SUB's engine diagnostic (``move_kick`` 0.5 through the coupled engine) and with the
    production option; the particle heights must be bit-identical."""

    from lpdm.turbulence import HannaScheme

    sys.path.insert(0, str(REPO / "tests"))
    assert_worktree_lpdm()
    base = dict(column="steady:6", direction="backward", z_lo=0.0, z_hi=376.6, hours=1 / 3,
                n_particles=2000, n_substeps=16, seed=5, n_fine=128, switch="lid_interface",
                target_lo=0.0, target_hi=40.0, snap_hours=())  # fmt: skip
    new = run(RunSpec(**base, move_kick=0.5))  # routed to the production option
    assert HannaScheme().drift_displacement == "full"

    old_cls = coupled_engine_class()

    class OldEngine(old_cls):  # the diagnostic as A5A-SUB ran it: w' − ½·drift·Δ in the engine
        def __init__(self, **kw):
            super().__init__(**{**kw, "move_kick": 0.5})

    orig = coupled_engine_class
    globals()["coupled_engine_class"] = lambda: OldEngine
    try:
        old = run(RunSpec(**base))  # production scheme, engine-side half kick
    finally:
        globals()["coupled_engine_class"] = orig
    prod = run(RunSpec(**base))  # production (full kick): must differ
    if torch.equal(new["z_end"], prod["z_end"]):
        print("the option had no effect: check failed")
        return 1
    same = torch.equal(new["z_end"], old["z_end"])
    print(f"z_end bit-identical: {same}; max |diff| "
          f"{float((new['z_end'] - old['z_end']).abs().max()):.3g} m")  # fmt: skip
    return 0 if same else 1


# ---------------------------------------------------------------------------
# gate values: the near-surface and sigma-floor gates' own harnesses, values printed
# ---------------------------------------------------------------------------


def gate_values(gate: str, regime: str, n_sub: int, option: str, seed: int, threads: int) -> dict:
    """The value a gate asserts on, from the gate's own harness imported unchanged from
    ``tests/``, at a chosen sub-step count, option and seed (the tests fix the count and seed).
    ``near_surface``: lowest 5% and 0-40 m occupancy of a closed column over its share
    (``tests/test_near_surface_well_mixed.py``, tolerance ±0.09); ``sigma_floor``: the
    downward/upward exchange ratio across a stable top (``tests/test_sigma_floor_gradient.py``,
    band 0.98-1.32, 1 in the short-sub-step limit)."""

    sys.path.insert(0, str(REPO / "tests"))
    torch.set_num_threads(threads)
    assert_worktree_lpdm()
    drift = {"off": "full", "on": "half"}[option]
    calls = {"loops": 0}
    from lpdm.turbulence import hanna

    orig = hanna.HannaScheme._integrate_vertical_substeps

    def counted(self, **kw):
        if self.drift_displacement == "half":
            calls["loops"] += 1
        return orig(self, **kw)

    hanna.HannaScheme._integrate_vertical_substeps = counted
    out = {"gate": gate, "regime": regime, "n_sub": n_sub, "option": option, "seed": seed}
    t0 = time.perf_counter()
    if gate == "near_surface":
        import test_near_surface_well_mixed as T

        blh, ustar, shf = T.REGIMES[regime]
        torch.manual_seed(seed)
        engine = T._LidEngine(blh, device="cpu")
        scheme = T._LidHanna(meander_enabled=False, static_substeps=False, n_substeps=n_sub,
                             drift_displacement=drift)  # fmt: skip
        met = T._met(blh, ustar, shf)
        n = 20_000
        particles = torch.zeros(n, 4, dtype=torch.float32)
        particles[:, 1] = 45.0
        particles[:, 2] = torch.rand(n, dtype=torch.float32) * blh
        particles[:, 3] = 1.0 / n
        state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
        active = torch.ones(n, dtype=torch.bool)
        samples = []
        for step in range(1, 361):  # as the test: 6 h at 60 s, every 15 min from 2 h
            particles, state = scheme.step(particles, state, met, t_alpha=0.5, dt_seconds=60.0,
                                           active_mask=active, engine=engine)  # fmt: skip
            if step >= 120 and step % 15 == 0:
                samples.append(particles[:, 2].clone())
        z = torch.stack(samples)
        out.update(blh=blh, tolerance=T.TOLERANCE,
                   lowest_5pc=float((z < 0.05 * blh).float().mean()) / 0.05,
                   lowest_40m=float((z < 40.0).float().mean()) / (40.0 / blh))  # fmt: skip
    elif gate == "sigma_floor":
        import test_sigma_floor_gradient as T

        scheme = hanna.HannaScheme(meander_enabled=False, static_substeps=False,
                                   n_substeps=n_sub, drift_displacement=drift)  # fmt: skip
        r, se = T.transfer_ratio(scheme, T.GATE_N_PER_ROW, seed=seed, column=regime)
        out.update(ratio=r, se=se, band=list(T.GATE_BAND))
    else:
        raise SystemExit(f"unknown gate {gate!r}")
    out["loops_with_option"] = calls["loops"]
    out["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out["provenance"] = provenance()
    return out


# ---------------------------------------------------------------------------
# pytest plugin: run tests with the option on and count that it was used
# ---------------------------------------------------------------------------

_PLUGIN = {"on": False, "loops": 0, "particle_substeps": 0, "per_test": {}, "start": (0, 0)}


def pytest_configure(config):  # noqa: ARG001 (pytest hook)
    from lpdm.turbulence import hanna

    _PLUGIN["on"] = True
    orig_init = hanna.HannaScheme.__init__
    orig_loop = hanna.HannaScheme._integrate_vertical_substeps

    def init(self, *a, **kw):
        # Forced, not a default: runs through lpdm.main pass the config's value ("full")
        # explicitly. Tests that ask for "full" on purpose (the option's own tests) are not
        # gates and are not run under the plugin.
        kw["drift_displacement"] = "half"
        orig_init(self, *a, **kw)

    def loop(self, **kw):
        if self.drift_displacement == "half":
            _PLUGIN["loops"] += 1
            mask = kw.get("active_mask")
            n_act = int(mask.sum()) if mask is not None else int(kw["T_Lw"].numel())
            _PLUGIN["particle_substeps"] += n_act * self.n_substeps
        return orig_loop(self, **kw)

    hanna.HannaScheme.__init__ = init
    hanna.HannaScheme._integrate_vertical_substeps = loop


def pytest_runtest_setup(item):  # noqa: ARG001
    _PLUGIN["start"] = (_PLUGIN["loops"], _PLUGIN["particle_substeps"])


def pytest_runtest_teardown(item):
    a, b = _PLUGIN["start"]
    _PLUGIN["per_test"][item.nodeid] = (_PLUGIN["loops"] - a, _PLUGIN["particle_substeps"] - b)


def pytest_terminal_summary(terminalreporter):
    for k, (lo, ps) in _PLUGIN["per_test"].items():
        terminalreporter.write_line(
            f"drift_displacement=half: {lo} loops, {ps} particle-sub-steps in {k}"
        )
    terminalreporter.write_line(
        f"drift_displacement=half: {_PLUGIN['loops']} loops, {_PLUGIN['particle_substeps']} "
        "particle-sub-steps in all"
    )


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    import argparse
    import json

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "column":
        return column_main(rest)
    if cmd == "specs":
        for d in SPEC_SETS[rest[0]]():
            print(json.dumps(d))
        return 0
    if cmd == "launch":
        ap = argparse.ArgumentParser(prog="runner.py launch")
        ap.add_argument("specs", type=Path)
        ap.add_argument("out", type=Path)
        ap.add_argument("particles", type=Path)
        ap.add_argument("--jobs", type=int, default=20)
        ap.add_argument("--max-total", type=int, default=0)
        ap.add_argument("--skip-started", action="store_true",
                        help="also skip specs with a log (another launcher is running them)")  # fmt: skip
        a = ap.parse_args(rest)
        return launch(a.specs, a.out, a.particles, a.jobs, a.max_total, a.skip_started)
    if cmd == "night":
        return night(rest)
    if cmd == "gpu":
        ap = argparse.ArgumentParser(prog="runner.py gpu")
        ap.add_argument("out", type=Path)
        ap.add_argument("day")
        ap.add_argument("hour", type=int)
        ap.add_argument("counts", type=int, nargs="+")
        ap.add_argument("--drift-displacement", default="full")
        ap.add_argument("--timeout", type=int, default=1440)
        ap.add_argument("--hours", type=int, default=12)
        ap.add_argument("--switch", default="production", help="diagnostic switch (column's)")
        ap.add_argument("--seed", type=int, default=42, help="run_realmet seed (tag _s<seed>)")
        ap.add_argument("--met-cache", type=Path,
                        default=Path("/scratch/u6za/chxmr.u6za/HALFKICK/met"))  # fmt: skip
        a = ap.parse_args(rest)
        return gpu_hold(a.out, a.day, a.hour, a.counts, a.drift_displacement, a.timeout,
                        a.met_cache, a.hours, a.switch, a.seed)  # fmt: skip
    if cmd == "gpu-runs":
        ap = argparse.ArgumentParser(prog="runner.py gpu-runs")
        ap.add_argument("out", type=Path)
        ap.add_argument(
            "runs", nargs="+", help="DAY:HOUR:COUNT:SEED[:full|half], e.g. 2024-01-19:6:64:100042"
        )
        ap.add_argument("--slots", type=int, default=4)
        ap.add_argument("--drift-displacement", default="full")
        ap.add_argument("--timeout", type=int, default=1440)
        ap.add_argument("--hours", type=int, default=12)
        ap.add_argument("--met-cache", type=Path,
                        default=Path("/scratch/u6za/chxmr.u6za/HALFKICK/met"))  # fmt: skip
        ap.add_argument(
            "--label", default="", help="run through gpu_hold.sh with this label (task SUBCOUNT)"
        )
        ap.add_argument(
            "--in-order",
            action="store_true",
            help="start the runs in the order given (timing runs), not longest first",
        )
        ap.add_argument(
            "--cells-dir",
            type=Path,
            default=None,
            help="keep each release's 0-40 m footprint per cell here (SUBCOUNT)",
        )
        a = ap.parse_args(rest)
        runs = []
        for r in a.runs:
            day, hour, count, seed, *drift = r.split(":")
            runs.append((day, int(hour), int(count), int(seed), *drift))
        what = f"{a.drift_displacement} {len(runs)} runs, slots {a.slots}: " + " ".join(a.runs)
        return _hold(a.out, runs, a.drift_displacement, a.timeout, a.met_cache, a.hours,
                     "production", a.slots, what, 1, a.label, a.in_order,
                     a.cells_dir)  # fmt: skip
    if cmd == "gate-values":
        ap = argparse.ArgumentParser(prog="runner.py gate-values")
        ap.add_argument("out", type=Path, help="JSONL file to append to")
        ap.add_argument("gate", choices=["near_surface", "sigma_floor"])
        ap.add_argument("regime")
        ap.add_argument("n_sub", type=int)
        ap.add_argument("option", choices=["off", "on"])
        ap.add_argument("seed", type=int)
        ap.add_argument("--threads", type=int, default=1)
        a = ap.parse_args(rest)
        rec = gate_values(a.gate, a.regime, a.n_sub, a.option, a.seed, a.threads)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "provenance"}), flush=True)
        return 0
    if cmd == "pytest":
        import pytest

        return pytest.main(rest, plugins=[sys.modules[__name__]])
    if cmd == "check-halfkick":
        return check_halfkick()
    raise SystemExit(f"unknown command {cmd!r}; see the module docstring")


if __name__ == "__main__":
    raise SystemExit(main())
