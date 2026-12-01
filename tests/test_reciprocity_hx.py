"""Reciprocity across a horizontal change in boundary-layer depth (task HXREC).

Every other reciprocity case (``test_reciprocity.py``, ``test_reciprocity_moving_h.py``,
``test_reciprocity_pulse.py``) uses horizontally uniform meteorology, so the
column a particle's turbulence is computed from never depends on where the
particle is. Here it does: in a steady, uniform westerly wind the
boundary-layer depth h deepens smoothly along the wind, from about 400 m to
about 1,000 m over a transition a few met grid cells wide, and the receptor is
an elevated inlet at 650–750 m downwind of it: inside the deep boundary layer,
above the shallow one. Tracer emitted at the surface under the shallow layer
reaches the inlet only after it has been advected into the deep layer and
mixed up; under the deep layer it is mixed up directly. The case probes
advection across a turbulence-regime change, and the sampling of h (and of
every column coefficient) at each particle's own horizontal position.

**Set-up** (``HX``, the ``near`` case). Steady met (every hourly window the
same): u = U = 5 m/s at every height, v = w = 0, u* 0.35 m/s, sensible heat
flux 150 W m⁻² (h/L −16 to −39: the unstable regime throughout), θ and
pressure as ``test_reciprocity_moving_h`` (horizontally uniform, so ρ is steady
and the flow non-divergent), and h(x) = 700 + 300·tanh((x − x_c)/w) m on a met
grid of 0.01° in longitude (787 m), x_c = −7 km and w = 1.25 km from the
receptor, so h rises from 10% to 90% of its change over 2.75 km (3.5 met
cells). The met varies in x only, never in y. Receptor: the point (0°E, 45°N),
650–750 m above ground, a one-hour window. Two source patches in the 0–40 m
layer, whole cells of the 0.025° footprint grid and 0.5° (56 km) wide in
latitude, far wider than the plume:

- ``upwind``: lon −0.2375…−0.1375 (10.8–18.7 km upwind), h 400–401 m;
- ``downwind``: lon −0.0625…−0.0125 (1.0–4.9 km upwind), h 984–1,000 m.

``HX_FAR`` puts the transition 20 km upwind and 11 km wide (0.04° grid), with
patches 35–46 km and 7–13 km upwind: the deep layer is well mixed long before
the receptor there, so that case is a mass budget and hardly sees the
transition. ``HX_UNIFORM`` is the near geometry with h = 1,000 m everywhere,
and ``HX_UNIFORM_RHO`` that with ρ_d constant through the boundary layer
(diagnostics).

**Quantity compared.** The steady-state mole-fraction enhancement at the
receptor from a constant surface flux F over one patch. Backward
(``backward_run``, ``predict_steady``): the production run path
(``lpdm.main._run`` via ``test_reciprocity_pulse.WindowReader``) writes
``footprints.zarr``; the prediction is Σ f · F · M_air / h_sfc over the
patch's cells of the 0–40 m layer and *every* age bin (a constant flux), with
f in s m³ kg⁻¹ (docs/physics.md §7). The run is long enough (1.5 h) that the
oldest age bin holds no sensitivity in either patch (``Prediction.tail``).
Forward (``forward_steady``): particles start uniformly over the patch in x
and over 0–40 m in z, with velocities from the Eulerian Gaussian, and are
stepped with the production step in forward mode (as ``test_reciprocity_pulse``:
``main._advect_active_particles`` with the wind negated, then
``HannaScheme.step`` with ``_forward_in_time``) until every one has passed
the receptor. Each particle's residence time in a receptor box (650–750 m,
x within ±Δx/2 of the receptor, Δx = 500 m), weighted by 1/ρ_d at its
position, gives

    χ = F · M_air · L_x / (Δx · Δz) · E[ Σ_k Δt · 1{in box at t_k} / ρ_d ]

(L_x the patch length; derived: a release of Q = F·A per unit time held
steady, divided by the box's air mass). The y direction is handled as
``test_reciprocity_pulse`` does: the met does not depend on y, so a particle
started at the receptor's y with displacement D_y stands for one started at
y_r − D_y, and is counted when that lies in the patch. The x direction cannot
be: the met depends on x. The box averages the forward field over 500 m
around the receptor; the bias is second order in Δx (``--boxes`` in the study
script measures it: under 0.4% between 250 m and 1 km).

**What the forward step samples.** ``HannaScheme.step`` gathers h, u*, H and
the surface temperature at each particle's own (x, y) (``_interp_surface_field``,
bilinear), on both paths, after the step's advection: so a forward step uses
the column at the particle's end-of-step position and the backward step at its
start-of-step position in forward time. They are not each other's reversal:
with u = U they sample the column U·Δt (300 m) apart. The study
measures this (``column_shift_m``: about 1.1% on the upwind patch), and the
slow test runs the forward with the read moved back by U·Δt. That reverses
only the mean-advection offset of the read: the step's own turbulent
displacement (about 60 m) and the random numbers still differ between the two
directions, so it is not an exact reversal of the backward step.

**Release velocities.** The theorem (and the forward tracer) start from the
Eulerian Gaussian. When this study was made production backward releases
started at u′ = v′ = w′ = 0, which for this elevated inlet mattered (−16% on
the downwind patch, measured), so the study started the backward releases from
the Eulerian Gaussian through a diagnostic patch and reported both. Since
decision 0037 (#91) production starts from the Eulerian Gaussian itself:
``backward_run(..., start="production")`` (the default, and the slow test's)
uses the real ``initialize_state``, and ``start="zero"`` is the historical
control, the private zero-start mode (``HannaScheme._zero_start``), checked to
be exactly zero at each particle's first active step (``release_start``).

**Planted faults** (``column_shift``): h is sampled at a horizontally shifted
position, or frozen at the receptor's column, in the backward run only.
Horizontally uniform met is blind to every such fault, so none of the other
reciprocity cases can catch it. Results: docs/VALIDATION.md §3.

What this does not test: horizontal gradients of σ_u, σ_v (GLIDE has no
horizontal well-mixed drift; argued small here, the σ_u change is spread over
kilometres), wind shear across the transition (the wind is uniform), terrain,
convection (off), and a time-varying h (``test_reciprocity_moving_h``).
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from test_reciprocity import (
    GRAVITY,
    LAT0,
    LON0,
    M_PER_DEG_LON,
    R_D,
    T0,
    _negated_wind,
    eulerian_sigmas,
)
from test_reciprocity_moving_h import CHANNELS, _levels, _thermo
from test_reciprocity_pulse import M_AIR, WindowReader, pulse_config

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine, use_static_step_path
from lpdm.main import _advect_active_particles, _run, _scheme_kwargs
from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata
from lpdm.turbulence import HannaScheme, get_scheme


@dataclass(frozen=True)
class Patch:
    """A surface source: whole cells of the footprint grid in the 0–40 m layer."""

    lon: tuple[float, float]
    lat: tuple[float, float] = (44.75, 45.25)


@dataclass(frozen=True)
class HxCase:
    """Steady met with h varying along the wind; times in seconds after T0."""

    receptor_lon: float = LON0
    receptor_lat: float = LAT0
    receptor_z: tuple[float, float] = (650.0, 750.0)
    receptor_t: tuple[float, float] = (3 * 3600.0, 4 * 3600.0)
    patches: dict[str, Patch] = field(
        default_factory=lambda: {
            "upwind": Patch(lon=(-0.2375, -0.1375)),
            "downwind": Patch(lon=(-0.0625, -0.0125)),
        }
    )
    flux_mol_m2_s: float = 1.0e-6
    # Met: steady, h(x) = h_mid + h_amp * tanh((x - x_c) / width), x in m east of the receptor.
    wind_m_s: float = 5.0
    ustar: float = 0.35
    shf: float = 150.0
    h_mid: float = 700.0
    h_amp: float = 300.0
    x_c_m: float = -7_000.0
    width_m: float = 1_250.0
    met_dlon: float = 0.01
    met_hours: int = 4
    # Output grid: 0.025° cells, the receptor at a cell centre.
    lon_bounds: tuple[float, float] = (-0.3375, 0.0625)
    lat_bounds: tuple[float, float] = (44.7, 45.3)
    cell_deg: float = 0.025
    z_edges: tuple[float, ...] = (0.0, 40.0, 1000.0, 4000.0)
    time_bin_s: int = 900
    length_s: int = 5400
    dt_s: int = 60
    # Forward receptor box along x (m).
    box_m: float = 500.0
    # Diagnostic: > 0 makes the dry-air density constant from the ground to this height
    # (T falls at g/R_d, the autoconvective lapse rate), so 1/ρ_d is the same at the
    # source and at the receptor; above it T falls at 6.5 K/km.
    isopycnic_to_m: float = 0.0

    @property
    def n_x(self) -> int:
        return round((self.lon_bounds[1] - self.lon_bounds[0]) / self.cell_deg)

    @property
    def n_y(self) -> int:
        return round((self.lat_bounds[1] - self.lat_bounds[0]) / self.cell_deg)

    def h_at_lon(self, lon: np.ndarray) -> np.ndarray:
        x = (np.asarray(lon, dtype=float) - self.receptor_lon) * M_PER_DEG_LON
        return self.h_mid + self.h_amp * np.tanh((x - self.x_c_m) / self.width_m)


HX = HxCase()
# The first design (``far``): the transition 20 km upwind of the receptor, 11 km wide.
# The deep layer is well mixed long before the receptor, so the receptor is insensitive
# to where the transition is (docs/VALIDATION.md §3); kept as a mass-budget check.
HX_FAR = HxCase(
    patches={"upwind": Patch(lon=(-0.5875, -0.4625)), "downwind": Patch(lon=(-0.1625, -0.0875))},
    x_c_m=-20_000.0,
    width_m=5_000.0,
    met_dlon=0.04,
    lon_bounds=(-0.8375, 0.0625),
    length_s=3 * 3600,
    box_m=1000.0,
)
# A control with the same geometry and h = 1,000 m everywhere (horizontally uniform):
# what the near case gives without the transition.
HX_UNIFORM = replace(HX, h_mid=1000.0, h_amp=0.0)
# The uniform control with ρ_d constant through the boundary layer (diagnostic).
HX_UNIFORM_RHO = replace(HX_UNIFORM, isopycnic_to_m=1000.0)
CASES = {"near": HX, "far": HX_FAR, "uniform": HX_UNIFORM, "uniform_rho": HX_UNIFORM_RHO}


def _isopycnic_thermo(level: np.ndarray, case: HxCase) -> tuple[np.ndarray, np.ndarray]:
    """T (K) and hydrostatic p (hPa) with ρ_d constant up to ``case.isopycnic_to_m``."""

    z1 = case.isopycnic_to_m
    t0 = 290.0
    t1 = t0 - GRAVITY / R_D * z1
    t_k = np.where(level <= z1, t0 - GRAVITY / R_D * level, t1 - 0.0065 * (level - z1))
    zf = np.linspace(0.0, float(level[-1]), 20001)
    tf = np.interp(zf, level, t_k)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (1 / tf[1:] + 1 / tf[:-1]) * np.diff(zf))])
    p = 1.0e5 * np.exp(-GRAVITY / R_D * np.interp(level, zf, integ))
    return t_k, p / 100.0


def hx_windows(case: HxCase = HX) -> list[HourlyMetTensors]:
    """``case.met_hours`` identical hourly windows from T0 (steady met), h varying
    along x on a 0.04° grid and uniform in y; everything else horizontally uniform."""

    level = _levels()
    t_k, p_hpa = _thermo(level) if not case.isopycnic_to_m else _isopycnic_thermo(level, case)
    lon = np.round(np.arange(-3.0, 3.0 + 1e-9, case.met_dlon), 10)
    lat = np.linspace(LAT0 - 2.0, LAT0 + 2.0, 4)
    shape = (level.size, lat.size, lon.size)

    def full(v: float) -> torch.Tensor:
        return torch.full(shape, float(v), dtype=torch.float32)

    h = torch.as_tensor(case.h_at_lon(lon), dtype=torch.float32).view(1, 1, -1).expand(shape)
    t3 = torch.as_tensor(t_k, dtype=torch.float32).view(-1, 1, 1).expand(shape)
    zeros = full(0.0)
    chans = [full(case.wind_m_s), zeros, zeros, h.contiguous(), full(1.0e5), t3.contiguous(),
             zeros, full(case.ustar), full(case.shf)]  # fmt: skip
    fields = torch.stack(chans, dim=0)
    height = torch.as_tensor(level, dtype=torch.float32).view(-1, 1, 1).expand(shape).contiguous()
    out = []
    for k in range(case.met_hours):
        md = MetFieldMetadata(
            lon=lon,
            lat=lat,
            level=level,
            pressure_level_hpa=p_hpa,
            time_start=T0 + timedelta(hours=k),
            time_end=T0 + timedelta(hours=k + 1),
            variable_units=dict.fromkeys(CHANNELS, "1"),
        )
        out.append(HourlyMetTensors(hour_start=fields, hour_end=fields, metadata=md,
                                    channel_names=CHANNELS, height_agl_m=height))  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# planted fault: h sampled at a horizontally shifted position
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def column_shift(shift_m: float, *, fixed_lon: float | None = None):
    """Within the block, every gather of h by the turbulence scheme
    (``HannaScheme._interp_surface_field``, the dynamic step path) reads the
    column ``shift_m`` metres east of the particle, or with ``fixed_lon`` the
    column at that longitude for every particle (h frozen at one column, as a
    model that ignored the horizontal variation of h along a trajectory would
    have it). ``shift_m = 0`` without ``fixed_lon`` is production."""

    if shift_m == 0.0 and fixed_lon is None:
        yield
        return
    original = HannaScheme.__dict__["_interp_surface_field"]
    dlon = shift_m / M_PER_DEG_LON

    def shifted(cls, met_window, channel_name, t_alpha, x, y, device, dtype, *, frame):
        if channel_name == "blh":
            lon = frame.lon_from_x(x) if fixed_lon is None else torch.full_like(x, fixed_lon)
            x = frame.x_from_lon(lon + dlon)
        return original.__func__(cls, met_window, channel_name, t_alpha, x, y, device, dtype,
                                 frame=frame)  # fmt: skip

    HannaScheme._interp_surface_field = classmethod(shifted)
    try:
        yield
    finally:
        HannaScheme._interp_surface_field = original


BACKWARD_STARTS = ("production", "zero")


@contextlib.contextmanager
def release_start(start: str = "production"):
    """How the backward releases start within the block.

    ``"production"``: unchanged, the real ``HannaScheme.initialize_state``
    (decision 0037: standard normals with ``sigma_last`` = 1, which the first
    step's carry scales to the local σ; the start the reciprocity theorem
    assumes), seeded by the run before it draws (decision 0021).
    ``"zero"``: the historical control at u′ = v′ = w′ = 0 (production before
    0037), by the private ``HannaScheme._zero_start`` mode, with a check at each
    particle's first active step that its velocities are exactly zero."""

    if start not in BACKWARD_STARTS:
        raise ValueError(f"start must be one of {BACKWARD_STARTS}, not {start!r}")
    if start == "production":
        yield
        return
    init, step = HannaScheme.initialize_state, HannaScheme.step
    seen: dict[str, torch.Tensor] = {}

    def checked_init(self, n_particles, *, device, dtype):
        seen["active"] = torch.zeros(n_particles, dtype=torch.bool, device=device)
        return init(self, n_particles, device=device, dtype=dtype)

    def checked_step(self, *, state, active_mask, **kw):
        first = active_mask & ~seen["active"]
        v = torch.stack([state[n][first] for n in ("u_prime", "v_prime", "w_prime")])
        if bool(v.any()):
            raise AssertionError(
                f"zero start is not zero at the first active step: max |u'| "
                f"{float(v.abs().max()):.3g}"
            )
        seen["active"] = seen["active"] | active_mask
        return step(self, state=state, active_mask=active_mask, **kw)

    zero = HannaScheme._zero_start
    HannaScheme._zero_start = True
    HannaScheme.initialize_state, HannaScheme.step = checked_init, checked_step
    try:
        yield
    finally:
        HannaScheme._zero_start = zero
        HannaScheme.initialize_state, HannaScheme.step = init, step


# ---------------------------------------------------------------------------
# backward: the production run path, writing footprints.zarr
# ---------------------------------------------------------------------------


def backward_run(
    case: HxCase,
    out: Path,
    *,
    column_shift_m: float = 0.0,
    fixed_column_lon: float | None = None,
    start: str = "production",
    **kw,
) -> Path:
    """GLIDE backward through ``lpdm.main._run``; returns the footprint store.
    ``column_shift_m`` plants the shifted-column fault (CPU path only);
    ``start`` is how the releases start (``release_start``: ``"production"``, the
    real initializer, or ``"zero"``, the historical control)."""

    cfg = pulse_config(case, str(out), **kw)  # type: ignore[arg-type]
    planted = column_shift_m or fixed_column_lon is not None
    if planted and use_static_step_path(torch.device(kw.get("device", "cpu"))):
        raise ValueError("the planted fault patches the dynamic (CPU) step path only")
    with column_shift(column_shift_m, fixed_lon=fixed_column_lon), release_start(start):
        meta = _run(cfg, reader=WindowReader(hx_windows(case)))
    assert meta["runtime"]["status"] == "completed"
    return out / "footprints.zarr"


@dataclass(frozen=True)
class Prediction:
    """Per-member steady enhancement (mol mol-1) and the patch's share by age bin."""

    members: np.ndarray
    by_age: np.ndarray  # [time_ago], member mean, mol mol-1

    @property
    def mean(self) -> float:
        return float(self.members.mean())

    @property
    def se(self) -> float:
        return float(self.members.std(ddof=1) / math.sqrt(self.members.size))

    @property
    def tail(self) -> float:
        """Share of the enhancement in the oldest age bin (truncation check): only
        particles released in the window's first bin width reach it, with travel
        times within one bin of the run length, where the run cuts them off."""

        total = float(self.by_age.sum())
        return float(self.by_age[-1]) / total if total > 0 else float("nan")


def predict_steady(store: Path | xr.Dataset, case: HxCase, patch: Patch) -> Prediction:
    """The enhancement from a constant flux F over ``patch``, from a written
    ``dry_air`` footprint with the documented units: Σ f · F · M_air / h_sfc
    over the patch's cells of the surface layer and every age bin."""

    ds = xr.open_zarr(store) if not isinstance(store, xr.Dataset) else store
    fp = ds["footprint"]
    if fp.attrs["density_weighting"] != "dry_air" or "kg-1" not in fp.attrs["units"]:
        raise ValueError(f"expected a dry_air footprint in s m3 kg-1, got {fp.attrs}")
    k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
    h_sfc = float(ds["z_top_m"].values[k0])
    lon_c, lat_c = ds["longitude"].values, ds["latitude"].values
    in_lon = (lon_c > patch.lon[0]) & (lon_c < patch.lon[1])
    in_lat = (lat_c > patch.lat[0]) & (lat_c < patch.lat[1])
    for edges, lo_hi in ((ds["longitude_edge"].values, patch.lon),
                         (ds["latitude_edge"].values, patch.lat)):  # fmt: skip
        assert all(np.isclose(edges, v, atol=1e-9).any() for v in lo_hi), (lo_hi, edges)
    layer = fp.isel(z_bin=k0).transpose("release", "time_ago", "latitude", "longitude")
    by_rt = layer.values.astype(np.float64)[:, :, in_lat][:, :, :, in_lon].sum(axis=(2, 3))
    scale = case.flux_mol_m2_s * M_AIR / h_sfc
    return Prediction(members=by_rt.sum(axis=1) * scale, by_age=by_rt.mean(axis=0) * scale)


# ---------------------------------------------------------------------------
# forward: steady-state tracer through the production step
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForwardResult:
    """Per-particle contributions ``a`` (mol mol-1, χ = mean(a))."""

    a: np.ndarray
    n_steps: int
    box_m: float

    @property
    def mean(self) -> float:
        return float(self.a.mean())

    @property
    def se(self) -> float:
        return float(self.a.std(ddof=1) / math.sqrt(self.a.size))

    @property
    def n_reaching(self) -> int:
        return int((self.a > 0).sum())


def forward_steady(
    case: HxCase,
    patch: Patch,
    *,
    n_particles: int,
    n_substeps: int,
    seed: int,
    device: str = "cpu",
    column_shift_m: float = 0.0,
    boxes_m: tuple[float, ...] | None = None,
    chunk: int | None = None,
) -> ForwardResult | dict[float, ForwardResult]:
    """The steady enhancement at the receptor from a constant flux over ``patch``
    (module docstring). Particles start uniformly over the patch's x range at the
    receptor's y, uniformly over the 0–40 m layer, with Eulerian-Gaussian
    velocities, and are stepped forward until all have passed the receptor box.

    ``column_shift_m`` shifts the column the forward turbulence reads (as the
    planted fault does); ``-U·Δt`` removes the mean-advection offset between the
    backward one (turbulence from the start-of-step column). ``boxes_m`` returns a
    result per receptor box width. ``chunk`` runs the particles in pieces (memory)."""

    boxes = tuple(boxes_m) if boxes_m is not None else (case.box_m,)
    if chunk is not None and chunk < n_particles:
        parts = []
        for i, start in enumerate(range(0, n_particles, chunk)):
            n = min(chunk, n_particles - start)
            parts.append(forward_steady(case, patch, n_particles=n, n_substeps=n_substeps,
                                        seed=seed * 1000 + i, device=device,
                                        column_shift_m=column_shift_m, boxes_m=boxes))  # fmt: skip
        out = {b: ForwardResult(np.concatenate([p[b].a for p in parts]), parts[0][b].n_steps, b)
               for b in boxes}  # fmt: skip
        return out if boxes_m is not None else out[case.box_m]

    dt = float(case.dt_s)
    cfg = pulse_config(case, "unused", n_particles=1, n_members=1, seed=0, n_substeps=n_substeps)  # type: ignore[arg-type]
    scheme = get_scheme(cfg.turbulence.scheme, **_scheme_kwargs(cfg), static_substeps=False)
    scheme.bind_met_interval(3600)
    window = hx_windows(replace(case, met_hours=1))[0]
    advect_window = _negated_wind(window)
    dev = torch.device(device)
    engine = GPUEngine(device=device, dtype=torch.float32)
    assert not scheme.step_includes_advection(engine)
    density = ParticleDryAirDensity(device)

    gen = torch.Generator().manual_seed(1_000_003 * seed + 29)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    particles = torch.zeros(n_particles, 4, dtype=torch.float32)
    particles[:, 0] = patch.lon[0] + torch.rand(n_particles, generator=gen) * (
        patch.lon[1] - patch.lon[0]
    )
    particles[:, 1] = case.receptor_lat
    particles[:, 2] = case.z_edges[0] + torch.rand(n_particles, generator=gen) * (
        case.z_edges[1] - case.z_edges[0]
    )
    particles[:, 3] = 1.0 / n_particles
    particles = particles.to(dev)
    y_start = particles[:, 1].clone()
    state = scheme.initialize_state(n_particles, device=dev, dtype=torch.float32)
    t_cursor = T0 + timedelta(seconds=1800.0 + 0.5 * dt)  # mid-window; the met is steady
    with column_shift(column_shift_m):
        sig = eulerian_sigmas(scheme, window, particles[:, :3], engine, t_alpha=0.5)
    g = torch.randn(n_particles, 3, generator=gen).to(dev)
    state["u_prime"] = sig[:, 0] * g[:, 0]
    state["v_prime"] = sig[:, 1] * g[:, 1]
    state["w_prime"] = sig[:, 2] * g[:, 2]
    state["sigma_last"] = sig.clone()

    # Steps until the slowest start has passed the widest box by 4 km.
    half_box_deg = [0.5 * b / M_PER_DEG_LON for b in boxes]
    reach_m = (case.receptor_lon - patch.lon[0]) * M_PER_DEG_LON + 0.5 * max(boxes) + 4000.0
    n_steps = math.ceil(reach_m / (case.wind_m_s * dt))
    acc = {b: torch.zeros(n_particles, dtype=torch.float64, device=dev) for b in boxes}
    zr0, zr1 = case.receptor_z
    active = torch.ones(n_particles, dtype=torch.bool, device=dev)
    with column_shift(column_shift_m):
        for _ in range(n_steps):
            particles, t_alpha, _ = _advect_active_particles(
                engine, dev, particles, advect_window, t_cursor, dt, torch.float32
            )
            scheme._forward_in_time = True
            try:
                particles, state = scheme.step(
                    particles=particles, state=state, met_window=window, t_alpha=t_alpha,
                    dt_seconds=dt, active_mask=active, engine=engine,
                )  # fmt: skip
            finally:
                scheme._forward_in_time = False
            z = particles[:, 2]
            lat_s = case.receptor_lat - (particles[:, 1] - y_start)
            near = (z >= zr0) & (z < zr1) & (lat_s >= patch.lat[0]) & (lat_s < patch.lat[1])
            if not bool(near.any()):
                continue
            dx = (particles[:, 0] - case.receptor_lon).abs()
            inv_rho = density.inverse_density(particles[:, :3], window, 0.5, engine).double()
            for b, hb in zip(boxes, half_box_deg, strict=True):
                acc[b] += torch.where(near & (dx < hb), inv_rho, torch.zeros_like(inv_rho)) * dt
    l_x = (patch.lon[1] - patch.lon[0]) * M_PER_DEG_LON
    dz = zr1 - zr0
    out = {}
    for b in boxes:
        scale = case.flux_mol_m2_s * M_AIR * l_x / (b * dz)
        out[b] = ForwardResult((acc[b] * scale).cpu().numpy(), n_steps, b)
    return out if boxes_m is not None else out[case.box_m]


# ---------------------------------------------------------------------------
# comparison and verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HxComparison:
    backward: Prediction
    forward: ForwardResult

    @property
    def diff(self) -> float:
        return self.backward.mean - self.forward.mean

    @property
    def diff_se(self) -> float:
        return math.hypot(self.backward.se, self.forward.se)

    @property
    def ratio(self) -> float:
        return self.backward.mean / self.forward.mean

    @property
    def dof(self) -> float:
        vb, vf = self.backward.se**2, self.forward.se**2
        nb, nf = self.backward.members.size - 1, self.forward.a.size - 1
        return (vb + vf) ** 2 / (vb**2 / nb + vf**2 / nf)

    @property
    def agrees(self) -> bool:
        from scipy.stats import t

        return abs(self.diff) <= float(t.ppf(0.975, self.dof)) * self.diff_se

    def summary(self) -> dict:
        """Diagnostics; the relative ones are None when no forward particle
        arrived (forward mean 0), so a failed run still reports why."""

        out = {
            "backward": self.backward.mean,
            "backward_se": self.backward.se,
            "forward": self.forward.mean,
            "forward_se": self.forward.se,
            "ratio": None,
            "diff_rel": None,
            "diff_se_rel": None,
            "agrees": None,
            "n_reaching": self.forward.n_reaching,
            "tail": self.backward.tail,
        }
        if self.forward.mean > 0:
            out.update(
                ratio=self.ratio,
                diff_rel=self.diff / self.forward.mean,
                diff_se_rel=self.diff_se / self.forward.mean,
                agrees=self.agrees,
            )
        return out


# As test_reciprocity_pulse: a comparison whose relative noise exceeds MAX_DIFF_SE_REL,
# that fewer than MIN_REACHING forward particles reach, or whose backward run is
# truncated (more than MAX_TAIL of the sensitivity in the oldest age bin), is
# insufficient, and insufficient fails the production check and the fault check alike.
MAX_DIFF_SE_REL = 0.015
MIN_REACHING = 10_000
MAX_TAIL = 0.002
# Unlike PULSE, the agreement allows a stated systematic difference on top of the 95%
# noise range: the study resolves a forward-backward residual of 0.3-1.1% that is the
# same with h uniform (the ``uniform`` control) and does not shrink from 32 to 64
# sub-steps (docs/VALIDATION.md §3; measured). It is not the horizontal handling this
# test guards, so the test allows for it rather than failing on it.
SYSTEMATIC_REL = 0.015


def verdict(c: HxComparison, systematic_rel: float = SYSTEMATIC_REL) -> str:
    # Arrivals and the backward tail first: with no forward arrivals forward.mean is 0
    # and the relative noise undefined; with no backward sensitivity the tail is NaN.
    if c.forward.n_reaching < MIN_REACHING or not c.backward.tail <= MAX_TAIL:
        return "insufficient"
    if c.diff_se / c.forward.mean > MAX_DIFF_SE_REL:
        return "insufficient"
    from scipy.stats import t

    band = float(t.ppf(0.975, c.dof)) * c.diff_se + systematic_rel * c.forward.mean
    return "pass" if abs(c.diff) <= band else "fail"


def hx_comparisons(
    tmp_path: Path,
    case: HxCase = HX,
    *,
    n_back: int,
    members: int,
    n_fwd: int | dict[str, int],
    n_substeps: int,
    seed: int,
    faults: dict[str, dict] | None = None,
    start: str = "production",
    fwd_column_shift_m: float = 0.0,
    device: str = "cpu",
) -> dict[str, dict[str, HxComparison]]:
    """The production backward run and one per planted fault in ``faults`` (name:
    ``backward_run`` keywords, and ``n_back`` to override the count), each compared
    per patch with one forward run from that patch (shared; ``n_fwd`` a count or a
    count per patch). ``start`` is how the backward releases start
    (``release_start``; the production start, from the Eulerian Gaussian since
    decision 0037, is the theorem's premise); ``fwd_column_shift_m`` = −U·Δt moves the forward
    read of h back by the mean advection, removing that offset between the two
    directions (not their turbulent displacement or noise; ``forward_steady``)."""

    fwd = {
        name: forward_steady(case, patch, n_substeps=n_substeps,
                             n_particles=n_fwd[name] if isinstance(n_fwd, dict) else n_fwd,
                             seed=1000 * seed + 2 + i, device=device,
                             column_shift_m=fwd_column_shift_m)
        for i, (name, patch) in enumerate(case.patches.items())
    }  # fmt: skip
    out: dict[str, dict[str, HxComparison]] = {}
    for label, kw in {"production": {}, **(faults or {})}.items():
        kw = dict(kw)
        store = backward_run(
            case, tmp_path / f"bwd_{label}", n_particles=kw.pop("n_back", n_back), n_members=members,
            seed=1000 * seed + 1, n_substeps=n_substeps, start=start, device=device, **kw,
        )  # fmt: skip
        out[label] = {name: HxComparison(predict_steady(store, case, patch), fwd[name])
                      for name, patch in case.patches.items()}  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

SLOW = os.environ.get("GLIDE_SLOW_TESTS", "") not in ("", "0", "false", "False")
slow = pytest.mark.skipif(
    not SLOW,
    reason="release check, minutes on CPU: set GLIDE_SLOW_TESTS=1 (docs/VALIDATION.md §3)",
)


@pytest.mark.parametrize("case_name", ["near", "far"])
def test_hx_met_has_the_transition_on_the_grid_and_is_otherwise_uniform(case_name: str) -> None:
    """Default suite, no particles: h on the met grid is within 10 m of 400 m
    under the upwind patch and within 35 m of 1,000 m from the downwind patch to
    the receptor, its 10–90% rise spans 3–4 met cells, it varies only in x, and
    the scheme reads it at each particle's own position (the planted shift by one
    met cell moves what it reads by one cell)."""

    case = CASES[case_name]
    w = hx_windows(case)[0]
    blh = w.hour_start[CHANNELS.index("blh"), 0]
    assert torch.equal(blh, blh[:1].expand_as(blh))  # uniform in y
    lon = np.asarray(w.metadata.lon)
    h = blh[0].numpy()
    up, down = case.patches["upwind"].lon, case.patches["downwind"].lon
    sel = (lon >= up[0]) & (lon <= up[1])
    assert h[sel].min() > 399.9 and h[sel].max() < 410.0
    sel = (lon >= down[0]) & (lon <= case.receptor_lon)
    assert h[sel].min() > 965.0 and h[sel].max() < 1000.0
    rise = (h > 460.0) & (h < 940.0)
    assert 3 <= int(rise.sum()) <= 4
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    frame = engine.frame
    x = torch.tensor([case.x_c_m / M_PER_DEG_LON + 0.003, 0.0], dtype=torch.float32)
    y = torch.full_like(x, LAT0)

    def read() -> np.ndarray:
        return HannaScheme._interp_surface_field(
            w, "blh", 0.5, x, y, torch.device("cpu"), torch.float32, frame=frame
        ).numpy()

    h0 = read()
    np.testing.assert_allclose(h0, np.interp(x.numpy(), lon, h), rtol=1e-5)
    with column_shift(case.met_dlon * M_PER_DEG_LON):
        np.testing.assert_allclose(read(), np.interp(x.numpy() + case.met_dlon, lon, h), rtol=1e-4)
    np.testing.assert_allclose(read(), h0)


# The downwind patch's forward is cheap (32 steps) and reaches the receptor less often, so it
# takes more particles; the fault run needs fewer (its effect is about 9%).
def test_verdict_with_no_forward_arrivals_is_insufficient() -> None:
    """Default suite, no particles: a forward run in which no particle reaches the
    receptor is "insufficient" (not a division by zero), and its summary still
    reports the counts that explain it; so is a backward run with no sensitivity
    in the patch (its truncation check is undefined)."""

    by_age = np.array([0.0, 1.0, 2.0, 0.0]) * 1e-9
    back = Prediction(members=np.full(8, 3.3e-8) * (1 + 0.01 * np.arange(8)), by_age=by_age)
    c = HxComparison(back, ForwardResult(a=np.zeros(50_000), n_steps=80, box_m=500.0))
    assert verdict(c) == "insufficient"
    s = c.summary()
    assert s["n_reaching"] == 0 and s["forward"] == 0.0
    assert s["ratio"] is None and s["diff_rel"] is None and s["agrees"] is None
    # A few arrivals, below MIN_REACHING: still insufficient, with finite diagnostics.
    a = np.zeros(50_000)
    a[:100] = 1e-6
    c2 = HxComparison(back, ForwardResult(a=a, n_steps=80, box_m=500.0))
    assert verdict(c2) == "insufficient"
    assert c2.summary()["n_reaching"] == 100 and c2.summary()["ratio"] is not None
    # Enough arrivals but no backward sensitivity in the patch: insufficient, not NaN-pass.
    a = np.full(50_000, 1e-6)
    zero_back = Prediction(members=np.zeros(8), by_age=np.zeros(4))
    assert math.isnan(zero_back.tail)
    assert verdict(HxComparison(zero_back, ForwardResult(a=a, n_steps=80, box_m=500.0))) == (
        "insufficient"
    )


SLOW_COUNTS = {
    "n_back": 40_000,
    "members": 8,
    "n_fwd": {"upwind": 200_000, "downwind": 500_000},
    "n_substeps": 64,
    "seed": 0,
}
# The planted fault: h frozen at the receptor's column for every particle of the
# backward run (a model that ignored the horizontal variation of h along a
# trajectory). Horizontally uniform met cannot see it. Measured effect on the upwind
# patch at 64 sub-steps: about +10% (docs/VALIDATION.md §3). A one-met-cell shift
# (787 m, +2.6%, measured paired) is below this test's resolution.
FAULTS = {"h_frozen_at_receptor": {"fixed_column_lon": HX.receptor_lon, "n_back": 15_000}}
# The forward step reads the column at the end of its advection, the backward one at
# the start (in forward time); shifting the forward read by -U·dt removes that
# mean-advection offset (worth about 1.1% on the upwind patch, measured paired,
# docs/VALIDATION.md §3). It does not reverse the step's turbulent displacement or its
# noise, so the two directions are still not exact mirrors.
FWD_REVERSAL_SHIFT_M = -HX.wind_m_s * HX.dt_s


@slow
def test_hx_steady_enhancement_backward_equals_forward_on_both_sides(tmp_path: Path) -> None:
    """Release check (GLIDE_SLOW_TESTS=1, about 15 minutes on 8 CPU threads), at
    64 sub-steps, the near case with the production start (Eulerian release
    velocities, decision 0037, the theorem's premise): for the patch under the shallow layer and the patch under the
    deep one, the enhancement predicted from footprints.zarr agrees with the
    forward tracer (its h read moved back by U·Δt) within its 95% noise
    range plus SYSTEMATIC_REL; with h frozen at the receptor's column in the
    backward run, the upwind comparison fails."""

    res = hx_comparisons(
        tmp_path, **SLOW_COUNTS, faults=FAULTS, fwd_column_shift_m=FWD_REVERSAL_SHIFT_M
    )
    for label, by_patch in res.items():
        for name, c in by_patch.items():
            print(label, name, verdict(c), c.summary())
    for name, c in res["production"].items():
        assert verdict(c) == "pass", (name, c.summary())
    bad = res["h_frozen_at_receptor"]["upwind"]
    assert verdict(bad) == "fail", bad.summary()


_TINY_BACKWARD = {"n_particles": 300, "n_members": 1, "seed": 3, "n_substeps": 4}


def _footprint(store: Path) -> np.ndarray:
    return xr.open_zarr(store)["footprint"].values


def test_backward_starts_are_what_they_say_and_set_by_the_seed(tmp_path: Path) -> None:
    """Default suite, seconds: the zero-start control passes its first-active-step
    check (u′ = v′ = w′ = 0 exactly) and, like the production start, gives the
    same footprint for one seed whatever the ambient random state; the two starts
    differ (the #91 review: the control had silently become the production start)."""

    out = {}
    for start in BACKWARD_STARTS:
        stores = []
        for ambient in (1, 2):
            torch.manual_seed(ambient)
            stores.append(_footprint(backward_run(
                HX, tmp_path / f"{start}{ambient}", start=start, **_TINY_BACKWARD
            )))  # fmt: skip
        np.testing.assert_array_equal(stores[0], stores[1])
        out[start] = stores[0]
    assert not np.array_equal(out["production"], out["zero"])
    assert HannaScheme._zero_start is False
    with pytest.raises(ValueError, match="start must be one of"):
        backward_run(HX, tmp_path / "bad", start="eulerian", **_TINY_BACKWARD)


def test_backward_zero_start_check_catches_a_nonzero_start(tmp_path: Path, monkeypatch) -> None:
    """The first-active-step check is live: a zero-start mode that leaves the
    random draws in place fails it."""

    original = HannaScheme.initialize_state

    def leaky(self, n_particles, *, device, dtype):
        state = original(self, n_particles, device=device, dtype=dtype)
        state["u_prime"] = torch.ones_like(state["u_prime"])
        return state

    monkeypatch.setattr(HannaScheme, "initialize_state", leaky)
    with pytest.raises(AssertionError, match="zero start is not zero"):
        backward_run(HX, tmp_path / "leak", start="zero", **_TINY_BACKWARD)
    assert HannaScheme.initialize_state is leaky
