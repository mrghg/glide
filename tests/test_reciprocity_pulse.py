"""Application-level reciprocity: a written footprint times an emission pulse (task PULSE).

The A6 reciprocity tests (``test_reciprocity.py``, ``test_reciprocity_moving_h.py``)
compare particle-level sensitivities in synthetic columns through their own
harness. They never read ``footprints.zarr``, never apply its documented units
and never cross an age-bin edge. This file does all three: it checks that the
footprint GLIDE writes, multiplied by a known emission pulse using only the
documented units, predicts the receptor enhancement that an independent forward
tracer calculation gives.

**Set-up** (``PULSE``). The moving-h morning column of ``test_reciprocity_moving_h``
(steady ρ; h, u*, H, the wind and the free-troposphere shear change hour by
hour), here five hourly fields from T0: h 450, 450, 650, 1050, 1350 m. Receptor:
a surface inlet, horizontally the point (0°E, 45°N), 0–40 m, sampled over
T0 + 3 h … T0 + 4 h. Source: a 2 × 3 patch of the footprint's 0.05° cells,
9.8–17.7 km upwind, in the 0–40 m layer, emitting a uniform flux F (mol m⁻² s⁻¹)
over T0 + 2 h … T0 + 2 h 45 min, which is exactly age bins 5, 6 and 7 (900 s
bins counted back from the receptor window's end), so the pulse straddles two
age-bin edges.

**Backward** (``backward_run``, ``predict_from_store``): the production run path,
``lpdm.main._run`` with the configuration machinery (``RunConfig``; the scheme
is built from it by ``_run`` itself), reading the synthetic met through a
``MetReader`` (``WindowReader``) because the production reader takes only zarr
stores; ``_run`` writes ``footprints.zarr``. The prediction reads that store and
applies only the documented units (docs/physics.md §7): a ``dry_air`` footprint
f is s m³ kg⁻¹, and the mole-fraction enhancement is
Σ f · F · M_air / h_sfc over the source cells of the 0–40 m layer and the age
bins of the pulse, each bin weighted by the fraction of it the pulse covers.
Ensemble members are independent releases of the same receptor in one run
(``kind: samples``, seed + index).

**Forward** (``forward_run``): the production step in forward mode
(``HannaScheme._forward_in_time``, as A6), with tracer emitted on the step grid
of the pulse (trapezoid weights, the quadrature the backward ``trapezoid``
counting applies to the same integral), uniformly over 0–40 m, with velocities
from the Eulerian Gaussian at emission. The mixing ratio at the receptor is
counted as physics.md §4 requires, each particle weighted by 1/ρ_d at its
position, at the receptor sample times the production backward run uses:
since decision 0036 it starts each particle at the step boundary nearest its
release (capped at the window's end), which for this window, whose ends are on
the step grid, is the trapezoid rule over T0 + 3 h + k·60 s, k = 0…60, half
weight at the two ends (``ForwardResult.a_trap``). Before 0036 it started each
at the boundary at or below its release, the left rule k = 0…59
(``a_left``, kept for the sensitivity report), about 0.7% higher here (PULSE,
measured). The receptor is a point horizontally, as in production; the
horizontal start of each forward particle over the source patch is integrated
analytically, which the horizontally uniform met makes exact: a particle with
displacement D contributes when x_r − D lies in the patch, so the release mass
M = F·|S|·T_e enters as F·T_e and no cell area is needed.

**Release velocities.** Production backward releases start from the local
Eulerian Gaussian (decision 0037, ``HannaScheme.initialize_state``; before it
at u′ = v′ = w′ = 0), and so does the forward tracer (an emitted tracer takes
the velocity of the air it is emitted into, and the theorem of physics.md §4
assumes it at both ends): ``forward_run(..., start="random")`` uses that same
initializer, after seeding. ``start="zero"`` is the historical control: the
private zero-start mode (``HannaScheme._zero_start``), checked to be exactly
zero at each particle's first step, measuring the effect of a zero forward
start on this source–receptor pair.

What this does not test: real meteorology, terrain, convection (off) and
horizontal inhomogeneity of the met.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from test_reciprocity import LAT0, LON0, T0, _negated_wind
from test_reciprocity_moving_h import CHANNELS, MetProfile, _window_at, moving_h_windows

from lpdm.air_density import ParticleDryAirDensity
from lpdm.config import RunConfig
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _advect_active_particles, _run, _scheme_kwargs, _step_window_time
from lpdm.met_reader import BoundingBoxRequest, HourlyMetTensors, MetReader
from lpdm.turbulence import get_scheme
from lpdm.turbulence.hanna import N_SUBSTEPS_DEFAULT

M_AIR = 0.02897  # kg mol-1, molar mass of dry air (docs/physics.md §7)

# The morning column of test_reciprocity_moving_h, preceded by an hour held at its
# first values: five hourly fields from T0.
PULSE_MET = MetProfile(
    blh=(450.0, 450.0, 650.0, 1050.0, 1350.0),
    ustar=(0.2, 0.2, 0.3, 0.35, 0.4),
    shf=(40.0, 40.0, 120.0, 200.0, 220.0),
    u_surface=(2.0, 2.0, 3.0, 3.0, 4.0),
    u_top=(4.0, 4.0, 5.0, 6.0, 7.0),
    ft_shear=(0.0, 0.0, 0.04, 0.045, 0.03),
)


@dataclass(frozen=True)
class PulseCase:
    """Receptor, source patch, pulse and grid; times in seconds after T0."""

    receptor_lon: float = LON0
    receptor_lat: float = LAT0
    receptor_z: tuple[float, float] = (0.0, 40.0)
    receptor_t: tuple[float, float] = (3 * 3600.0, 4 * 3600.0)
    # Source patch: whole cells of the output grid, in the 0-40 m layer.
    source_lon: tuple[float, float] = (-0.225, -0.125)
    source_lat: tuple[float, float] = (44.925, 45.075)
    emission_t: tuple[float, float] = (2 * 3600.0, 2 * 3600.0 + 2700.0)
    flux_mol_m2_s: float = 1.0e-6  # F, uniform over the patch and the pulse
    # Output grid: 0.05° cells with the receptor at a cell centre.
    lon_bounds: tuple[float, float] = (-1.025, 0.225)
    lat_bounds: tuple[float, float] = (44.525, 45.475)
    cell_deg: float = 0.05
    z_edges: tuple[float, ...] = (0.0, 40.0, 1000.0, 4000.0)
    time_bin_s: int = 900
    length_s: int = 7200
    dt_s: int = 60
    profile: MetProfile = PULSE_MET

    @property
    def n_x(self) -> int:
        return round((self.lon_bounds[1] - self.lon_bounds[0]) / self.cell_deg)

    @property
    def n_y(self) -> int:
        return round((self.lat_bounds[1] - self.lat_bounds[0]) / self.cell_deg)


PULSE = PulseCase()


# ---------------------------------------------------------------------------
# backward: the production run path, writing footprints.zarr
# ---------------------------------------------------------------------------


@dataclass
class WindowReader(MetReader):
    """Serves prebuilt hourly windows (``moving_h_windows``) to ``lpdm.main._run``,
    which otherwise reads only zarr stores. Window k holds the fields at T0 + k h
    and T0 + (k + 1) h, as ``ArcoEra5ZarrReader`` would return them."""

    windows: list[HourlyMetTensors]
    channel_names: tuple[str, ...] = CHANNELS
    fetches: int = field(default=0)

    def fetch_hourly_window(self, request: BoundingBoxRequest) -> HourlyMetTensors:
        k = round((request.time.start - T0).total_seconds() / 3600.0)
        if not 0 <= k < len(self.windows):
            raise KeyError(f"no synthetic window for {request.time.start}")
        self.fetches += 1
        return self.windows[k]

    def get_time_coverage(self) -> tuple[datetime, datetime]:
        return T0, T0 + timedelta(hours=len(self.windows))

    def get_lon_lat_coverage(self) -> tuple[float, float, float, float]:
        md = self.windows[0].metadata
        return float(md.lon[0]), float(md.lon[-1]), float(md.lat[0]), float(md.lat[-1])


def pulse_config(
    case: PulseCase,
    output_uri: str,
    *,
    n_particles: int,
    n_members: int,
    seed: int,
    n_substeps: int,
    deposition: str = "trapezoid",
    device: str = "cpu",
) -> RunConfig:
    """The production configuration of the backward run: ``n_members`` identical
    receptor samples (independent releases: seeds seed + index), Hanna with
    meander as the shipped configurations have it, no convection, dry-air
    density weighting (the default)."""

    t_r0 = T0 + timedelta(seconds=case.receptor_t[0])
    duration = int(case.receptor_t[1] - case.receptor_t[0])
    return RunConfig.model_validate(
        {
            "io": {"zarr_store": "synthetic://pulse", "output_uri": output_uri},
            "simulation": {
                "start_time": t_r0,
                "length_seconds": case.length_s,
                "dt_seconds": case.dt_s,
                "device": device,
            },
            "release": {
                "kind": "samples",
                "samples": [
                    {
                        "name": f"R{i:02d}",
                        "lon": case.receptor_lon,
                        "lat": case.receptor_lat,
                        "start_time": t_r0.isoformat(),
                        "duration_seconds": duration,
                        "alt_min_agl_m": case.receptor_z[0],
                        "alt_max_agl_m": case.receptor_z[1],
                    }
                    for i in range(n_members)
                ],
                "n_particles_per_release": n_particles,
                "seed": seed,
            },
            "batch": {"max_releases_per_batch": n_members},
            "turbulence": {
                "scheme": "hanna_1982",
                "n_substeps": n_substeps,
                "meander": {"enabled": True, "coefficient": 0.16},
            },
            "convection": {"scheme": "none"},
            "output_grid": {
                "lon_bounds": case.lon_bounds,
                "lat_bounds": case.lat_bounds,
                "n_x": case.n_x,
                "n_y": case.n_y,
                "z_edges_m": case.z_edges,
                "n_time_bins": math.ceil(case.length_s / case.time_bin_s),
                "time_bin_seconds": case.time_bin_s,
                "density_weighting": "dry_air",
                "deposition": {"position": deposition},
            },
            "met_domain": {
                "lon_bounds": (-3.0, 3.0),
                "lat_bounds": (43.0, 47.0),
                "alt_max_m": 4000.0,
            },  # fmt: skip
            "memory": {
                "met_cache_max_hours": 6,
                "met_cache_on_host": True,
                "met_prefetch": False,
                "log_every_steps": 0,
                "gc_every_steps": 0,
                "guard_check_every_steps": 1,
            },
        }
    )


def backward_run(case: PulseCase, out: Path, **kw) -> Path:
    """Run GLIDE backward through ``lpdm.main._run`` and return the footprint store."""

    cfg = pulse_config(case, str(out), **kw)
    meta = _run(cfg, reader=WindowReader(moving_h_windows(case.profile)))
    assert meta["runtime"]["status"] == "completed"
    return out / "footprints.zarr"


@dataclass(frozen=True)
class Prediction:
    """Per-member predicted enhancement (mol mol-1) and its ensemble statistics."""

    members: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.members.mean())

    @property
    def se(self) -> float:
        return float(self.members.std(ddof=1) / math.sqrt(self.members.size))


def predict_from_store(
    store: Path | xr.Dataset,
    case: PulseCase,
    *,
    age_bin_shift: int = 0,
    treat_as_plain_seconds: bool = False,
) -> Prediction:
    """The receptor enhancement predicted from a written footprint, with only the
    documented units (docs/physics.md §7; the store's own attributes).

    ``f`` (dry_air) is residence time per unit released mass divided by the
    dry-air density, s m³ kg⁻¹. A surface flux F (mol m⁻² s⁻¹) is a source of
    F / h_sfc per unit volume in the surface layer (h_sfc its depth), so the
    mole-fraction enhancement is Σ f · (F / h_sfc) · M_air over the source cells
    of that layer and the time-ago bins, each bin weighted by the fraction of its
    absolute interval [window_end − age_end, window_end − age_start) that the
    pulse covers. No cell area enters: f already integrates over the cell. The
    fractional weight assumes the sensitivity is uniform within a bin: a store of
    bin totals holds no finer time profile, so a pulse covering part of a bin is
    exact only where the footprint is constant across it.

    Planted faults (for the test's teeth only): ``age_bin_shift`` reads the
    footprint ``age_bin_shift`` bins older than the pulse; ``treat_as_plain_seconds``
    applies the ``none`` formula to a ``dry_air`` store (dividing again by a
    surface density)."""

    ds = xr.open_zarr(store) if not isinstance(store, xr.Dataset) else store
    fp = ds["footprint"]
    if fp.attrs["density_weighting"] != "dry_air" or "kg-1" not in fp.attrs["units"]:
        raise ValueError(f"expected a dry_air footprint in s m3 kg-1, got {fp.attrs}")
    # The surface layer: the z bin from 0 to h_sfc.
    k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
    h_sfc = float(ds["z_top_m"].values[k0])
    lon_c, lat_c = ds["longitude"].values, ds["latitude"].values
    in_lon = (lon_c > case.source_lon[0]) & (lon_c < case.source_lon[1])
    in_lat = (lat_c > case.source_lat[0]) & (lat_c < case.source_lat[1])
    # The patch is whole cells: its edges must be cell edges.
    for edges, lo_hi in ((ds["longitude_edge"].values, case.source_lon),
                         (ds["latitude_edge"].values, case.source_lat)):  # fmt: skip
        assert all(np.isclose(edges, v, atol=1e-9).any() for v in lo_hi), (lo_hi, edges)

    window_end = ds["release_time"].values.astype("datetime64[ns]") + (
        ds["release_duration_seconds"].values * 1e9
    ).astype("timedelta64[ns]")
    age0 = ds["time_ago_start_hours"].values * 3600.0
    age1 = ds["time_ago_end_hours"].values * 3600.0
    e0 = np.datetime64(T0.replace(tzinfo=None), "ns") + np.timedelta64(int(case.emission_t[0]), "s")
    e1 = np.datetime64(T0.replace(tzinfo=None), "ns") + np.timedelta64(int(case.emission_t[1]), "s")
    layer = fp.isel(z_bin=k0).transpose("release", "time_ago", "latitude", "longitude")
    patch = layer.values.astype(np.float64)[:, :, in_lat][:, :, :, in_lon].sum(axis=(2, 3))
    if age_bin_shift:
        # Bin k of the pulse reads the footprint's bin k + shift (zero off the axis).
        n_t, s = patch.shape[1], age_bin_shift
        shifted = np.zeros_like(patch)
        if s > 0:
            shifted[:, : n_t - s] = patch[:, s:]
        else:
            shifted[:, -s:] = patch[:, : n_t + s]
        patch = shifted
    out = np.zeros(patch.shape[0])
    for r in range(patch.shape[0]):
        t_hi = window_end[r] - (age0 * 1e9).astype("timedelta64[ns]")  # younger edge
        t_lo = window_end[r] - (age1 * 1e9).astype("timedelta64[ns]")
        overlap = (np.minimum(t_hi, e1) - np.maximum(t_lo, e0)).astype(np.float64) / 1e9
        frac = np.clip(overlap, 0.0, None) / (age1 - age0)
        out[r] = float((patch[r] * frac).sum())
    scale = case.flux_mol_m2_s * M_AIR / h_sfc
    if treat_as_plain_seconds:
        scale = scale / _surface_density(case)
    return Prediction(out * scale)


def _surface_density(case: PulseCase) -> float:
    w = moving_h_windows(case.profile)[0]
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    xyz = torch.tensor([[case.receptor_lon, case.receptor_lat, 20.0]])
    inv = ParticleDryAirDensity("cpu").inverse_density(xyz, w, 0.0, engine)
    return float(1.0 / inv[0])


# ---------------------------------------------------------------------------
# forward: an independent tracer calculation through the production step
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForwardResult:
    """Per-particle contributions ``a`` (mol mol-1, so χ = mean(a)), and the
    alternative receptor-time quadratures for the sensitivity report."""

    a_left: np.ndarray  # left rule t_r0 + k dt, k = 0..n-1 (production before decision 0036)
    a_trap: np.ndarray  # trapezoid over t_r0 .. t_r1 (production since 0036; the comparison)
    n_steps: int

    @property
    def mean(self) -> float:
        return float(self.a_trap.mean())

    @property
    def se(self) -> float:
        return float(self.a_trap.std(ddof=1) / math.sqrt(self.a_trap.size))


FORWARD_STARTS = ("random", "zero")


def forward_run(
    case: PulseCase,
    *,
    n_particles: int,
    n_substeps: int,
    seed: int,
    start: str = "random",
    device: str = "cpu",
) -> ForwardResult:
    """Emit tracer over the pulse and count its mixing ratio at the receptor.

    Particles are emitted at the step times of the pulse, T0 + t_e0 + i·dt
    (i = 0…n_e), an equal number per time with trapezoid weights (half at the two
    ends), uniformly in height over the source layer and at one horizontal point
    (the patch is applied through the displacement, module docstring). Each step
    over [t, t + dt] is the production one (``main._advect_active_particles`` with
    the wind negated, then ``HannaScheme.step`` in forward mode, the met at
    t + dt/2) for the particles emitted by t. The scheme is built from the
    production configuration (``_scheme_kwargs``), so meander and every Hanna
    option are as in the backward run.

    ``start``: ``"random"``, the production start (decision 0037: the scheme's
    ``initialize_state``, drawn after seeding, so a seed gives one start whatever
    the ambient random state); ``"zero"``, the historical control at
    u′ = v′ = w′ = 0 (the private ``_zero_start`` mode), asserted exactly zero at
    each particle's first step."""

    if start not in FORWARD_STARTS:
        raise ValueError(f"start must be one of {FORWARD_STARTS}, not {start!r}")
    dt = float(case.dt_s)
    cfg = pulse_config(case, "unused", n_particles=1, n_members=1, seed=0, n_substeps=n_substeps)
    # The dynamic step path on every device: on CUDA the static path folds the
    # advection into the step, and this loop advects separately.
    scheme = get_scheme(cfg.turbulence.scheme, **_scheme_kwargs(cfg), static_substeps=False)
    scheme._zero_start = start == "zero"
    scheme.bind_met_interval(3600)
    windows = moving_h_windows(case.profile)
    advect_windows = [_negated_wind(w) for w in windows]
    dev = torch.device(device)
    engine = GPUEngine(device=device, dtype=torch.float32)
    assert not scheme.step_includes_advection(engine)
    density = ParticleDryAirDensity(device)

    n_e = round((case.emission_t[1] - case.emission_t[0]) / dt)  # emission intervals
    assert abs(n_e * dt - (case.emission_t[1] - case.emission_t[0])) < 1e-6
    i_r0 = round((case.receptor_t[0] - case.emission_t[0]) / dt)
    i_r1 = round((case.receptor_t[1] - case.emission_t[0]) / dt)
    gen = torch.Generator().manual_seed(1_000_003 * seed + 17)
    # The same number of particles at every emission time (the remainder dropped),
    # so the trapezoid weights alone set the emission profile.
    n_particles -= n_particles % (n_e + 1)
    cohort = torch.arange(n_particles) % (n_e + 1)  # emission time index
    w_emit = torch.where((cohort == 0) | (cohort == n_e), 0.5, 1.0).double()
    w_emit = w_emit / w_emit.mean()
    particles = torch.zeros(n_particles, 4, dtype=torch.float32)
    particles[:, 0] = case.receptor_lon  # any point: only the displacement is used
    particles[:, 1] = case.receptor_lat
    z_lo, z_hi = case.z_edges[0], case.z_edges[1]  # the source layer
    particles[:, 2] = z_lo + torch.rand(n_particles, generator=gen) * (z_hi - z_lo)
    particles[:, 3] = 1.0 / n_particles
    particles = particles.to(dev)
    start_xy = particles[:, :2].clone()
    # Seed first: the random start draws from the default generator.
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    state = scheme.initialize_state(n_particles, device=dev, dtype=torch.float32)

    acc = torch.zeros(n_particles, dtype=torch.float64, device=dev)
    s_first = torch.zeros_like(acc)
    s_last = torch.zeros_like(acc)
    cohort_d = cohort.to(dev)
    zr0, zr1 = case.receptor_z

    def receptor_value(t_s: float) -> torch.Tensor:
        k, a = _window_at(windows, t_s)
        inv_rho = density.inverse_density(particles[:, :3], windows[k], a, engine).double()
        lon_s = case.receptor_lon - (particles[:, 0] - start_xy[:, 0])
        lat_s = case.receptor_lat - (particles[:, 1] - start_xy[:, 1])
        z = particles[:, 2]
        hit = (
            (z >= zr0) & (z < zr1)
            & (lon_s >= case.source_lon[0]) & (lon_s < case.source_lon[1])
            & (lat_s >= case.source_lat[0]) & (lat_s < case.source_lat[1])
            & (cohort_d <= emitted_upto)
        )  # fmt: skip
        return torch.where(hit, inv_rho, torch.zeros_like(inv_rho))

    emitted_upto = -1
    for i in range(i_r1):
        t_i = case.emission_t[0] + i * dt
        if i <= n_e:
            if start == "zero":
                # The cohort's first active step: its velocities must be exactly 0.
                new = cohort_d == i
                first = torch.stack([state[n][new] for n in ("u_prime", "v_prime", "w_prime")])
                if bool(first.any()):
                    raise AssertionError(
                        f"zero start is not zero at cohort {i}'s first step: "
                        f"max |u'| {float(first.abs().max()):.3g}"
                    )
            emitted_upto = i
        active = cohort_d <= emitted_upto
        t_cursor = T0 + timedelta(seconds=t_i + dt)  # the step's later end
        t_window = (_step_window_time(t_cursor, dt) - T0).total_seconds()
        k, _ = _window_at(windows, t_window)
        sub = particles[active]
        sub_state = {name: v[active] for name, v in state.items()}
        sub, t_alpha, _ = _advect_active_particles(
            engine, dev, sub, advect_windows[k], t_cursor, dt, torch.float32
        )
        scheme._forward_in_time = True
        try:
            sub, sub_state = scheme.step(
                particles=sub, state=sub_state, met_window=windows[k], t_alpha=t_alpha,
                dt_seconds=dt, active_mask=torch.ones(sub.shape[0], dtype=torch.bool, device=dev),
                engine=engine,
            )  # fmt: skip
        finally:
            scheme._forward_in_time = False
        particles[active] = sub
        for name, v in sub_state.items():
            state[name][active] = v
        j = i + 1  # particles are now at t_{i+1}
        if i_r0 <= j <= i_r1:
            val = receptor_value(case.emission_t[0] + j * dt)
            if j < i_r1:
                acc += val
            if j == i_r0:
                s_first = val
            if j == i_r1:
                s_last = val
    n_r = i_r1 - i_r0
    conc = case.flux_mol_m2_s * (case.emission_t[1] - case.emission_t[0]) * M_AIR
    conc /= case.receptor_z[1] - case.receptor_z[0]
    w = w_emit.to(dev)
    a_left = (conc * w * acc / n_r).cpu().numpy()
    a_trap = (conc * w * (acc - 0.5 * s_first + 0.5 * s_last) / n_r).cpu().numpy()
    return ForwardResult(a_left=a_left, a_trap=a_trap, n_steps=i_r1)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PulseComparison:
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
        """Welch–Satterthwaite degrees of freedom: the backward s.e. comes from
        the spread of a few members, the forward one from many particles."""

        vb, vf = self.backward.se**2, self.forward.se**2
        nb, nf = self.backward.members.size - 1, self.forward.a_trap.size - 1
        return (vb + vf) ** 2 / (vb**2 / nb + vf**2 / nf)

    @property
    def agrees(self) -> bool:
        """The plan's sum criterion applied to the enhancement: the difference
        inside its 95% noise range (Student's t with ``dof``)."""

        from scipy.stats import t

        return abs(self.diff) <= float(t.ppf(0.975, self.dof)) * self.diff_se

    @property
    def n_reaching(self) -> int:
        """Forward particles in the receptor volume at one or more sample times."""

        return int((self.forward.a_trap > 0).sum())

    def summary(self) -> dict:
        """Diagnostics; the relative ones are None when no forward particle
        arrived (forward mean 0), so a failed run still reports why."""

        out = {
            "backward": self.backward.mean,
            "backward_se": self.backward.se,
            "forward": self.forward.mean,
            "forward_se": self.forward.se,
            "n_reaching": self.n_reaching,
            "ratio": None,
            "diff_rel": None,
            "diff_se_rel": None,
            "agrees": None,
        }
        if self.forward.mean > 0:
            out.update(
                ratio=self.ratio,
                diff_rel=self.diff / self.forward.mean,
                diff_se_rel=self.diff_se / self.forward.mean,
                agrees=self.agrees,
            )
        return out


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

SLOW = os.environ.get("GLIDE_SLOW_TESTS", "") not in ("", "0", "false", "False")
slow = pytest.mark.skipif(
    not SLOW,
    reason="release check, minutes on CPU: set GLIDE_SLOW_TESTS=1 (docs/VALIDATION.md §3)",
)


def _synthetic_store(case: PulseCase, *, weighting: str = "dry_air") -> xr.Dataset:
    """A store laid out as ``main._build_footprint_dataset_metadata`` writes it, with
    k + 1 s m³ kg⁻¹ in age bin k of each source cell of the 0–40 m layer, and large
    values where the prediction must not look: the next layer up and the cells two
    columns east of the patch. Release 1's window ends 15 min after release 0's."""

    n_t = 12
    lon_e = np.linspace(case.lon_bounds[0], case.lon_bounds[1], case.n_x + 1)
    lat_e = np.linspace(case.lat_bounds[0], case.lat_bounds[1], case.n_y + 1)
    lon_c, lat_c = 0.5 * (lon_e[1:] + lon_e[:-1]), 0.5 * (lat_e[1:] + lat_e[:-1])
    in_lon = (lon_c > case.source_lon[0]) & (lon_c < case.source_lon[1])
    in_lat = (lat_c > case.source_lat[0]) & (lat_c < case.source_lat[1])
    z_e = np.asarray(case.z_edges)
    fp = np.zeros((2, n_t, z_e.size - 1, case.n_y, case.n_x), dtype=np.float32)
    patch = in_lat[:, None] & in_lon[None, :]
    assert patch.sum() == 6
    fp[:, :, 0, patch] = (np.arange(n_t, dtype=np.float32) + 1.0)[None, :, None]
    fp[:, :, 1, patch] = 1e6  # 40-1000 m: not the surface layer
    fp[:, :, 0, np.roll(patch, 2, axis=1)] += 1e6  # two cells east: outside the patch
    t_r0 = np.datetime64(T0.replace(tzinfo=None), "ns") + np.timedelta64(3, "h")
    w = case.time_bin_s / 3600.0
    units = "s m3 kg-1" if weighting == "dry_air" else "s"
    attrs = {"density_weighting": weighting, "units": units}
    dims = ("release", "time_ago", "z_bin", "latitude", "longitude")
    return xr.Dataset(
        {"footprint": (dims, fp, attrs)},
        coords={
            "release_time": ("release", [t_r0, t_r0 + np.timedelta64(15, "m")]),
            "release_duration_seconds": ("release", [3600.0, 3600.0]),
            "time_ago": np.arange(n_t),
            "time_ago_start_hours": ("time_ago", np.arange(n_t) * w),
            "time_ago_end_hours": ("time_ago", np.arange(n_t) * w + w),
            "z_bin": 0.5 * (z_e[1:] + z_e[:-1]),
            "z_bottom_m": ("z_bin", z_e[:-1]),
            "z_top_m": ("z_bin", z_e[1:]),
            "latitude": lat_c,
            "longitude": lon_c,
            "latitude_edge": ("latitude_edge", lat_e),
            "longitude_edge": ("longitude_edge", lon_e),
        },
        attrs=attrs,
    )


def test_prediction_from_a_store_applies_the_documented_units_by_hand() -> None:
    """Default suite, no particles: the prediction from a store, by hand.

    The pulse (T0 + 2 h … 2 h 45 min) is ages 1 h 15 min … 2 h of release 0
    (window end T0 + 4 h): bins 5, 6, 7, whose cells hold 6, 7, 8 s m³ kg⁻¹; for
    release 1 (window end 15 min later) bins 6, 7, 8. Each of the 6 cells adds
    f · F · M_air / 40 m. A pulse moved by half a bin takes half of each end bin.
    The planted faults give what they should, and a plain-seconds store is refused."""

    ds = _synthetic_store(PULSE)
    unit = PULSE.flux_mol_m2_s * M_AIR / 40.0 * 6
    pred = predict_from_store(ds, PULSE)
    np.testing.assert_allclose(pred.members, [unit * (6 + 7 + 8), unit * (7 + 8 + 9)], rtol=1e-6)
    e0, e1 = PULSE.emission_t
    half = replace(PULSE, emission_t=(e0 + 450.0, e1 + 450.0))
    np.testing.assert_allclose(
        predict_from_store(ds, half).members,
        [unit * (0.5 * 5 + 6 + 7 + 0.5 * 8), unit * (0.5 * 6 + 7 + 8 + 0.5 * 9)],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        predict_from_store(ds, PULSE, age_bin_shift=1).members,
        [unit * (7 + 8 + 9), unit * (8 + 9 + 10)],
        rtol=1e-6,
    )
    rho = _surface_density(PULSE)
    assert 1.1 < rho < 1.3
    np.testing.assert_allclose(
        predict_from_store(ds, PULSE, treat_as_plain_seconds=True).members,
        pred.members / rho,
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="dry_air"):
        predict_from_store(_synthetic_store(PULSE, weighting="none"), PULSE)


# Planted faults in reading the store (the test's teeth).
FAULTS = {
    "age_bin_off_by_one": {"age_bin_shift": 1},
    "density_applied_twice": {"treat_as_plain_seconds": True},
}


def pulse_comparisons(
    tmp_path: Path, *, n_back: int, members: int, n_fwd: int, n_substeps: int, seed: int
) -> dict[str, PulseComparison]:
    """The production prediction and each planted fault against one forward run."""

    store = backward_run(
        PULSE, tmp_path / "bwd", n_particles=n_back, n_members=members,
        seed=1000 * seed + 1, n_substeps=n_substeps,
    )  # fmt: skip
    fwd = forward_run(PULSE, n_particles=n_fwd, n_substeps=n_substeps, seed=1000 * seed + 2)
    out = {"production": PulseComparison(predict_from_store(store, PULSE), fwd)}
    for name, kw in FAULTS.items():
        out[name] = PulseComparison(predict_from_store(store, PULSE, **kw), fwd)
    return out


QUICK = {"n_back": 4000, "members": 4, "n_fwd": 16_000, "n_substeps": 16, "seed": 0}
QUICK_BAND = 0.08


def test_pulse_prediction_matches_forward_and_planted_faults_fail_quick(tmp_path: Path) -> None:
    """Default suite, about a minute on 8 threads: the end-to-end chain at small
    counts (production run path, written store, documented units, forward
    tracer). The production prediction is within QUICK_BAND of the forward
    enhancement; reading the footprint one age bin too old, or dividing a
    dry_air footprint by the density again, is outside it. QUICK_BAND is about
    3 times the forward–backward noise at these counts (2.5%, measured), and
    the faults move the prediction by 17–18% (measured, docs/VALIDATION.md §3).
    A fault in the writing of the age bins moves this pulse by about 5%, which
    only the slow test resolves
    (``scripts/validation/reciprocity/pulse_planted_faults.py``)."""

    res = pulse_comparisons(tmp_path, **QUICK)
    for name, c in res.items():
        print(name, c.summary())
    prod = res["production"]
    assert prod.n_reaching >= 1000, prod.summary()  # before any division by the forward mean
    assert prod.diff_se / prod.forward.mean < 0.04, prod.summary()
    assert abs(prod.ratio - 1.0) <= QUICK_BAND, prod.summary()
    for name in FAULTS:
        assert abs(res[name].ratio - 1.0) > QUICK_BAND, (name, res[name].summary())


# The release check: the plan's sum criterion (the difference inside its 95% noise
# range) on a comparison that resolves differences of a few per cent. A comparison
# whose relative noise exceeds MAX_DIFF_SE_REL, or that fewer than MIN_REACHING
# forward particles reach, is insufficient: it fails the production check and the
# planted-fault check alike (as A6's coverage verdict).
# At the default sub-step count, as the release checklist asks (docs/VALIDATION.md
# §6); it was fixed at 16 until Dec 2026, after the default had moved to 32.
SLOW_COUNTS = {
    "n_back": 25_000,
    "members": 8,
    "n_fwd": 200_000,
    "n_substeps": N_SUBSTEPS_DEFAULT,
    "seed": 0,
}
MAX_DIFF_SE_REL = 0.015
MIN_REACHING = 10_000


def _verdict(c: PulseComparison) -> str:
    # Arrivals first: with none, forward.mean is 0 and the relative noise undefined.
    if c.n_reaching < MIN_REACHING:
        return "insufficient"
    if c.diff_se / c.forward.mean > MAX_DIFF_SE_REL:
        return "insufficient"
    return "pass" if c.agrees else "fail"


@slow
def test_pulse_enhancement_from_the_written_footprint_equals_the_forward_tracer(
    tmp_path: Path,
) -> None:
    """Release check (GLIDE_SLOW_TESTS=1, several minutes on 8 threads), at the
    default sub-step count (32, decision 0027): the enhancement
    predicted from footprints.zarr with the documented units agrees with the
    forward tracer (trapezoid sampling, decision 0036) within its 95% noise
    range; the planted faults (one age bin too old; the density applied
    twice) are detected on the same, adequately resolved comparison."""

    res = pulse_comparisons(tmp_path, **SLOW_COUNTS)
    for name, c in res.items():
        print(name, _verdict(c), c.summary())
    assert _verdict(res["production"]) == "pass", res["production"].summary()
    for name in FAULTS:
        assert _verdict(res[name]) == "fail", (name, res[name].summary())


def test_verdict_with_no_forward_arrivals_is_insufficient() -> None:
    """Default suite, no particles: a forward run in which no particle reaches the
    receptor is "insufficient" (not a division by zero), and its summary still
    reports the counts that explain it."""

    fwd = ForwardResult(a_left=np.zeros(50_000), a_trap=np.zeros(50_000), n_steps=120)
    c = PulseComparison(Prediction(np.full(8, 2.7e-8) * (1 + 0.01 * np.arange(8))), fwd)
    assert _verdict(c) == "insufficient"
    s = c.summary()
    assert s["n_reaching"] == 0 and s["forward"] == 0.0
    assert s["ratio"] is None and s["diff_rel"] is None and s["agrees"] is None
    # A few arrivals, below MIN_REACHING: still insufficient, with finite diagnostics.
    a = np.zeros(50_000)
    a[:100] = 1e-6
    c2 = PulseComparison(c.backward, ForwardResult(a_left=a, a_trap=a, n_steps=120))
    assert _verdict(c2) == "insufficient"
    assert c2.summary()["n_reaching"] == 100 and c2.summary()["ratio"] is not None


_TINY_FORWARD = {"n_particles": 2_000, "n_substeps": 4, "seed": 5}


def test_forward_start_depends_on_the_seed_alone() -> None:
    """Default suite, seconds: the forward tracer's start is set by its seed, not
    the ambient random state (the #91 review: the state was drawn before seeding,
    so a "zero start" kept random normals that changed with the ambient seed).
    For each start, two runs with the same seed after different ambient seeds are
    identical; the zero start passes its first-active-step check (u′ = v′ = w′ =
    0 exactly), and differs from the random start."""

    out = {}
    for start in FORWARD_STARTS:
        runs = []
        for ambient in (1, 2):
            torch.manual_seed(ambient)
            runs.append(forward_run(PULSE, start=start, **_TINY_FORWARD).a_trap)
        np.testing.assert_array_equal(runs[0], runs[1])
        out[start] = runs[0]
    assert not np.array_equal(out["random"], out["zero"])
    with pytest.raises(ValueError, match="start must be one of"):
        forward_run(PULSE, start="eulerian", **_TINY_FORWARD)


def test_forward_zero_start_check_catches_a_nonzero_start(monkeypatch) -> None:
    """The first-active-step check is live: a zero-start mode whose state is not
    zero (here, the random draws kept, as the review found) fails it."""

    from lpdm.turbulence.hanna import HannaScheme

    original = HannaScheme.initialize_state

    def leaky(self, n_particles, *, device, dtype):
        self._zero_start = False
        return original(self, n_particles, device=device, dtype=dtype)

    monkeypatch.setattr(HannaScheme, "initialize_state", leaky)
    with pytest.raises(AssertionError, match="zero start is not zero"):
        forward_run(PULSE, start="zero", **_TINY_FORWARD)
