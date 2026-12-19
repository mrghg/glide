"""Forward/backward check of how the meander velocities start (task MEANDER).

Production starts each particle's meander velocities (u_m, v_m) at zero
(docs/turbulence.md §7); the turbulent velocities have started from their local
Eulerian distribution since decision 0037. The reciprocity theorem's premise is
that the backward release is drawn from the stationary distribution of the
velocities, so for the meander it is N(0, σ_m²). This module measures what the
zero start costs, with the harness of ``test_reciprocity_hx`` (steady met, a
uniform 5 m/s westerly, surface patches upwind of a receptor, the backward run
through ``lpdm.main._run`` and its ``footprints.zarr``, a steady forward tracer
through the production step in forward mode).

**What differs from ``test_reciprocity_hx``.**

- The synthetic wind is uniform, so the model's own σ_m (the local standard
  deviation of the grid wind) is zero there. ``prescribed_meander`` replaces the
  σ_m field by a uniform value in both directions, of the size found in real
  meteorology (``scripts/validation/meander_start/sigma_m_stats.py``). With a
  uniform σ_m the meander is an exact stationary Ornstein–Uhlenbeck velocity,
  identical under time reversal, so a forward tracer whose meander starts from
  N(0, σ_m²) is the reference for a backward run that does the same.
- ``backward_run(start=...)`` selects the backward releases' meander start:
  ``"zero"`` (the default) or ``"stationary"`` (the option
  ``turbulence.meander.stationary_start``), and ``meander_start`` checks it at
  every particle's first active step. The turbulent velocities start as in production (decision
  0037) in both.
- The forward tracer (``forward_rows``) starts its meander velocities from
  N(0, σ_m²) directly, without the option, so its agreement with the
  stationary backward run also checks that option.
- Sources. A patch 58 km wide across the wind integrates the cross-wind
  displacement out, so only the along-wind meander could change it. To see the
  cross-wind meander each band of longitude is split into rows of footprint
  cells: ``axis``, the row of cells that holds the receptor (±1.38 km), and
  ``flank``, the rows either side (1.38–4.15 km from the axis, both sides
  summed), beside ``wide`` (±29 km). The output grid is shifted by half a cell
  in latitude from HXREC's so that the receptor is at a cell centre.
- The two directions are made to estimate the same thing (task MEANDERFIX). (i)
  The forward step reads h after its advection, at the step's end; the backward
  step, also after its advection, at the step's start in forward time. Unshifted,
  the forward plume meets the change in h of ``near`` and ``low`` U·Δt = 300 m
  early, which widens it across the wind and moved 1–4% between the rows and the
  wide source (measured). ``forward_rows`` therefore reads h U·Δt upwind of the
  particle, as HXREC's slow test does (``column_shift``). (ii) A point release in
  a steady uniform wind puts every backward particle near a multiple of U·Δt from
  the receptor at each step boundary, and where the turbulence is weak the cell
  edges alias against those positions (``cell_profile.py``; up to 2% on
  ``stable_low``'s downwind band). The receptor is a segment of 2·U·Δt along the
  wind (``SEGMENT_M``): the forward box, and the backward releases spread
  uniformly over it (``release_along_wind``), which removes the lattice and makes
  the two estimate the same segment mean.
- Cases (``CASES``): ``near``, HXREC's near case (inlet 650–750 m, h 400 → 1,000 m
  along the wind, unstable); ``low``, the same met with the inlet at 5–15 m;
  ``stable_low``, a 5–15 m inlet in a horizontally uniform stable layer
  (h = 200 m, u* 0.2 m/s, H = −20 W m⁻²), where the small-scale horizontal
  turbulence is weakest and the meander matters most.

The study script is ``scripts/validation/meander_start/run_synthetic.py``; the
measured tables are in docs/VALIDATION.md §3 ("How the meander velocities
start") and summarised in docs/turbulence.md §7. The default-suite tests here
only check the machinery (seconds).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from test_reciprocity import M_PER_DEG_LON, T0, _negated_wind, eulerian_sigmas
from test_reciprocity_hx import (
    HX,
    ForwardResult,
    HxCase,
    Patch,
    column_shift,
    hx_windows,
    predict_steady,
)
from test_reciprocity_pulse import M_AIR, WindowReader, pulse_config

from lpdm.air_density import ParticleDryAirDensity
from lpdm.gpu_engine import GPUEngine
from lpdm.main import _advect_active_particles, _run, _scheme_kwargs
from lpdm.turbulence import HannaScheme, get_scheme

# The footprint grid of HXREC moved half a cell (0.0125°) in latitude: the receptor's
# latitude is a cell centre, so one row of cells is centred on the plume axis. The
# receptor is a segment 2·U·Δt (600 m) long along the wind in both directions (the
# forward box, and the backward releases spread over it: ``release_along_wind``).
SEGMENT_M = 2 * HX.wind_m_s * HX.dt_s
_GRID = {"lat_bounds": (44.6875, 45.3125), "box_m": SEGMENT_M}
MND_NEAR = replace(HX, **_GRID)
MND_LOW = replace(MND_NEAR, receptor_z=(5.0, 15.0))
MND_STABLE_LOW = replace(MND_LOW, h_mid=200.0, h_amp=0.0, ustar=0.2, shf=-20.0)
CASES = {"near": MND_NEAR, "low": MND_LOW, "stable_low": MND_STABLE_LOW}

BANDS = {"upwind": (-0.2375, -0.1375), "downwind": (-0.0625, -0.0125)}
# Rows across the wind, as |latitude − receptor latitude| in degrees (whole cells).
ROWS = {"wide": (0.0, 0.2625), "axis": (0.0, 0.0125), "flank": (0.0125, 0.0375)}


def source_patches(case: HxCase, band: str, row: str) -> list[Patch]:
    """The rectangles of footprint cells that make up one source."""

    lon, (lo, hi), lat = BANDS[band], ROWS[row], case.receptor_lat
    if lo == 0.0:
        return [Patch(lon=lon, lat=(lat - hi, lat + hi))]
    return [Patch(lon=lon, lat=(lat + lo, lat + hi)), Patch(lon=lon, lat=(lat - hi, lat - lo))]


SOURCES = [(band, row) for band in BANDS for row in ROWS]


@contextlib.contextmanager
def prescribed_meander(sigma_m: float):
    """Within the block every scheme's σ_m field is ``sigma_m`` (m/s) everywhere,
    for both components, in place of the local standard deviation of the grid
    wind (which is zero in a uniform wind). Built through the scheme's own
    per-window cache, as the real field is."""

    original = HannaScheme._meander_sigma_fields

    def uniform(self, met_window, device, dtype, frame):
        shape = met_window.hour_start.shape[1:]

        def _build() -> torch.Tensor:
            return torch.full((2, *shape), float(sigma_m), device=device, dtype=dtype)

        fields = self._cached_window_field(met_window, "meander", _build, device, dtype)
        return fields, self._grid_bounds(met_window, frame)

    HannaScheme._meander_sigma_fields = uniform
    try:
        yield
    finally:
        HannaScheme._meander_sigma_fields = original


MEANDER_STARTS = ("zero", "stationary")


@contextlib.contextmanager
def meander_start(start: str, seen: dict | None = None):
    """Check how the backward releases' meander velocities start within the block.

    ``"zero"``: the default. ``"stationary"``: the option
    ``turbulence.meander.stationary_start`` (set by `backward_run`). Each particle
    is checked at its first active step: exactly zero and no marker, or marked
    unstarted with a non-zero draw. ``seen`` collects the timescale the scheme
    used and the number of particles checked."""

    if start not in MEANDER_STARTS:
        raise ValueError(f"start must be one of {MEANDER_STARTS}, not {start!r}")
    init, step = HannaScheme.initialize_state, HannaScheme.step
    seen = {} if seen is None else seen
    seen["checked"] = 0

    def checked_init(self, n_particles, *, device, dtype, **kw):
        seen["active"] = torch.zeros(n_particles, dtype=torch.bool, device=device)
        return init(self, n_particles, device=device, dtype=dtype, **kw)

    def checked_step(self, *, state, active_mask, **kw):
        first = active_mask & ~seen["active"]
        um = state["u_meander"][first]
        marker = state.get("meander_unstarted")
        if start == "zero":
            if marker is not None or bool(um.any()) or bool(state["v_meander"][first].any()):
                raise AssertionError("zero meander start is not zero at the first active step")
        elif marker is None or not bool(marker[first].all()) or bool((um == 0).any()):
            raise AssertionError("stationary meander start: a first step without its draw")
        seen["checked"] += int(first.sum())
        seen["timescale_s"] = float(self.meander_timescale_seconds)
        seen["active"] = seen["active"] | active_mask
        return step(self, state=state, active_mask=active_mask, **kw)

    HannaScheme.initialize_state, HannaScheme.step = checked_init, checked_step
    try:
        yield seen
    finally:
        HannaScheme.initialize_state, HannaScheme.step = init, step
        seen.pop("active", None)


def with_meander_start(cfg, start: str):
    """``cfg`` with ``turbulence.meander.stationary_start`` set for ``start``."""

    if start not in MEANDER_STARTS:
        raise ValueError(f"start must be one of {MEANDER_STARTS}, not {start!r}")
    d = cfg.model_dump()
    d["turbulence"]["meander"]["stationary_start"] = start == "stationary"
    return type(cfg).model_validate(d)


@contextlib.contextmanager
def release_along_wind(width_m: float):
    """Within the block every backward release's particles are spread uniformly in
    longitude over ``width_m`` metres centred on the release point (a receptor
    segment along the wind, the forward box's), from a generator seeded by the
    release's own seed, so a run is still set by its seed. ``width_m = 0`` is the
    point release of production."""

    if width_m == 0.0:
        yield
        return
    import lpdm.main as lpdm_main

    original = lpdm_main.generate_batch_particles

    def spread(batch, **kw):
        pb = original(batch, **kw)
        start = 0
        for rel in batch.releases:
            n = rel.n_particles
            gen = torch.Generator().manual_seed(7_919 * int(rel.seed or 0) + 17)
            off = (torch.rand(n, generator=gen, dtype=torch.float64) - 0.5) * width_m
            pb.particles[start : start + n, 0] += (off / M_PER_DEG_LON).to(pb.particles)
            start += n
        assert start == pb.particles.shape[0]
        return pb

    lpdm_main.generate_batch_particles = spread
    try:
        yield
    finally:
        lpdm_main.generate_batch_particles = original


def backward_run(
    case: HxCase,
    out: Path,
    *,
    sigma_m: float,
    start: str,
    seen: dict | None = None,
    release_width_m: float | None = None,
    **kw,
) -> Path:
    """GLIDE backward through ``lpdm.main._run`` with the prescribed σ_m and the
    given meander start; returns the footprint store. The releases are spread
    along the wind over ``release_width_m`` (``release_along_wind``; default the
    forward box, ``case.box_m``; 0 is production's point release)."""

    width = case.box_m if release_width_m is None else release_width_m
    cfg = with_meander_start(pulse_config(case, str(out), **kw), start)  # type: ignore[arg-type]
    with prescribed_meander(sigma_m), meander_start(start, seen), release_along_wind(width):
        meta = _run(cfg, reader=WindowReader(hx_windows(case)))
    assert meta["runtime"]["status"] == "completed"
    return out / "footprints.zarr"


@dataclass(frozen=True)
class RowPrediction:
    """Per-member steady enhancement (mol mol⁻¹) of one source, and the share of
    it in the oldest age bin (truncation check)."""

    members: np.ndarray
    tail: float

    @property
    def mean(self) -> float:
        return float(self.members.mean())

    @property
    def se(self) -> float:
        return float(self.members.std(ddof=1) / math.sqrt(self.members.size))


def predict_source(store: Path, case: HxCase, band: str, row: str) -> RowPrediction:
    """The backward prediction for one source: ``predict_steady`` summed over its
    rectangles."""

    parts = [predict_steady(store, case, p) for p in source_patches(case, band, row)]
    members = np.sum([p.members for p in parts], axis=0)
    by_age = np.sum([p.by_age for p in parts], axis=0)
    total = float(by_age.sum())
    return RowPrediction(members, float(by_age[-1]) / total if total > 0 else float("nan"))


def forward_rows(
    case: HxCase,
    band: str,
    *,
    sigma_m: float,
    n_particles: int,
    n_substeps: int,
    seed: int,
    device: str = "cpu",
    chunk: int | None = None,
    meander_from_rest: bool = False,
    column_shift_m: float | None = None,
) -> dict[str, ForwardResult]:
    """The steady enhancement at the receptor from a constant flux over each row
    of ``band`` (``test_reciprocity_hx.forward_steady`` with the meander: σ_m
    prescribed, the meander velocities started from N(0, σ_m²), and the cross-wind
    start integrated per row). One set of particles serves every row, so the rows'
    estimates are correlated. ``meander_from_rest`` starts the forward meander at
    zero instead (a diagnostic: emission at rest, not the reference).

    ``column_shift_m`` moves the forward step's read of h (``column_shift``). The
    default, −U·Δt, reads the column where the backward step reads it: a step reads
    it after its advection, which forward in time is the step's end and backward its
    start, U·Δt (300 m) apart. Without the shift the forward plume sees the change
    in h 300 m early, which in ``near`` and ``low`` moves 1–3% between the rows and
    the wide source (task MEANDERFIX, docs/VALIDATION.md). 0 is the unshifted read."""

    if column_shift_m is None:
        column_shift_m = -case.wind_m_s * case.dt_s

    if chunk is not None and chunk < n_particles:
        parts = []
        for i, first in enumerate(range(0, n_particles, chunk)):
            n = min(chunk, n_particles - first)
            parts.append(forward_rows(case, band, sigma_m=sigma_m, n_particles=n,
                                      n_substeps=n_substeps, seed=seed * 1000 + i, device=device,
                                      meander_from_rest=meander_from_rest,
                                      column_shift_m=column_shift_m))  # fmt: skip
        return {r: ForwardResult(np.concatenate([p[r].a for p in parts]), parts[0][r].n_steps,
                                 case.box_m) for r in ROWS}  # fmt: skip

    dt = float(case.dt_s)
    lon = BANDS[band]
    cfg = pulse_config(case, "unused", n_particles=1, n_members=1, seed=0, n_substeps=n_substeps)  # type: ignore[arg-type]
    scheme = get_scheme(cfg.turbulence.scheme, **_scheme_kwargs(cfg), static_substeps=False)
    assert scheme.meander_enabled
    scheme.bind_met_interval(3600)
    window = hx_windows(replace(case, met_hours=1))[0]
    advect_window = _negated_wind(window)
    dev = torch.device(device)
    engine = GPUEngine(device=device, dtype=torch.float32)
    assert not scheme.step_includes_advection(engine)
    density = ParticleDryAirDensity(device)

    gen = torch.Generator().manual_seed(1_000_003 * seed + 31)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    particles = torch.zeros(n_particles, 4, dtype=torch.float32)
    particles[:, 0] = lon[0] + torch.rand(n_particles, generator=gen) * (lon[1] - lon[0])
    particles[:, 1] = case.receptor_lat
    particles[:, 2] = case.z_edges[0] + torch.rand(n_particles, generator=gen) * (
        case.z_edges[1] - case.z_edges[0]
    )
    particles[:, 3] = 1.0 / n_particles
    particles = particles.to(dev)
    y_start = particles[:, 1].clone()
    state = scheme.initialize_state(n_particles, device=dev, dtype=torch.float32)
    assert "meander_unstarted" not in state
    t_cursor = T0 + timedelta(seconds=1800.0 + 0.5 * dt)  # mid-window; the met is steady
    with column_shift(column_shift_m):
        sig = eulerian_sigmas(scheme, window, particles[:, :3], engine, t_alpha=0.5)
    g = torch.randn(n_particles, 5, generator=gen).to(dev)
    state["u_prime"] = sig[:, 0] * g[:, 0]
    state["v_prime"] = sig[:, 1] * g[:, 1]
    state["w_prime"] = sig[:, 2] * g[:, 2]
    state["sigma_last"] = sig.clone()
    if not meander_from_rest:
        state["u_meander"] = float(sigma_m) * g[:, 3]
        state["v_meander"] = float(sigma_m) * g[:, 4]

    # Steps until the slowest start has passed the box by 4 km at 80% of the wind
    # speed (the along-wind meander slows some particles).
    half_box_deg = 0.5 * case.box_m / M_PER_DEG_LON
    reach_m = (case.receptor_lon - lon[0]) * M_PER_DEG_LON + 0.5 * case.box_m + 4000.0
    n_steps = math.ceil(reach_m / (0.8 * case.wind_m_s * dt))
    acc = {r: torch.zeros(n_particles, dtype=torch.float64, device=dev) for r in ROWS}
    zr0, zr1 = case.receptor_z
    active = torch.ones(n_particles, dtype=torch.bool, device=dev)
    with prescribed_meander(sigma_m), column_shift(column_shift_m):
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
            in_box = (z >= zr0) & (z < zr1)
            in_box &= (particles[:, 0] - case.receptor_lon).abs() < half_box_deg
            if not bool(in_box.any()):
                continue
            # A particle started at the receptor's latitude with displacement D_y stands
            # for one started D_y to the other side: its source is |D_y| from the axis.
            off_axis = (particles[:, 1] - y_start).abs()
            inv_rho = density.inverse_density(particles[:, :3], window, 0.5, engine).double()
            for r, (lo, hi) in ROWS.items():
                hit = in_box & (off_axis >= lo) & (off_axis < hi)
                acc[r] += torch.where(hit, inv_rho, torch.zeros_like(inv_rho)) * dt
    l_x = (lon[1] - lon[0]) * M_PER_DEG_LON
    scale = case.flux_mol_m2_s * M_AIR * l_x / (case.box_m * (zr1 - zr0))
    return {r: ForwardResult((acc[r] * scale).cpu().numpy(), n_steps, case.box_m) for r in ROWS}


# ---------------------------------------------------------------------------
# tests (default suite: the machinery only)
# ---------------------------------------------------------------------------

_TINY = {"n_particles": 300, "n_members": 2, "seed": 3, "n_substeps": 4}


def test_source_rows_are_whole_cells_and_partition_the_band() -> None:
    """Every source rectangle's edges are edges of the footprint grid, the receptor
    is at a cell centre in both directions, and axis + flank is the ±4.15 km strip."""

    for case in CASES.values():
        lat_edges = case.lat_bounds[0] + case.cell_deg * np.arange(case.n_y + 1)
        lon_edges = case.lon_bounds[0] + case.cell_deg * np.arange(case.n_x + 1)
        assert np.isclose(lat_edges[-1], case.lat_bounds[1])
        assert np.isclose(np.abs(lat_edges - case.receptor_lat).min(), case.cell_deg / 2)
        assert np.isclose(np.abs(lon_edges - case.receptor_lon).min(), case.cell_deg / 2)
        for band, row in SOURCES:
            for p in source_patches(case, band, row):
                assert all(np.isclose(lat_edges, v, atol=1e-9).any() for v in p.lat), (row, p)
                assert all(np.isclose(lon_edges, v, atol=1e-9).any() for v in p.lon), (band, p)
    widths = {
        r: sum(p.lat[1] - p.lat[0] for p in source_patches(MND_NEAR, "upwind", r)) for r in ROWS
    }
    assert np.isclose(widths["axis"], 0.025) and np.isclose(widths["flank"], 0.05)


def test_prescribed_meander_and_start_restore_the_scheme() -> None:
    original = HannaScheme._meander_sigma_fields
    init, step = HannaScheme.initialize_state, HannaScheme.step
    with prescribed_meander(0.3), meander_start("stationary"):
        assert HannaScheme._meander_sigma_fields is not original
        assert HannaScheme.initialize_state is not init
    assert HannaScheme._meander_sigma_fields is original
    assert HannaScheme.initialize_state is init and HannaScheme.step is step
    with pytest.raises(ValueError, match="start must be one of"), meander_start("random"):
        pass


def test_backward_meander_starts_are_checked_reproducible_and_different(tmp_path: Path) -> None:
    """Default suite, seconds: each start passes its first-active-step check for
    every particle, gives the same footprint for one seed whatever the ambient
    random state, and the two starts give different footprints. With σ_m = 0 the
    stationary start is the zero start (ξ·0), bit for bit: the two runs share
    every other random draw."""

    out = {}
    for start in MEANDER_STARTS:
        stores = []
        for ambient in (1, 2):
            torch.manual_seed(ambient)
            seen: dict = {}
            store = backward_run(MND_LOW, tmp_path / f"{start}{ambient}", sigma_m=0.3,
                                 start=start, seen=seen, **_TINY)  # fmt: skip
            assert seen["checked"] == _TINY["n_particles"] * _TINY["n_members"]
            assert seen["timescale_s"] == 1800.0
            stores.append(xr_footprint(store))
        np.testing.assert_array_equal(stores[0], stores[1])
        out[start] = stores[0]
    assert not np.array_equal(out["zero"], out["stationary"])
    still = [
        xr_footprint(backward_run(MND_LOW, tmp_path / f"still_{start}", sigma_m=0.0,
                                  start=start, **_TINY))
        for start in MEANDER_STARTS
    ]  # fmt: skip
    np.testing.assert_array_equal(still[0], still[1])


def xr_footprint(store: Path) -> np.ndarray:
    import xarray as xr

    return xr.open_zarr(store)["footprint"].values


def test_meander_start_check_catches_a_wrong_start(tmp_path: Path, monkeypatch) -> None:
    """The first-active-step checks are live: a zero start with a velocity left
    in, and a stationary start that lost its marker, both fail."""

    original = HannaScheme.initialize_state

    def leaky(self, n_particles, *, device, dtype, **kw):
        state = original(self, n_particles, device=device, dtype=dtype, **kw)
        state.pop("meander_unstarted", None)
        state["u_meander"] = torch.ones_like(state["u_meander"])
        return state

    monkeypatch.setattr(HannaScheme, "initialize_state", leaky)
    with pytest.raises(AssertionError, match="zero meander start is not zero"):
        backward_run(MND_LOW, tmp_path / "z", sigma_m=0.3, start="zero", **_TINY)
    with pytest.raises(AssertionError, match="a first step without its draw"):
        backward_run(MND_LOW, tmp_path / "s", sigma_m=0.3, start="stationary", **_TINY)


def test_forward_rows_split_the_wide_source_and_see_the_meander() -> None:
    """Default suite, seconds: the rows are nested as their definitions say (axis
    and flank are disjoint parts of wide, per particle), and a large σ_m moves
    sensitivity from the axis row to the rows beside it (the upwind band of the
    stable case, where the small-scale turbulence alone leaves it all on the axis)."""

    res = {
        s: forward_rows(MND_STABLE_LOW, "upwind", sigma_m=s, n_particles=20_000,
                        n_substeps=4, seed=5)
        for s in (0.0, 1.0)
    }  # fmt: skip
    for r in res.values():
        assert r["wide"].n_reaching > 1_000
        assert np.all(r["axis"].a + r["flank"].a <= r["wide"].a * (1 + 1e-12) + 1e-30)
    share = {s: r["axis"].mean / r["wide"].mean for s, r in res.items()}
    assert share[0.0] > 0.95 and share[1.0] < 0.7, share


def test_release_along_wind_spreads_each_release_over_the_segment(monkeypatch) -> None:
    """Default suite, no particles stepped: each release's particles move along x
    only, uniformly within ±width/2, by draws set by the release's seed; width 0 is
    the point release untouched."""

    import types

    import lpdm.main as lpdm_main

    def fake(batch, **kw):
        n = sum(r.n_particles for r in batch.releases)
        p = torch.zeros(n, 4)
        p[:, 1] = 45.0
        return types.SimpleNamespace(particles=p)

    monkeypatch.setattr(lpdm_main, "generate_batch_particles", fake)
    rel = types.SimpleNamespace
    batch = types.SimpleNamespace(releases=[rel(n_particles=20_000, seed=11),
                                            rel(n_particles=20_000, seed=12)])  # fmt: skip
    with release_along_wind(0.0):
        assert lpdm_main.generate_batch_particles is fake
    with release_along_wind(SEGMENT_M):
        a = lpdm_main.generate_batch_particles(batch).particles
        b = lpdm_main.generate_batch_particles(batch).particles
    assert lpdm_main.generate_batch_particles is fake
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(a[:, 1:], fake(batch).particles[:, 1:])
    x_m = a[:, 0].double() * M_PER_DEG_LON
    assert float(x_m.abs().max()) <= 0.5 * SEGMENT_M * (1 + 1e-6)
    for part in (x_m[:20_000], x_m[20_000:]):
        assert abs(float(part.mean())) < 5.0
        assert abs(float(part.std()) / (SEGMENT_M / math.sqrt(12.0)) - 1.0) < 0.02
    assert not torch.equal(a[:20_000, 0], a[20_000:, 0])


def test_forward_rows_reads_h_where_the_backward_step_does() -> None:
    """Default suite, seconds: by default the forward reads h U·Δt upwind of the
    particle (``column_shift``), which changes the ``near`` forward (h varies along
    the wind) and not the ``stable_low`` one (h uniform) beyond float32 rounding."""

    kw = {"sigma_m": 0.0, "n_particles": 3_000, "n_substeps": 4, "seed": 2}
    shift = -MND_NEAR.wind_m_s * MND_NEAR.dt_s
    near = {s: forward_rows(MND_NEAR, "upwind", column_shift_m=s, **kw) for s in (None, shift, 0.0)}
    np.testing.assert_array_equal(near[None]["wide"].a, near[shift]["wide"].a)
    assert not np.array_equal(near[None]["wide"].a, near[0.0]["wide"].a)
    flat = {
        s: forward_rows(MND_STABLE_LOW, "downwind", column_shift_m=s, **kw) for s in (None, 0.0)
    }
    # The same h either way; only the float32 rounding of the interpolation differs.
    np.testing.assert_allclose(flat[None]["wide"].a, flat[0.0]["wide"].a, rtol=1e-5, atol=0)
