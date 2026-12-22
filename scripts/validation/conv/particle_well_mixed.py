"""Particles through the convection scheme, against the well-mixed criterion (task WMPART).

An ensemble distributed in proportion to air mass must stay so. The exact tests of task
CONVFIX (``grid_sensitivity/analysis.py``, ``column_test``) apply the scheme's transition
matrix to layer masses. Here PARTICLES go through the model's own code: the host cell
(nearest level), the random transition draw, the placement in the destination cell, and
(``run_model``) the runtime's cursor loop that fires the scheme once per met interval.

The reference is the true air mass, never a layer mass of the scheme: total (moist) air,
``(p(a) - p(b)) / g``, which is what the scheme's layer masses are built from. On
synthetic columns p is the hydrostatic pressure of the sounding on a 0.5 m grid; on real
columns it is integrated from the surface pressure through ERA5's 137 model levels
(``native_truth``, the method of the independent review of PR #107), never from the
height grid. ln p is linear in height between the points of either profile.

Two ways of running:

- ``run_events``: ``EmanuelReducedConvection.maybe_convect`` event after event, nothing
  else. Many particle-events per second, so this carries the statistical power.
- ``run_model``: ``lpdm.main._run`` on a frozen, motionless met window, from an ensemble
  that replaces the release (``generate_batch_particles`` is wrapped), with no turbulence
  or with the Hanna scheme, on the dynamic or the static path.

The runtime calls the scheme backward only. The forward direction is the same
``maybe_convect`` with ``transition_matrices(backward=False)`` (``DirectedConvection``).

The statistics are described at ``summarise``; the design (particle counts, power) at
``design``. Run from the worktree root with ``PYTHONPATH=src``:

    python scripts/validation/conv/particle_well_mixed.py <command> --help

Commands: ``columns`` (reads the cached met windows), ``events`` and ``model``
(measurements), ``domain`` (real meteorology) and ``domain-table``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "grid_sensitivity"))
import analysis as wm  # noqa: E402

from lpdm.convection.emanuel import EmanuelReducedConvection  # noqa: E402
from lpdm.gpu_engine import GPUEngine  # noqa: E402
from lpdm.met_reader import (  # noqa: E402
    BoundingBoxRequest,
    HourlyMetTensors,
    MetFieldMetadata,
    MetReader,
)
from lpdm.turbulence.base import TurbulenceScheme  # noqa: E402
from lpdm.vertical_grid import (  # noqa: E402
    apply_agl_regrid,
    compute_agl_regrid_weights,
    stretched_agl_levels,
)

G = 9.80665
R_D = 287.05
Z_TOP = 15000.0
BINS = (
    (0.0, 10.0),
    (10.0, 40.0),
    (40.0, 100.0),
    (100.0, 1000.0),
    (1000.0, 5000.0),
    (5000.0, Z_TOP),
)
EDGES = (*(a for a, _ in BINS), BINS[-1][1])
BIN_NAMES = ("0-10 m", "10-40 m", "40-100 m", "100-1000 m", "1-5 km", "5-15 km")
# Prescribed clouds of the synthetic column (base m, top m, cloud-base flux kg m-2 s-1):
# those of tests/test_convection_mass_layers.py.
CLOUDS = {"shallow": (600.0, 1600.0, 0.012), "deep": (900.0, 11000.0, 0.03)}


# ---------------------------------------------------------------------------
# Columns and their true air mass
# ---------------------------------------------------------------------------


class Column(NamedTuple):
    """One column on the model's height grid, and its true pressure profile."""

    height: np.ndarray  # [Z], m, from 0
    t: np.ndarray
    q: np.ndarray
    p: np.ndarray  # Pa, as the reader gives it
    sp: float
    z_true: np.ndarray  # [K], m, from 0
    p_true: np.ndarray  # [K], Pa
    surface: dict[str, float] = {}  # blh, ustar, shf  # noqa: RUF012


def synthetic_column(n_levels: int, z1_ml: float = 10.0) -> Column:
    """A moist sounding regridded as ``ArcoEra5ZarrReader`` regrids model levels: linear in
    height between them, constant below the lowest (at ``z1_ml``). The same sounding and
    model levels as ``tests/test_convection_mass_layers.py``."""

    z = np.arange(0.0, 17000.0, 0.5)
    t = np.maximum(290.0 - 0.0065 * z, 216.0)
    q = 0.009 * np.exp(-z / 2000.0)
    tv = t * (1.0 + 0.6077 * q)
    dlnp = -G / (R_D * 0.5 * (tv[1:] + tv[:-1])) * np.diff(z)
    p = 101300.0 * np.exp(np.concatenate([[0.0], np.cumsum(dlnp)]))
    z_ml, dz = [z1_ml], 20.0
    while z_ml[-1] < 16500.0:
        z_ml.append(z_ml[-1] + dz)
        dz = min(dz * 1.12, 300.0)
    z_ml = np.asarray(z_ml)
    fields = np.stack([np.interp(z_ml, z, f) for f in (t, q, p)])  # [3, K]
    agl = stretched_agl_levels(n_levels, Z_TOP)
    w = compute_agl_regrid_weights(z_ml.reshape(-1, 1, 1), agl)
    reg = apply_agl_regrid(fields.reshape(3, -1, 1, 1), w)[:, :, 0, 0]
    return Column(
        np.asarray(agl, dtype=np.float64),
        reg[0],
        reg[1],
        reg[2],
        float(p[0]),
        z,
        p,
        {"blh": 800.0, "ustar": 0.3, "shf": 80.0},
    )


def native_truth(ds, when: datetime, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """True pressure profile of a real column: heights (m above ground, from 0) and
    pressures (Pa) at the surface and ERA5's 137 model levels, integrated hydrostatically
    up from the surface pressure with the virtual temperature of the model levels
    (constant layer mean; the lowest level's below it). Fields are the mean of the hour's
    two ends, as the convection scheme sees them at t_alpha 0.5. The method of
    ``outputs/agents/CONVFIX/review/wm_true.py``; no height grid enters."""

    names = [
        "geopotential",
        "temperature",
        "specific_humidity",
        "geopotential_at_surface",
        "surface_pressure",
    ]
    times = [np.datetime64((when + timedelta(hours=h)).replace(tzinfo=None)) for h in (0, 1)]
    phi = t = q = phis = sp = 0.0
    for tm in times:
        s = ds[names].sel(time=tm).sel(latitude=lat, longitude=lon, method="nearest").compute()
        phi = phi + 0.5 * s.geopotential.values.astype(np.float64)
        t = t + 0.5 * s.temperature.values.astype(np.float64)
        q = q + 0.5 * s.specific_humidity.values.astype(np.float64)
        phis += 0.5 * float(s.geopotential_at_surface.values)
        sp += 0.5 * float(s.surface_pressure.values)
    o = np.argsort(phi)
    phi, t, q = phi[o], t[o], q[o]
    tv = t * (1.0 + (461.5 / R_D - 1.0) * q)
    dphi = np.diff(np.concatenate([[phis], phi]))
    tvl = np.concatenate([[tv[0]], 0.5 * (tv[1:] + tv[:-1])])
    lnp = math.log(sp) - np.cumsum(dphi / (R_D * tvl))
    return np.concatenate([[0.0], (phi - phis) / G]), np.exp(np.concatenate([[math.log(sp)], lnp]))


def window_columns(window: HourlyMetTensors, idx: Sequence[int], ds) -> list[Column]:
    """Real columns ``idx`` (flat, iy * n_lon + ix) of a cached met window, at mid-hour."""

    lon, lat = np.asarray(window.metadata.lon), np.asarray(window.metadata.lat)
    p0, p1 = window.column_pressure_hpa()

    def mid(name: str) -> np.ndarray:
        a, b = window.channel(name)
        return (0.5 * (a.double() + b.double())).flatten(1)[:, idx].numpy()

    ch = {n: mid(n) for n in ("t", "q", "sp", "blh", "ustar", "shf")}
    p = (0.5 * (p0.double() + p1.double()) * 100.0).flatten(1)[:, idx].numpy()
    h = window.height_agl_m.double().flatten(1)[:, idx].numpy()
    out = []
    for k, c in enumerate(idx):
        zt, pt = native_truth(
            ds, window.metadata.time_start, float(lat[c // lon.size]), float(lon[c % lon.size])
        )
        surface = {n: float(ch[n][0, k]) for n in ("blh", "ustar", "shf")}
        out.append(
            Column(
                h[:, k], ch["t"][:, k], ch["q"][:, k], p[:, k], float(ch["sp"][0, k]),
                zt, pt, surface,
            )
        )  # fmt: skip
    return out


def save_columns(path: Path, groups: dict[str, list[Column]], **meta) -> None:
    """Columns as one compressed npz, float64 truth and float32 fields; keys
    ``<group>/<name>``."""

    out = {k: np.array(v) for k, v in meta.items()}
    for g, cols in groups.items():
        for n in ("height", "t", "q", "p", "sp"):
            out[f"{g}/{n}"] = np.stack([np.float32(getattr(c, n)) for c in cols])
        out[f"{g}/z_true"] = np.stack([c.z_true for c in cols])
        out[f"{g}/p_true"] = np.stack([c.p_true for c in cols])
        for n in ("blh", "ustar", "shf"):
            out[f"{g}/{n}"] = np.array([c.surface[n] for c in cols], dtype=np.float32)
    np.savez_compressed(path, **out)


def load_columns(path: Path, group: str) -> list[Column]:
    d = np.load(path)
    f = {n: d[f"{group}/{n}"] for n in ("height", "t", "q", "p", "sp", "z_true", "p_true")}
    s = {n: d[f"{group}/{n}"] for n in ("blh", "ustar", "shf")}
    return [
        Column(
            *(np.asarray(f[n][i], dtype=np.float64) for n in ("height", "t", "q", "p")),
            float(f["sp"][i]),
            f["z_true"][i],
            f["p_true"][i],
            {n: float(s[n][i]) for n in s},
        )
        for i in range(f["sp"].size)
    ]


def pressure_at(col: Column, z: np.ndarray) -> np.ndarray:
    return np.exp(np.interp(z, col.z_true, np.log(col.p_true)))


def reference_shares(cols: Sequence[Column]) -> np.ndarray:
    """[C, B]: each bin's share of the column's true air mass between 0 and 15 km."""

    pe = np.stack([pressure_at(c, np.asarray(EDGES)) for c in cols])
    return (pe[:, :-1] - pe[:, 1:]) / (pe[:, :1] - pe[:, -1:])


def sample_heights(
    cols: Sequence[Column], n: int, seed: int, device="cpu", z0: float = 0.0, z1: float = Z_TOP
) -> torch.Tensor:
    """[C, n] heights drawn independently and uniformly in true air mass over [z0, z1]
    (float64 draw and inversion, returned as float32, the runtime's dtype)."""

    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = torch.empty((len(cols), n), dtype=torch.float32, device=dev)
    for i, c in enumerate(cols):
        lp = torch.as_tensor(np.log(c.p_true[::-1]).copy(), device=dev)  # ascending
        z = torch.as_tensor(c.z_true[::-1].copy(), device=dev)
        p_bot, p_top = (float(v) for v in pressure_at(c, np.array([z0, z1])))
        u = torch.rand(n, generator=gen, device=dev, dtype=torch.float64)
        x = torch.log(p_bot - u * (p_bot - p_top))
        j = torch.searchsorted(lp, x).clamp(1, lp.numel() - 1)
        f = (x - lp[j - 1]) / (lp[j] - lp[j - 1])
        out[i] = (z[j - 1] + f * (z[j] - z[j - 1])).clamp(z0, z1).float()
    return out


# ---------------------------------------------------------------------------
# A motionless met window: each column repeated over a 3 x 3 block of grid points
# ---------------------------------------------------------------------------

BLOCK = 3  # grid points per column in x (and rows in y), 1 degree apart


def block_window(cols: Sequence[Column], t0: datetime | None = None) -> HourlyMetTensors:
    """Column k fills longitudes 3k..3k+2 and all three latitudes, 1 degree apart, so a
    particle near a block's centre stays in it (nearest column) and between identical
    grid points (interpolation) whatever the turbulence does to it in a day. No wind."""

    n = len(cols)
    n_lev = cols[0].height.size
    shape = (n_lev, BLOCK, n * BLOCK)

    def field(vals: np.ndarray) -> torch.Tensor:  # [C, Z] or [C] -> [Z, 3, 3C]
        v = torch.as_tensor(np.asarray(vals), dtype=torch.float32)
        v = v.T if v.ndim == 2 else v.unsqueeze(0).expand(n_lev, -1)
        return v.repeat_interleave(BLOCK, dim=1).unsqueeze(1).expand(shape).contiguous()

    chans = {k: torch.zeros(shape) for k in ("u", "v", "w")}
    for k in ("blh", "ustar", "shf"):
        chans[k] = field(np.array([c.surface[k] for c in cols]))
    chans["sp"] = field(np.array([c.sp for c in cols]))
    chans["t"] = field(np.stack([c.t for c in cols]))
    chans["q"] = field(np.stack([c.q for c in cols]))
    names = tuple(chans)
    stack = torch.stack([chans[k] for k in names])
    p_hpa = field(np.stack([c.p for c in cols])) / 100.0
    t0 = t0 or datetime(2024, 1, 17, 12, tzinfo=UTC)
    meta = MetFieldMetadata(
        lon=np.arange(n * BLOCK, dtype=np.float64),
        lat=np.array([51.0, 52.0, 53.0]),
        level=cols[0].height,
        pressure_level_hpa=p_hpa.mean(dim=(1, 2)).double().numpy(),
        time_start=t0,
        time_end=t0 + timedelta(hours=1),
        variable_units=dict.fromkeys(names, ""),
    )
    return HourlyMetTensors(
        hour_start=stack,
        hour_end=stack,
        metadata=meta,
        channel_names=names,
        height_agl_m=field(np.stack([c.height for c in cols])),
        pressure_hpa=(p_hpa, p_hpa),
    )


def block_centres(n: int) -> np.ndarray:
    return BLOCK * np.arange(n) + 1.0


# ---------------------------------------------------------------------------
# The scheme, with a direction and (synthetic columns) a prescribed cloud
# ---------------------------------------------------------------------------


class DirectedConvection(EmanuelReducedConvection):
    """The model's scheme. ``backward=False`` gives ``maybe_convect`` the scheme's forward
    transition; ``cloud`` (base m, top m, flux) prescribes the cloud in every column, at
    the first levels at or above those heights; ``reuse`` keeps the diagnosis and the
    matrices of the first call, which is exact here because the window never changes.
    Host cell, draw and placement are the scheme's."""

    def __init__(self, *, backward: bool = True, cloud=None, reuse: bool = True, **kw) -> None:
        super().__init__(**kw)
        self.backward, self.cloud, self.reuse = backward, cloud, reuse
        self._kept: dict[str, object] = {}

    def column_state(self, met_window, **kw):
        if self.reuse and "cols" in self._kept:
            return self._kept["cols"]
        c = super().column_state(met_window, **kw)
        if self.cloud is not None:
            z_lcl, z_lnb, m_b = self.cloud
            c = c._replace(
                i_lcl=(c.height_m < z_lcl).sum(dim=1),
                i_lnb=(c.height_m < z_lnb).sum(dim=1),
                m_b=torch.full_like(c.m_b, m_b),
                fires=torch.ones_like(c.fires),
            )
        self._kept["cols"] = c
        return c

    def transition_matrices(self, cols, idx, *, interval_s=None, backward=True):
        if self.reuse and "prob" in self._kept:
            return self._kept["prob"]
        p = super().transition_matrices(cols, idx, interval_s=interval_s, backward=self.backward)
        self._kept["prob"] = p
        return p


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def chi2_sf(x: float, dof: int) -> float:
    return float(
        torch.special.gammaincc(
            torch.tensor(dof / 2.0, dtype=torch.float64),
            torch.tensor(max(x, 0.0) / 2.0, dtype=torch.float64),
        )
    )


def quadratic(d: np.ndarray, cov: np.ndarray) -> tuple[float, float, int]:
    """``d' cov^+ d``, its p-value and its degrees of freedom, the rank of ``cov``: B - 1
    when every bin exchanges particles (the departures sum to zero), less when a bin
    cannot change (above a shallow cloud, over one event). A departure that ``cov`` says
    is impossible has p = 0."""

    s = np.sqrt(np.diag(cov))
    s = np.where(s > 0.0, s, 1.0)
    lam, vec = np.linalg.eigh(cov / np.outer(s, s))
    y = vec.T @ (d / s)
    keep = lam > 1e-9 * lam.max()
    if np.abs(y[~keep]).max(initial=0.0) > 1e-3:
        return math.inf, 0.0, int(keep.sum())
    x, dof = float((y[keep] ** 2 / lam[keep]).sum()), int(keep.sum())
    return x, chi2_sf(x, dof), dof


def summarise(raw: dict, ref: np.ndarray, operator: np.ndarray | None = None) -> dict:
    """The three statistics of an ensemble run, against the reference shares ``ref``
    [C, B]. Particles are independent, ``n`` per column, started from the reference.

    - ``final``: bin counts after the last event. Under the criterion every particle is
      still an independent draw from its column's reference, so each column's counts are
      multinomial whatever the number of events: the covariance is exact and the
      quadratic form is chi-square with B - 1 degrees of freedom (Pearson's statistic for
      one column; the smallest expected count is in the hundreds or more).
    - ``mean``: each particle's occupancy of the bins averaged over the records. Records
      of one particle are correlated, particles are not, so the covariance is the sample
      covariance over particles (within columns). Under the criterion the expected
      occupancy is the reference at every record.
    - ``first``: change of the bin counts over the first event, particle by particle, so
      the noise of the start cancels: the per-event departure.

    Relative departures and their standard errors are per bin; ``chi2`` and ``p`` test all
    bins against the criterion. With ``operator`` (``operator_shares`` of the same columns,
    scheme and direction) ``chi2_operator`` and ``p_operator`` test the same departures
    against the exact operator's instead (for ``final`` with the observed shares'
    multinomial covariance)."""

    n = raw["n"]
    expect = n * ref.sum(axis=0)

    def multinomial_of(shares: np.ndarray) -> np.ndarray:
        return n * sum(np.diag(r) - np.outer(r, r) for r in shares)

    multinomial = multinomial_of(ref)

    def entry(d: np.ndarray, cov: np.ndarray, op=None, op_cov=None) -> dict:
        x, p, dof = quadratic(d, cov)
        rel, se = d / expect, np.sqrt(np.diag(cov)) / expect
        k = int(np.argmax(np.abs(rel) / np.where(se > 0.0, se, np.inf)))
        out = {
            "rel": rel.tolist(),
            "se": se.tolist(),
            "chi2": x,
            "p": p,
            "dof": dof,
            "largest": [BIN_NAMES[k], float(rel[k]), float(se[k])],
        }
        if op is not None:
            out["operator"] = op.tolist()
            out["chi2_operator"], out["p_operator"], _ = quadratic(
                d - expect * op, cov if op_cov is None else op_cov
            )
        return out

    op = operator
    out = {
        "final": entry(
            raw["final"].sum(axis=0) - expect,
            multinomial,
            None if op is None else op[raw["events"] - 1],
            multinomial_of(raw["final"] / n),
        )
    }
    if "occ" in raw:
        cov = sum(o2 - np.outer(o, o) / n for o, o2 in zip(raw["occ"], raw["occ2"], strict=True))
        op_mean = None if op is None else op[np.asarray(raw["records"]) - 1].mean(axis=0)
        out["mean"] = entry(raw["occ"].sum(axis=0) - expect, cov, op_mean)
    if "d1" in raw:
        cov = sum(o2 - np.outer(o, o) / n for o, o2 in zip(raw["d1"], raw["d2"], strict=True))
        out["first"] = entry(raw["d1"].sum(axis=0), cov, None if op is None else op[0])
    if "series" in raw:
        rel = raw["series"].sum(axis=1) / expect - 1.0  # [events kept, B]
        out["series"] = {
            "events": list(raw["series_events"]),
            "rel": rel.tolist(),
            "se": (np.sqrt(np.diag(multinomial)) / expect).tolist(),
        }
        if op is not None:
            out["series"]["operator"] = op[np.asarray(raw["series_events"]) - 1].tolist()
    return out


def pool(raws: Sequence[dict]) -> dict:
    """Independent repetitions (own seeds) as one ensemble."""

    out = dict(raws[0])
    out["n"] = sum(r["n"] for r in raws)
    for k in ("final", "occ", "occ2", "d1", "d2", "series", "at_ground"):
        if k in out:
            out[k] = sum(r[k] for r in raws)
    return out


# ---------------------------------------------------------------------------
# Particles through ``maybe_convect``
# ---------------------------------------------------------------------------


def run_events(
    cols: Sequence[Column],
    scheme: EmanuelReducedConvection,
    *,
    n: int,
    events: int,
    burn_in: int = 0,
    every: int = 1,
    seed: int = 1,
    device: str = "cpu",
    series: Sequence[int] = (),
    keep_heights: bool = False,
) -> dict:
    """``events`` convection events on ``n`` particles per column, through
    ``scheme.maybe_convect``. Occupancy is recorded after event ``burn_in + every``,
    ``burn_in + 2 every``, ... Returns the sums ``summarise`` uses."""

    dev = torch.device(device)
    c = len(cols)
    window = block_window(cols)
    engine = GPUEngine(device=device)  # degrees frame
    z = sample_heights(cols, n, seed, device)
    particles = torch.zeros((c * n, 4), device=dev)
    centre = torch.as_tensor(block_centres(c), dtype=torch.float32, device=dev)
    particles[:, 0] = centre.repeat_interleave(n)
    particles[:, 1] = 52.0
    particles[:, 2] = z.flatten()
    particles[:, 3] = 1.0 / n
    active = torch.ones(c * n, dtype=torch.bool, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 10_000_019)
    inner = torch.tensor(EDGES[1:-1], device=dev)
    b = len(BINS)

    def onehot() -> torch.Tensor:  # [C, n, B]
        k = torch.bucketize(particles[:, 2].contiguous(), inner, right=True)
        return torch.nn.functional.one_hot(k, b).view(c, n, b).to(torch.float32)

    def sums(y: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        y = y.double()
        return y.sum(1).cpu().numpy(), torch.bmm(y.transpose(1, 2), y).cpu().numpy()

    records = tuple(range(burn_in + every, events + 1, every))
    out: dict = {"n": n, "events": events, "records": records, "series_events": tuple(series)}
    occ = torch.zeros((c, n, b), device=dev)
    kept = []
    state = scheme.initialize_state(c * n, device=dev, dtype=torch.float32)
    before = onehot()
    for k in range(1, events + 1):
        particles, state = scheme.maybe_convect(
            particles,
            state,
            window,
            t_alpha=0.5,
            dt_seconds=60.0,
            active_mask=active,
            engine=engine,
            generator=gen,
        )
        if k == 1:
            out["d1"], out["d2"] = sums(onehot() - before)
            del before
        if k in records:
            occ += onehot()
        if k in series:
            kept.append(onehot().double().sum(1).cpu().numpy())
    z = particles[:, 2]
    assert float(z.min()) >= 0.0 and float(z.max()) <= Z_TOP
    out["at_ground"] = int((z == 0.0).sum())
    out["final"] = onehot().double().sum(1).cpu().numpy()
    if records:
        out["occ"], out["occ2"] = sums(occ / len(records))
    if kept:
        out["series"] = np.stack(kept)
    if keep_heights:
        out["heights"] = z.view(c, n)
    return out


# ---------------------------------------------------------------------------
# Particles through the whole model: ``lpdm.main._run``
# ---------------------------------------------------------------------------


class NoTurbulence(TurbulenceScheme):
    """Leaves the particles where they are, so that convection is the only transport. Not
    registered: no configuration key switches turbulence off."""

    name = "none (WMPART harness)"

    def required_met_keys(self) -> tuple[str, ...]:
        return ()

    def initialize_state(self, n_particles, *, device, dtype):
        return {}

    def step(self, particles, state, met_window, t_alpha, dt_seconds, active_mask, engine):
        return particles, state


class FrozenReader(MetReader):
    """The same motionless window for every hour."""

    met_interval_seconds = 3600

    def __init__(self, window: HourlyMetTensors) -> None:
        self.window = window
        self.channel_names = window.channel_names

    def get_time_coverage(self) -> tuple[datetime, datetime]:
        return datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC)

    def fetch_hourly_window(self, request: BoundingBoxRequest) -> HourlyMetTensors:
        meta = dataclasses.replace(
            self.window.metadata, time_start=request.time.start, time_end=request.time.end
        )
        return dataclasses.replace(self.window, metadata=meta)


@contextlib.contextmanager
def ensemble_release(position):
    """Inside, the runtime's particle generator keeps its bookkeeping (weights, release
    indices) but ``position(k, n, device)`` gives release k's longitudes, latitudes,
    heights and weight factors, and every particle starts at its release time."""

    import lpdm.main as main

    original = main.generate_batch_particles

    def generate(batch, **kw):
        pb = original(batch, **kw)
        dev = pb.particles.device
        parts = [position(r.release_idx, r.n_particles, dev) for r in batch.releases]
        particles = pb.particles.clone()
        for j in range(3):
            particles[:, j] = torch.cat([q[j] for q in parts])
        particles[:, 3] *= torch.cat([q[3] for q in parts])
        zero = torch.zeros_like(pb.release_time_offsets_s)
        return dataclasses.replace(
            pb, particles=particles, release_time_offsets_s=zero, release_window_end_offsets_s=zero
        )

    main.generate_batch_particles = generate
    try:
        yield
    finally:
        main.generate_batch_particles = original


@contextlib.contextmanager
def step_path(static: bool | None):
    """``GLIDE_STATIC_SUBSTEPS`` for one run (None: the device's own path)."""

    old = os.environ.get("GLIDE_STATIC_SUBSTEPS")
    if static is not None:
        os.environ["GLIDE_STATIC_SUBSTEPS"] = "1" if static else "0"
    try:
        yield
    finally:
        if static is not None:
            if old is None:
                del os.environ["GLIDE_STATIC_SUBSTEPS"]
            else:
                os.environ["GLIDE_STATIC_SUBSTEPS"] = old


def set_options(cfg: dict, options: dict[str, object]) -> dict:
    """Dotted configuration keys set in a nested dict."""

    for key, value in options.items():
        *path, last = key.split(".")
        node = cfg
        for part in path:
            node = node.setdefault(part, {})
        node[last] = value
    return cfg


def run_model(
    cols: Sequence[Column],
    out_dir: Path,
    *,
    n: int,
    releases: int,
    hours: int,
    turbulence: bool,
    dt: int = 60,
    seed: int = 1,
    device: str = "cpu",
    static: bool | None = None,
    options: dict[str, object] | None = None,
    convection: EmanuelReducedConvection | None = None,
    bins_per_hour: int = 1,
    low: tuple[float, float] | None = None,
) -> dict:
    """The model on the frozen window of ``cols``: ``releases`` ensembles of ``n`` particles
    per column, all started at 00 UTC and followed back ``hours`` hours, one convection
    event an hour. ``options`` are dotted configuration keys; ``convection`` replaces the
    configured scheme object (prescribed clouds, the forward direction). ``low`` (z, f)
    starts a share f of the particles below z, with weights that keep the ensemble
    proportional to air mass: less noise near the ground, but the endpoint counts are then
    not multinomial, so only the residence is returned.

    Returns ``summarise``'s sums for the endpoint particles, and ``residence``
    [R, H * bins_per_hour, C, B]: each time bin's residence shares, from the model's own
    footprint."""

    import pandas as pd
    import xarray as xr

    from lpdm.config import RunConfig
    from lpdm.main import _run

    c = len(cols)
    lon1 = float(BLOCK * c - 1)
    start = "2024-01-20T00:00:00Z"
    cfg = {
        "io": {"zarr_store": "frozen://window", "output_uri": str(out_dir)},
        "simulation": {
            "start_time": start,
            "length_seconds": hours * 3600,
            "dt_seconds": dt,
            "device": device,
        },
        "release": {
            "kind": "samples",
            "samples": [
                {"name": f"e{k:03d}", "lon": 1.0, "lat": 52.0, "start_time": start,
                 "duration_seconds": dt, "alt_min_agl_m": 10.0, "alt_max_agl_m": 10.0}
                for k in range(releases)
            ],
            "n_particles_per_release": c * n,
            "seed": seed,
        },
        "batch": {"max_releases_per_batch": releases},
        "turbulence": {"scheme": "hanna_1982"},
        "convection": {"scheme": "emanuel_reduced"},
        "output_grid": {
            "lon_bounds": (-0.5, lon1 + 0.5),
            "lat_bounds": (50.5, 53.5),
            "n_x": c,
            "n_y": 1,
            "z_edges_m": EDGES,
            "n_time_bins": hours * bins_per_hour,
            "time_bin_seconds": 3600 // bins_per_hour,
            "density_weighting": "none",
        },
        "met_domain": {
            "lon_bounds": (0.0, lon1),
            "lat_bounds": (51.0, 53.0),
            "alt_max_m": Z_TOP,
            "vertical_levels": int(cols[0].height.size),
        },
        "memory": {"log_every_steps": 0, "gc_every_steps": 0},
    }  # fmt: skip
    cfg = RunConfig.model_validate(set_options(cfg, options or {}))
    lon = block_centres(c)

    def position(k: int, m: int, dev) -> tuple[torch.Tensor, ...]:
        s = seed * 100_003 + k
        if low is None:
            z = sample_heights(cols, n, s, str(dev))
            w = torch.ones_like(z)
        else:
            z_low, f = low
            m_low = round(f * n)
            z = torch.cat(
                [
                    sample_heights(cols, m_low, s, str(dev), 0.0, z_low),
                    sample_heights(cols, n - m_low, s + 50_000, str(dev), z_low, Z_TOP),
                ],
                dim=1,
            )
            w = torch.ones_like(z)
            for i, col in enumerate(cols):
                pe = pressure_at(col, np.array([0.0, z_low, Z_TOP]))
                share = float((pe[0] - pe[1]) / (pe[0] - pe[2]))
                w[i, :m_low] = share * n / m_low
                w[i, m_low:] = (1.0 - share) * n / (n - m_low)
        x = torch.as_tensor(lon, dtype=torch.float32, device=dev).repeat_interleave(n)
        return x, torch.full_like(x, 52.0), z.flatten(), w.flatten()

    kw = {} if turbulence else {"scheme": NoTurbulence()}
    with ensemble_release(position), step_path(static):
        t0 = time.perf_counter()
        meta = _run(
            cfg, reader=FrozenReader(block_window(cols)), convection_scheme=convection, **kw
        )
        wall = time.perf_counter() - t0
    assert meta["runtime"]["status"] == "completed", meta["runtime"]
    ends = pd.read_parquet(out_dir / "endpoint_particles.parquet")
    zcol = next(k for k in ends.columns if k.startswith("alt") or k == "z")
    z = ends[zcol].to_numpy()
    col = np.tile(np.repeat(np.arange(c), n), releases)
    k = np.searchsorted(np.asarray(EDGES[1:-1]), z, side="right")
    final = np.bincount(col * len(BINS) + k, minlength=c * len(BINS)).reshape(c, len(BINS))
    ds = xr.open_zarr(out_dir / "footprints.zarr")
    f = ds["footprint"].transpose("release", "time_ago", "longitude", "z_bin", "latitude")
    res = f.values.astype(np.float64).sum(axis=-1)
    res = res[:, : hours * bins_per_hour]  # the runtime adds a bin for the release window
    return {
        "n": n * releases,
        "final": final.astype(np.float64),
        "residence": res / res.sum(axis=-1, keepdims=True),
        "z": z.reshape(releases, c, n),
        "wall": wall,
        "runtime": meta["runtime"].get("convection"),
        "escaped": int((z > Z_TOP).sum()),
        "options": options or {},
    }


def residence_departure(residence: np.ndarray, ref: np.ndarray) -> dict:
    """Relative departure of the residence shares, pooled over columns and (``mean``) over
    hours, with the standard error over the independent releases."""

    per = residence.sum(axis=2) / ref.sum(axis=0) - 1.0  # [R, H, B]
    r = per.shape[0]
    by_hour, mean = per, per.mean(axis=1)
    return {
        "by_hour": by_hour.mean(axis=0).tolist(),
        "by_hour_se": (by_hour.std(axis=0, ddof=1) / math.sqrt(r)).tolist(),
        "mean": mean.mean(axis=0).tolist(),
        "mean_se": (mean.std(axis=0, ddof=1) / math.sqrt(r)).tolist(),
    }


def exact_columns(cols: Sequence[Column], scheme: EmanuelReducedConvection):
    """Per column: its transition matrix [Z, Z] (the scheme's direction) and the pressure
    its layers use (None with the option off). ``scheme`` must not keep state between
    calls (``DirectedConvection(reuse=False)``)."""

    n = len(cols)
    c = scheme.column_state(
        block_window(cols), t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32
    )
    idx = torch.as_tensor(BLOCK * n + block_centres(n), dtype=torch.long)  # middle row
    assert bool(c.fires[idx].all())
    prob = scheme.transition_matrices(c, idx).double().numpy()
    prob = prob / prob.sum(axis=2, keepdims=True)  # float32 rows; the particle path does this
    lp = c.layer_pressure_pa
    return prob, [None if lp is None else lp[i].double().numpy() for i in idx]


def operator_shares(
    cols: Sequence[Column], scheme: EmanuelReducedConvection, events: int
) -> np.ndarray:
    """[events, B]: the relative departure of the pooled bin shares that the exact operator
    (``analysis.column_test``: the scheme's matrix, host rule and placement applied to the
    true air mass, no sampling) gives for the same columns, scheme and direction."""

    ref = reference_shares(cols)
    tot = 0.0
    for col, r, p, lp in zip(cols, ref, *exact_columns(cols, scheme), strict=True):
        tot = tot + r * wm.column_test(
            col.height, p, lp, col.z_true, col.p_true, n_events=events, bins=BINS
        )
    return tot / ref.sum(axis=0)


# ---------------------------------------------------------------------------
# Design: sampling errors and power, from the exact operator (no particles)
# ---------------------------------------------------------------------------


def chi2_critical(alpha: float, dof: int) -> float:
    lo, hi = 0.0, 1000.0
    for _ in range(80):
        x = 0.5 * (lo + hi)
        lo, hi = (x, hi) if chi2_sf(x, dof) > alpha else (lo, x)
    return hi


def chi2_power(lam: float, crit: float, dof: int) -> float:
    """P(noncentral chi-square with noncentrality ``lam`` > ``crit``)."""

    if lam > 1000.0:  # far beyond any critical value used here
        return 1.0
    w, total = math.exp(-lam / 2.0), 0.0
    for j in range(int(lam) + 200):
        total += w * chi2_sf(crit, dof + 2 * j)
        w *= lam / 2.0 / (j + 1)
    return total


def design(
    cols: Sequence[Column],
    scheme: EmanuelReducedConvection,
    *,
    n: int,
    events: int,
    burn_in: int,
    every: int,
    bias: float,
    alpha: float,
) -> dict:
    """What ``run_events`` with these settings can resolve, from the exact operator.

    The covariance of a particle's record-mean occupancy follows from the transition of a
    particle between height sub-bins, started from the reference. A defect is modelled as
    a source: after every event the share of one bin is raised by ``bias`` times itself,
    at the expense of the rest of the column in proportion. Its departure accumulates
    until convection exchanges the bin's air. Returns each bin's sampling error (relative,
    one snapshot; the record mean; the first event's change), and for a source in each bin
    the accumulated departure and the power of the record-mean test at level ``alpha``."""

    nb = len(BINS)
    ref = reference_shares(cols)
    records = list(range(burn_in + every, events + 1, every))
    cov = np.zeros((nb, nb))
    cov1 = np.zeros((nb, nb))
    shift = np.zeros((nb, nb))  # [source bin, bin], in share
    shift0 = np.zeros(nb)
    for col, prob, lp in zip(cols, *exact_columns(cols, scheme), strict=True):
        edges = wm.sub_bin_edges(col.height, BINS)
        mass = wm.true_sub_bin_mass(edges, col.z_true, col.p_true)
        mass = mass / mass.sum()
        place = wm.placement_matrix(col.height, lp, edges)
        centre = 0.5 * (edges[:-1] + edges[1:])
        host = wm.host_of(centre, col.height)
        stay = np.diag(prob)
        move = prob - np.diag(stay)
        ind = np.stack([(centre >= a) & (centre < b) for a, b in BINS], axis=1).astype(float)

        def back(f, host=host, stay=stay, move=move, place=place):  # E[f after one event | s]
            return stay[host][:, None] * f + (move @ (place @ f))[host]

        def ahead(m, host=host, stay=stay, move=move, place=place):  # masses [S, K]
            cell = np.zeros((stay.size, m.shape[1]))
            np.add.at(cell, host, m)
            return m * stay[host][:, None] + place.T @ (move.T @ cell)

        p = mass @ ind
        lag = [ind]
        for _ in range((len(records) - 1) * every):
            lag.append(back(lag[-1]))
        r = len(records)
        for k in range(r):
            f = lag[k * every]
            ck = (mass[:, None] * ind).T @ f - np.outer(p, mass @ f)
            cov += n * (r - k) / r**2 * (ck if k == 0 else ck + ck.T)
        f1 = lag[1] if len(lag) > 1 else back(ind)
        # Var of (after - before): E[a a'] + E[b b'] - E[b a'] - E[a b'].
        cross = (mass[:, None] * ind).T @ f1
        cov1 += n * (2 * np.diag(p) - cross - cross.T)
        m = np.repeat(mass[:, None], nb + 1, axis=1)  # last: no source
        acc = np.zeros((nb, nb + 1))
        for k in range(1, events + 1):
            m = ahead(m)
            for s in range(nb):
                inside = ind[:, s] * m[:, s]
                other = m[:, s] - inside
                gain = bias * inside.sum()
                m[:, s] = inside * (1 + bias) + other * (1 - gain / other.sum())
            if k in records:
                acc += ind.T @ m / m.sum(axis=0) / r  # the matrix's rows are float32
        shift += (acc[:, :nb] - acc[:, nb:]).T
        shift0 += acc[:, nb] - p
    expect = n * ref.sum(axis=0)
    crit = chi2_critical(alpha, nb - 1)
    multinomial = n * sum(np.diag(q) - np.outer(q, q) for q in ref)

    def lam(d: np.ndarray) -> float:
        return quadratic(n * d, cov)[0]

    own = lam(shift0)
    return {
        "n_per_column": n,
        "columns": len(cols),
        "events": events,
        "burn_in": burn_in,
        "every": every,
        "bias_per_event": bias,
        "alpha": alpha,
        "expected_final": expect.tolist(),
        "se_final": (np.sqrt(np.diag(multinomial)) / expect).tolist(),
        "se_mean": (np.sqrt(np.diag(cov)) / expect).tolist(),
        "se_first": (np.sqrt(np.maximum(np.diag(cov1), 0.0)) / expect).tolist(),
        "accumulated": [float(n * shift[s, s] / expect[s]) for s in range(nb)],
        "power_by_source_bin": [chi2_power(lam(shift[s]), crit, nb - 1) for s in range(nb)],
        "scheme_departure": (n * shift0 / expect).tolist(),
        "scheme_noncentrality": own,
        "rejection_rate_of_the_scheme_itself": chi2_power(own, crit, nb - 1),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

JAN_STORE = "/projects/u6za/glide-data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
CACHES = (wm.A5_CACHE, "/scratch/u6za/chxmr.u6za/CONVFIX/metcache")
OUT = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/WMPART")
FIXTURE = REPO / "tests" / "data" / "wmpart_columns_jan2024.npz"


def cached_window(levels: int, when: str) -> HourlyMetTensors:
    for cache in CACHES:
        with contextlib.suppress(FileNotFoundError):
            return torch.load(wm.window_path(cache, levels, when), weights_only=False)
    raise FileNotFoundError(f"no L{levels} window at {when} in {CACHES}")


def cmd_columns(args) -> int:
    """Real firing columns with their true pressure profiles, on 40 and 240 levels: with
    ``--fixture`` the eight of ``tests/data/convfix_columns_jan2024.npz``, else ``--n`` per
    window drawn at random (seed 0) from those of the receptor box that fire on both grids."""

    import xarray as xr

    torch.set_grad_enabled(False)
    ds = xr.open_zarr(JAN_STORE)
    groups: dict[str, list[Column]] = {}
    picked = {}
    for when in args.when.split(","):
        windows = {g: cached_window(g, when) for g in (40, 240)}
        if args.fixture:
            idx = np.load(REPO / "tests/data/convfix_columns_jan2024.npz")["column_index"]
        else:
            ok = wm.box_mask(windows[40])
            for w in windows.values():
                s = EmanuelReducedConvection().column_state(
                    w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32
                )
                ok = ok & s.fires.numpy()
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(np.flatnonzero(ok), args.n, replace=False))
        picked[f"index_{when}"] = idx
        for g, w in windows.items():
            groups[f"L{g}" if args.fixture else f"L{g}_{when[:8]}"] = window_columns(w, idx, ds)
    save_columns(args.out, groups, window=args.when, store=Path(JAN_STORE).name, **picked)
    for g, cols in groups.items():
        r = reference_shares(cols)
        print(g, len(cols), "columns; mean reference shares (%)", np.round(100 * r.mean(0), 4))
    return 0


SERIES = (1, 2, 5, 10, 20, 50, 100, 200, 400)
ARMS = {"default": {}, "option": {"mass_consistent_layers": True}}
REAL = OUT / "columns.npz"


def case_columns(case: str, levels: int) -> tuple[list[Column], object]:
    """``shallow`` or ``deep`` (synthetic, prescribed cloud), ``jan17`` or ``jan19`` (24
    real columns, their own diagnosed clouds): the columns and the cloud."""

    if case in CLOUDS:
        return [synthetic_column(levels)], CLOUDS[case]
    return load_columns(REAL, f"L{levels}_202401{case[3:]}"), None


def finest_cells(raw: dict, cols: Sequence[Column]) -> dict:
    """Relative departure and error of the share in the lowest and the highest host cell
    (level 0's, [0, z1 / 2], and the top level's) after the last event."""

    out = {}
    for name in ("ground cell", "top cell"):
        count = expect = var = 0.0
        for z, col in zip(raw["heights"], cols, strict=True):
            h = col.height
            mid = 0.5 * (h[0] + h[1]) if name == "ground cell" else 0.5 * (h[-2] + h[-1])
            pe = pressure_at(col, np.array([0.0, mid, Z_TOP]))
            share = (pe[0] - pe[1]) / (pe[0] - pe[2])
            low = int((z.double() < mid).sum())
            if name == "top cell":
                share, low = 1.0 - share, z.numel() - low
            count, expect = count + low, expect + z.numel() * share
            var += z.numel() * share * (1.0 - share)
        out[name] = [count / expect - 1.0, math.sqrt(var) / expect]
    return out


def cmd_events(args) -> int:
    """Particles through ``maybe_convect``: the first event (``--first`` repetitions of one
    event) and ``--events`` events (``--reps`` repetitions), for every case, grid, arm and
    direction, with the exact operator's prediction. One JSON record."""

    sys.path.insert(0, str(HERE.parent / "convergence"))
    import common

    torch.set_grad_enabled(False)
    rec = {"bins": BIN_NAMES, "runs": {}, "args": {k: str(v) for k, v in vars(args).items()}}
    seed = args.seed
    for levels in (int(x) for x in args.levels.split(",")):
        for case in args.cases.split(","):
            cols, cloud = case_columns(case, levels)
            ref = reference_shares(cols)
            n = args.n // len(cols)
            for arm in args.arms.split(","):
                for direction in ("backward", "forward"):
                    kw = {"backward": direction == "backward", "cloud": cloud, **ARMS[arm]}
                    op = operator_shares(cols, DirectedConvection(reuse=False, **kw), args.events)
                    t0 = time.perf_counter()
                    scheme = DirectedConvection(**kw)
                    ones = []
                    for _ in range(args.first):
                        seed += 1
                        ones.append(
                            run_events(cols, scheme, n=n, events=1, seed=seed, device=args.device)
                        )
                    many, cells = [], []
                    for _ in range(args.reps):
                        seed += 1
                        many.append(
                            run_events(
                                cols,
                                scheme,
                                n=n,
                                events=args.events,
                                burn_in=40,
                                every=4,
                                seed=seed,
                                device=args.device,
                                series=[k for k in SERIES if k <= args.events],
                                keep_heights=True,
                            )
                        )
                        cells.append(finest_cells(many[-1], cols))
                        del many[-1]["heights"]
                    r = summarise(pool(many), ref, op)
                    r["first"] = summarise(pool(ones), ref, op)["first"]
                    r["cells"] = {
                        k: [
                            float(np.mean([c[k][0] for c in cells])),
                            cells[0][k][1] / math.sqrt(len(cells)),
                        ]
                        for k in cells[0]
                    }
                    r["at_ground"] = sum(m["at_ground"] for m in many)
                    r["particles"] = n * len(cols) * args.reps
                    r["seconds"] = time.perf_counter() - t0
                    key = f"L{levels}/{case}/{arm}/{direction}"
                    rec["runs"][key] = r
                    f, m = r["first"], r["mean"]
                    print(
                        f"{key}: first 10-40 m {100 * f['rel'][1]:+.3f} +- {100 * f['se'][1]:.3f}% "
                        f"(operator {100 * f['operator'][1]:+.3f}), p {f['p']:.2g}, p_op "
                        f"{f['p_operator']:.2g}; mean {100 * m['rel'][1]:+.3f} +- "
                        f"{100 * m['se'][1]:.3f}% ({100 * m['operator'][1]:+.3f}), p {m['p']:.2g}, "
                        f"p_op {m['p_operator']:.2g}; final p {r['final']['p']:.2g}, p_op "
                        f"{r['final']['p_operator']:.2g}; {r['seconds']:.1f} s",
                        flush=True,
                    )
    rec["provenance"] = common.provenance(
        rec["args"], seeds={"first": args.seed + 1, "last": seed}, device=args.device, settings={}
    )
    common.write_record(args.out, rec)
    return 0


ADOPTED = {
    "turbulence.drift_displacement": "half",
    "simulation.rng_streams": "independent",
    "turbulence.meander.enabled": True,
    "turbulence.meander.stationary_start": True,
}
CONV = "convection.emanuel.mass_consistent_layers"
MODEL_ARMS = {
    "none": {"convection.scheme": "none"},
    "default": {},
    "option": {CONV: True},
    "adopted": {CONV: True, **ADOPTED},
    "adopted-none": {"convection.scheme": "none", **ADOPTED},
}


def cmd_model(args) -> int:
    """The model's own cursor loop on frozen columns (``run_model``): every arm on every
    path, in one direction, with turbulence off or on. One JSON record."""

    sys.path.insert(0, str(HERE.parent / "convergence"))
    import shutil

    import common

    torch.set_grad_enabled(False)
    rec = {"bins": BIN_NAMES, "runs": {}, "args": {k: str(v) for k, v in vars(args).items()}}
    low = (2000.0, 0.6) if args.turbulence else None
    for levels in (int(x) for x in args.levels.split(",")):
        for case in args.cases.split(","):
            cols, cloud = case_columns(case, levels)
            ref = reference_shares(cols)
            for arm in args.arms.split(","):
                for path in args.paths.split(","):
                    options = dict(MODEL_ARMS[arm])
                    scheme = None
                    if options.get("convection.scheme") != "none" and (cloud or args.forward):
                        kw = {
                            "backward": not args.forward,
                            "cloud": cloud,
                            "mass_consistent_layers": bool(options.get(CONV, False)),
                        }
                        scheme = DirectedConvection(**kw)
                    work = args.work / f"L{levels}_{case}_{arm}_{path}_{args.seed}"
                    r = run_model(
                        cols,
                        work,
                        n=args.n // len(cols),
                        releases=args.releases,
                        hours=args.hours,
                        turbulence=args.turbulence,
                        dt=args.dt,
                        seed=args.seed,
                        device=args.device,
                        static=None if path == "auto" else path == "static",
                        options=options,
                        convection=scheme,
                        bins_per_hour=args.bins_per_hour,
                        low=low,
                    )
                    shutil.rmtree(work)
                    entry = {k: r[k] for k in ("wall", "runtime", "escaped", "options")}
                    entry["residence"] = residence_departure(r["residence"], ref)
                    per = r["residence"].sum(axis=2) / ref.sum(axis=0) - 1.0
                    entry["residence_by_release"] = per.tolist()  # [R, time, B]
                    if low is None:
                        op = None
                        if arm != "none":
                            fresh = DirectedConvection(
                                reuse=False,
                                backward=not args.forward,
                                cloud=cloud,
                                mass_consistent_layers=CONV in options,
                            )
                            op = operator_shares(cols, fresh, args.hours)
                        entry["endpoint"] = summarise({**r, "events": args.hours}, ref, op)["final"]
                    key = f"L{levels}/{case}/{arm}/{path}"
                    rec["runs"][key] = entry
                    m = entry["residence"]
                    line = ", ".join(
                        f"{100 * a:+.2f}+-{100 * b:.2f}"
                        for a, b in zip(m["mean"], m["mean_se"], strict=True)
                    )
                    end = entry.get("endpoint", {})
                    print(
                        f"{key}: residence departure (%) {line}; endpoint p {end.get('p')}, "
                        f"p_op {end.get('p_operator')}; {r['wall']:.0f} s",
                        flush=True,
                    )
                    rec["provenance"] = common.provenance(
                        rec["args"], seeds={"seed": args.seed}, device=args.device, settings={}
                    )
                    common.write_record(args.out, rec)
    return 0


# ---------------------------------------------------------------------------
# Real meteorology: a domain-filling ensemble
# ---------------------------------------------------------------------------

DOMAIN = {"lon_bounds": (-60.0, 30.0), "lat_bounds": (30.0, 75.0)}  # the cached windows' box
CELL = 3.0  # degrees, the output cells
INNER = {"lon": (-51.0, 0.0), "lat": (39.0, 66.0)}  # output cells evaluated
OFTEN = 0.5  # share of an output cell's columns that fire, averaged over the run


class CachedReader(MetReader):
    """The cached 40-level (or other) windows of 15-17 January 2024, read only, every one
    asked for kept as ``seen`` statistics: the air mass of each output cell and height bin
    at mid-hour, and the share of its columns that fire."""

    met_interval_seconds = 3600

    def __init__(self, levels: int, times: Sequence[datetime]) -> None:
        self.levels = levels
        self.times = sorted(times)
        self.channel_names = self.window(self.times[-1]).channel_names

    def window(self, start: datetime) -> HourlyMetTensors:
        return cached_window(self.levels, f"{start:%Y%m%dT%H%M}")

    def get_time_coverage(self) -> tuple[datetime, datetime]:
        return self.times[0], self.times[-1] + timedelta(hours=1)

    def fetch_hourly_window(self, request: BoundingBoxRequest) -> HourlyMetTensors:
        w = self.window(request.time.start)
        assert w.metadata.time_end == request.time.end, (w.metadata, request)
        for ax, want in (("lon", DOMAIN["lon_bounds"]), ("lat", DOMAIN["lat_bounds"])):
            got = getattr(w.metadata, ax)
            assert (float(np.min(got)), float(np.max(got))) == want, (ax, got[0], got[-1])
        return w


def log_pressure_at(height: torch.Tensor, lnp: torch.Tensor, z: float) -> torch.Tensor:
    """ln p at height ``z`` in every column ([Z, Y, X] level heights and ln p, surface
    first), linear in height between the levels."""

    k = (height <= z).sum(dim=0).clamp(1, height.shape[0] - 1).unsqueeze(0)
    h0, h1 = height.gather(0, k - 1)[0], height.gather(0, k)[0]
    l0, l1 = lnp.gather(0, k - 1)[0], lnp.gather(0, k)[0]
    return l0 + (l1 - l0) * (z - h0) / (h1 - h0)


def surface_first(w: HourlyMetTensors, end: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Level heights and ln p (Pa) [Z, Y, X] of the window at time weight ``end``, with the
    surface pressure as a level at 0 m in place of anything at or below the ground."""

    h = w.height_agl_m.double()
    p = 100.0 * ((1.0 - end) * w.pressure_hpa[0].double() + end * w.pressure_hpa[1].double())
    if float(h[0].mean()) > float(h[-1].mean()):
        h, p = h.flip(0), p.flip(0)
    sp = [v[0].double() for v in w.channel("sp")]
    sp = (1.0 - end) * sp[0] + end * sp[1]
    if float(h[0].max()) <= 0.0:
        h, p = h[1:], p[1:]
    return torch.cat([torch.zeros_like(h[:1]), h]), torch.cat([sp.unsqueeze(0), p]).log()


def column_weights(w: HourlyMetTensors) -> np.ndarray:
    """[Y, X] area of each grid column (trapezoid weights in lon and lat, cos lat)."""

    lon, lat = np.asarray(w.metadata.lon), np.asarray(w.metadata.lat)
    wx, wy = np.ones(lon.size), np.cos(np.radians(lat))
    wx[[0, -1]] *= 0.5
    wy[[0, -1]] *= 0.5
    return wy[:, None] * wx


def to_cells(w: HourlyMetTensors, field: np.ndarray) -> np.ndarray:
    """Sums [cell x, cell y] of a [Y, X] field; a column on a cell edge is shared."""

    def share(axis: np.ndarray, lo: float, hi: float) -> np.ndarray:
        edges = np.arange(lo, hi + 1e-9, CELL)
        d = float(abs(axis[1] - axis[0])) / 2
        over = np.minimum(axis[:, None] + d, edges[1:]) - np.maximum(axis[:, None] - d, edges[:-1])
        over = np.clip(over, 0.0, None)
        return over / over.sum(axis=1, keepdims=True)

    sx = share(np.asarray(w.metadata.lon), *DOMAIN["lon_bounds"])
    sy = share(np.asarray(w.metadata.lat), *DOMAIN["lat_bounds"])
    return np.einsum("yx,xi,yj->ij", field, sx, sy)


def cell_air_mass(w: HourlyMetTensors, end: float) -> np.ndarray:
    """[cell x, cell y, B]: air mass (Pa times relative area) per output cell and bin."""

    h, lnp = surface_first(w, end)
    p = [log_pressure_at(h, lnp, z).exp().numpy() for z in EDGES]
    area = column_weights(w)
    return np.stack([to_cells(w, area * (a - b)) for a, b in zip(p, p[1:], strict=False)], axis=-1)


def domain_position(w: HourlyMetTensors, seed: int, low: tuple[float, float], device: str):
    """``ensemble_release``'s position function: particles in proportion to the air mass
    over the whole box and 0-15 km at the window's END, a share ``low[1]`` of them below
    ``low[0]`` metres (weights keep the ensemble proportional to air mass)."""

    h, lnp = (v.to(device) for v in surface_first(w, 1.0))
    area = torch.as_tensor(column_weights(w), device=device)
    pe = [log_pressure_at(h, lnp, z).exp() for z in (0.0, low[0], Z_TOP)]
    n_z, n_y, n_x = h.shape
    hc, lc = h.reshape(n_z, -1).T.contiguous(), (-lnp).reshape(n_z, -1).T.contiguous()
    lon = torch.as_tensor(np.asarray(w.metadata.lon), dtype=torch.float64, device=device)
    lat = torch.as_tensor(np.asarray(w.metadata.lat), dtype=torch.float64, device=device)
    step = float(abs(lon[1] - lon[0]))
    total = float((area * (pe[0] - pe[2])).sum())

    def part(m: int, bot: torch.Tensor, top: torch.Tensor, g: torch.Generator):
        mass = (area * (bot - top)).flatten()
        cdf = mass.cumsum(0)
        u = torch.rand(m, generator=g, device=device, dtype=torch.float64)
        c = torch.searchsorted(cdf, u * cdf[-1]).clamp(max=mass.numel() - 1)
        jit = (torch.rand(2, m, generator=g, device=device, dtype=torch.float64) - 0.5) * step
        x = (lon[c % n_x] + jit[0]).clamp(lon.min(), lon.max())
        y = (lat[c // n_x] + jit[1]).clamp(lat.min(), lat.max())
        b, t = bot.flatten()[c], top.flatten()[c]
        v = torch.rand(m, generator=g, device=device, dtype=torch.float64)
        q = -(b - v * (b - t)).log()  # -ln p rises with height
        k = torch.searchsorted(lc[c], q.unsqueeze(1)).clamp(1, n_z - 1)
        q0, q1 = lc[c].gather(1, k - 1)[:, 0], lc[c].gather(1, k)[:, 0]
        z0, z1 = hc[c].gather(1, k - 1)[:, 0], hc[c].gather(1, k)[:, 0]
        z = z0 + (z1 - z0) * (q - q0) / (q1 - q0)
        return x, y, z.clamp(0.0, Z_TOP), float(cdf[-1]) / total

    def position(k: int, n: int, dev):
        g = torch.Generator(device=device).manual_seed(seed * 100_003 + k)
        m_low = round(low[1] * n)
        lower = part(m_low, pe[0], pe[1], g)
        upper = part(n - m_low, pe[1], pe[2], g)
        w_ = torch.cat(
            [
                torch.full((m_low,), lower[3] * n / m_low, device=device),
                torch.full((n - m_low,), upper[3] * n / (n - m_low), device=device),
            ]
        )
        xyz = [torch.cat([a, b]).float() for a, b in zip(lower[:3], upper[:3], strict=True)]
        return tuple(v.to(dev) for v in (*xyz, w_.float()))

    return position, total


def cmd_domain(args) -> int:
    """Real meteorology, advection and turbulence on: an ensemble that fills the cached box
    (60 W-30 E, 30-75 N, 0-15 km) in proportion to air mass at 13 UTC on 17 January 2024,
    followed back ``--hours``, its footprint per 3-degree cell, height bin and hour divided
    by the air mass there. One record per arm; read them with ``domain-table``."""

    sys.path.insert(0, str(HERE.parent / "convergence"))
    import shutil

    import common
    import xarray as xr

    from lpdm.config import RunConfig
    from lpdm.main import _run

    torch.set_grad_enabled(False)
    end = datetime(2024, 1, 17, 13, tzinfo=UTC)
    hours = [end - timedelta(hours=k + 1) for k in range(args.hours)]
    reader = CachedReader(args.levels, [end, *hours])  # the release window ends after 13 UTC
    mass, fire = [], []
    scheme = EmanuelReducedConvection(mass_consistent_layers=True)
    for t in hours:  # hour k back: the window that ends k hours before the start
        w = reader.window(t)
        mass.append(cell_air_mass(w, 0.5))
        c = scheme.column_state(w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
        area = column_weights(w)
        f = c.fires.reshape(area.shape).double().numpy()
        fire.append(to_cells(w, area * f) / to_cells(w, area))
    mass, fire = np.stack(mass), np.stack(fire)  # [H, X, Y, B], [H, X, Y]
    n_x, n_y = mass.shape[1:3]
    first = reader.window(hours[0])
    for arm in args.arms.split(","):
        out = args.work / f"domain_{arm}_{args.seed}"
        start = f"{end:%Y-%m-%dT%H:%M:%SZ}"
        cfg = {
            "io": {"zarr_store": "cached://windows", "output_uri": str(out)},
            "simulation": {"start_time": start, "length_seconds": args.hours * 3600,
                           "dt_seconds": args.dt, "device": args.device},
            "release": {
                "kind": "samples",
                "samples": [
                    {"name": f"e{k:03d}", "lon": -15.0, "lat": 52.0, "start_time": start,
                     "duration_seconds": args.dt, "alt_min_agl_m": 10.0, "alt_max_agl_m": 10.0}
                    for k in range(args.releases)
                ],
                "n_particles_per_release": args.n,
                "seed": args.seed,
            },
            "batch": {"max_releases_per_batch": args.releases},
            "turbulence": {"scheme": "hanna_1982"},
            "convection": {"scheme": "emanuel_reduced"},
            "output_grid": {**DOMAIN, "n_x": n_x, "n_y": n_y, "z_edges_m": EDGES,
                            "n_time_bins": args.hours, "time_bin_seconds": 3600,
                            "density_weighting": "none"},
            "met_domain": {**DOMAIN, "alt_max_m": Z_TOP, "vertical_levels": args.levels},
            "memory": {"log_every_steps": 0, "gc_every_steps": 50},
        }  # fmt: skip
        cfg = RunConfig.model_validate(set_options(cfg, MODEL_ARMS[arm]))
        position, total = domain_position(first, args.seed, (2000.0, 0.6), args.device)
        with ensemble_release(position):
            t0 = time.perf_counter()
            meta = _run(cfg, reader=reader)
            wall = time.perf_counter() - t0
        assert meta["runtime"]["status"] == "completed", meta["runtime"]
        f = xr.open_zarr(out / "footprints.zarr")["footprint"]
        f = f.transpose("release", "time_ago", "longitude", "latitude", "z_bin")
        res = f.values.astype(np.float64)[:, : args.hours]
        shutil.rmtree(out)
        # Under the criterion: 3600 s times the cell's share of the ensemble's air mass.
        rel = args.out.with_name(f"{args.out.stem}_{arm}")
        np.savez_compressed(
            rel.with_suffix(".npz"), residence=res, mass=mass, fire=fire, total=total, wall=wall
        )
        common.write_record(
            rel.with_suffix(".json"),
            {
                "arm": arm,
                "wall": wall,
                "convection": meta["runtime"].get("convection"),
                "provenance": common.provenance(
                    {k: str(v) for k, v in vars(args).items()},
                    seeds={"seed": args.seed},
                    device=args.device,
                    settings={},
                ),
            },
        )
        r = res[:, 0].sum(axis=(0, 1, 2)) / args.releases / 3600.0
        q = mass[0].sum(axis=(0, 1)) / total
        print(f"{arm}: {wall:.0f} s; hour 1, whole box, over air mass: {np.round(r / q, 4)}")
    return 0


def cmd_domain_table(args) -> int:
    """Residence over air mass (departure from 1, %) by bin and period, for each arm, and
    each arm minus the no-convection control (same seed, release by release): all inner
    cells, and those where convection fires often. Several records (seeds) are combined
    with inverse-variance weights; ``chi2`` is their scatter against those errors, for
    (seeds - 1) degrees of freedom. Then the control by longitude at the last hour."""

    data = {
        (stem, a): dict(np.load(f"{stem}_{a}.npz"))
        for stem in args.stems
        for a in args.arms.split(",")
        if Path(f"{stem}_{a}.npz").exists()
    }
    any_ = data[args.stems[0], "none"]
    n_h, n_x, n_y = any_["fire"].shape
    lon = DOMAIN["lon_bounds"][0] + CELL * (np.arange(n_x) + 0.5)
    lat = DOMAIN["lat_bounds"][0] + CELL * (np.arange(n_y) + 0.5)
    in_lat = (lat > INNER["lat"][0]) & (lat < INNER["lat"][1])
    inner = ((lon > INNER["lon"][0]) & (lon < INNER["lon"][1]))[:, None] & in_lat
    often = inner & (any_["fire"].mean(axis=0) >= OFTEN)

    def departure(d, cells: np.ndarray, hrs: slice) -> np.ndarray:  # [R, B], %
        r = (d["residence"][:, hrs] * cells[None, None, :, :, None]).sum(axis=(1, 2, 3))
        m = (d["mass"][hrs] * cells[None, :, :, None]).sum(axis=(0, 1, 2))
        return 100.0 * (r / 3600.0 / m * d["total"] - 1.0)

    def line(label: str, per_seed: list[np.ndarray]) -> None:
        m = np.array([v.mean(axis=0) for v in per_seed])
        w = np.array([v.shape[0] / v.var(axis=0, ddof=1) for v in per_seed])
        mean = (w * m).sum(axis=0) / w.sum(axis=0)
        txt = ", ".join(
            f"{a:+.2f}+-{b**-0.5:.2f}" for a, b in zip(mean, w.sum(axis=0), strict=True)
        )
        chi2 = ((m - mean) ** 2 * w).sum(axis=0)
        tail = f"; chi2 {np.round(chi2, 1)}" if len(per_seed) > 1 else ""
        print(f"    {label:15} {len(per_seed)} seed(s) {txt}{tail}")

    print(f"bins: {BIN_NAMES}; inner cells {inner.sum()}, firing often {often.sum()}")
    for name, cells in (("inner", inner), ("often", often)):
        if not cells.any():
            continue
        print(f"{name}: columns firing {100 * any_['fire'][:, cells].mean():.1f}%")
        for hrs in (slice(0, 1), slice(1, 6), slice(6, 12), slice(12, 24), slice(24, n_h)):
            if hrs.start >= n_h:
                continue
            print(f"  hours {hrs.start + 1}-{min(hrs.stop, n_h)}")
            dep = {k: departure(d, cells, hrs) for k, d in data.items()}
            for a in args.arms.split(","):
                line(a, [v for (_, b), v in dep.items() if a == b])
            for a in args.arms.split(","):
                if a != "none":
                    line(f"{a} - none", [v - dep[s, "none"] for (s, b), v in dep.items() if a == b])
    print("no convection by longitude, inner latitudes, last hour (%), mean of the seeds:")
    print(f"    {'lon':>10} " + " ".join(f"{x:6.1f}" for x in lon))
    for b in (1, 5):
        rows = []
        for stem in args.stems:
            d = data[stem, "none"]
            r = d["residence"][:, -1][:, :, in_lat, b].mean(axis=0).sum(axis=1) / 3600.0
            rows.append(100.0 * (r / d["mass"][-1][:, in_lat, b].sum(axis=1) * d["total"] - 1.0))
        print(f"    {BIN_NAMES[b]:>10} " + " ".join(f"{x:6.1f}" for x in np.mean(rows, axis=0)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("columns", help=cmd_columns.__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--when", default="20240117T1200,20240119T1200")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--fixture", action="store_true")
    p.set_defaults(func=cmd_columns)
    p = sub.add_parser("events", help=cmd_events.__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--levels", default="40,240")
    p.add_argument("--cases", default="shallow,deep,jan17,jan19")
    p.add_argument("--arms", default="default,option")
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=480_000, help="particles per repetition")
    p.add_argument("--events", type=int, default=200)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--first", type=int, default=4)
    p.add_argument("--seed", type=int, default=1000)
    p.set_defaults(func=cmd_events)
    p = sub.add_parser("model", help=cmd_model.__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("/scratch/u6za/chxmr.u6za/WMPART/runs"))
    p.add_argument("--levels", default="40")
    p.add_argument("--cases", default="jan17")
    p.add_argument("--arms", default="default,option")
    p.add_argument("--paths", default="auto", help="auto, dynamic and/or static")
    p.add_argument("--forward", action="store_true")
    p.add_argument("--turbulence", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=60_000, help="particles per release")
    p.add_argument("--releases", type=int, default=16)
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--dt", type=int, default=1200)
    p.add_argument("--bins-per-hour", type=int, default=1)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_model)
    p = sub.add_parser("domain", help=cmd_domain.__doc__)
    p.add_argument("out", type=Path, help="OUT.json: one OUT_ARM.npz and .json per arm")
    p.add_argument("--work", type=Path, default=Path("/scratch/u6za/chxmr.u6za/WMPART/runs"))
    p.add_argument("--levels", type=int, default=40)
    p.add_argument("--arms", default="none,default,option")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n", type=int, default=62_500, help="particles per release")
    p.add_argument("--releases", type=int, default=16)
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--dt", type=int, default=60)
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(func=cmd_domain)
    p = sub.add_parser("domain-table", help=cmd_domain_table.__doc__)
    p.add_argument("stems", nargs="+", help="each record's path without _ARM.npz (one per seed)")
    p.add_argument("--arms", default="none,default,option")
    p.set_defaults(func=cmd_domain_table)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
