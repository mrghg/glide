"""The option ``convection.emanuel.mass_consistent_layers`` (task CONVFIX).

With the option off (the default) the convective layer masses are centred
half-brackets of the per-column pressure, which the reader holds constant below
ERA5's lowest model level, and a mover lands between levels dest-1 and dest. A
well-mixed ensemble is then not kept well mixed. With the option on the layers
are the host cells, their masses the cells' true air masses (the levels below
the lowest model level rebuilt from the surface pressure), and movers land
uniformly in air mass in their cell.

The well-mixed tests are exact (no Monte-Carlo noise): `wellmixed.column_test`
moves the true air-mass distribution through the scheme's own transition
matrices, its host rule and its placement (see that module). They assert the
corrected behaviour for the option on only; the numbers with the option off are
printed (``pytest -s``) and recorded in docs/validation/grid-sensitivity.md.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from lpdm.config import EmanuelConvectionConfig
from lpdm.convection.emanuel import (
    GRAVITY_M_S2,
    R_DRY_AIR_J_KG_K,
    EmanuelReducedConvection,
    _cell_masses_per_area,
    _layer_masses_per_area,
    surface_consistent_pressure,
)
from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata
from lpdm.vertical_grid import apply_agl_regrid, compute_agl_regrid_weights, stretched_agl_levels

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "grid_sensitivity")
)
import analysis as wm  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "convfix_columns_jan2024.npz"
TOL_PER_EVENT = 0.002  # stated before the runs (dev/agent/progress/CONVFIX.md, E1)
N_EVENTS = 5


# ---------------------------------------------------------------------------
# A synthetic column the way the reader builds it
# ---------------------------------------------------------------------------


def _truth(z: np.ndarray, sp: float = 101300.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T, q and the hydrostatic pressure on a fine ascending height grid z (from 0)."""

    t = np.maximum(290.0 - 0.0065 * z, 216.0)
    q = 0.009 * np.exp(-z / 2000.0)
    tv = t * (1.0 + 0.6077 * q)
    dlnp = -GRAVITY_M_S2 / (R_DRY_AIR_J_KG_K * 0.5 * (tv[1:] + tv[:-1])) * np.diff(z)
    p = sp * np.exp(np.concatenate([[0.0], np.cumsum(dlnp)]))
    return t, q, p


def _reader_like_column(n_levels: int, z1_ml: float = 10.0) -> dict[str, np.ndarray]:
    """One column regridded as `ArcoEra5ZarrReader` regrids model levels: linear in
    height between model levels, constant below the lowest (at ``z1_ml``)."""

    z_fine = np.arange(0.0, 17000.0, 0.5)
    t_f, q_f, p_f = _truth(z_fine)
    # ERA5-like model levels: 10 m, spacing growing by 12% per level up to 300 m.
    z_ml = [z1_ml]
    dz = 20.0
    while z_ml[-1] < 16500.0:
        z_ml.append(z_ml[-1] + dz)
        dz = min(dz * 1.12, 300.0)
    z_ml = np.asarray(z_ml)
    fields = np.stack([np.interp(z_ml, z_fine, f) for f in (t_f, q_f, p_f)])  # [3, Zp]
    agl = stretched_agl_levels(n_levels, 15000.0)
    w = compute_agl_regrid_weights(z_ml.reshape(-1, 1, 1), agl)
    reg = apply_agl_regrid(fields.reshape(1, 3, -1, 1, 1)[0], w)[:, :, 0, 0]
    return {
        "height": agl,
        "t": reg[0],
        "q": reg[1],
        "p": reg[2],
        "sp": np.array(p_f[0]),
        "z_fine": z_fine,
        "p_fine": p_f,
    }


def _window(cols: list[dict[str, np.ndarray]]) -> HourlyMetTensors:
    """A met window with one row of columns [Z, 1, C] and per-column pressure."""

    n_lev = cols[0]["height"].size
    n_col = len(cols)
    shape = (n_lev, 1, n_col)

    def field(key: str) -> torch.Tensor:
        return torch.as_tensor(np.stack([c[key] for c in cols], axis=1), dtype=torch.float32).view(
            shape
        )

    sp = torch.as_tensor(np.array([float(c["sp"]) for c in cols]), dtype=torch.float32)
    chans = {
        "u": torch.zeros(shape),
        "v": torch.zeros(shape),
        "w": torch.zeros(shape),
        "blh": torch.full(shape, 800.0),
        "sp": sp.view(1, 1, n_col).expand(shape).contiguous(),
        "t": field("t"),
        "q": field("q"),
    }
    names = tuple(chans)
    stack = torch.stack([chans[n] for n in names])
    p_hpa = field("p") / 100.0
    t0 = datetime(2024, 1, 17, 12, tzinfo=UTC)
    meta = MetFieldMetadata(
        lon=np.linspace(-1.0, 1.0, n_col),
        lat=np.array([52.0]),
        level=cols[0]["height"],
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
        height_agl_m=field("height"),
        pressure_hpa=(p_hpa, p_hpa),
    )


def _cols_with_cloud(scheme, window, lcl: int, lnb: int, m_b: float):
    """``column_state`` of the window, with the cloud prescribed in every column."""

    c = scheme.column_state(window, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
    n = c.fires.numel()
    return c._replace(
        i_lcl=torch.full((n,), lcl, dtype=torch.long),
        i_lnb=torch.full((n,), lnb, dtype=torch.long),
        m_b=torch.full((n,), m_b, dtype=torch.float64),
        fires=torch.ones(n, dtype=torch.bool),
    )


def _heights_at(height: np.ndarray, z: float) -> int:
    return int(np.searchsorted(height, z))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_option_is_off_by_default_validated_and_passed_to_the_scheme() -> None:
    from lpdm.main import _convection_scheme_kwargs

    assert EmanuelConvectionConfig().mass_consistent_layers is False
    assert EmanuelReducedConvection().mass_consistent_layers is False
    with pytest.raises(ValueError):
        EmanuelConvectionConfig(mass_consistent_layers="yes")
    with pytest.raises(ValueError):
        EmanuelReducedConvection(mass_consistent_layers=1)

    class _Cfg:
        convection = type(
            "C",
            (),
            {
                "scheme": "emanuel_reduced",
                "emanuel": EmanuelConvectionConfig(mass_consistent_layers=True),
            },
        )()

    kwargs = _convection_scheme_kwargs(_Cfg())
    assert kwargs["mass_consistent_layers"] is True
    scheme = EmanuelReducedConvection(**kwargs)
    assert scheme.run_diagnostics()["mass_consistent_layers"] is True


# ---------------------------------------------------------------------------
# The pressure below the lowest model level, and the cell masses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("z1_ml", [10.0, 23.0])
def test_surface_consistent_pressure_rebuilds_the_levels_below_the_lowest_model_level(
    z1_ml: float,
) -> None:
    col = _reader_like_column(40, z1_ml)
    h, p = col["height"], col["p"]
    p_true = np.interp(h, col["z_fine"], col["p_fine"])
    below = h < z1_ml
    assert below.sum() >= (1 if z1_ml <= 10.0 else 2)
    # The reader's field is the lowest model level's pressure there.
    assert np.ptp(p[below]) == pytest.approx(0.0, abs=0.05)
    out = surface_consistent_pressure(
        torch.as_tensor(p).unsqueeze(0),
        torch.as_tensor(h).unsqueeze(0),
        torch.as_tensor(col["t"]).unsqueeze(0),
        torch.as_tensor(col["q"]).unsqueeze(0),
        torch.as_tensor(col["sp"]).reshape(1),
    )[0].numpy()
    assert out[0] == pytest.approx(float(col["sp"]), abs=1e-6)
    np.testing.assert_allclose(out[below], p_true[below], rtol=0, atol=0.5)  # Pa
    np.testing.assert_array_equal(out[~below], p[~below])  # unchanged above


@pytest.mark.parametrize("n_levels", [40, 240])
def test_cell_masses_are_the_true_air_masses_of_the_host_cells(n_levels: int) -> None:
    """The cells below 50 m (the lowest model level and the one above it) to 0.2%.
    Above, the reader's pressure is linear in height between model levels (not in
    ln p), which on a grid finer than the model levels moves cell masses by up to
    about 1% either way, alternating, against the hydrostatic truth: a property of
    the reader's field that the option does not change, and that cancels in height
    bins (the well-mixed tests below). Checked to 1.5% there."""

    col = _reader_like_column(n_levels)
    h = col["height"]
    bounds = np.concatenate([[h[0]], 0.5 * (h[:-1] + h[1:]), [h[-1]]])
    pb = np.interp(bounds, col["z_fine"], col["p_fine"])
    true = (pb[:-1] - pb[1:]) / GRAVITY_M_S2
    p = torch.as_tensor(col["p"]).unsqueeze(0)
    pc = surface_consistent_pressure(
        p,
        torch.as_tensor(h).unsqueeze(0),
        torch.as_tensor(col["t"]).unsqueeze(0),
        torch.as_tensor(col["q"]).unsqueeze(0),
        torch.as_tensor(col["sp"]).reshape(1),
    )
    on = _cell_masses_per_area(pc)[0].numpy()
    off = _layer_masses_per_area(p)[0].numpy()
    print(
        f"\n{n_levels} levels, cell mass / true - 1: option off: level 0 {off[0] / true[0] - 1:+.1%}, "
        f"level 1 {off[1] / true[1] - 1:+.1%}; option on: max {np.abs(on / true - 1).max():.2e}"
    )
    low = h < 50.0
    np.testing.assert_allclose(on[low], true[low], rtol=2e-3)
    np.testing.assert_allclose(on, true, rtol=1.5e-2)


# ---------------------------------------------------------------------------
# Exact well-mixed tests through the scheme's own matrices, host rule and placement
# ---------------------------------------------------------------------------

CLOUDS = {"shallow": (600.0, 1600.0, 0.012), "deep": (900.0, 11000.0, 0.03)}


@pytest.mark.parametrize("n_levels", [40, 240])
@pytest.mark.parametrize("cloud", sorted(CLOUDS))
@pytest.mark.parametrize("backward", [True, False])
def test_synthetic_well_mixed_column_stays_well_mixed(
    n_levels: int, cloud: str, backward: bool
) -> None:
    col = _reader_like_column(n_levels)
    h = col["height"]
    z_lcl, z_lnb, m_b = CLOUDS[cloud]
    window = _window([col])
    res = {}
    for on in (False, True):
        scheme = EmanuelReducedConvection(mass_consistent_layers=on)
        c = _cols_with_cloud(scheme, window, _heights_at(h, z_lcl), _heights_at(h, z_lnb), m_b)
        prob = scheme.transition_matrices(c, torch.tensor([0]), backward=backward)[0]
        lp = None if c.layer_pressure_pa is None else c.layer_pressure_pa[0].double().numpy()
        res[on] = wm.column_test(
            h, prob.double().numpy(), lp, col["z_fine"], col["p_fine"], n_events=N_EVENTS
        )
    print(
        f"\n{n_levels} levels, {cloud}, {'backward' if backward else 'forward'}; "
        f"bins {[f'{a:g}-{b:g}' for a, b in wm.BINS_M]}\n"
        f"  off, 1 event (%): {np.round(100 * res[False][0], 3)}\n"
        f"  on,  1 event (%): {np.round(100 * res[True][0], 4)}\n"
        f"  on,  {N_EVENTS} events (%): {np.round(100 * res[True][-1], 4)}"
    )
    for k in range(N_EVENTS):
        assert np.abs(res[True][k]).max() <= TOL_PER_EVENT * (k + 1), (k, res[True][k])


@pytest.mark.parametrize("grid", ["L40", "L240"])
@pytest.mark.parametrize("backward", [True, False])
def test_real_january_columns_stay_well_mixed(grid: str, backward: bool) -> None:
    """Eight firing columns of 17 Jan 2024 12-13 UTC (A5's met box; the fixture is
    made by ``analysis.py fixture``), with their own diagnosed clouds. The
    reference air mass is independent of the option's surface pressure: ln p
    extrapolated below 20 m from the two lowest levels at or above 20 m (the
    reference of task A5A-GRID), ln-p interpolated above."""

    d = np.load(FIXTURE)
    n_col = d["column_index"].size
    cols = [
        {
            "height": d[f"{grid}_height_m"][i],
            "t": d[f"{grid}_t"][i],
            "q": d[f"{grid}_q"][i],
            "p": d[f"{grid}_pressure_pa"][i],
            "sp": d[f"{grid}_sp_pa"][i],
        }
        for i in range(n_col)
    ]
    window = _window(cols)
    res = {}
    for on in (False, True):
        scheme = EmanuelReducedConvection(mass_consistent_layers=on)
        c = scheme.column_state(
            window, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32
        )
        assert bool(c.fires.all())
        prob = scheme.transition_matrices(c, torch.arange(n_col), backward=backward).double()
        out = []
        for i in range(n_col):
            h = cols[i]["height"].astype(np.float64)
            p_ref = wm.reference_pressure(h, cols[i]["p"].astype(np.float64))
            lp = None if c.layer_pressure_pa is None else c.layer_pressure_pa[i].double().numpy()
            out.append(wm.column_test(h, prob[i].numpy(), lp, h, p_ref, n_events=N_EVENTS))
        res[on] = np.array(out)  # [col, event, bin]
    print(
        f"\n{grid}, {'backward' if backward else 'forward'}, mean over {n_col} columns\n"
        f"  off, 1 event (%): {np.round(100 * res[False][:, 0].mean(0), 3)}\n"
        f"  on,  1 event (%): {np.round(100 * res[True][:, 0].mean(0), 4)}\n"
        f"  on,  max |{N_EVENTS} events| (%): {np.round(100 * np.abs(res[True][:, -1]).max(0), 4)}"
    )
    for k in range(N_EVENTS):
        assert np.abs(res[True][:, k]).max() <= TOL_PER_EVENT * (k + 1), (k, res[True][:, k])


def test_stationary_distribution_is_the_cell_mass_in_both_directions() -> None:
    col = _reader_like_column(40)
    scheme = EmanuelReducedConvection(mass_consistent_layers=True)
    c = _cols_with_cloud(scheme, _window([col]), 8, 25, 0.03)
    m = _cell_masses_per_area(c.layer_pressure_pa.double())[0]
    for backward in (True, False):
        prob = scheme.transition_matrices(c, torch.tensor([0]), backward=backward)[0].double()
        torch.testing.assert_close(m @ prob, m, rtol=1e-5, atol=0.0)


# ---------------------------------------------------------------------------
# Placement through `_redistribute_particles`
# ---------------------------------------------------------------------------


def _forced_moves(heights: np.ndarray, p_layer: np.ndarray | None, src: int, dest: int, n: int):
    """Every particle hosted at level ``src`` moves to level ``dest``."""

    n_lev = heights.size
    prob = torch.eye(n_lev).unsqueeze(0).clone()
    prob[0, src] = 0.0
    prob[0, src, dest] = 1.0
    particles = torch.zeros(n, 4)
    particles[:, 0] = 3.0
    particles[:, 1] = 4.0
    particles[:, 3] = 0.5
    particles[:, 2] = float(heights[src])
    zeros = torch.zeros(n, dtype=torch.long)
    out, n_moved = EmanuelReducedConvection._redistribute_particles(
        particles=particles,
        eligible=torch.ones(n, dtype=torch.bool),
        particle_col=zeros,
        particle_slot=zeros,
        height_col=torch.as_tensor(heights, dtype=torch.float32).unsqueeze(0),
        prob=prob,
        generator=torch.Generator().manual_seed(11),
        device=torch.device("cpu"),
        dtype=torch.float32,
        layer_pressure_col=None
        if p_layer is None
        else torch.as_tensor(p_layer, dtype=torch.float32).unsqueeze(0),
    )
    assert n_moved == n
    assert torch.equal(out[:, [0, 1, 3]], particles[:, [0, 1, 3]])  # only altitude changes
    return out[:, 2].double().numpy()


def test_production_placement_is_unchanged_with_the_option_off() -> None:
    heights = np.array([0.0, 100.0, 300.0, 600.0])
    z = _forced_moves(heights, None, 1, 2, 2000)
    assert z.min() >= 100.0 and z.max() <= 300.0  # between levels dest-1 and dest
    z0 = _forced_moves(heights, None, 2, 0, 50)
    assert np.all(z0 == 0.0)  # destination 0 lands at exactly the ground (the defect)


@pytest.mark.parametrize("dest", [0, 1, 7, 39])
def test_movers_land_in_their_cell_uniformly_in_air_mass(dest: int) -> None:
    col = _reader_like_column(40)
    h = col["height"]
    pc = surface_consistent_pressure(
        torch.as_tensor(col["p"]).unsqueeze(0),
        torch.as_tensor(h).unsqueeze(0),
        torch.as_tensor(col["t"]).unsqueeze(0),
        torch.as_tensor(col["q"]).unsqueeze(0),
        torch.as_tensor(col["sp"]).reshape(1),
    )[0].numpy()
    src = 20 if dest != 20 else 5
    n = 40000
    z = _forced_moves(h, pc, src, dest, n)
    lo = h[0] if dest == 0 else 0.5 * (h[dest - 1] + h[dest])
    hi = h[-1] if dest == h.size - 1 else 0.5 * (h[dest] + h[dest + 1])
    assert z.min() >= lo - 1e-3 * max(1.0, lo) and z.max() <= hi + 1e-3 * hi
    assert z.min() >= 0.0 and z.max() <= h[-1]
    # Uniform in air mass: the true pressure at the landing heights is uniform
    # between the cell's bounds (mean 1/2, variance 1/12).
    pz = np.interp(z, col["z_fine"], col["p_fine"])
    pl, ph = np.interp([lo, hi], col["z_fine"], col["p_fine"])
    f = (pl - pz) / (pl - ph)
    se = math.sqrt(1.0 / 12.0 / n)
    assert abs(f.mean() - 0.5) < 4.0 * se + 2e-3, f.mean()
    assert abs(f.var() - 1.0 / 12.0) < 0.004


def test_movers_use_their_own_columns_cells() -> None:
    """Several columns with different heights and pressures: each mover lands in
    its own column's cell, exactly as a one-column call places it."""

    cols = [_reader_like_column(40, z1_ml) for z1_ml in (10.0, 23.0)]
    heights = np.stack([c["height"] * f for c, f in zip(cols, (1.0, 1.07), strict=True)])
    p = np.stack([c["p"] * f for c, f in zip(cols, (1.0, 0.93), strict=True)])
    n_col, n_lev = heights.shape
    n = 4000
    rng = np.random.default_rng(5)
    col = torch.as_tensor(rng.integers(0, n_col, n))
    dest = torch.as_tensor(rng.integers(0, n_lev, n))
    u = torch.as_tensor(rng.random(n))
    h_t = torch.as_tensor(heights)
    place = EmanuelReducedConvection._place_in_cell_by_mass
    z = place(h_t[col], torch.as_tensor(p), col, dest, u).numpy()
    for c in range(n_col):
        sel = (col == c).numpy()
        one = place(
            h_t[c : c + 1].expand(int(sel.sum()), n_lev),
            torch.as_tensor(p[c : c + 1]),
            torch.zeros(int(sel.sum()), dtype=torch.long),
            dest[sel],
            u[sel],
        ).numpy()
        assert np.array_equal(z[sel], one)
        h = heights[c]
        d = dest[sel].numpy()
        lo = np.where(d == 0, h[0], 0.5 * (h[np.maximum(d - 1, 0)] + h[d]))
        hi = np.where(d == n_lev - 1, h[-1], 0.5 * (h[d] + h[np.minimum(d + 1, n_lev - 1)]))
        assert np.all(z[sel] >= lo - 1e-9) and np.all(z[sel] <= hi + 1e-9)


# ---------------------------------------------------------------------------
# End to end through `maybe_convect`
# ---------------------------------------------------------------------------


def _convective_window() -> HourlyMetTensors:
    """test_convection's moist-unstable window with per-column pressure that, like
    the reader's, holds level 1's pressure at level 0."""

    from test_convection import _build_convective_met_window

    met = _build_convective_met_window()
    p = torch.as_tensor(met.metadata.pressure_level_hpa, dtype=torch.float32)
    p = torch.cat([p[1:2], p[1:]])
    p3 = p.view(-1, 1, 1).expand(met.hour_start.shape[1:]).contiguous()
    return dataclasses.replace(met, pressure_hpa=(p3, p3))


def test_maybe_convect_with_the_option_conserves_particles_and_stays_in_the_column() -> None:
    from lpdm.convection import ConvectionState
    from lpdm.gpu_engine import GPUEngine

    met = _convective_window()
    top = float(met.height_agl_m.max())
    n = 20000
    g = torch.Generator().manual_seed(5)
    particles = torch.zeros(n, 4)
    particles[:, 0] = torch.rand(n, generator=g) * 2.0 - 1.0
    particles[:, 1] = torch.rand(n, generator=g) * 2.0 - 1.0
    particles[:, 2] = torch.rand(n, generator=g) * top
    particles[:, 3] = 1.0
    outs = {}
    for on in (False, True):
        scheme = EmanuelReducedConvection(mass_consistent_layers=on)
        out, _ = scheme.maybe_convect(
            particles,
            ConvectionState(),
            met,
            t_alpha=0.5,
            dt_seconds=60.0,
            active_mask=torch.ones(n, dtype=torch.bool),
            engine=GPUEngine(device="cpu"),
            generator=torch.Generator().manual_seed(9),
        )
        assert out.shape == particles.shape
        assert torch.equal(out[:, [0, 1, 3]], particles[:, [0, 1, 3]])
        assert float(out[:, 2].min()) >= 0.0 and float(out[:, 2].max()) <= top
        outs[on] = out
    moved = outs[True][:, 2] != particles[:, 2]
    assert int(moved.sum()) > 100
    # On: no mover lands at exactly the ground (off, a mover to level 0 does).
    assert int((outs[True][:, 2] == 0.0).sum()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cpu_and_cuda_agree_with_the_option() -> None:
    col = _reader_like_column(40)
    out = {}
    for dev in ("cpu", "cuda"):
        scheme = EmanuelReducedConvection(mass_consistent_layers=True)
        window = _window([col, col])
        c = scheme.column_state(
            window, t_alpha=0.5, device=torch.device(dev), dtype=torch.float32
        )._replace()
        n = c.fires.numel()
        c = c._replace(
            i_lcl=torch.full((n,), 8, dtype=torch.long, device=dev),
            i_lnb=torch.full((n,), 25, dtype=torch.long, device=dev),
            m_b=torch.full((n,), 0.03, dtype=torch.float64, device=dev),
            fires=torch.ones(n, dtype=torch.bool, device=dev),
        )
        prob = scheme.transition_matrices(c, torch.arange(n, device=dev))
        u = torch.linspace(0.0, 0.999, 4000, device=dev)
        dest = torch.arange(4000, device=dev) % 40
        heights = c.height_m[0].unsqueeze(0).expand(4000, -1)
        z = EmanuelReducedConvection._place_in_cell_by_mass(
            heights, c.layer_pressure_pa, torch.zeros(4000, dtype=torch.long, device=dev), dest, u
        )
        out[dev] = (c.layer_pressure_pa.cpu(), prob.cpu(), z.cpu())
    torch.testing.assert_close(out["cpu"][0], out["cuda"][0], rtol=1e-6, atol=0.05)
    torch.testing.assert_close(out["cpu"][1], out["cuda"][1], rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(out["cpu"][2], out["cuda"][2], rtol=1e-5, atol=1e-3)
