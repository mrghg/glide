"""The private free-troposphere hook of task A5A-GRID (``HannaScheme._ft_fields_override``).

Production never sets it (no configuration key). These tests pin that the hook is
off by default, that a hook returning the closure's own stack leaves a step
bit-identical to production, that a hook's stack is what the particles see, and
the study's level interpolation (``scripts/validation/grid_sensitivity``).
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from lpdm.local_frame import DEGREES
from lpdm.turbulence import HannaScheme

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "grid_sensitivity")
)
import ft_variants  # noqa: E402


def _sheared_met(levels: np.ndarray, *, blh: float = 600.0):
    """A small horizontally uniform window with wind shear and a stable θ profile,
    so the closure gives K above its floor in places."""

    from lpdm.met_reader import HourlyMetTensors, MetFieldMetadata

    n_lev, n_lat, n_lon = levels.size, 4, 4
    z = torch.as_tensor(levels, dtype=torch.float32).view(-1, 1, 1).expand(n_lev, n_lat, n_lon)
    shape = z.shape
    u = 5.0 + 10.0 * torch.tanh((z - 1500.0) / 150.0)  # a sharp shear layer at 1.5 km
    chans = {
        "u": u,
        "v": 0.002 * z,
        "w": torch.zeros(shape),
        "blh": torch.full(shape, blh),
        "sp": torch.full(shape, 101325.0),
        "t": 285.0 - 0.0055 * z,
        "ustar": torch.full(shape, 0.3),
        "shf": torch.full(shape, 0.0),
    }
    names = ("u", "v", "w", "blh", "sp", "t", "ustar", "shf")
    fields = torch.stack([chans[n].contiguous() for n in names], dim=0)
    t0 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    p = 1013.25 * np.exp(-levels / 8000.0)
    metadata = MetFieldMetadata(
        lon=np.linspace(-2.0, 2.0, n_lon),
        lat=np.linspace(-2.0, 2.0, n_lat),
        level=levels,
        pressure_level_hpa=p,
        time_start=t0,
        time_end=t0 + timedelta(hours=1),
        variable_units=dict.fromkeys(names, "m/s"),
    )
    return HourlyMetTensors(
        hour_start=fields,
        hour_end=fields,
        metadata=metadata,
        channel_names=names,
        height_agl_m=z.contiguous(),
    )


def _run(met, z0: float, *, n: int = 64, steps: int = 3, dt: float = 60.0, static: bool = False):
    from lpdm.gpu_engine import GPUEngine

    torch.manual_seed(7)
    scheme = HannaScheme(n_substeps=4, static_substeps=static)
    engine = GPUEngine(device="cpu")
    particles = torch.zeros(n, 4, dtype=torch.float32)
    particles[:, 2] = z0 + torch.linspace(0.0, 400.0, n)
    particles[:, 3] = 1.0
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    active = torch.ones(n, dtype=torch.bool)
    for _ in range(steps):
        particles, state = scheme.step(
            particles, state, met, t_alpha=0.5, dt_seconds=dt, active_mask=active, engine=engine
        )
    return particles


@pytest.fixture
def restore_hook():
    yield
    HannaScheme._ft_fields_override = None


def test_hook_is_off_by_default() -> None:
    assert HannaScheme._ft_fields_override is None
    assert HannaScheme()._ft_fields_override is None


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_hook_returning_the_closure_is_bit_identical(restore_hook, static: bool) -> None:
    met = _sheared_met(np.linspace(0.0, 4000.0, 41))
    reference = _run(met, 1200.0, static=static)
    stack, _ = HannaScheme()._free_trop_fields(met, torch.device("cpu"), torch.float32, DEGREES)
    assert float(stack[0].max()) > float(stack[0].min())  # the closure is not flat here
    HannaScheme._ft_fields_override = lambda s, w, d, t: stack.clone()
    hooked = _run(met, 1200.0, static=static)
    assert torch.equal(reference, hooked)


def test_hook_stack_is_what_the_particles_see(restore_hook) -> None:
    met = _sheared_met(np.linspace(0.0, 4000.0, 41))
    HannaScheme._ft_fields_override = ft_variants.constant_override(0.1, 100.0)
    stack, _ = HannaScheme()._free_trop_fields(met, torch.device("cpu"), torch.float32, DEGREES)
    assert torch.allclose(stack[0], torch.full_like(stack[0], math.sqrt(0.1 / 100.0)))
    assert torch.equal(stack[2], torch.full_like(stack[2], 100.0))
    const = _run(met, 1200.0)
    HannaScheme._ft_fields_override = None
    closure = _run(met, 1200.0)
    assert not torch.equal(const, closure)  # particles above h move differently


def test_interp_levels_identity_and_linearity() -> None:
    src = np.array([0.0, 100.0, 300.0, 1000.0])
    stack = torch.arange(2 * 4 * 2 * 3, dtype=torch.float32).view(2, 4, 2, 3) ** 1.5
    assert ft_variants.interp_levels(stack, src, src.copy()) is stack
    dst = np.array([0.0, 50.0, 100.0, 200.0, 650.0, 1000.0])
    out = ft_variants.interp_levels(stack, src, dst)
    assert out.shape == (2, 6, 2, 3)
    torch.testing.assert_close(out[:, 1], 0.5 * (stack[:, 0] + stack[:, 1]))
    torch.testing.assert_close(out[:, 3], 0.5 * (stack[:, 1] + stack[:, 2]))
    torch.testing.assert_close(out[:, 4], 0.5 * (stack[:, 2] + stack[:, 3]))
    torch.testing.assert_close(out[:, 5], stack[:, 3])


def test_reference_profile_is_reproduced_on_a_finer_grid() -> None:
    """σ_w from the coarse grid, interpolated onto a finer grid that contains every
    coarse level, gives the same linear-in-z profile at any height."""

    coarse = np.linspace(0.0, 4000.0, 11)
    fine = np.linspace(0.0, 4000.0, 41)  # contains every coarse level
    met = _sheared_met(coarse)
    stack, _ = HannaScheme()._free_trop_fields(met, torch.device("cpu"), torch.float32, DEGREES)
    on_fine = ft_variants.interp_levels(stack, coarse, fine)
    z = np.linspace(10.0, 3990.0, 97)
    a = ft_variants.interp_levels(stack, coarse, z)
    b = ft_variants.interp_levels(on_fine, fine, z)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# The private convection placement switch (A5A-GRID, step 4)
# ---------------------------------------------------------------------------


def _forced_move(place_in_cell: bool) -> torch.Tensor:
    """Every particle hosted at level 1 moves to level 2 (heights 0, 100, 300, 600 m)."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    heights = torch.tensor([[0.0, 100.0, 300.0, 600.0]])
    prob = torch.zeros(1, 4, 4)
    prob[0, :, :] = torch.eye(4)
    prob[0, 1] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    n = 2000
    particles = torch.zeros(n, 4)
    particles[:, 2] = 100.0
    zeros = torch.zeros(n, dtype=torch.long)
    old = EmanuelReducedConvection._place_in_mass_cell
    EmanuelReducedConvection._place_in_mass_cell = place_in_cell
    try:
        out, n_moved = EmanuelReducedConvection._redistribute_particles(
            particles=particles,
            eligible=torch.ones(n, dtype=torch.bool),
            particle_col=zeros,
            particle_slot=zeros,
            height_col=heights,
            prob=prob,
            generator=torch.Generator().manual_seed(3),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
    finally:
        EmanuelReducedConvection._place_in_mass_cell = old
    assert n_moved == n
    return out[:, 2]


def test_convection_placement_switch_is_off_by_default() -> None:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    assert EmanuelReducedConvection._place_in_mass_cell is False


def test_convection_placement_production_and_switch() -> None:
    z_prod = _forced_move(False)
    z_cell = _forced_move(True)
    # Production: between level dest-1 (100 m) and dest (300 m).
    assert float(z_prod.min()) >= 100.0 and float(z_prod.max()) <= 300.0
    # Switch: between the half levels around dest, 200 and 450 m.
    assert float(z_cell.min()) >= 200.0 and float(z_cell.max()) <= 450.0
    # The same uniform numbers: an affine map of the production heights.
    torch.testing.assert_close(z_cell, 200.0 + (z_prod - 100.0) * 250.0 / 200.0)
