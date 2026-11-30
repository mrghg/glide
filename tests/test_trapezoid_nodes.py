"""The merged trapezoid deposit (task FREEZE): one deposit per node.

Under `trapezoid` (decision 0029) the end half of one step and the start half of
the next sit at the same position and time. The runtime deposits them together
(`lpdm.main._deposit_trapezoid_node`). These tests run the same trajectories
through the per-step reference (`_deposit_step`, two half deposits per step) and
through the nodes, with particles released and leaving at different steps, a
short first step, ages off the bin grid and bins narrower than a step, and require
the same grid to float64 rounding.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import torch

from lpdm.footprint_gridder import FootprintGridder
from lpdm.gpu_engine import GPUEngine
from lpdm.local_frame import DEGREES
from lpdm.main import (
    _deposit_step,
    _deposit_trapezoid_node,
    _HalfStep,
    _time_ago_index,
)


def _gridder(n_time_bins: int) -> FootprintGridder:
    return FootprintGridder(
        lon_bounds=(0.0, 4.0),
        lat_bounds=(0.0, 3.0),
        z_edges_m=(0.0, 40.0, 1000.0),
        n_time_bins=n_time_bins,
        n_y=3,
        n_x=4,
        n_releases=2,
        device="cpu",
        dtype=torch.float64,
        frame=DEGREES,
    )


def _run_both(n_time_bins: int, time_bin_s: float, age_offset_s: float, seed: int):
    gen = torch.Generator().manual_seed(seed)
    n, steps = 64, 12
    deltas = [20.0] + [60.0] * (steps - 1)  # a short first step, as the runtime takes
    # Positions at every node (steps + 1), some outside the grid (the gridder drops them).
    xyz = torch.stack(
        [
            torch.rand(steps + 1, n, generator=gen) * 4.4 - 0.2,
            torch.rand(steps + 1, n, generator=gen) * 3.3 - 0.15,
            torch.rand(steps + 1, n, generator=gen) * 1100.0,
        ],
        dim=-1,
    ).to(torch.float32)
    weights = torch.rand(n, generator=gen).to(torch.float32) + 0.5
    release_idx = torch.randint(0, 2, (n,), generator=gen)
    first = torch.randint(0, steps, (n,), generator=gen)  # step of release
    last = first + torch.randint(0, steps, (n,), generator=gen)  # last active step
    window_end = torch.where(release_idx == 0, 0.0, age_offset_s).to(torch.float32)
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)
    met_window = SimpleNamespace(
        metadata=SimpleNamespace(time_start=t0 - timedelta(hours=2), time_end=t0)
    )
    engine = GPUEngine(device="cpu", frame=DEGREES)

    ref, merged = _gridder(n_time_bins), _gridder(n_time_bins)
    cursor = 0.0  # seconds before t0
    pending = None
    for k in range(steps):
        active = (first <= k) & (k <= last)
        elapsed = (window_end + cursor).clamp(min=0.0).to(torch.float32)
        t_cursor = t0 - timedelta(seconds=cursor)
        _deposit_step(
            ref,
            position="trapezoid",
            start_xyz=xyz[k],
            end_xyz=xyz[k + 1],
            active_mask=active,
            weights=weights,
            elapsed_s=elapsed,
            t_idx=_time_ago_index(elapsed, time_bin_s, ref.n_t),
            time_bin_s=time_bin_s,
            release_idx=release_idx,
            delta_s=deltas[k],
            t_cursor=t_cursor,
            particle_density=None,
            met_window=met_window,
            t_alpha=0.5,
            engine=engine,
        )
        half = 0.5 * deltas[k]
        _deposit_trapezoid_node(
            merged,
            xyz=xyz[k],
            weights=weights,
            release_idx=release_idx,
            before=pending,
            after=_HalfStep(active, elapsed, half),
            time_bin_s=time_bin_s,
            t_node_s=t_cursor.timestamp(),
            particle_density=None,
            met_window=met_window,
            engine=engine,
        )
        pending = _HalfStep(active, elapsed + half, half)
        cursor += deltas[k]
    _deposit_trapezoid_node(
        merged,
        xyz=xyz[steps],
        weights=weights,
        release_idx=release_idx,
        before=pending,
        after=None,
        time_bin_s=time_bin_s,
        t_node_s=(t0 - timedelta(seconds=cursor)).timestamp(),
        particle_density=None,
        met_window=met_window,
        engine=engine,
    )
    return ref.tensor, merged.tensor


@pytest.mark.parametrize(
    ("n_time_bins", "time_bin_s", "age_offset_s"),
    [
        (1, 3600.0, 0.0),  # time-integrated
        (8, 120.0, 0.0),  # bins of two steps, ages on the step grid
        (8, 120.0, 50.0),  # ages 50 s off the grid: halves straddle bin edges
        (30, 25.0, 17.0),  # bins narrower than a half step
    ],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_merged_nodes_equal_separate_half_deposits(n_time_bins, time_bin_s, age_offset_s, seed):
    ref, merged = _run_both(n_time_bins, time_bin_s, age_offset_s, seed)
    assert ref.sum() > 0
    torch.testing.assert_close(merged, ref, rtol=1e-13, atol=1e-12)


def test_merged_nodes_keep_every_second_per_bin():
    """Unit weights, one cell: each particle's lifetime is in the grid exactly."""

    g = _gridder(4)
    xyz = torch.tensor([[1.5, 1.5, 10.0]], dtype=torch.float32)
    one = torch.ones(1, dtype=torch.bool)
    kwargs = dict(
        xyz=xyz,
        weights=torch.ones(1),
        release_idx=torch.zeros(1, dtype=torch.int64),
        time_bin_s=100.0,
        t_node_s=0.0,
        particle_density=None,
        met_window=None,
        engine=GPUEngine(device="cpu", frame=DEGREES),
    )
    # Ages 50..230 s in three 60 s steps: nodes at 50, 110, 170 and 230 s.
    ages = [50.0, 110.0, 170.0]
    pending = None
    for a in ages:
        age = torch.tensor([a])
        _deposit_trapezoid_node(g, before=pending, after=_HalfStep(one, age, 30.0), **kwargs)
        pending = _HalfStep(one, age + 30.0, 30.0)
    _deposit_trapezoid_node(g, before=pending, after=None, **kwargs)
    per_bin = g.tensor[0, :, 0, 1, 1].tolist()
    assert per_bin == [50.0, 100.0, 30.0, 0.0]
