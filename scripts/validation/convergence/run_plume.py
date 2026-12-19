"""The analytic-plume case of the A5 convergence study: time step and particle count.

    PYTHONPATH=src python scripts/validation/convergence/run_plume.py OUT_DIR \
        --dt DT [DT ...] --n N [N ...] --seeds S [S ...] [--rules endpoint trapezoid]

The case is that of ``tests/test_plume_footprint.py`` with its constants (uniform
wind, homogeneous OU turbulence, ground reflection, release at 50 m; the exact
cell-integrated residence time as the reference), through the same engine
primitives in the same order. Two things differ from the test, both so that a
time-step sweep means something:

- the travel time is fixed (4,000 s) and the step count follows the time step;
- the residence time is counted by either rule: ``endpoint`` (the test's: a
  particle counts for the whole step where the step ends) or ``trapezoid`` (the
  production default, decision 0029: half the step at each end). The trapezoid
  rule is applied here as production applies it in effect, a half-step deposit
  at the start position and one at the end position of every step.

The grid is moved west by 0.37 of a cell width from the test's, so that the
particles' deterministic along-wind positions (multiples of U·dt) never fall on
a cell edge for any step in the sweep (the test's layout puts them exactly on
edges, where float rounding decides the cell: B7's incident), and the exact
residence is integrated over each cell's travel times (the test evaluates it
at the cell centre, an error of the reference of up to 0.3% in the near
columns). A step that does not divide the 50 s a particle spends over a cell
gives columns alternately too many and too few samples, so the column and cell
measures mean something only for steps that divide 50 s; the total over the
band does not have that restriction.

``--centred`` (added after the first time-step sweep, to separate two errors;
docs/validation/convergence-design.md) moves the grid instead by U·dt/2 of a cell, for steps
that divide 50 s. This plume has no along-wind turbulence and one release
instant, so every particle is at the same along-wind positions at the step
nodes, a lattice of spacing U·dt. With the 0.37 offset the lattice is not
centred in the cells, and the node sum of the residence is a one-sided
quadrature of the exact along-wind integral: an error of first order in U·dt
whose sign and size depend on where the lattice falls in the cells, on top of
the scheme's own. Centred, the node sum is the midpoint rule over each cell and
that term vanishes to first order. For every run it writes
``OUT_DIR/plume_dt<DT>_n<N>_<rule>_s<S>.json`` with, over the columns between
2 T_L of travel and the last fully sampled column: the total surface residence
over the exact value, the crosswind-integrated column errors, the cell-wise L2
error, the fitted crosswind width against Taylor's, and the particle-noise
standard error of the total from 10 disjoint particle subsets.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

sys.path.insert(0, str(common.REPO / "tests"))

N_SUBSETS = 10
T_TOTAL_S = 4000.0


def run(dt: float, n_part: int, seed: int, rule: str, centred: bool = False) -> dict:
    import test_plume_footprint as tpf

    from lpdm.footprint_gridder import FootprintGridder
    from lpdm.gpu_engine import GPUEngine
    from lpdm.local_frame import DEGREES

    u, sigma2, t_l, z_r, h_surf = tpf.U_MS, tpf.SIGMA2, tpf.T_L, tpf.Z_R, tpf.H_SURF
    dx, dy, nx, ny = tpf.DX_M, tpf.DY_M, tpf.NX, tpf.NY
    # 0.37 of a cell west of the test's origin: no multiple of U·dt is a cell edge.
    # Centred: half a node spacing, so the nodes sit symmetrically in every cell.
    offset = 0.37
    if centred:
        per_cell = dx / (u * dt)
        if (
            abs(per_cell - round(per_cell)) > 1e-9
            or abs(tpf.X0_M / dx - round(tpf.X0_M / dx)) > 1e-9
        ):
            raise ValueError(f"--centred needs a step that divides {dx / u:g} s; got {dt:g}")
        offset = 0.5 / round(per_cell)
    x0, y0 = tpf.X0_M - offset * dx, tpf.Y0_M
    n_steps = round(T_TOTAL_S / dt)
    if abs(n_steps * dt - T_TOTAL_S) > 1e-9:
        raise ValueError(f"dt {dt} does not divide {T_TOTAL_S} s")
    torch.manual_seed(seed)
    engine = GPUEngine(device="cpu", dtype=torch.float64)
    gridder = FootprintGridder(
        lon_bounds=(x0 / tpf.M_PER_DEG_LON, (x0 + nx * dx) / tpf.M_PER_DEG_LON),
        lat_bounds=(y0 / tpf.M_PER_DEG_LAT, (y0 + ny * dy) / tpf.M_PER_DEG_LAT),
        z_edges_m=(0.0, h_surf, 10000.0),
        n_time_bins=1, n_y=ny, n_x=nx, n_releases=N_SUBSETS,
        device="cpu", dtype=torch.float64, frame=DEGREES,
    )  # fmt: skip
    particles = torch.zeros((n_part, 4), dtype=torch.float64)
    particles[:, 2] = z_r
    # Each particle belongs to one of N_SUBSETS disjoint subsets (the gridder's
    # release axis), weighted so that each subset is a footprint estimate of its own.
    subset = torch.arange(n_part) % N_SUBSETS
    counts = torch.bincount(subset, minlength=N_SUBSETS).double()
    particles[:, 3] = 1.0 / counts[subset]
    sigma = math.sqrt(sigma2)
    v_prime = torch.randn(n_part, dtype=torch.float64) * sigma
    w_prime = torch.randn(n_part, dtype=torch.float64) * sigma
    u_zero = torch.zeros(n_part, dtype=torch.float64)
    t_idx = torch.zeros(n_part, dtype=torch.int64)
    active = torch.ones(n_part, dtype=torch.bool)

    def wind_fn(xyz: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(xyz)
        out[:, 0] = u / tpf.M_PER_DEG_LON
        return out

    def deposit(seconds: float) -> None:
        gridder.accumulate(particles=particles[:, :3], active_mask=active,
                           weights=particles[:, 3], t_idx=t_idx, release_idx=subset,
                           dt_seconds=seconds)  # fmt: skip

    for _ in range(n_steps):
        if rule == "trapezoid":
            deposit(0.5 * dt)
        particles = engine.rk2_advect_backward(particles, dt_seconds=dt, wind_fn=wind_fn)
        v_prime = engine.update_langevin_velocity(
            v_prime, t_lagrangian=t_l, sigma_w2=sigma2, dt_seconds=dt
        )
        w_prime = engine.update_langevin_velocity(
            w_prime, t_lagrangian=t_l, sigma_w2=sigma2, dt_seconds=dt
        )
        particles = engine.apply_horizontal_turbulence(
            particles, u_zero, v_prime, dt_seconds=dt, backward=True
        )
        particles = engine.apply_vertical_turbulence(
            particles, w_prime, dt_seconds=dt, backward=True
        )
        particles, w_prime = engine.reflect_surface(particles, w_prime, z_surface=0.0)
        deposit(0.5 * dt if rule == "trapezoid" else dt)

    sub = gridder.tensor[:, 0, 0].numpy()  # [subset, NY, NX], seconds
    raw = sub.mean(axis=0)
    x_edges = x0 + np.arange(nx + 1) * dx
    y_edges = y0 + np.arange(ny + 1) * dy
    y_c = 0.5 * (y_edges[1:] + y_edges[:-1])

    def taylor(t: np.ndarray) -> np.ndarray:
        return np.sqrt(2.0 * sigma2 * t_l * (t - t_l * (1.0 - np.exp(-t / t_l))))

    # Exact residence per cell: the along-wind integral over the cell's travel times by
    # 16-point Gauss-Legendre (the test takes the integrand at the cell centre).
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    analytic = np.zeros_like(raw)
    for j in range(nx):
        t_lo, t_hi = -x_edges[j + 1] / u, -x_edges[j] / u
        if t_lo < 0.0:
            continue  # at or downwind of the receptor
        ts = 0.5 * (t_hi + t_lo) + 0.5 * (t_hi - t_lo) * gl_x
        s = taylor(ts)
        p_y = ndtr(y_edges[1:, None] / s) - ndtr(y_edges[:-1, None] / s)
        p_z = (ndtr((h_surf - z_r) / s) - ndtr(-z_r / s)) + (
            ndtr((h_surf + z_r) / s) - ndtr(z_r / s)
        )
        analytic[:, j] = 0.5 * (t_hi - t_lo) * ((p_y * p_z) @ gl_w)
    travel_lo, travel_hi = -x_edges[1:] / u, -x_edges[:-1] / u
    cols = np.where((travel_lo >= 2 * t_l) & (travel_hi <= T_TOTAL_S - dx / u))[0]
    got, want = raw[:, cols], analytic[:, cols]
    total = float(got.sum() / want.sum())
    sub_total = sub[:, :, cols].sum(axis=(1, 2)) / want.sum()
    col_rel = got.sum(axis=0) / want.sum(axis=0) - 1.0
    width_rel = []
    for c in cols[:: max(1, len(cols) // 8)]:
        col = raw[:, c]
        mu = float((col * y_c).sum() / col.sum())
        var = float((col * (y_c - mu) ** 2).sum() / col.sum())
        a_col = analytic[:, c]
        var_a = float((a_col * y_c**2).sum() / a_col.sum())
        width_rel.append(math.sqrt(var / var_a) - 1.0)
    return {
        "total_ratio": total,
        "total_ratio_se": float(sub_total.std(ddof=1) / math.sqrt(N_SUBSETS)),
        "subset_total_ratios": sub_total.tolist(),
        "column_rel_rms": float(np.sqrt(np.mean(col_rel**2))),
        "column_rel_mean": float(col_rel.mean()),
        "column_rel_max": float(np.abs(col_rel).max()),
        "cell_l2_rel": float(np.sqrt(((got - want) ** 2).sum() / (want**2).sum())),
        "width_rel_mean": float(np.mean(width_rel)),
        "n_columns": int(cols.size),
        "n_steps": n_steps,
        "grid_offset_cells": offset,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--dt", type=float, nargs="+", required=True)
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rules", nargs="+", default=["trapezoid", "endpoint"],
                    choices=("trapezoid", "endpoint"))  # fmt: skip
    ap.add_argument("--family", default="")
    ap.add_argument("--centred", action="store_true",
                    help="centre the step nodes in the cells (module docstring)")  # fmt: skip
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    import test_plume_footprint as tpf

    for dt in args.dt:
        for n in args.n:
            for rule in args.rules:
                for seed in args.seeds:
                    name = f"plume_dt{dt:g}_n{n}_{rule}_s{seed}"
                    if args.centred:
                        name += "_centred"
                    path = args.out / f"{name}.json"
                    if path.exists():
                        continue
                    t = time.perf_counter()
                    res = run(dt, n, seed, rule, args.centred)
                    settings = {"case": "plume", "dt_seconds": dt, "n_particles": n,
                                "deposition": rule, "family": args.family,
                                "travel_seconds": T_TOTAL_S}  # fmt: skip
                    if args.centred:
                        settings["centred"] = True
                    case = {
                        k: getattr(tpf, k)
                        for k in (
                            "U_MS",
                            "SIGMA2",
                            "T_L",
                            "Z_R",
                            "H_SURF",
                            "DX_M",
                            "DY_M",
                            "NX",
                            "NY",
                        )
                    }
                    rec = {"name": name, "settings": settings, "result": res,
                           "seconds": time.perf_counter() - t,
                           "provenance": common.provenance(
                               case | settings, seeds={"seed": seed}, device="cpu",
                               settings=settings)}  # fmt: skip
                    common.write_record(path, rec)
                    print(f"{name}: total {res['total_ratio'] - 1:+.4%} ± "
                          f"{res['total_ratio_se']:.4%}, columns rms {res['column_rel_rms']:.4%}, "
                          f"width {res['width_rel_mean']:+.4%} ({rec['seconds']:.0f} s)",
                          flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
