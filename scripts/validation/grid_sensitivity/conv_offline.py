"""Task A5A-GRID, step 4 (offline): the convection scheme on the A5 grids, with
no particle run.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/conv_offline.py OUT_JSON \
        [--cache DIR] [--grids 40,80,160,240] [--every-hours 6] [--device cuda|cpu]

For each saved met window (A5's cache, read only) and grid: the production
``EmanuelReducedConvection.column_state`` (how many columns fire, the closure's
cloud-base flux), and a well-mixed probe in the firing columns of a box around
the receptors (lon -20..10, lat 45..62): particles placed in proportion to air
mass (uniform in pressure) from the surface to 15 km, moved once with the
production backward transition matrices and the production
``_redistribute_particles``, and counted in 0–40 m, 40–200 m and 200–1000 m
before and after. The transition leaves the layer masses stationary, so a
well-mixed ensemble should stay well mixed; a change in the 0–40 m count is a
bias of the redistribution itself. The same draw is repeated with movers placed
in the cell the matrix's layer masses describe (half-way to each neighbouring
level, as FLEXPART's ``redist`` places them between the half levels), computed
here, not in ``src/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from ft_offline import DEFAULT_CACHE, window_path  # noqa: E402

BOX = {"lon": (-20.0, 10.0), "lat": (45.0, 62.0)}
EDGES = (0.0, 40.0, 200.0, 1000.0, 3000.0)
N_PER_COLUMN = 8000
MAX_COLUMNS = 400


def probe(window, device: torch.device, rng: torch.Generator) -> dict:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    conv = EmanuelReducedConvection()
    cols = conv.column_state(window, t_alpha=0.5, device=device, dtype=torch.float32)
    lon = np.asarray(window.metadata.lon)
    lat = np.asarray(window.metadata.lat)
    lon2, lat2 = np.meshgrid(lon, lat)  # columns are [Y*X] in row-major order
    in_box = ((lon2 >= BOX["lon"][0]) & (lon2 <= BOX["lon"][1])
              & (lat2 >= BOX["lat"][0]) & (lat2 <= BOX["lat"][1])).ravel()  # fmt: skip
    fires = cols.fires.cpu().numpy()
    out = {"n_fire": int(fires.sum()), "n_col": int(fires.size),
           "n_fire_box": int((fires & in_box).sum()), "n_box": int(in_box.sum()),
           "mb_mean_fire_box": float(cols.m_b.cpu().numpy()[fires & in_box].mean())
           if (fires & in_box).any() else 0.0}  # fmt: skip
    idx = np.flatnonzero(fires & in_box)
    if idx.size == 0:
        return out
    if idx.size > MAX_COLUMNS:
        idx = np.sort(np.random.default_rng(0).choice(idx, MAX_COLUMNS, replace=False))
    use = torch.as_tensor(idx, device=device)
    prob = conv.transition_matrices(cols, use)  # [U, Z, Z]
    h = cols.height_m[use]  # [U, Z]
    p = cols.pressure_pa[use]
    u_n, n_lev = h.shape
    # Mass-proportional particles: uniform in pressure between the surface and 15 km.
    frac = torch.rand(u_n, N_PER_COLUMN, generator=rng, device=device)
    p_part = p[:, :1] + frac * (p[:, -1:] - p[:, :1])
    # Height of each particle: p is descending with height in each column.
    j = torch.searchsorted(-p.contiguous(), -p_part.contiguous()).clamp(1, n_lev - 1)
    pa, pb = p.gather(1, j - 1), p.gather(1, j)
    za, zb = h.gather(1, j - 1), h.gather(1, j)
    z = za + (p_part - pa) / (pb - pa) * (zb - za)
    n = u_n * N_PER_COLUMN
    particles = torch.zeros(n, 4, device=device)
    particles[:, 2] = z.reshape(-1)
    slot = torch.arange(u_n, device=device).repeat_interleave(N_PER_COLUMN)
    # `height_col` is indexed by column: give each particle its own slot's heights.
    gen = torch.Generator(device=device).manual_seed(1234)
    moved, n_moved = conv._redistribute_particles(
        particles=particles,
        eligible=torch.ones(n, dtype=torch.bool, device=device),
        particle_col=slot,
        particle_slot=slot,
        height_col=h,
        prob=prob,
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    z0 = particles[:, 2]
    z1 = moved[:, 2]
    # The same moves, placed in the layer-mass cell of the destination level.
    hs = h[slot]  # [N, Z]
    host = _nearest(hs, z0)
    dest = _nearest_exact(hs, z1, z0, host)
    mid_lo = torch.where(dest > 0, 0.5 * (hs.gather(1, (dest - 1).clamp(min=0)[:, None])[:, 0]
                                          + hs.gather(1, dest[:, None])[:, 0]), hs[:, 0])  # fmt: skip
    mid_hi = torch.where(dest < n_lev - 1, 0.5 * (hs.gather(1, dest[:, None])[:, 0]
                         + hs.gather(1, (dest + 1).clamp(max=n_lev - 1)[:, None])[:, 0]),
                         hs[:, -1])  # fmt: skip
    u2 = torch.rand(n, generator=rng, device=device)
    z_cell = torch.where(z1 != z0, mid_lo + u2 * (mid_hi - mid_lo), z0)
    counts = {}
    for name, zz in (("before", z0), ("after", z1), ("after_cell", z_cell)):
        counts[name] = [int(((zz >= a) & (zz < b)).sum()) for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)]  # fmt: skip
    out.update({"n_columns_probed": int(u_n), "n_particles": int(n), "n_moved": int(n_moved),
                "counts": counts, "edges": list(EDGES),
                "at_zero_after": int((z1 == 0).sum())})  # fmt: skip
    return out


def _nearest(hs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    n_lev = hs.shape[1]
    up = torch.searchsorted(hs.contiguous(), z[:, None].contiguous())[:, 0].clamp(1, n_lev - 1)
    lo = up - 1
    zl, zu = hs.gather(1, lo[:, None])[:, 0], hs.gather(1, up[:, None])[:, 0]
    return torch.where((z - zl) < (zu - z), lo, up)


def _nearest_exact(hs, z1, z0, host):
    """The destination level of a mover: the production code places it in
    [z(dest-1), z(dest)], so dest is the upper level of the interval holding z1."""

    n_lev = hs.shape[1]
    up = torch.searchsorted(hs.contiguous(), z1[:, None].contiguous(), right=False)[:, 0]
    up = up.clamp(0, n_lev - 1)
    return torch.where(z1 != z0, up, host)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"windows": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        res["windows"][str(g)] = []
        for when in times:
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            rng = torch.Generator(device=device).manual_seed(99)
            r = probe(w, device, rng) | {"when": when, "levels": g}
            res["windows"][str(g)].append(r)
            c = r.get("counts")
            msg = (f"L{g} {when}: fire {r['n_fire']}/{r['n_col']}, box {r['n_fire_box']}/{r['n_box']}, "
                   f"mb {r['mb_mean_fire_box']:.4f}")  # fmt: skip
            if c:
                b, a, ac = c["before"][0], c["after"][0], c["after_cell"][0]
                msg += (f"; moved {r['n_moved']}/{r['n_particles']}; 0-40 m before {b} after {a} "
                        f"({a / b - 1:+.1%}) cell-placed {ac} ({ac / b - 1:+.1%}); at z=0 {r['at_zero_after']}")  # fmt: skip
            print(msg, flush=True)
            del w
    args.out.write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
