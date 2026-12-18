"""Task A5A-GRID, review findings B1/S1 (offline): the convection redistribution
against the TRUE air-mass distribution, with no particle run.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/conv_wellmixed_true.py OUT_JSON \
        [--cache DIR] [--grids 40,80,160,240] [--every-hours 6] [--max-columns 200]

``conv_offline.py`` took "well mixed" as uniform in the window's per-column
pressure on the AGL grid. Below ERA5's lowest model level (about 10 m) that
pressure is constant-extrapolated by the regridding, so p(0 m) is close to
p(10 m) and the reference has almost no air in 0–10 m. Here the reference is
corrected: below 20 m, ln p is extrapolated linearly in height from the two
lowest levels at or above 20 m. Particles are drawn in proportion to that
corrected air mass (a two-component mixture, uniform in corrected pressure over
the column and over the lowest 200 m, with importance weights so the counts are
unbiased and the near-ground bins are well sampled), moved once through the
production ``_redistribute_particles`` and counted in 0–10, 10–40, 0–40,
40–200 m. Four arms, the same particles:

- production matrix (production layer masses), production placement;
- production matrix, movers placed in their layer-mass cell;
- matrix rebuilt from the corrected pressure, production placement;
- matrix rebuilt from the corrected pressure, mass-cell placement.

Also reports p(level 0) − p(level 1) over all columns of each window. This is an
independent Monte-Carlo check of the reviewer's deterministic
``review/real_column_exact.py``.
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
from conv_offline import BOX, _nearest, _nearest_exact  # noqa: E402
from ft_offline import DEFAULT_CACHE, window_path  # noqa: E402

BINS = {"0-10": (0.0, 10.0), "10-40": (10.0, 40.0), "0-40": (0.0, 40.0), "40-200": (40.0, 200.0)}
N_PER_COLUMN = 20000
Z_FIX = 20.0
Z_LOW = 200.0


def corrected_pressure(h: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """ln p extrapolated linearly in z below Z_FIX from the two lowest levels at or above it."""

    k2 = (h < Z_FIX).sum(dim=1)  # first level at or above Z_FIX, per column
    k3 = k2 + 1
    lp = torch.log(p.double())
    z2, z3 = h.double().gather(1, k2[:, None]), h.double().gather(1, k3[:, None])
    l2, l3 = lp.gather(1, k2[:, None]), lp.gather(1, k3[:, None])
    slope = (l3 - l2) / (z3 - z2)
    lp_ex = l2 + slope * (h.double() - z2)
    below = h < Z_FIX
    return torch.where(below, torch.exp(lp_ex), p.double()).to(p.dtype)


def z_of_p(h, p, p_part):
    n_lev = h.shape[1]
    j = torch.searchsorted(-p.contiguous(), -p_part.contiguous()).clamp(1, n_lev - 1)
    pa, pb = p.gather(1, j - 1), p.gather(1, j)
    za, zb = h.gather(1, j - 1), h.gather(1, j)
    return za + (p_part - pa) / (pb - pa) * (zb - za)


def cell_place(hs, z0, z1, rng):
    n_lev = hs.shape[1]
    host = _nearest(hs, z0)
    dest = _nearest_exact(hs, z1, z0, host)
    zd = hs.gather(1, dest[:, None])[:, 0]
    lo = torch.where(
        dest > 0, 0.5 * (hs.gather(1, (dest - 1).clamp(min=0)[:, None])[:, 0] + zd), zd
    )
    hi = torch.where(
        dest < n_lev - 1,
        0.5 * (zd + hs.gather(1, (dest + 1).clamp(max=n_lev - 1)[:, None])[:, 0]),
        zd,
    )
    u = torch.rand(z0.shape[0], generator=rng, device=z0.device)
    return torch.where(z1 != z0, lo + u * (hi - lo), z0)


def probe(window, max_columns: int, rng: torch.Generator) -> dict:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    device = torch.device("cpu")
    conv = EmanuelReducedConvection()
    cols = conv.column_state(window, t_alpha=0.5, device=device, dtype=torch.float32)
    p_all = cols.pressure_pa
    dp01 = (p_all[:, 0] - p_all[:, 1]).double().cpu().numpy() / 100.0
    out = {
        "dp01_hpa": {
            "median": float(np.median(dp01)),
            "max": float(dp01.max()),
            "frac_zero": float((dp01 == 0).mean()),
        }
    }
    hc = cols.height_m
    pc = corrected_pressure(hc, p_all)
    dp01c = (pc[:, 0] - pc[:, 1]).double().cpu().numpy() / 100.0
    out["dp01_corrected_hpa_median"] = float(np.median(dp01c))
    lon = np.asarray(window.metadata.lon)
    lat = np.asarray(window.metadata.lat)
    lon2, lat2 = np.meshgrid(lon, lat)
    in_box = ((lon2 >= BOX["lon"][0]) & (lon2 <= BOX["lon"][1])
              & (lat2 >= BOX["lat"][0]) & (lat2 <= BOX["lat"][1])).ravel()  # fmt: skip
    fires = cols.fires.cpu().numpy()
    idx = np.flatnonzero(fires & in_box)
    if idx.size == 0:
        return out
    if idx.size > max_columns:
        idx = np.sort(np.random.default_rng(0).choice(idx, max_columns, replace=False))
    use = torch.as_tensor(idx, device=device)
    prob_prod = conv.transition_matrices(cols, use)
    prob_corr = conv.transition_matrices(cols._replace(pressure_pa=pc), use)
    h = hc[use]
    p = pc[use].double()  # TRUE (corrected) pressure: the reference
    u_n, n_lev = h.shape
    # Mixture proposal: half uniform in corrected p over the column, half over the lowest Z_LOW.
    p_top, p_sfc = p[:, -1:], p[:, :1]
    p_low = z_to_p(h.double(), p, Z_LOW)
    comp = torch.rand(u_n, N_PER_COLUMN, generator=rng, device=device) < 0.5
    f = torch.rand(u_n, N_PER_COLUMN, generator=rng, device=device, dtype=torch.float64)
    p_part = torch.where(comp, p_sfc + f * (p_low - p_sfc), p_sfc + f * (p_top - p_sfc))
    in_low = p_part >= p_low
    q = 0.5 / (p_sfc - p_top) + 0.5 * in_low / (p_sfc - p_low)
    w = (1.0 / (p_sfc - p_top)) / q  # importance weight against the true air mass
    z = z_of_p(h.double(), p, p_part).float()
    n = u_n * N_PER_COLUMN
    slot = torch.arange(u_n, device=device).repeat_interleave(N_PER_COLUMN)
    hs = h[slot]
    particles = torch.zeros(n, 4, device=device)
    particles[:, 2] = z.reshape(-1)
    w = w.reshape(-1)
    z0 = particles[:, 2].clone()
    arms = {}
    for mname, prob in (("prod_matrix", prob_prod), ("corrected_matrix", prob_corr)):
        gen = torch.Generator(device=device).manual_seed(1234)
        moved, _ = conv._redistribute_particles(
            particles=particles.clone(),
            eligible=torch.ones(n, dtype=torch.bool, device=device),
            particle_col=slot,
            particle_slot=slot,
            height_col=h,
            prob=prob,
            generator=gen,
            device=device,
            dtype=torch.float32,
        )
        z1 = moved[:, 2]
        arms[f"{mname}+prod_placement"] = z1
        arms[f"{mname}+cell_placement"] = cell_place(hs, z0, z1, rng)
    res = {}
    for b, (a, c) in BINS.items():
        m0 = ((z0 >= a) & (z0 < c)).double()
        before = float((w * m0).sum())
        res[b] = {"before_weighted": before}
        for name, zz in arms.items():
            after = float((w * ((zz >= a) & (zz < c)).double()).sum())
            res[b][name] = after / before - 1.0
    # The production-pressure "well mixed" reference (conv_offline.py) against the true one, 0-10 m.
    p_prod = p_all[use].double()
    share_prod = (
        (p_prod[:, 0] - z_to_p(h.double(), p_prod, 10.0)[:, 0]) / (p_prod[:, 0] - p_prod[:, -1])
    ).mean()
    share_true = ((p[:, 0] - z_to_p(h.double(), p, 10.0)[:, 0]) / (p[:, 0] - p[:, -1])).mean()
    out.update(
        {
            "n_columns_probed": int(u_n),
            "n_particles": int(n),
            "rel_change": res,
            "prod_reference_0_10_share_vs_true": float(share_prod / share_true - 1.0),
            "at_zero_after_prod": int((arms["prod_matrix+prod_placement"] == 0).sum()),
        }
    )
    return out


def z_to_p(h, p, z_target: float) -> torch.Tensor:
    """Pressure at height z_target per column, ln p linear in z between levels: [U, 1]."""

    n_lev = h.shape[1]
    j = (h < z_target).sum(dim=1).clamp(1, n_lev - 1)[:, None]
    za, zb = h.gather(1, j - 1), h.gather(1, j)
    la, lb = torch.log(p.gather(1, j - 1)), torch.log(p.gather(1, j))
    return torch.exp(la + (z_target - za) / (zb - za) * (lb - la))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    ap.add_argument("--max-columns", type=int, default=200)
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"windows": {}, "method": __doc__}
    for g in [int(x) for x in args.grids.split(",")]:
        res["windows"][str(g)] = []
        for when in times:
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            rng = torch.Generator().manual_seed(99)
            r = probe(w, args.max_columns, rng) | {"when": when, "levels": g}
            res["windows"][str(g)].append(r)
            msg = f"L{g} {when}: dp01 median {r['dp01_hpa']['median']:.3f} hPa (corrected {r['dp01_corrected_hpa_median']:.3f})"
            if "rel_change" in r:
                rc = r["rel_change"]
                msg += " | " + "; ".join(
                    f"{b}: "
                    + " ".join(
                        f"{k.split('+')[0][:4]}/{k.split('+')[1][:4]} {v:+.2%}"
                        for k, v in rc[b].items()
                        if k != "before_weighted"
                    )
                    for b in ("0-10", "0-40")
                )
                msg += f" | prod-ref 0-10 share vs true {r['prod_reference_0_10_share_vs_true']:+.1%}; at z=0 {r['at_zero_after_prod']}"
            print(msg, flush=True)
            del w
        args.out.write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
