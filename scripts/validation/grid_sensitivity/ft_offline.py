"""Task A5A-GRID, step 1: the free-troposphere closure's fields on the A5 grids,
with no particle run.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/ft_offline.py OUT_JSON \
        [--cache DIR] [--grids 40,80,160,240] [--every-hours 6]

Loads the met windows A5 saved (``run_realmet.py --met-cache``; read only), builds
the closure's stack ``(σ_w, σ_uv, T_Lw, T_Luv)`` on each grid with the production
method (``HannaScheme._free_trop_fields``), and samples it on one common set of
heights the way a particle samples it (linear between grid levels, as the
trilinear lookup does), so grids can be compared point for point. The
diffusivity a particle sees is ``K = σ_w(z)² · T_Lw(z)`` from the two sampled
fields. Statistics are over every column of the met box and over the release
neighbourhoods, for points above the boundary layer only (``z > blh``, the
window-midpoint ERA5 boundary-layer height of the column), where the closure is
used. The density drift's ``∂ρ/∂z`` is compared the same way, since it is built
with the same stencil.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
import common  # noqa: E402

DEFAULT_CACHE = Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache")
Z_COMMON = np.arange(20.0, 14_000.0, 10.0)
SITES = {"MHD": (-9.9046, 53.3267), "TAC": (1.1387, 52.5176)}
# K within 5% of the floor counts as at the floor: σ_w and T_Lw are sampled
# separately, so (lerp σ_w)² · lerp T_Lw straddles the floor between levels.
# Height bands (m above ground) for the column statistics; only z > blh counts.
BANDS = ((0.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0), (5000.0, 9000.0), (9000.0, 14000.0))
ABOVE_H = ((0.0, 300.0), (300.0, 1000.0))  # bands measured from blh upwards
K_FLOOR, K_CEIL = 0.1, 50.0


class _Frame:
    """Only ``_grid_bounds`` uses the frame; this study never calls it."""


def window_path(cache: Path, levels: int, when: str) -> Path:
    hits = sorted(cache.glob(f"L{levels}_{when}_*.pt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one L{levels} window at {when} in {cache}, got {hits}")
    return hits[0]


def closure_stack(window) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(stack [4, Z, Y, X], drho_dz [Z, Y, X], levels [Z])`` by the production
    methods, float32 on CPU as the met windows are."""

    from lpdm.turbulence.hanna import HannaScheme

    scheme = HannaScheme()
    # Call the production builder; bypass only the interpolation bounds (no frame).
    orig = HannaScheme._grid_bounds
    HannaScheme._grid_bounds = staticmethod(lambda w, f: None)
    try:
        stack, _ = scheme._free_trop_fields(window, torch.device("cpu"), torch.float32, _Frame())
        dens = scheme._density_fields(window, torch.device("cpu"), torch.float32)
    finally:
        HannaScheme._grid_bounds = orig
    levels = np.asarray(window.metadata.level, dtype=np.float64)
    return stack.numpy(), dens[1].numpy(), levels


def sample(field: np.ndarray, levels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Linear in z between levels, per column: ``[Z, Y, X] -> [len(z), Y, X]``."""

    i = np.clip(np.searchsorted(levels, z) - 1, 0, levels.size - 2)
    f = ((z - levels[i]) / (levels[i + 1] - levels[i])).clip(0.0, 1.0)
    return field[i] * (1 - f)[:, None, None] + field[i + 1] * f[:, None, None]


def nearest(lon: np.ndarray, lat: np.ndarray, site: tuple[float, float]) -> tuple[int, int]:
    return int(np.abs(lat - site[1]).argmin()), int(np.abs(lon - site[0]).argmin())


def one_window(cache: Path, levels: int, when: str) -> dict:
    w = torch.load(window_path(cache, levels, when), weights_only=False)
    stack, drho, lev = closure_stack(w)
    blh = 0.5 * (w.channel("blh")[0][0] + w.channel("blh")[1][0]).numpy()  # [Y, X]
    lon, lat = np.asarray(w.metadata.lon), np.asarray(w.metadata.lat)
    sw = sample(stack[0], lev, Z_COMMON)
    tl = sample(stack[2], lev, Z_COMMON)
    k = sw.astype(np.float64) ** 2 * tl
    dr = sample(drho, lev, Z_COMMON).astype(np.float64)
    above = Z_COMMON[:, None, None] > blh[None]
    out: dict = {"levels": int(lev.size), "when": when, "bands": {}, "above_h": {}, "sites": {}}
    for lo, hi in BANDS:
        m = above & ((lo <= Z_COMMON) & (hi > Z_COMMON))[:, None, None]
        kk = k[m]
        out["bands"][f"{lo:.0f}-{hi:.0f}"] = {
            "mean_K": float(kk.mean()),
            "median_K": float(np.median(kk)),
            "frac_floor": float((kk <= K_FLOOR * 1.05).mean()),
            "p90_K": float(np.percentile(kk, 90)),
            "p99_K": float(np.percentile(kk, 99)),
            "frac_ceil": float((kk >= K_CEIL * 0.9999).mean()),
            "mean_TL": float(tl[m].mean()),
            "n": int(m.sum()),
        }
    zrel = Z_COMMON[:, None, None] - blh[None]
    for lo, hi in ABOVE_H:
        m = (zrel > lo) & (zrel <= hi)
        out["above_h"][f"h+{lo:.0f}-{hi:.0f}"] = {"mean_K": float(k[m].mean()),
                                                  "frac_floor": float((k[m] <= K_FLOOR * 1.05).mean())}  # fmt: skip
    for name, site in SITES.items():
        j, i = nearest(lon, lat, site)
        sl = (slice(None), slice(max(j - 2, 0), j + 3), slice(max(i - 2, 0), i + 3))
        out["sites"][name] = {
            "blh": float(blh[j, i]),
            "K_profile_5x5_mean": k[sl].mean(axis=(1, 2)).tolist(),
            "K_profile_column": k[:, j, i].tolist(),
            "drho_column": dr[:, j, i].tolist(),
        }
    # Grid-point quantities at the site column (no resampling), for profiles.
    out["sites"]["MHD"]["grid_levels"] = lev.tolist()
    j, i = nearest(lon, lat, SITES["MHD"])
    out["sites"]["MHD"]["grid_K"] = (
        stack[0][:, j, i].astype(np.float64) ** 2 * stack[2][:, j, i]
    ).tolist()
    # Whole-box column integral of K above h to 14 km (m3 s-1 per column, mean).
    out["col_int_K_above_h"] = float((np.where(above, k, 0.0).sum(axis=0) * 10.0).mean())
    out["col_int_drho_rel"] = float(np.abs(dr).mean())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"z_common": Z_COMMON.tolist(), "windows": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        res["windows"][str(g)] = []
        for when in times:
            r = one_window(args.cache, g, when)
            res["windows"][str(g)].append(r)
            b = r["bands"]
            print(f"L{g} {when}: " + "  ".join(f"{k} K={v['mean_K']:.3f} fl={v['frac_floor']:.2f}"
                                               for k, v in b.items()), flush=True)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
