"""Free-troposphere variants for task A5A-GRID, installed through the private
test-only hook ``HannaScheme._ft_fields_override`` (no configuration key; the
production path is untouched when it is None).

- ``reference_grid_override(cache, levels)``: the closure's stack
  ``(σ_w, σ_uv, T_Lw, T_Luv)`` built by the production method on the met window of
  a fixed reference grid (A5's saved windows, read only), then interpolated
  linearly in height, channel by channel, onto the run's grid. A particle samples
  σ_w and T_Lw linearly between levels, so on any run grid it then sees the
  reference grid's profile, except that the corner at a reference level is cut
  where no run level falls on it. When the run grid is the reference grid the
  stack is returned unchanged.
- ``constant_override(k_m2_s, t_l_s)``: K = ``k_m2_s`` everywhere above the
  boundary layer, with T_Lw = T_Luv = ``t_l_s`` and σ_w = σ_uv = √(K/T_L).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def interp_levels(
    stack: torch.Tensor, src_levels: np.ndarray, dst_levels: np.ndarray
) -> torch.Tensor:
    """``[C, Zs, Y, X]`` on ``src_levels`` -> ``[C, Zd, Y, X]`` on ``dst_levels``,
    linear in height, constant beyond the ends."""

    src = np.asarray(src_levels, dtype=np.float64)
    dst = np.asarray(dst_levels, dtype=np.float64)
    if src.shape == dst.shape and np.array_equal(src, dst):
        return stack
    i = np.clip(np.searchsorted(src, dst) - 1, 0, src.size - 2)
    f = np.clip((dst - src[i]) / (src[i + 1] - src[i]), 0.0, 1.0)
    lo = stack[:, torch.as_tensor(i, device=stack.device)]
    hi = stack[:, torch.as_tensor(i + 1, device=stack.device)]
    w = torch.as_tensor(f, device=stack.device, dtype=stack.dtype)[None, :, None, None]
    return lo + (hi - lo) * w


def find_window(cache_dirs: list[Path], levels: int, time_start) -> Path:
    stamp = f"{time_start:%Y%m%dT%H%M}"
    for d in cache_dirs:
        hits = sorted(d.glob(f"L{levels}_{stamp}_*.pt"))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise RuntimeError(f"ambiguous reference windows {hits}")
    raise FileNotFoundError(f"no L{levels} window at {stamp} in {cache_dirs}")


def reference_grid_override(cache_dirs: list[Path], levels: int, log: list | None = None):
    from lpdm.turbulence.hanna import HannaScheme

    def override(scheme, met_window, device, dtype):
        path = find_window(cache_dirs, levels, met_window.metadata.time_start)
        ref_window = torch.load(path, weights_only=False)
        if (np.asarray(ref_window.metadata.lon).shape != np.asarray(met_window.metadata.lon).shape
                or not np.allclose(ref_window.metadata.lon, met_window.metadata.lon)
                or not np.allclose(ref_window.metadata.lat, met_window.metadata.lat)
                or ref_window.metadata.time_start != met_window.metadata.time_start):  # fmt: skip
            raise RuntimeError(f"reference window {path} does not match the run's window")
        ref = HannaScheme()
        ref._ft_fields_override = None  # the closure itself on the reference window
        ref._grid_bounds = lambda w, f: None  # no frame needed for the stack
        stack, _ = ref._free_trop_fields(ref_window, device, dtype, None)
        out = interp_levels(stack, ref_window.metadata.level, met_window.metadata.level)
        if log is not None:
            log.append(path.name)
        return out.contiguous()

    return override


def constant_override(k_m2_s: float = 0.1, t_l_s: float = 100.0):
    sigma = math.sqrt(k_m2_s / t_l_s)

    def override(scheme, met_window, device, dtype):
        shape = met_window.height_agl_m.shape
        s = torch.full(shape, sigma, device=device, dtype=dtype)
        t = torch.full(shape, t_l_s, device=device, dtype=dtype)
        return torch.stack([s, s, t, t], dim=0)

    return override
