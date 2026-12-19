"""Exact (deterministic) well-mixed test of the convective redistribution (task CONVFIX).

A mass-proportional ensemble of particles is represented by its mass in fine height
sub-bins of one column. One convection event moves it exactly, as
``EmanuelReducedConvection._redistribute_particles`` moves particles:

- each sub-bin's host layer is its nearest level (the code's rule, at the sub-bin
  midpoint; sub-bin edges include every height midpoint, so no sub-bin straddles two
  host cells);
- the fraction ``P[i, i]`` of host cell i stays where it is;
- the fraction ``P[i, j]`` (j ≠ i) lands in cell j with the placement's distribution,
  evaluated by quadrature on a regular grid of uniform numbers: with the option
  ``mass_consistent_layers``, ``EmanuelReducedConvection._place_in_cell_by_mass``
  itself; without it, the production formula (uniform between levels j-1 and j).

``P`` is the scheme's own transition matrix (``transition_matrices``), backward or
forward. Repeating the event gives the ensemble after several events. The result is
compared with the TRUE air mass in height bins, from a reference pressure profile
given by the caller (ln p interpolated linearly in height between its levels).

No Monte-Carlo noise, so 0–10 m (about 0.1% of a column's mass) is resolved. Used
by ``tests/test_convection_mass_layers.py`` (synthetic columns) and by
``analysis.py wellmixed`` (real January 2024 columns).
"""

from __future__ import annotations

import numpy as np
import torch

BINS_M = (
    (0.0, 10.0),
    (10.0, 40.0),
    (40.0, 100.0),
    (100.0, 300.0),
    (300.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 5000.0),
    (5000.0, 15000.0),
)
N_QUADRATURE = 4000


def _interp_lnp(z_ref: np.ndarray, p_ref: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pressure at heights ``z`` by ln-p interpolation (extrapolation at the ends)."""

    lp = np.log(p_ref)
    j = np.clip(np.searchsorted(z_ref, z) - 1, 0, z_ref.size - 2)
    f = (z - z_ref[j]) / (z_ref[j + 1] - z_ref[j])
    return np.exp(lp[j] + f * (lp[j + 1] - lp[j]))


def sub_bin_edges(heights: np.ndarray, bins=BINS_M, fine_m: float = 0.5) -> np.ndarray:
    """Sub-bin edges: every level, height midpoint and bin edge, plus a fine grid
    (``fine_m`` below 100 m, 5 m to 2 km, 25 m above)."""

    top = float(heights[-1])
    mids = 0.5 * (heights[:-1] + heights[1:])
    fine = np.concatenate(
        [
            np.arange(0.0, 100.0, fine_m),
            np.arange(100.0, 2000.0, 5.0),
            np.arange(2000.0, top, 25.0),
        ]
    )
    edges = np.concatenate([heights, mids, fine, [e for b in bins for e in b if e <= top]])
    edges = np.unique(np.clip(edges, heights[0], top))
    return edges


def host_of(z: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """The code's host rule (`_redistribute_particles`): nearest level, ties upward."""

    n_lev = heights.size
    up = np.clip(np.searchsorted(heights, z), 1, n_lev - 1)
    lo = up - 1
    return np.where((z - heights[lo]) < (heights[up] - z), lo, up)


def placement_matrix(
    heights: np.ndarray,
    layer_pressure: np.ndarray | None,
    edges: np.ndarray,
    n_quad: int = N_QUADRATURE,
) -> np.ndarray:
    """[Z, B] probability that a mover to level j lands in sub-bin b."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    n_lev = heights.size
    u = (np.arange(n_quad) + 0.5) / n_quad
    dest = np.repeat(np.arange(n_lev), n_quad)
    uu = np.tile(u, n_lev)
    if layer_pressure is None:  # production: uniform between levels j-1 and j
        lo = heights[np.clip(dest - 1, 0, None)]
        z = lo + uu * (heights[dest] - lo)
    else:
        h = torch.as_tensor(heights, dtype=torch.float64).unsqueeze(0).expand(dest.size, -1)
        z = (
            EmanuelReducedConvection._place_in_cell_by_mass(
                h,
                torch.as_tensor(layer_pressure, dtype=torch.float64).unsqueeze(0),
                torch.zeros(dest.size, dtype=torch.long),
                torch.as_tensor(dest),
                torch.as_tensor(uu),
            )
            .numpy()
            .astype(np.float64)
        )
    b = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, edges.size - 2)
    out = np.zeros((n_lev, edges.size - 1))
    np.add.at(out, (dest, b), 1.0 / n_quad)
    return out


def evolve(
    mass: np.ndarray,
    edges: np.ndarray,
    heights: np.ndarray,
    prob: np.ndarray,
    place: np.ndarray,
    n_events: int,
) -> list[np.ndarray]:
    """Sub-bin masses after 1..n_events events (list of [B])."""

    centre = 0.5 * (edges[:-1] + edges[1:])
    host = host_of(centre, heights)
    n_lev = heights.size
    onehot = np.zeros((edges.size - 1, n_lev))
    onehot[np.arange(centre.size), host] = 1.0
    stay = np.diag(prob)
    move = prob - np.diag(stay)
    out = []
    m = mass.copy()
    for _ in range(n_events):
        cell = onehot.T @ m  # [Z]
        m = m * stay[host] + (cell @ move) @ place
        out.append(m.copy())
    return out


def bin_shares(mass: np.ndarray, edges: np.ndarray, bins=BINS_M) -> np.ndarray:
    lo, hi = edges[:-1], edges[1:]
    total = mass.sum()
    return np.array([mass[(lo >= a) & (hi <= b)].sum() / total for a, b in bins])


def reference_pressure(h: np.ndarray, p: np.ndarray, z_fix: float = 20.0) -> np.ndarray:
    """Reference pressure on a column's levels, independent of the surface pressure:
    below ``z_fix``, ln p extrapolated linearly in height from the two lowest levels
    at or above it (the reference of task A5A-GRID's ``conv_wellmixed_true``); the
    column's own pressure above."""

    k2 = int((h < z_fix).sum())
    lp = np.log(p)
    slope = (lp[k2 + 1] - lp[k2]) / (h[k2 + 1] - h[k2])
    return np.where(h < z_fix, np.exp(lp[k2] + slope * (h - h[k2])), p)


def true_sub_bin_mass(edges: np.ndarray, z_ref: np.ndarray, p_ref: np.ndarray) -> np.ndarray:
    p = _interp_lnp(z_ref, p_ref, edges)
    return p[:-1] - p[1:]


def column_test(
    heights: np.ndarray,
    prob: np.ndarray,
    layer_pressure: np.ndarray | None,
    z_ref: np.ndarray,
    p_ref: np.ndarray,
    n_events: int = 5,
    bins=BINS_M,
) -> np.ndarray:
    """Relative change of each bin's share against the true air mass, [n_events, nbins]."""

    edges = sub_bin_edges(heights, bins)
    m0 = true_sub_bin_mass(edges, z_ref, p_ref)
    ref = bin_shares(m0, edges, bins)
    place = placement_matrix(heights, layer_pressure, edges)
    res = evolve(m0, edges, heights, prob, place, n_events)
    return np.array([bin_shares(m, edges, bins) / ref - 1.0 for m in res])
