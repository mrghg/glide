"""Particle-noise standard errors from particle-subset footprints (task A7).

A run with ``output_grid.footprint_subsets: K`` writes ``footprint_subset``, the
contribution of each of K disjoint particle subsets with the ordinary weights
(1/n per particle), so that the subsets sum to ``footprint``; the coordinate
``subset_n_particles`` gives the particles n_k in each subset (particle j of a
release is in subset j mod K, so the sizes differ by at most one).

**Statistical basis.** The particles of a release are independent and
identically distributed, and the subsets are fixed before the run, so the K
subset estimates of any quantity linear in the footprint, L (a regional sum, or
the footprint times an emission map),

    Lhat_k = (n / n_k) L_k,     L_k the quantity computed from footprint_subset[k],

are independent and unbiased, with variance sigma^2 / n_k (sigma^2 the
per-particle variance). The run's own value is L = sum_k L_k = sum_k (n_k / n)
Lhat_k, of variance sigma^2 / n. Its standard error is estimated by

    SE^2 = sum_k n_k (Lhat_k - L)^2 / ((K - 1) n),

which is unbiased for any n_k (E[n_k (Lhat_k - L)^2] = sigma^2 (1 - n_k / n),
summing to (K - 1) sigma^2) and, for equal n_k = n / K, is the familiar standard
error of the mean of the K subset estimates, sum_k (Lhat_k - L)^2 / (K (K - 1)).
With K - 1 degrees of freedom, (L - E L) / SE follows Student's t with K - 1
degrees of freedom when the Lhat_k are close to normal (each sums n_k
particles), which gives the interval of `linear_functional_noise`.

This is subsampling into K fixed groups, not resampling. For a smooth
non-linear function of the footprint (a score, a ratio) use
`jackknife_standard_error`, the delete-one-subset jackknife: for a linear
quantity with equal subsets it equals SE above exactly. A bootstrap over the K
subsets (drawing K of them with replacement) is not provided: its variance is
biased low by the factor (K - 1) / K, it has only a few distinct resamples for
the K of order 10 that the storage cost allows, and for a linear quantity it
adds nothing to the exact formula above.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import xarray as xr


def _check_counts(n_k: np.ndarray, n_subsets: int) -> None:
    if n_subsets < 2:
        raise ValueError(f"a standard error needs at least 2 subsets, got {n_subsets}")
    if np.any(n_k <= 0):
        raise ValueError(
            "every subset needs at least one particle (subset_n_particles has a zero); "
            "an empty subset carries no estimate"
        )


def subset_standard_error(
    subset_sums: np.ndarray, subset_n_particles: np.ndarray, axis: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """``(L, SE)`` of a linear quantity from its value in each subset.

    ``subset_sums`` holds L_k, the quantity computed from each subset's
    ``footprint_subset`` (with the ordinary weights, so that they sum to the
    run's value L), along ``axis``; ``subset_n_particles`` holds n_k, broadcast
    against it. Returns L = sum_k L_k and its standard error
    sqrt(sum_k n_k (Lhat_k - L)^2 / ((K - 1) n)), Lhat_k = n L_k / n_k (module
    docstring), with the subset axis removed. Degrees of freedom: K - 1.
    """

    sums = np.asarray(subset_sums, dtype=np.float64)
    counts = np.broadcast_to(np.asarray(subset_n_particles, dtype=np.float64), sums.shape)
    n_subsets = sums.shape[axis]
    _check_counts(counts, n_subsets)
    total = sums.sum(axis=axis, keepdims=True)
    n = counts.sum(axis=axis, keepdims=True)
    lhat = n * sums / counts
    se2 = (counts * (lhat - total) ** 2).sum(axis=axis, keepdims=True) / ((n_subsets - 1) * n)
    return np.squeeze(total, axis=axis), np.sqrt(np.squeeze(se2, axis=axis))


def linear_functional_noise(
    footprint_subset: xr.DataArray,
    weights: xr.DataArray | None = None,
    *,
    sum_dims: Sequence[str] | None = None,
    subset_n_particles: xr.DataArray | None = None,
    confidence: float = 0.95,
) -> xr.Dataset:
    """Estimate, standard error and Student-t interval of a linear functional.

    The functional is ``sum over sum_dims of (footprint * weights)``: with
    ``weights`` an emission map it is the modelled mole fraction (up to the
    unit factors), with ``weights`` a 0/1 region mask a regional sum, and with
    ``weights=None`` the plain sum. ``sum_dims`` defaults to every dimension of
    ``footprint_subset`` except ``release`` and ``subset``. ``subset_n_particles``
    defaults to the coordinate of that name (the store writes it).

    Returns a Dataset with ``estimate`` (equal to the same functional of
    ``footprint``, up to float32 rounding of the stored subsets),
    ``standard_error``, ``ci_lower`` and ``ci_upper`` (the ``confidence``
    interval estimate +- t_{K-1} SE), over the remaining dimensions; the
    attribute ``degrees_of_freedom`` is K - 1.
    """

    from scipy import stats

    if "subset" not in footprint_subset.dims:
        raise ValueError("footprint_subset has no 'subset' dimension")
    counts = subset_n_particles
    if counts is None:
        if "subset_n_particles" not in footprint_subset.coords:
            raise ValueError("pass subset_n_particles: footprint_subset has no such coordinate")
        counts = footprint_subset.coords["subset_n_particles"]
    fs = footprint_subset.astype(np.float64)
    if "subset_n_particles" in fs.coords:
        fs = fs.drop_vars("subset_n_particles")
    if sum_dims is None:
        sum_dims = [d for d in fs.dims if d not in ("release", "subset")]
    product = fs if weights is None else fs * weights
    sums = product.sum(dim=list(sum_dims))
    counts_b, sums_b = xr.broadcast(counts.astype(np.float64), sums)
    sums_b = sums_b.transpose(*[d for d in sums_b.dims if d != "subset"], "subset")
    counts_b = counts_b.transpose(*sums_b.dims)
    estimate, se = subset_standard_error(sums_b.values, counts_b.values, axis=-1)
    n_subsets = int(footprint_subset.sizes["subset"])
    dof = n_subsets - 1
    half = stats.t.ppf(0.5 + 0.5 * confidence, dof) * se
    out_dims = sums_b.dims[:-1]
    coords = {k: v for k, v in sums_b.coords.items() if set(v.dims) <= set(out_dims)}
    out = xr.Dataset(
        {
            "estimate": (out_dims, estimate),
            "standard_error": (out_dims, se),
            "ci_lower": (out_dims, estimate - half),
            "ci_upper": (out_dims, estimate + half),
        },
        coords=coords,
    )
    out.attrs.update(
        degrees_of_freedom=dof,
        confidence=confidence,
        method="K particle subsets: SE^2 = sum_k n_k (Lhat_k - L)^2 / ((K-1) n), "
        "Lhat_k = n L_k / n_k; Student-t interval with K-1 degrees of freedom (lpdm.subset_noise)",
    )
    return out


def jackknife_standard_error(
    func: Callable[[np.ndarray], np.ndarray | float],
    footprint_subset: np.ndarray,
    subset_n_particles: np.ndarray,
    axis: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``(theta, SE)`` of a smooth function of the footprint, by the delete-one-subset jackknife.

    ``footprint_subset`` holds the subset footprints along ``axis`` (one
    release, or anything ``func`` accepts once that axis is removed);
    ``subset_n_particles`` the K subset sizes. ``theta = func(F)`` with F the
    sum of the subsets (the run's footprint); the jackknife replicates are
    ``theta_k = func(F_(-k))`` with ``F_(-k) = n (F - S_k) / (n - n_k)``, the
    footprint estimated without subset k, and
    ``SE^2 = (K - 1) / K * sum_k (theta_k - mean_k theta_k)^2``. For a linear
    ``func`` and equal subset sizes this equals `subset_standard_error` exactly;
    with sizes differing by one (n not a multiple of K) it is the usual
    equal-group jackknife, a close approximation. Like any jackknife it assumes
    ``func`` is smooth near F; it is not suitable for a maximum or a quantile.
    """

    subsets = np.moveaxis(np.asarray(footprint_subset, dtype=np.float64), axis, 0)
    counts = np.asarray(subset_n_particles, dtype=np.float64).reshape(-1)
    n_subsets = subsets.shape[0]
    if counts.shape[0] != n_subsets:
        raise ValueError(f"{counts.shape[0]} subset sizes for {n_subsets} subsets")
    _check_counts(counts, n_subsets)
    full = subsets.sum(axis=0)
    n = counts.sum()
    theta = np.asarray(func(full), dtype=np.float64)
    replicates = np.stack(
        [
            np.asarray(func(n * (full - subsets[k]) / (n - counts[k])), dtype=np.float64)
            for k in range(n_subsets)
        ]
    )
    dev = replicates - replicates.mean(axis=0)
    se = np.sqrt((n_subsets - 1) / n_subsets * (dev**2).sum(axis=0))
    return theta, se
