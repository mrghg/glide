"""Particle-noise standard errors from particle-subset footprints (task A7).

A run with ``output_grid.footprint_subsets: K`` writes ``footprint_subset``, the
contribution of each of K disjoint particle subsets with the ordinary weights
(1/n per particle), so that the subsets sum to ``footprint``; the coordinate
``subset_n_particles`` gives the particles n_k in each subset (particle j of a
release is in subset j mod K, so the sizes differ by at most one).

**Statistical basis.** Assume the particles of a release are independent and
identically distributed; the subsets are fixed before the run. Then the K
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

**When the assumption fails.** (1) On a seeded CPU run with
``simulation.rng_streams: legacy`` (the default) the first release's particles j
and j + 8 share random numbers (release time and starting velocity;
`lpdm.release_generator.subset_indices`, review S1 of A7, decision 0039). With
K = 2, 4 or 8 each such pair stays in one subset and the subsets remain
independent. With other K and pair correlation rho, E[SE^2] / Var(L) =
(1 - rho / (K - 1)) / (1 + rho) (derived). Measured in a synthetic case built
to make release time matter (task RNGSTREAM, 80 seeds), rho = -0.014 +- 0.005
for an x-weighted sum and consistent with zero otherwise: about 1% on SE at
K = 10. CUDA runs are not affected (measured), and with
``rng_streams: independent`` the coupling is gone (measured). (2) The t interval assumes close-to-normal subset estimates. With few
particles in a subset reaching a quantity, or very skewed contributions (a
single cell, a short time bin), it undercovers: for exponential per-particle
values and n_k <= 26 the measured coverage of a 95% interval was 94.1-94.7%
(review M5), and zero-inflated cell values are worse. A cell or bin that no
particle reaches has SE = 0 and a zero-width interval. Prefer quantities that
many particles (tens per subset) contribute to, such as regional sums or
emission-weighted totals. (3) With bit-rounded storage
(``footprint_keep_mantissa_bits = b``) each stored subset carries its own
relative rounding error of up to 2^-(b+1), which enters SE; it matters only
when the particle noise is that small.

This is subsampling into K fixed groups, not resampling. For a smooth
non-linear function of the footprint (a score, a ratio) use
`jackknife_standard_error`, the delete-one-subset jackknife: for a linear
quantity with equal subsets it equals SE above exactly. A bootstrap over the K
subsets (drawing K of them with replacement) is not provided: its variance is
biased low by the factor (K - 1) / K, it has only a few distinct resamples for
the K of order 10 that the storage cost allows, and for a linear quantity it
adds nothing to the exact formula above.

**Design notes (task A7; moved here from its progress file).**

- *Assignment.* j mod K by generation order, per release
  (`lpdm.release_generator.subset_indices`). Rejected: a random assignment (it
  would consume random numbers or need a generator of its own, and adds nothing
  for exchangeable particles); contiguous blocks (statistically equivalent, but
  round robin keeps the sizes within one without a special case).
- *What is stored.* Each subset's contribution with the ordinary weights 1/n, so
  the subsets sum to ``footprint``. Rejected: storing the K-scaled estimates
  (they would not sum to the footprint, and n not a multiple of K needs
  per-subset factors anyway); deriving ``footprint`` from the subsets (saves a
  scatter, but the footprint would then differ in the last bit from a run
  without subsets).
- *Exactness.* The ordinary footprint keeps its own scatter; each contribution
  also goes, with the same value, into a second accumulator of the same dtype at
  its subset's slice (`FootprintGridder.accumulate_pieces`, through which every
  counting path deposits: endpoint, both trapezoid halves, merged nodes, the
  window-edge split). Both are rounded to float32 at the write, so per cell
  |sum_k S_k - F| <= 2^-24 (sum_k S_k + F) plus the accumulation-order
  difference, about N 2^-53 relative for N contributions in float64 (of order
  N 2^-24 with ``accumulation_dtype: float32``, not tested); with
  ``footprint_keep_mantissa_bits = b`` the bound is 2^-(b+1) (sum_k S_k + F).
- *Sparse output.* ``value_subset`` is stored at the footprint's own entries;
  this is complete because every contribution is non-negative (a cell zero in
  the footprint is zero in every subset), and the writer refuses otherwise.
- *Use downstream.* For Tier 3 linear quantities the t interval above; for
  non-linear DATEM scores `jackknife_standard_error` over the K subsets.
  validation-plan.md speaks of "bootstrap resamples" for Tier 0 reciprocity and
  Tier 3 score intervals; which interval and which K the registered protocol
  names is a decision for A8b.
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
    run's value L), along ``axis``. ``subset_n_particles`` holds n_k: either a
    1-D array of the K sizes, applied along ``axis``, or an array with the same
    number of dimensions as ``subset_sums`` (subset axis also at ``axis``) that
    broadcasts against it. Returns L = sum_k L_k and its standard error
    sqrt(sum_k n_k (Lhat_k - L)^2 / ((K - 1) n)), Lhat_k = n L_k / n_k (module
    docstring), with the subset axis removed. Degrees of freedom: K - 1.
    """

    # The subset axis goes last in both arrays before broadcasting, so 1-D sizes
    # can never be lined up with another axis of the same length (review M2).
    sums = np.moveaxis(np.asarray(subset_sums, dtype=np.float64), axis, -1)
    n_subsets = sums.shape[-1]
    counts = np.asarray(subset_n_particles, dtype=np.float64)
    if counts.ndim == 1:
        if counts.shape[0] != n_subsets:
            raise ValueError(f"{counts.shape[0]} subset sizes for {n_subsets} subsets")
    elif counts.ndim == sums.ndim:
        counts = np.moveaxis(counts, axis, -1)
    else:
        raise ValueError(
            "subset_n_particles must be 1-D (the K sizes) or have the same number of "
            f"dimensions as subset_sums; got {counts.ndim} and {sums.ndim}"
        )
    counts = np.broadcast_to(counts, sums.shape)
    _check_counts(counts, n_subsets)
    total = sums.sum(axis=-1, keepdims=True)
    n = counts.sum(axis=-1, keepdims=True)
    lhat = n * sums / counts
    se2 = (counts * (lhat - total) ** 2).sum(axis=-1, keepdims=True) / ((n_subsets - 1) * n)
    return total[..., 0], np.sqrt(se2[..., 0])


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

    ``weights`` must be on the footprint's own grid: its coordinates on every
    dimension it shares with ``footprint_subset`` must equal the footprint's
    exactly, and it must have no missing values. Either fault raises
    ``ValueError``; nothing is selected, interpolated or filled here.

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
    if weights is None:
        product = fs
    else:
        # A mismatch must not pass silently: xarray's default alignment keeps only
        # the coordinate values the two share, and the sum skips missing values,
        # so a shifted grid or a missing inventory would give 0 +- 0.
        if bool(weights.isnull().any()):
            raise ValueError(
                "weights has missing values; fill or mask them before calling "
                "(a missing emission would be counted as zero)"
            )
        try:
            fs, weights = xr.align(fs, weights, join="exact", copy=False)
        except ValueError as exc:
            raise ValueError(
                "weights and footprint_subset have different coordinates on a shared "
                "dimension; select or regrid the weights onto the footprint grid first"
            ) from exc
        product = fs * weights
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
    with sizes differing by one (n not a multiple of K, as a run writes them) it
    is the usual equal-group jackknife, a close approximation. Sizes that differ
    by more than one are refused: the equal-group formula is then biased (by a
    factor of 2.5 in variance for sizes 1, 5, 50, 200; review M3). Like any
    jackknife it assumes ``func`` is smooth near F; it is not suitable for a
    maximum or a quantile.
    """

    subsets = np.moveaxis(np.asarray(footprint_subset, dtype=np.float64), axis, 0)
    counts = np.asarray(subset_n_particles, dtype=np.float64).reshape(-1)
    n_subsets = subsets.shape[0]
    if counts.shape[0] != n_subsets:
        raise ValueError(f"{counts.shape[0]} subset sizes for {n_subsets} subsets")
    _check_counts(counts, n_subsets)
    if counts.max() - counts.min() > 1:
        raise ValueError(
            "the delete-one-subset jackknife needs subset sizes within one of each other "
            f"(as a run writes them); got sizes from {counts.min():g} to {counts.max():g}"
        )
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
