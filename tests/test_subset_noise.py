"""The particle-subset noise helpers, `lpdm.subset_noise` (task A7).

Synthetic, independent "particles" stand in for a run: each draws a value, the
particles are split into K subsets by the run's rule (j mod K), and the helpers
must reproduce the textbook results. The statistical checks use fixed seeds, so
they are deterministic; each states the probability that a correct
implementation would fail it for a random choice of seed.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from lpdm.release_generator import subset_indices, subset_particle_counts
from lpdm.subset_noise import (
    jackknife_standard_error,
    linear_functional_noise,
    subset_standard_error,
)


def _split(values: np.ndarray, n_subsets: int) -> tuple[np.ndarray, np.ndarray]:
    """Subset sums with the ordinary weights 1/n, and the subset sizes, along the
    last axis (values: (..., n))."""

    n = values.shape[-1]
    idx = subset_indices(n, n_subsets).numpy()
    sums = np.stack([values[..., idx == k].sum(axis=-1) / n for k in range(n_subsets)], axis=-1)
    return sums, subset_particle_counts(n, n_subsets)


def test_equal_subsets_give_the_standard_error_of_the_mean() -> None:
    rng = np.random.default_rng(1)
    values = rng.exponential(size=120)
    sums, counts = _split(values, 8)
    total, se = subset_standard_error(sums, counts)
    estimates = 8 * sums  # each subset's estimate of the mean
    assert total == pytest.approx(values.mean(), rel=1e-12)
    assert se == pytest.approx(estimates.std(ddof=1) / np.sqrt(8), rel=1e-12)


def test_unequal_subsets_are_unbiased_for_the_variance() -> None:
    """n = 103 particles, K = 10 (sizes 11 and 10): the mean of SE^2 over 20,000
    independent runs equals the true variance of the run's value, sigma^2 / n.

    The weighted form is exactly unbiased for any sizes (module docstring). The
    check is a z test on the Monte Carlo mean at 4.5 standard errors: a correct
    implementation fails it with probability about 7e-6 per seed."""

    rng = np.random.default_rng(2)
    n, k, reps = 103, 10, 20_000
    values = rng.exponential(size=(reps, n))  # sigma^2 = 1
    sums, counts = _split(values, k)
    _, se = subset_standard_error(sums, counts)
    se2 = se**2
    z = (se2.mean() - 1.0 / n) / (se2.std(ddof=1) / np.sqrt(reps))
    assert abs(z) < 4.5, z


def test_t_interval_covers_at_its_nominal_rate() -> None:
    """95% intervals from K = 6 subsets of normal particles cover the true mean in
    95% of 20,000 runs (binomial check at 4.5 standard deviations: false-failure
    probability about 7e-6). With the normal quantile instead of t(5) the
    coverage would be about 89%, which the check rejects."""

    rng = np.random.default_rng(3)
    n, k, reps = 60, 6, 20_000
    values = rng.normal(loc=2.0, size=(reps, n))
    sums, counts = _split(values, k)
    fs = xr.DataArray(
        sums,
        dims=("release", "subset"),
        coords={"subset_n_particles": (("release", "subset"), np.broadcast_to(counts, sums.shape))},
    )
    out = linear_functional_noise(fs)
    covered = ((out["ci_lower"] <= 2.0) & (out["ci_upper"] >= 2.0)).values
    p = 0.95
    sd = np.sqrt(p * (1 - p) / reps)
    assert abs(covered.mean() - p) < 4.5 * sd, covered.mean()
    assert out.attrs["degrees_of_freedom"] == k - 1


def test_linear_functional_matches_the_footprint_and_numpy() -> None:
    """With an emission map: the estimate is the same functional of the summed
    footprint, per release, and the standard error is `subset_standard_error` of
    the per-subset functionals."""

    rng = np.random.default_rng(4)
    r, k, t, z, y, x = 2, 5, 3, 2, 4, 6
    sub = rng.exponential(size=(r, k, t, z, y, x)).astype(np.float32)
    counts = np.array([[21, 21, 20, 20, 20], [4, 4, 4, 4, 4]])
    dims = ("release", "subset", "time_ago", "z_bin", "latitude", "longitude")
    fs = xr.DataArray(
        sub,
        dims=dims,
        coords={"subset_n_particles": (("release", "subset"), counts)},
    )
    emissions = xr.DataArray(rng.uniform(size=(y, x)), dims=("latitude", "longitude"))
    out = linear_functional_noise(fs, emissions)
    footprint = fs.astype(np.float64).sum("subset")
    expected = (footprint * emissions).sum(["time_ago", "z_bin", "latitude", "longitude"])
    np.testing.assert_allclose(out["estimate"].values, expected.values, rtol=1e-12)
    per_subset = (sub.astype(np.float64) * emissions.values).sum(axis=(2, 3, 4, 5))
    _, se = subset_standard_error(per_subset, counts)
    np.testing.assert_allclose(out["standard_error"].values, se, rtol=1e-12)
    assert out["estimate"].dims == ("release",)
    # Keeping a dimension: one value per time-ago bin.
    by_age = linear_functional_noise(fs, emissions, sum_dims=["z_bin", "latitude", "longitude"])
    assert by_age["estimate"].dims == ("release", "time_ago")
    np.testing.assert_allclose(by_age["estimate"].sum("time_ago").values, expected.values)


def test_jackknife_equals_the_subset_error_for_a_linear_quantity() -> None:
    rng = np.random.default_rng(5)
    sub = rng.exponential(size=(8, 3, 4))  # (K, y, x)
    counts = np.full(8, 25)
    weights = rng.uniform(size=(3, 4))

    def linear(f):
        return float((f * weights).sum())

    theta, se_jack = jackknife_standard_error(linear, sub, counts, axis=0)
    total, se = subset_standard_error((sub * weights).sum(axis=(1, 2)), counts)
    assert theta == pytest.approx(total, rel=1e-12)
    assert se_jack == pytest.approx(se, rel=1e-10)


def test_jackknife_of_a_ratio_is_close_to_the_delta_method() -> None:
    """A smooth non-linear functional, the share of the total in one cell: the
    jackknife standard error agrees with the delta-method standard error (from
    the subsets' covariance) to within 10% on 1,000 subsets of correlated
    synthetic data (a loose, deterministic check of the replicate formula)."""

    rng = np.random.default_rng(6)
    k = 1000
    a = rng.exponential(size=k)
    b = a + rng.exponential(size=k)  # correlated with a
    sub = np.stack([a, b], axis=1) / k  # (K, 2), ordinary weights
    counts = np.full(k, 7)

    def share(f):
        return f[0] / (f[0] + f[1])

    theta, se_jack = jackknife_standard_error(share, sub, counts, axis=0)
    est = k * sub  # subset estimates of (A, B)
    mean = est.mean(axis=0)
    cov = np.cov(est.T) / k
    s = mean.sum()
    grad = np.array([mean[1] / s**2, -mean[0] / s**2])
    se_delta = float(np.sqrt(grad @ cov @ grad))
    assert theta == pytest.approx(share(sub.sum(axis=0)))
    assert se_jack == pytest.approx(se_delta, rel=0.1)


def test_empty_or_single_subset_is_refused() -> None:
    sums = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="at least one particle"):
        subset_standard_error(sums, np.array([30, 0, 0]))
    with pytest.raises(ValueError, match="at least 2 subsets"):
        subset_standard_error(np.array([1.0]), np.array([30]))
    with pytest.raises(ValueError, match="at least one particle"):
        jackknife_standard_error(lambda f: f.sum(), np.ones((3, 2)), np.array([5, 5, 0]))


def test_sizes_follow_the_subset_axis_whatever_the_shape() -> None:
    """Review M2: with a square input and the subset axis first, 1-D sizes must
    apply along the subset axis, not the trailing one (the earlier broadcast did
    the latter silently)."""

    rng = np.random.default_rng(7)
    sums = rng.exponential(size=(3, 3))  # (K, quantity)
    counts = np.array([10, 20, 70])
    total, se = subset_standard_error(sums, counts, axis=0)
    for q in range(3):
        t_q, se_q = subset_standard_error(sums[:, q], counts)
        assert total[q] == pytest.approx(t_q, rel=1e-12)
        assert se[q] == pytest.approx(se_q, rel=1e-12)
    # Sizes given with the full shape, subset axis also first.
    full = np.broadcast_to(counts[:, None], sums.shape)
    np.testing.assert_allclose(subset_standard_error(sums, full, axis=0)[1], se, rtol=1e-12)
    # Same answer with the subset axis last.
    np.testing.assert_allclose(subset_standard_error(sums.T, counts, axis=-1)[1], se, rtol=1e-12)
    with pytest.raises(ValueError, match="subset sizes"):
        subset_standard_error(sums, np.array([10, 20]), axis=0)
    with pytest.raises(ValueError, match="dimensions"):
        subset_standard_error(sums[None], full, axis=1)


def test_jackknife_refuses_sizes_differing_by_more_than_one() -> None:
    """Review M3: the equal-group jackknife is biased for very unequal sizes, so
    only sizes within one of each other (as a run writes them) are accepted."""

    sub = np.ones((4, 2))
    with pytest.raises(ValueError, match="within one"):
        jackknife_standard_error(lambda f: f.sum(), sub, np.array([1, 5, 50, 200]))
    with pytest.raises(ValueError, match="within one"):
        jackknife_standard_error(lambda f: f.sum(), sub, np.array([10, 10, 10, 12]))
    theta, se = jackknife_standard_error(lambda f: f.sum(), sub, np.array([11, 11, 10, 10]))
    assert theta == pytest.approx(8.0)


def _small_subset_footprint() -> xr.DataArray:
    return xr.DataArray(
        np.array([[1.0, 2.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]),
        dims=("subset", "lon"),
        coords={"lon": np.arange(4.0), "subset_n_particles": ("subset", [5, 5])},
    )


def test_weights_on_a_shifted_grid_are_refused() -> None:
    """A half-cell shift shares no longitudes; it once gave 0 +- 0, interval [0, 0]."""

    fs = _small_subset_footprint()
    on_grid = xr.DataArray(np.ones(4), dims="lon", coords={"lon": fs["lon"].values})
    out = linear_functional_noise(fs, on_grid)
    assert float(out["estimate"]) == pytest.approx(6.0)
    assert float(out["standard_error"]) == pytest.approx(2.0)

    shifted = on_grid.assign_coords(lon=fs["lon"].values + 0.5)
    with pytest.raises(ValueError, match="different coordinates"):
        linear_functional_noise(fs, shifted)
    # A partial overlap is refused too, not silently cropped.
    with pytest.raises(ValueError, match="different coordinates"):
        linear_functional_noise(fs, on_grid.isel(lon=slice(1, None)))


def test_weights_with_missing_values_are_refused() -> None:
    """An all-missing emission map on the right grid once gave 0 +- 0 as well."""

    fs = _small_subset_footprint()
    lon = fs["lon"].values
    all_missing = xr.DataArray(np.full(4, np.nan), dims="lon", coords={"lon": lon})
    one_missing = xr.DataArray(np.array([1.0, np.nan, 1.0, 1.0]), dims="lon", coords={"lon": lon})
    for weights in (all_missing, one_missing):
        with pytest.raises(ValueError, match="missing values"):
            linear_functional_noise(fs, weights)


def test_weights_without_coordinates_or_on_extra_dimensions_still_work() -> None:
    """The check is on shared labelled dimensions only."""

    fs = _small_subset_footprint()
    bare = xr.DataArray(np.ones(4), dims="lon")
    assert float(linear_functional_noise(fs, bare)["estimate"]) == pytest.approx(6.0)
    by_sector = xr.DataArray(
        np.ones((3, 4)), dims=("sector", "lon"), coords={"lon": fs["lon"].values}
    )
    out = linear_functional_noise(fs, by_sector, sum_dims=["lon"])
    assert out["estimate"].shape == (3,)
