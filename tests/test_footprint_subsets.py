"""Particle-subset footprints for noise estimates (task A7, the bootstrap part).

`output_grid.footprint_subsets: K` tags particle j of each release with subset
j mod K and writes `footprint_subset`, each subset's contribution with the
ordinary weights, beside the unchanged `footprint`. These tests check that

* the option is off by default and, off, adds nothing to the store;
* on, the ordinary footprint and the particles are bit-identical to a run with
  it off (the tagging draws no random numbers), on the dynamic and the static
  step path, for both counting rules, with time-ago bins and density weighting;
* the subsets sum to the footprint within the stated float32 bound;
* the assignment does not depend on the batch (a release alone or batched), the
  device or the step path;
* the standard error from the subsets agrees with the scatter of independent
  runs with different seeds (a statistical test with a stated false-failure
  rate), and the same test detects planted faults.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pydantic
import pytest
import torch
import xarray as xr
from scipy import stats
from test_density_weighting import _FrozenTurbulence
from test_main_runtime import (
    AnalyticMetReader,
    _make_periodic_config,
    _make_reader,
    _make_run_config,
)
from test_sample_release import _sample, _samples_config

import lpdm.release_generator as release_generator
from lpdm.config import ConcreteRelease, ReleaseBatch, RunConfig
from lpdm.footprint_gridder import FootprintGridder
from lpdm.local_frame import DEGREES
from lpdm.main import PreflightValidationError, _run, _scheme_kwargs
from lpdm.output_writer import OutputWriter
from lpdm.release_generator import (
    generate_batch_particles,
    subset_indices,
    subset_particle_counts,
)
from lpdm.sparse_footprint import (
    load_sparse_footprint,
    load_sparse_footprint_subsets,
    write_sparse_footprints,
)
from lpdm.subset_noise import linear_functional_noise
from lpdm.turbulence import get_scheme
from lpdm.turbulence.placeholder import PlaceholderConstantOU

U32 = 2.0**-24  # unit roundoff of float32 (round to nearest)
FP_DIMS = ["time_ago", "z_bin", "latitude", "longitude"]


def _with(cfg: RunConfig, **output_grid: object) -> RunConfig:
    data = cfg.model_dump(mode="json")
    for key, value in output_grid.items():
        if key == "position":
            data["output_grid"]["deposition"] = {"position": value}
        else:
            data["output_grid"][key] = value
    return RunConfig.model_validate(data)


def _store(path: Path) -> xr.Dataset:
    return xr.open_zarr(path / "footprints.zarr").load()


def _assert_subsets_sum_to_footprint(ds: xr.Dataset) -> None:
    """Per cell, |sum_k S_k - F| <= u (sum_k S_k + F) + 1e-10 F, u = 2^-24.

    Each contribution goes into the footprint and into one subset with the same
    value, both summed in float64 (the default accumulator), so the two float64
    totals differ only by the order of the additions (about N 2^-53 relative for
    N contributions to a cell, far below 1e-10 here); each is then rounded to
    float32 once (at most u relative). The sum over subsets is taken in float64.
    """

    sub = ds["footprint_subset"].values.astype(np.float64)
    fp = ds["footprint"].values.astype(np.float64)
    total = sub.sum(axis=1)
    bound = U32 * (np.abs(sub).sum(axis=1) + np.abs(fp)) * (1 + 1e-6) + 1e-10 * np.abs(fp)
    excess = np.abs(total - fp) - bound
    assert excess.max() <= 0.0, f"subsets miss the footprint by {excess.max():.3e} over the bound"
    # A cell that is zero in the footprint is zero in every subset (all
    # contributions are non-negative), which the sparse layout relies on.
    assert np.all(sub[np.broadcast_to((fp == 0)[:, None], sub.shape)] == 0)


# ---------------------------------------------------------------------------
# Configuration and the assignment rule
# ---------------------------------------------------------------------------


def test_off_by_default_and_validated() -> None:
    cfg = _make_run_config()
    assert cfg.output_grid.footprint_subsets is None
    for bad in (0, 1, -3):
        with pytest.raises(pydantic.ValidationError):
            _with(cfg, footprint_subsets=bad)
    assert _with(cfg, footprint_subsets=2).output_grid.footprint_subsets == 2


def test_fewer_particles_than_subsets_is_refused(tmp_path: Path) -> None:
    cfg = _with(
        _make_run_config(output_uri=str(tmp_path / "o"), n_particles=7), footprint_subsets=8
    )
    with pytest.raises(PreflightValidationError, match="footprint_subsets"):
        _run(cfg, reader=_make_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.0)))


@pytest.mark.parametrize("n", [1, 2, 7, 8, 9, 100, 130, 1023])
@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_round_robin_assignment_and_counts(n: int, k: int) -> None:
    if n < k:
        with pytest.raises(ValueError, match="cannot fill"):
            subset_indices(n, k)
        return
    idx = subset_indices(n, k)
    assert idx.dtype == torch.int64
    np.testing.assert_array_equal(idx.numpy(), np.arange(n) % k)
    counts = subset_particle_counts(n, k)
    np.testing.assert_array_equal(np.bincount(idx.numpy(), minlength=k), counts)
    assert counts.sum() == n and counts.max() - counts.min() <= (0 if n % k == 0 else 1)


def _release(idx: int, minutes: int, n: int, seed: int) -> ConcreteRelease:
    cfg = _make_run_config()
    return ConcreteRelease(
        release_idx=idx,
        release_time=cfg.simulation.start_time + timedelta(minutes=minutes),
        lon=0.0,
        lat=0.0,
        alt_agl_m=100.0,
        duration_seconds=600,
        n_particles=n,
        seed=seed,
        alt_top_agl_m=300.0,
    )


def test_assignment_independent_of_batch_companions_and_draws_nothing() -> None:
    """A release's subset indices (and particles) are the same alone and behind
    other releases in a batch, and tagging draws no random numbers."""

    target = _release(5, 30, 101, seed=11)
    others = (_release(3, 0, 64, seed=3), _release(4, 10, 250, seed=4))
    alone = generate_batch_particles(ReleaseBatch(0, (target,)), device="cpu", n_subsets=4)
    batched = generate_batch_particles(
        ReleaseBatch(0, (*others, target)), device="cpu", n_subsets=4
    )
    rows = batched.release_idx == 5
    np.testing.assert_array_equal(batched.subset_idx[rows].numpy(), alone.subset_idx.numpy())
    np.testing.assert_array_equal(batched.particles[rows].numpy(), alone.particles.numpy())

    torch.manual_seed(0)
    before = torch.get_rng_state()
    plain = generate_batch_particles(ReleaseBatch(0, (target,)), device="cpu")
    tagged = generate_batch_particles(ReleaseBatch(0, (target,)), device="cpu", n_subsets=4)
    assert torch.equal(torch.get_rng_state(), before)
    assert plain.subset_idx is None
    assert torch.equal(plain.particles, tagged.particles)


# ---------------------------------------------------------------------------
# The gridder
# ---------------------------------------------------------------------------


def _gridder(**kw) -> FootprintGridder:
    return FootprintGridder(
        lon_bounds=(-1.0, 1.0),
        lat_bounds=(-1.0, 1.0),
        z_edges_m=(0.0, 100.0, 1000.0),
        n_time_bins=3,
        n_y=5,
        n_x=6,
        n_releases=2,
        device="cpu",
        dtype=torch.float64,
        frame=DEGREES,
        **kw,
    )


def test_gridder_subsets_sum_to_the_unchanged_footprint() -> None:
    gen = torch.Generator().manual_seed(1)
    n = 500
    xyz = torch.stack(
        [
            torch.rand(n, generator=gen) * 2.4 - 1.2,  # some outside the grid
            torch.rand(n, generator=gen) * 2.4 - 1.2,
            torch.rand(n, generator=gen) * 1200.0,
        ],
        dim=1,
    )
    active = torch.rand(n, generator=gen) > 0.2
    weights = torch.full((n,), 1.0 / 250)
    release_idx = (torch.arange(n) >= 250).long()
    inv_density = torch.rand(n, generator=gen) + 0.5
    pieces = [
        (torch.randint(-1, 4, (n,), generator=gen), torch.rand(n, generator=gen) * 30.0),
        (torch.randint(0, 3, (n,), generator=gen), 15.0),
    ]
    subset_idx = torch.cat([subset_indices(250, 3), subset_indices(250, 3)])
    plain, tagged = _gridder(), _gridder(n_subsets=3, subset_idx=subset_idx)
    for g in (plain, tagged):
        g.accumulate_pieces(xyz, active, weights, release_idx, pieces, inv_density=inv_density)
        g.accumulate(xyz, active, weights, pieces[1][0], release_idx, 7.0)
    assert plain.subset_tensor is None
    assert torch.equal(plain.tensor, tagged.tensor)  # the footprint is untouched
    assert tagged.subset_tensor.shape == (2, 3, 3, 2, 5, 6)
    torch.testing.assert_close(tagged.subset_tensor.sum(dim=1), tagged.tensor, rtol=1e-14, atol=0)
    assert torch.all(tagged.subset_tensor.sum(dim=(0, 2, 3, 4, 5)) > 0)

    with pytest.raises(ValueError, match="rows"):
        tagged.accumulate(
            xyz[:10], active[:10], weights[:10], pieces[1][0][:10], release_idx[:10], 1.0
        )
    with pytest.raises(ValueError, match="together"):
        _gridder(n_subsets=3)


def test_gridder_size_cap_counts_the_subsets(monkeypatch) -> None:
    # One grid is 2 x 3 x 2 x 5 x 6 = 360 cells, 2880 B in float64. With K = 2 the
    # accumulators are 3 x 2880 = 8640 B, and the float32 copy the runtime makes
    # of the subsets for the write adds 2 x 1440 = 2880 B (review M4): 11,520 B.
    monkeypatch.setenv("LPDM_FOOTPRINT_MAX_GIB", str(10_000 / 1024**3))
    _gridder()
    with pytest.raises(MemoryError, match="subset grids"):
        _gridder(n_subsets=2, subset_idx=torch.zeros(4, dtype=torch.int64))
    monkeypatch.setenv("LPDM_FOOTPRINT_MAX_GIB", str(11_600 / 1024**3))
    _gridder(n_subsets=2, subset_idx=torch.zeros(4, dtype=torch.int64))  # just above it


# ---------------------------------------------------------------------------
# Runs on synthetic meteorology
# ---------------------------------------------------------------------------


def _reader(cfg: RunConfig) -> AnalyticMetReader:
    all_releases = [r for b in cfg.expand_to_batches() for r in b.releases]
    earliest = min(r.release_time for r in all_releases)
    latest_end = max(r.release_time + timedelta(seconds=r.duration_seconds) for r in all_releases)
    return AnalyticMetReader(
        coverage_start=earliest - timedelta(seconds=cfg.simulation.length_seconds + 7200),
        coverage_end=latest_end + timedelta(hours=1),
        wind_fn=lambda _: (5.0, 2.0, 0.0),
        channel_names=("u", "v", "w", "blh", "sp", "t", "q"),
        q_kg_kg=0.004,
    )


def _periodic(out: Path, **output_grid: object) -> RunConfig:
    # Three releases of 130 particles (not a multiple of K = 4), two batches.
    cfg = _make_periodic_config(
        output_uri=str(out),
        n_releases=3,
        n_particles_per_release=130,
        max_releases_per_batch=2,
        simulation_length_seconds=3600,
    )
    return _with(cfg, **output_grid)


CASES = [
    # (position, n_time_bins, density_weighting)
    ("endpoint", 1, "none"),
    ("trapezoid", 3, "dry_air"),
    ("trapezoid", 1, "none"),
    ("endpoint", 3, "dry_air"),
]


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize(("position", "n_time_bins", "weighting"), CASES)
def test_option_on_keeps_the_run_and_subsets_sum_to_it(
    tmp_path: Path, monkeypatch, static: bool, position: str, n_time_bins: int, weighting: str
) -> None:
    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "1" if static else "0")
    common = dict(position=position, n_time_bins=n_time_bins, density_weighting=weighting)
    off = _periodic(tmp_path / "off", **common)
    on = _periodic(tmp_path / "on", footprint_subsets=4, **common)
    meta_off = _run(off, reader=_reader(off))
    meta_on = _run(on, reader=_reader(on))
    a, b = _store(tmp_path / "off"), _store(tmp_path / "on")

    # Off: nothing new in the store or the metadata.
    assert "footprint_subset" not in a and "subset" not in a.dims
    assert "subset_n_particles" not in a.coords
    assert "footprint_subsets" not in meta_off
    # On: the footprint, the endpoints and the coordinates are unchanged, bit for bit.
    assert float(a["footprint"].sum()) > 0
    np.testing.assert_array_equal(a["footprint"].values, b["footprint"].values)
    for name in ("endpoint_particles.parquet",):
        assert (tmp_path / "off" / name).read_bytes() == (tmp_path / "on" / name).read_bytes()
    xr.testing.assert_identical(
        a.drop_vars(["footprint"]),
        b.drop_vars(["footprint", "footprint_subset", "subset", "subset_n_particles"]),
    )
    assert b["footprint"].attrs == a["footprint"].attrs

    assert b["footprint_subset"].dims == (
        "release",
        "subset",
        "time_ago",
        "z_bin",
        "latitude",
        "longitude",
    )
    assert b["footprint_subset"].dtype == np.float32
    np.testing.assert_array_equal(b["subset"].values, np.arange(4))
    np.testing.assert_array_equal(b["subset_n_particles"].values, [[33, 33, 32, 32]] * 3)
    assert b["footprint_subset"].attrs["density_weighting"] == weighting
    assert "subset k alone estimates" in b["footprint_subset"].attrs["subset_normalisation"]
    assert meta_on["footprint_subsets"]["n_subsets"] == 4
    _assert_subsets_sum_to_footprint(b)
    per_subset = b["footprint_subset"].sum(FP_DIMS).values
    assert np.all(per_subset > 0)


def test_bit_rounded_store_keeps_the_footprint_and_bounds_the_subset_sum(tmp_path: Path) -> None:
    """Review M1: with `footprint_keep_mantissa_bits = b` each stored value, in
    `footprint` and in every subset, is rounded on its own to b mantissa bits
    (relative error at most 2^-(b+1)), so the subsets sum to the footprint only
    within 2^-(b+1) of the values, not 2^-24. What holds: the footprint is
    bit-identical to the same bit-rounded run without subsets, and per cell
    |sum_k S_k - F| <= 2^-(b+1) (sum_k S_k + F), plus the float64 order term."""

    b = 9
    off = _periodic(tmp_path / "off", footprint_keep_mantissa_bits=b, footprint_zstd_level=3)
    on = _periodic(
        tmp_path / "on", footprint_keep_mantissa_bits=b, footprint_zstd_level=3, footprint_subsets=4
    )
    _run(off, reader=_reader(off))
    _run(on, reader=_reader(on))
    a, d = _store(tmp_path / "off"), _store(tmp_path / "on")
    np.testing.assert_array_equal(a["footprint"].values, d["footprint"].values)
    sub = d["footprint_subset"].values.astype(np.float64)
    fp = d["footprint"].values.astype(np.float64)
    bound = 2.0 ** -(b + 1) * (sub.sum(axis=1) + fp) * (1 + 1e-6) + 1e-10 * fp
    assert np.all(np.abs(sub.sum(axis=1) - fp) <= bound)
    assert "2^-(b+1)" in d["footprint_subset"].attrs["subset_normalisation"]


def test_samples_kind_with_a_height_range(tmp_path: Path) -> None:
    cfg = _samples_config([_sample("a", dur=900), _sample("b", minutes=15, lo=5.0, hi=50.0)], n=50)
    cfg = _with(cfg.with_overrides(output_uri=str(tmp_path / "out")), footprint_subsets=3)
    _run(cfg, reader=_make_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.0)))
    ds = _store(tmp_path / "out")
    np.testing.assert_array_equal(ds["subset_n_particles"].values, [[17, 17, 16]] * 2)
    assert list(ds["site"].values) == ["a", "b"]
    _assert_subsets_sum_to_footprint(ds)


def test_release_alone_or_batched_gives_the_same_subsets(tmp_path: Path) -> None:
    """With no turbulence a particle's path depends only on its own release time,
    so each release's subset footprints must be bit-identical whether its batch
    holds one release or three (the assignment is per release)."""

    runs = {}
    for per_batch in (1, 3):
        out = tmp_path / f"b{per_batch}"
        cfg = _with(
            _make_periodic_config(
                output_uri=str(out),
                n_releases=3,
                n_particles_per_release=130,
                max_releases_per_batch=per_batch,
            ),
            footprint_subsets=4,
        )
        _run(cfg, reader=_reader(cfg), scheme=_FrozenTurbulence())
        runs[per_batch] = _store(out)
    a, b = runs[1], runs[3]
    assert float(a["footprint"].sum()) > 0
    sums = a["footprint_subset"].sum(FP_DIMS).values
    assert np.ptp(sums, axis=1).max() > 0  # the subsets differ (release times)
    np.testing.assert_array_equal(a["footprint"].values, b["footprint"].values)
    np.testing.assert_array_equal(a["footprint_subset"].values, b["footprint_subset"].values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_static_path_matches_and_assignment_is_device_independent(tmp_path: Path) -> None:
    """On CUDA (the static path, eager): the option leaves the footprint unchanged
    to float32 rounding (CUDA's scatter_add_ adds in a varying order) and the
    subsets sum to it within the bound plus that order; the subset index of each
    particle is the same as on the CPU."""

    rel = _release(0, 0, 130, seed=1)
    cpu = generate_batch_particles(ReleaseBatch(0, (rel,)), device="cpu", n_subsets=4)
    gpu = generate_batch_particles(ReleaseBatch(0, (rel,)), device="cuda", n_subsets=4)
    assert gpu.subset_idx.device.type == "cuda"
    assert torch.equal(gpu.subset_idx.cpu(), cpu.subset_idx)

    common = dict(position="trapezoid", n_time_bins=3, density_weighting="dry_air")
    runs = {}
    for name, k in (("off", None), ("on", 4)):
        cfg = _periodic(tmp_path / name, footprint_subsets=k, **common).with_overrides(
            device="cuda"
        )
        meta = _run(cfg, reader=_reader(cfg))
        assert str(meta["runtime"]["device"]).startswith("cuda")
        runs[name] = _store(tmp_path / name)
    a, b = runs["off"]["footprint"].values, runs["on"]["footprint"].values
    np.testing.assert_allclose(b, a, rtol=4 * U32, atol=0)
    _assert_subsets_sum_to_footprint(runs["on"])


def test_sparse_store_carries_the_subsets(tmp_path: Path) -> None:
    cfg = _periodic(tmp_path / "out", footprint_subsets=3, footprint_sparse=True)
    meta = _run(cfg, reader=_reader(cfg))
    dense = _store(tmp_path / "out")
    sparse_path = meta["outputs"]["footprints_sparse"]
    xr.testing.assert_equal(load_sparse_footprint(sparse_path), dense["footprint"])
    sub = load_sparse_footprint_subsets(sparse_path)
    np.testing.assert_array_equal(sub.values, dense["footprint_subset"].values)
    np.testing.assert_array_equal(sub["subset_n_particles"].values, [[44, 43, 43]] * 3)
    assert sub.dims == dense["footprint_subset"].dims


def test_sparse_writer_refuses_subset_values_outside_the_footprint(tmp_path: Path) -> None:
    """Planted fault: a subset value where the footprint is zero cannot be held at
    the footprint's entries; the writer must say so rather than drop it."""

    w = OutputWriter()
    dense = str(tmp_path / "d.zarr")
    w.create_footprint_store(
        dense,
        shape=(1, 1, 1, 2, 2),
        coords={"time_ago": np.arange(1)},
        subset_n_particles=np.array([[5, 5]]),
    )
    fp = torch.tensor([[[[[1.0, 0.0], [0.0, 2.0]]]]])
    sub = torch.zeros(1, 2, 1, 1, 2, 2)
    sub[0, 0, 0, 0, 0, 0] = 1.0
    sub[0, 1, 0, 0, 1, 1] = 2.0
    w.write_footprint_region(dense, fp, release_start=0, release_stop=1, footprint_subset=sub)
    write_sparse_footprints(dense, tmp_path / "ok.zarr")  # consistent: fine
    sub[0, 1, 0, 0, 0, 1] = 0.5  # where the footprint is zero
    w.write_footprint_region(dense, fp, release_start=0, release_stop=1, footprint_subset=sub)
    with pytest.raises(RuntimeError, match="footprint is zero"):
        write_sparse_footprints(dense, tmp_path / "bad.zarr")


def test_store_layout_and_codecs(tmp_path: Path) -> None:
    w = OutputWriter()
    path = str(tmp_path / "s.zarr")
    w.create_footprint_store(
        path,
        shape=(2, 1, 1, 3, 4),
        coords={"time_ago": np.arange(1)},
        attrs={"units": "s"},
        zstd_level=3,
        subset_n_particles=np.array([[3, 2], [3, 2]]),
    )
    import zarr

    group = zarr.open_group(path, mode="r")
    assert group["footprint_subset"].chunks == (1, 1, 1, 1, 3, 4)
    assert group["footprint_subset"].compressors == group["footprint"].compressors
    ds = xr.open_zarr(path)
    assert ds["footprint_subset"].attrs["units"] == "s"
    with pytest.raises(ValueError, match="subset_n_particles"):
        w.create_footprint_store(
            str(tmp_path / "t.zarr"), shape=(2, 1, 1, 3, 4), subset_n_particles=np.ones((3, 2))
        )


# ---------------------------------------------------------------------------
# The standard error against the scatter of independent runs
# ---------------------------------------------------------------------------

K_STAT = 8
ALPHA = 1e-3  # two-sided false-failure probability of the variance-ratio test


class _GroupSharedOU(PlaceholderConstantOU):
    """Planted fault: the K particles j, j+1, ..., j+K-1 (one in each subset) share
    one random path, as if they drew the same random numbers, so the subsets are
    copies of each other (correlated subsets)."""

    def step(self, particles, state, met_window, t_alpha, dt_seconds, active_mask, engine):
        particles, state = super().step(
            particles, state, met_window, t_alpha, dt_seconds, active_mask, engine
        )
        j = torch.arange(particles.shape[0])
        leader = j - j % K_STAT
        particles[:, 2] = particles[leader, 2]
        state["w_prime"] = state["w_prime"][leader].clone()
        return particles, state


def _stat_run(tmp_path: Path, seed: int, scheme=None) -> xr.Dataset:
    out = tmp_path / f"s{seed}"
    cfg = _with(
        _make_run_config(
            output_uri=str(out),
            n_particles=1024,
            release_seed=seed,
            n_time_bins=1,
            simulation_length_seconds=10800,
        ),
        footprint_subsets=K_STAT,
    )
    _run(cfg, reader=_make_reader(cfg, wind_fn=lambda _: (5.0, 0.0, 0.0)), scheme=scheme)
    return _store(out)


def _functional(ds: xr.Dataset) -> xr.DataArray:
    """An emission map on the lowest layer, rising eastward: the modelled signal
    of a surface source (up to unit factors)."""

    lon = ds["longitude"]
    return xr.where(ds["z_bin"] == ds["z_bin"][0], 1.0 + (lon - lon.min()), 0.0)


def _estimates(runs: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    est, se = [], []
    for ds in runs:
        out = linear_functional_noise(ds["footprint_subset"], _functional(ds))
        est.append(float(out["estimate"].isel(release=0)))
        se.append(float(out["standard_error"].isel(release=0)))
    return np.array(est), np.array(se)


def _variance_ratio(est: np.ndarray, se: np.ndarray) -> tuple[float, float, float]:
    """R = (scatter of the M runs' values) / (mean of their subset SE^2).

    Under the null (each SE^2 an unbiased K-1 degree-of-freedom estimate of the
    variance of a run's value, values close to normal, runs independent),
    R ~ F(M - 1, M (K - 1)). Returns R and the two-sided ALPHA acceptance bounds."""

    m = est.size
    with np.errstate(divide="ignore"):  # identical subsets: SE = 0, R = inf
        r = float(np.var(est, ddof=1) / np.mean(se**2))
    print(
        f"variance ratio {r:.4g} (M={m}); mean SE {se.mean():.4g}, sd of values {est.std(ddof=1):.4g}"
    )
    lo, hi = stats.f.ppf([ALPHA / 2, 1 - ALPHA / 2], m - 1, m * (K_STAT - 1))
    return r, float(lo), float(hi)


def test_subset_standard_error_matches_the_scatter_of_independent_runs(
    tmp_path: Path, monkeypatch
) -> None:
    """30 runs with different seeds (all of the randomness: release times and
    turbulence). The scatter of their values of a linear functional must agree
    with the mean of their K = 8 subset standard errors: the variance ratio lies
    inside the two-sided 0.1% bounds of F(29, 210). A correct model fails this
    with probability 0.001 per choice of seeds; the seeds were fixed before the
    test was first run and have not been changed.

    The same test must then reject three planted faults: correlated subsets
    (the K particles of a group share one random path), every particle in
    subset 0, and a normalisation slip (each subset's sum taken as an estimate
    of the footprint, without the factor n / n_k)."""

    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "0")
    runs = [_stat_run(tmp_path, 1000 + i) for i in range(30)]
    est, se = _estimates(runs)
    # The estimate is the footprint's own functional.
    fp_value = float((runs[0]["footprint"].astype(np.float64) * _functional(runs[0])).sum())
    assert est[0] == pytest.approx(fp_value, rel=1e-6)
    assert np.all(se > 0) and np.all(se < 0.2 * est)
    r, lo, hi = _variance_ratio(est, se)
    assert lo < r < hi, f"variance ratio {r:.3f} outside [{lo:.3f}, {hi:.3f}]"

    # Planted fault 3, on the same runs: SE from the raw subset sums.
    raw_se = []
    for ds in runs:
        sums = (ds["footprint_subset"].astype(np.float64) * _functional(ds)).sum(FP_DIMS)
        raw_se.append(float(sums.isel(release=0).std(ddof=1)) / np.sqrt(K_STAT))
    r3, _, hi3 = _variance_ratio(est, np.array(raw_se))
    assert r3 > hi3, f"normalisation slip not detected: ratio {r3:.3f}"

    # Planted fault 1: correlated subsets (fewer runs suffice, the effect is large).
    shared = [_stat_run(tmp_path / "shared", 2000 + i, scheme=_GroupSharedOU()) for i in range(8)]
    r1, _, hi1 = _variance_ratio(*_estimates(shared))
    assert r1 > hi1, f"correlated subsets not detected: ratio {r1:.3f}"

    # Planted fault 2: every particle in subset 0 (the store still claims equal sizes).
    monkeypatch.setattr(
        release_generator, "subset_indices", lambda n, k: torch.zeros(n, dtype=torch.int64)
    )
    lumped = [_stat_run(tmp_path / "lumped", 3000 + i) for i in range(8)]
    r2, lo2, _ = _variance_ratio(*_estimates(lumped))
    assert r2 < lo2, f"all-in-one-subset not detected: ratio {r2:.3f}"


HANNA_CHANNELS = ("u", "v", "w", "blh", "sp", "t", "q", "ustar", "shf")


def _hanna_run(tmp_path: Path, seed: int, k: int) -> xr.Dataset:
    out = tmp_path / f"h{seed}"
    cfg = _make_run_config(
        output_uri=str(out),
        n_particles=503,  # not a multiple of K: sizes 51 and 50
        release_seed=seed,
        n_time_bins=1,
        simulation_length_seconds=3600,
        release_duration_seconds=1800,
    )
    data = cfg.model_dump(mode="json")
    data["output_grid"]["footprint_subsets"] = k
    data["turbulence"]["scheme"] = "hanna_1982"
    cfg = RunConfig.model_validate(data)
    reader = AnalyticMetReader(
        coverage_start=cfg.simulation.start_time - timedelta(seconds=3600 + 7200),
        coverage_end=cfg.simulation.start_time + timedelta(seconds=1800 + 3600),
        wind_fn=lambda _: (5.0, 1.0, 0.0),
        channel_names=HANNA_CHANNELS,
        q_kg_kg=0.004,
    )
    _run(cfg, reader=reader, scheme=get_scheme("hanna_1982", **_scheme_kwargs(cfg)))
    return _store(out)


def test_subset_standard_error_with_hanna_and_k_not_dividing_8(tmp_path: Path, monkeypatch) -> None:
    """The same variance-ratio test with the production turbulence scheme (Hanna,
    random start, horizontal turbulence) and K = 10, which does not divide 8.

    On seeded CPU runs the first release shares its random stream with torch's
    default generator, so the release times of particles j and j + 8 and their
    starting velocities come from the same uniforms (review S1, pre-existing;
    README "Particle-subset footprints"). With K = 10 such pairs fall in
    different subsets. The coupling is argued to be small (the starting velocity
    is forgotten within T_L), and this test is not expected to detect it: it
    catches an error of the subset standard error above about 50%, at a
    false-failure probability of 0.001 per choice of seeds. The seeds (4000 to
    4029) were fixed before the test was first run and have not been changed."""

    monkeypatch.setenv("GLIDE_STATIC_SUBSTEPS", "0")
    k = 10
    runs = [_hanna_run(tmp_path, 4000 + i, k) for i in range(30)]
    np.testing.assert_array_equal(runs[0]["subset_n_particles"].values, [[51] * 3 + [50] * 7])
    est, se = _estimates(runs)
    m = est.size
    with np.errstate(divide="ignore"):
        r = float(np.var(est, ddof=1) / np.mean(se**2))
    lo, hi = stats.f.ppf([ALPHA / 2, 1 - ALPHA / 2], m - 1, m * (k - 1))
    print(f"Hanna K=10: variance ratio {r:.4g}, bounds [{lo:.3f}, {hi:.3f}]")
    assert lo < r < hi, f"variance ratio {r:.3f} outside [{lo:.3f}, {hi:.3f}]"
