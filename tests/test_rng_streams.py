"""Independent random streams for release draws (task RNGSTREAM, `simulation.rng_streams`).

The legacy scheme (default) seeds release i's generator with seed + i, and the run
seeds torch's default generators with seed: on the CPU release 0's times (and
`samples` heights) are the same uniforms that Hanna's random start then turns into
normals, pair (j, j + 8) by pair. The option draws each release's times and heights
from streams of their own. These tests pin both: the coupling is there under
"legacy" (so the tests can see it) and gone under "independent"."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from scipy import stats
from test_main_runtime import AnalyticMetReader, _make_run_config

import lpdm.main as main_mod
from lpdm.config import ConcreteRelease, ReleaseBatch, RunConfig
from lpdm.main import _run, _scheme_kwargs
from lpdm.release_generator import generate_batch_particles
from lpdm.rng_streams import PURPOSE_RELEASE_HEIGHT, PURPOSE_RELEASE_TIME, stream_uniform
from lpdm.turbulence import get_scheme

T0 = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)


def _rel(idx: int, *, seed: int | None, top: float | None = 100.0, n: int = 256, minutes=0):
    return ConcreteRelease(
        release_idx=idx,
        release_time=T0 + timedelta(minutes=minutes),
        lon=0.0,
        lat=0.0,
        alt_agl_m=10.0,
        duration_seconds=600,
        n_particles=n,
        seed=seed,
        alt_top_agl_m=top,
    )


def _gen(*releases: ConcreteRelease, mode: str = "independent", run_seed: int | None = 7, **kw):
    return generate_batch_particles(
        ReleaseBatch(batch_idx=0, releases=tuple(releases)),
        device="cpu",
        rng_streams=mode,
        run_seed=run_seed,
        **kw,
    )


def _times_heights(pb, release_idx: int):
    sel = pb.release_idx == release_idx
    return pb.release_time_offsets_s[sel], pb.particles[sel, 2]


def test_default_is_legacy_and_leaves_the_draws_unchanged() -> None:
    assert _make_run_config().simulation.rng_streams == "legacy"
    batch = ReleaseBatch(batch_idx=0, releases=(_rel(0, seed=7), _rel(1, seed=8, minutes=5)))
    a = generate_batch_particles(batch, device="cpu")
    b = generate_batch_particles(batch, device="cpu", rng_streams="legacy", run_seed=7)
    assert torch.equal(a.particles, b.particles)
    assert torch.equal(a.release_time_offsets_s, b.release_time_offsets_s)


def test_config_validates_the_option() -> None:
    d = _make_run_config().model_dump(mode="json")
    d["simulation"]["rng_streams"] = "independent"
    assert RunConfig.model_validate(d).simulation.rng_streams == "independent"
    d["simulation"]["rng_streams"] = "philox"
    with pytest.raises(ValidationError):
        RunConfig.model_validate(d)
    with pytest.raises(ValueError, match="needs run_seed"):
        _gen(_rel(0, seed=7), run_seed=None)
    with pytest.raises(ValueError, match="rng_streams must be"):
        _gen(_rel(0, seed=7), mode="other")


def test_stream_derivation_is_pinned() -> None:
    """The derivation (SeedSequence -> PCG64 raw outputs -> top 24 bits) is part of
    seeded output: these values must not change with numpy or torch versions."""

    np.testing.assert_array_equal(
        stream_uniform(42, 0, PURPOSE_RELEASE_TIME, 4, 0.0, 1.0).numpy(),
        np.array(
            [0.5700286626815796, 0.9724904894828796, 0.5037700533866882, 0.5425313115119934],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        stream_uniform(42, 3, PURPOSE_RELEASE_HEIGHT, 3, 10.0, 200.0).numpy(),
        np.array([173.3311309814453, 42.36644744873047, 83.76141357421875], dtype=np.float32),
    )


def test_legacy_draws_are_pinned() -> None:
    """The default ("legacy") release draws must not move: pinned values for a
    two-release batch (release 0 with a sampled column, release 1 a point; seeds 7
    and 8), so a change to the legacy path fails here as well as in the golden."""

    pb = _gen(_rel(0, seed=7, n=8), _rel(1, seed=8, n=8, top=None, minutes=5), mode="legacy")
    t0, h0 = _times_heights(pb, 0)
    t1, h1 = _times_heights(pb, 1)
    np.testing.assert_array_equal(
        t0[:4].numpy(),
        np.array(
            [320.9535217285156, 119.28191375732422, 395.5270080566406, 394.1341552734375],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        h0[:4].numpy(),
        np.array(
            [42.87845230102539, 86.61415100097656, 86.94488525390625, 59.58416748046875],
            dtype=np.float32,
        ),
    )
    np.testing.assert_array_equal(
        t1[:4].numpy(),
        np.array(
            [658.75634765625, 807.1776733398438, 867.8461303710938, 477.9181823730469],
            dtype=np.float32,
        ),
    )
    assert torch.all(h1 == 10.0)


def test_independent_streams_are_reproducible_and_depend_on_seed_release_and_purpose() -> None:
    a = _gen(_rel(0, seed=7), run_seed=7)
    b = _gen(_rel(0, seed=7), run_seed=7)
    c = _gen(_rel(0, seed=8), run_seed=8)
    assert torch.equal(a.particles, b.particles)
    assert torch.equal(a.release_time_offsets_s, b.release_time_offsets_s)
    assert not torch.equal(a.release_time_offsets_s, c.release_time_offsets_s)
    # Times and heights are different streams (not the same uniforms rescaled).
    u_t = a.release_time_offsets_s / 600.0
    u_h = (a.particles[:, 2] - 10.0) / 90.0
    assert not torch.allclose(u_t, u_h, atol=1e-3)
    # The draws differ from the legacy ones.
    leg = _gen(_rel(0, seed=7), mode="legacy")
    assert not torch.equal(a.release_time_offsets_s, leg.release_time_offsets_s)


def test_a_release_does_not_depend_on_its_batch_companions() -> None:
    """Release 1's times and heights are the same alone or in a batch of three
    (decision 0036's batch independence), under both schemes."""

    for mode in ("legacy", "independent"):
        alone = _gen(_rel(1, seed=8, minutes=5), mode=mode)
        batch = _gen(
            _rel(0, seed=7), _rel(1, seed=8, minutes=5), _rel(2, seed=9, minutes=9), mode=mode
        )
        t_a, h_a = _times_heights(alone, 1)
        t_b, h_b = _times_heights(batch, 1)
        t_a = t_a + 300.0  # the batch starts 5 minutes before release 1
        assert torch.equal(h_a, h_b)
        assert torch.equal(t_a, t_b)


def test_seeds_s_and_s_plus_1_share_streams_only_under_legacy() -> None:
    """Legacy: release 1 of the run with seed s is release 0 of the run with seed s + 1
    (both seeded s + 1). Independent: the streams derive from (run seed, index)."""

    s = 11
    leg_s = _gen(_rel(0, seed=s), _rel(1, seed=s + 1), mode="legacy", run_seed=s)
    leg_s1 = _gen(_rel(0, seed=s + 1), mode="legacy", run_seed=s + 1)
    assert torch.equal(_times_heights(leg_s, 1)[0], _times_heights(leg_s1, 0)[0])
    ind_s = _gen(_rel(0, seed=s), _rel(1, seed=s + 1), run_seed=s)
    ind_s1 = _gen(_rel(0, seed=s + 1), run_seed=s + 1)
    assert not torch.equal(_times_heights(ind_s, 1)[0], _times_heights(ind_s1, 0)[0])


def test_independent_draws_do_not_touch_the_default_generator_and_subsets_draw_nothing() -> None:
    torch.manual_seed(123)
    state = torch.get_rng_state()
    a = _gen(_rel(0, seed=7, n=103), _rel(1, seed=8, n=103))
    assert torch.equal(torch.get_rng_state(), state)
    b = _gen(_rel(0, seed=7, n=103), _rel(1, seed=8, n=103), n_subsets=10)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(a.particles, b.particles)
    assert torch.equal(a.release_time_offsets_s, b.release_time_offsets_s)
    assert b.subset_idx is not None


def test_independent_draws_are_uniform() -> None:
    """KS test against U[0, 600) and U[10, 100) at n = 20,000 (fixed seeds, chosen
    before the first run; fails at p < 0.001)."""

    pb = _gen(_rel(0, seed=31, n=20_000), run_seed=31)
    t = pb.release_time_offsets_s.numpy().astype(np.float64)
    h = pb.particles[:, 2].numpy().astype(np.float64)
    assert t.min() >= 0.0 and t.max() < 600.0 and h.min() >= 10.0 and h.max() < 100.0
    assert stats.kstest(t, stats.uniform(0.0, 600.0).cdf).pvalue > 1e-3
    assert stats.kstest(h, stats.uniform(10.0, 90.0).cdf).pvalue > 1e-3
    assert abs(stats.pearsonr(t, h).statistic) < 4.0 / np.sqrt(t.size)


# ----------------------------------------------------------------- real runs (CPU)

_CHANNELS = ("u", "v", "w", "blh", "sp", "t", "ustar", "shf")


def _captured_run(tmp_path: Path, mode: str, *, samples: bool, n: int, seed: int = 42):
    """Run `_run` (CPU, Hanna, analytic met) and capture the first batch's release
    offsets, heights and the initial (u', v', w') standard normals."""

    cap: dict = {}
    orig_gen = main_mod.generate_batch_particles

    def gen(batch, **kw):
        pb = orig_gen(batch, **kw)
        cap.setdefault("pb", pb)
        return pb

    cfg = _make_run_config(
        output_uri=str(tmp_path / f"{mode}-{samples}"),
        turbulence_scheme="hanna_1982",
        simulation_length_seconds=900,
        n_particles=n,
        n_time_bins=1,
        release_duration_seconds=600,
        release_alt_agl_m=50.0,
        release_seed=seed,
    )
    d = cfg.model_dump(mode="json")
    d["simulation"]["rng_streams"] = mode
    if samples:
        d["release"] = {
            "kind": "samples",
            "n_particles_per_release": n,
            "seed": seed,
            "samples": [
                {
                    "name": "s0",
                    "lon": 0.0,
                    "lat": 0.0,
                    "start_time": cfg.simulation.start_time.isoformat(),
                    "duration_seconds": 600,
                    "alt_min_agl_m": 10.0,
                    "alt_max_agl_m": 200.0,
                }
            ],
        }
    cfg = RunConfig.model_validate(d)
    reader = AnalyticMetReader(
        coverage_start=cfg.simulation.start_time - timedelta(seconds=900 + 3600),
        coverage_end=cfg.simulation.start_time + timedelta(seconds=3600),
        wind_fn=lambda _: (5.0, 0.0, 0.0),
        channel_names=_CHANNELS,
    )
    scheme = get_scheme("hanna_1982", **_scheme_kwargs(cfg))
    orig_init = scheme.initialize_state

    def init(n_particles, **kw):
        st = orig_init(n_particles, **kw)
        cap.setdefault("state", {k: st[k].clone() for k in ("u_prime", "v_prime")})
        return st

    scheme.initialize_state = init
    main_mod.generate_batch_particles = gen
    try:
        _run(cfg, reader=reader, scheme=scheme)
    finally:
        main_mod.generate_batch_particles = orig_gen
    pb = cap["pb"]
    u = (pb.release_time_offsets_s / 600.0).double().numpy()
    h = ((pb.particles[:, 2] - 10.0) / 190.0).double().numpy()
    return u, h, {k: v.double().numpy() for k, v in cap["state"].items()}


def _coupling(uniform: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """(median Box-Muller identity residual over pairs (j, j + 8), corr(U, |z|),
    corr(U, z) over the second element of each pair, whose angle is its own U)."""

    j = np.arange(uniform.size)
    first = np.where((j % 16) < 8)[0]
    first = first[first + 8 < uniform.size]
    res = np.abs(z[first] ** 2 + z[first + 8] ** 2 + 2.0 * np.log1p(-uniform[first]))
    second = first + 8
    return (
        float(np.median(res)),
        float(np.corrcoef(uniform, np.abs(z))[0, 1]),
        float(np.corrcoef(uniform[second], z[second])[0, 1]),
    )


@pytest.mark.parametrize("samples", [False, True], ids=["point", "samples"])
def test_the_cpu_coupling_is_there_under_legacy_and_gone_under_independent(
    tmp_path: Path, samples: bool
) -> None:
    """Legacy (seed 42, n = 1024): release times fix u' through the exact identity
    u'_j^2 + u'_(j+8)^2 = -2 log(1 - U_j) (measured residual ~1e-7) and corr(U, |u'|)
    ~ 0.33; for `samples` the heights do the same to v'. Independent: the identity
    residual is O(1) (median 1.4 for independent draws) and every correlation is
    within 4 standard errors of zero (1/sqrt(n) = 0.031 for |z|, 0.044 for the
    second elements), a test that the legacy values (0.33, -0.70) fail."""

    n = 1024
    pairs = []
    for mode in ("legacy", "independent"):
        u, h, st = _captured_run(tmp_path, mode, samples=samples, n=n)
        pairs.append((mode, _coupling(u, st["u_prime"])))
        if samples:
            pairs.append((mode, _coupling(h, st["v_prime"])))
    for mode, (median_res, c_abs, c_sign) in pairs:
        if mode == "legacy":
            assert median_res < 1e-4
            assert c_abs > 0.2 and c_sign < -0.5
        else:
            assert median_res > 0.5
            assert abs(c_abs) < 4.0 / np.sqrt(n)
            assert abs(c_sign) < 4.0 / np.sqrt(n // 2)
