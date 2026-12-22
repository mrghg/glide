"""Particles through the convection scheme keep a well-mixed ensemble well mixed.

The criterion: an ensemble distributed in proportion to air mass stays so. The other
convection tests check it for the scheme's transition matrix, applied to layer masses.
Here particles go through the model's own code: the host cell (nearest level), the random
transition draw, the placement in the destination cell (``maybe_convect``), and the
runtime's loop that fires the scheme once per met interval (``lpdm.main._run``).

The reference is the true air mass (total, moist air: what the scheme's layer masses are
built from), never a layer mass of the scheme: the hydrostatic pressure of the sounding on
synthetic columns; on real columns (eight firing columns of 17 January 2024, 12-13 UTC)
the pressure integrated from the surface through ERA5's 137 model levels. Harness,
statistics and design: ``scripts/validation/conv/particle_well_mixed.py``.

Each test starts particles independently in proportion to that mass, 0-15 km, and compares
their shares of six height bins (0-10, 10-40, 40-100, 100-1,000 m, 1-5, 5-15 km) with it:

- after the last event: under the criterion the counts are exactly multinomial, whatever
  the number of events (Pearson's chi-square);
- averaged over many events: the covariance is taken over particles, which are independent.

Every test is at level 1e-4 (``LEVEL``) and the seeds are fixed. Power (derived from the
exact operator, ``design``), for an error that raises one bin's share by b per event, event
after event, so that it accumulates:

========================= ================== ======= ==================== =========
tier                      particles x events b       10-40 m and 40-100 m 0-10 m
========================= ================== ======= ==================== =========
default suite             5e5 x 200          0.5%    >= 0.99              0.36-0.87
slow, CPU                 4e6 x 300          0.15%   1.00                 0.42-0.88
slow, CUDA                3.2e7 x 400        0.05%   1.00                 0.58-0.96
========================= ================== ======= ==================== =========

An error that settles at a wrong but steady state, such as a wrong layer mass, has to be
larger: for power 0.99 the default suite needs a steady departure of 4.5-6.3% in 10-40 m,
2.7-4.5% in 40-100 m or 9-12% in 0-10 m (the slow CPU tier 1.3-1.9%, 0.8-1.5%, 2.6-3.4%).
The exact tests see such errors (``test_convection_mass_layers.py``: 1% in one layer's
mass). They do not see a host cell taken by floor or a row of the draw left unnormalised;
these do. Two errors keep the air mass and so pass the criterion: the forward matrix used
backward, and a particle given its neighbour's column or matrix (every test column is
repeated over a 3 x 3 block); ``test_convection.py`` and ``test_convection_closure.py``
see those.

Times: 3-17 s a case in the default suite (8 threads; 75 s in all), 45-110 s on the slow
CPU tier (10 threads; 15 min in all), 100-130 s on the slow CUDA tier (GH200).

What the option ``convection.emanuel.mass_consistent_layers`` must do is asserted: the
criterion holds. The default configuration (option off: full-layer placement) fails it,
by +1.4% to +6.2% in 10-40 m per event, and the departure accumulates. That is asserted
too, as agreement with the exact operator at its known size, in the tests named
``..._default_...``: they document a known defect, are built from the configuration's own
default, and must be rewritten when that default changes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import torch

from lpdm.config import EmanuelConvectionConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "conv"))
import particle_well_mixed as pwm  # noqa: E402

LEVEL = 1e-4  # of every chi-square test
OPTION = {"mass_consistent_layers": True}
DEFAULT = {"mass_consistent_layers": EmanuelConvectionConfig().mass_consistent_layers}

SLOW = os.environ.get("GLIDE_SLOW_TESTS", "") not in ("", "0", "false", "False")
slow = pytest.mark.skipif(
    not SLOW, reason="minutes on CPU: set GLIDE_SLOW_TESTS=1 (docs/VALIDATION.md §4)"
)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Tier(NamedTuple):
    device: str
    particles: int  # per repetition, over all columns
    events: int
    repetitions: int


FAST = Tier("cpu", 500_000, 200, 1)
SLOW_CPU = Tier("cpu", 500_000, 300, 8)
SLOW_CUDA = Tier("cuda", 4_000_000, 400, 8)
BURN_IN, EVERY = 40, 4  # records after events 44, 48, ...


def _columns(name: str, levels: int):
    """``shallow``/``deep``: the synthetic sounding with a prescribed cloud; ``real``: the
    eight real columns with the clouds the scheme diagnoses."""

    if name == "real":
        return pwm.load_columns(pwm.FIXTURE, f"L{levels}"), None
    return [pwm.synthetic_column(levels)], pwm.CLOUDS[name]


def _run(name: str, levels: int, direction: str, option: dict, tier: Tier, seed: int):
    """``summarise`` of the ensemble, with the exact operator's prediction. Every case has
    its own seeds (50 apart; repetitions 1,000 apart), so no two share a start."""

    seed += 50 * (
        ["shallow", "deep", "real"].index(name)
        + 3 * [40, 240].index(levels)
        + 6 * ["backward", "forward"].index(direction)
    )
    cols, cloud = _columns(name, levels)
    kw = {"backward": direction == "backward", "cloud": cloud, **option}
    scheme = pwm.DirectedConvection(**kw)
    raws = [
        pwm.run_events(
            cols,
            scheme,
            n=tier.particles // len(cols),
            events=tier.events,
            burn_in=BURN_IN,
            every=EVERY,
            seed=seed + 1000 * k,
            device=tier.device,
        )
        for k in range(tier.repetitions)
    ]
    exact = pwm.DirectedConvection(reuse=False, **kw)
    op = pwm.operator_shares(cols, exact, tier.events)
    return pwm.summarise(pwm.pool(raws), pwm.reference_shares(cols), op)


def _table(r: dict) -> str:
    head = f"{'':16}" + "".join(f"{n:>18}" for n in pwm.BIN_NAMES)
    lines = [head]
    for k in ("first", "mean", "final"):
        if k in r:
            cells = "".join(
                f"{100 * a:+10.3f} ±{100 * b:6.3f}"
                for a, b in zip(r[k]["rel"], r[k]["se"], strict=True)
            )
            lines.append(f"{k + ' (%)':16}{cells}   p = {r[k]['p']:.2g}")
            if "operator" in r[k]:
                lines.append(
                    f"{'  operator (%)':16}"
                    + "".join(f"{100 * a:+18.3f}" for a in r[k]["operator"])
                    + f"   p = {r[k]['p_operator']:.2g}"
                )
    return "\n" + "\n".join(lines)


def _assert_well_mixed(r: dict) -> None:
    print(_table(r))
    for k in ("mean", "final"):
        assert r[k]["p"] > LEVEL, f"not well mixed ({k}); departure from air mass:{_table(r)}"


# ---------------------------------------------------------------------------
# The option: the criterion holds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "levels", "direction"),
    [
        ("shallow", 40, "backward"),
        ("shallow", 40, "forward"),
        ("deep", 40, "backward"),
        ("deep", 40, "forward"),
        ("real", 40, "backward"),
        ("deep", 240, "backward"),
    ],
)
def test_option_keeps_a_well_mixed_ensemble_well_mixed(
    name: str, levels: int, direction: str
) -> None:
    _assert_well_mixed(_run(name, levels, direction, OPTION, FAST, seed=100_000))


@slow
@pytest.mark.parametrize(
    "tier", [SLOW_CPU, pytest.param(SLOW_CUDA, marks=cuda)], ids=lambda t: t.device
)
@pytest.mark.parametrize("levels", [40, 240])
@pytest.mark.parametrize("name", ["shallow", "deep", "real"])
@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_option_keeps_a_well_mixed_ensemble_well_mixed_full(
    name: str, levels: int, direction: str, tier: Tier
) -> None:
    _assert_well_mixed(
        _run(
            name,
            levels,
            direction,
            OPTION,
            tier,
            seed={"cpu": 200_000, "cuda": 300_000}[tier.device],
        )
    )


class _CompleteMixing(pwm.DirectedConvection):
    """Every firing column mixes completely in one event: each row of the transition is the
    scheme's own cell masses, so every cell, the ground's and the model top's included,
    sends and receives particles. (No cloud does that: detrainment is zero at the cloud
    top, so the top level never receives a mover.)"""

    def transition_matrices(self, cols, idx, **kw):
        m = self._layer_masses(cols, cols.layer_pressure_pa[idx]).double()
        n_lev = m.shape[1]
        p = (m / m.sum(dim=1, keepdim=True)).unsqueeze(1).expand(-1, n_lev, -1)
        return p.to(cols.pressure_pa.dtype)


def test_every_cell_keeps_its_air_mass_under_complete_mixing() -> None:
    """Host cell, draw and placement from the ground cell to the model top, one event, 40
    levels, 2 million particles, against the true mass: the six bins, and the two halves of
    every host cell (a mover's height within its cell)."""

    col = pwm.synthetic_column(40)
    scheme = _CompleteMixing(cloud=pwm.CLOUDS["deep"], **OPTION)
    raw = pwm.run_events([col], scheme, n=2_000_000, events=1, seed=301, keep_heights=True)
    r = pwm.summarise(raw, pwm.reference_shares([col]))
    print(_table(r))
    assert r["final"]["p"] > LEVEL, _table(r)
    h = col.height
    edges = np.sort(np.concatenate([h, 0.5 * (h[:-1] + h[1:])]))  # 78 half cells
    count = np.histogram(raw["heights"].double().numpy(), edges)[0]
    p = pwm.pressure_at(col, edges)
    expect = count.sum() * (p[:-1] - p[1:]) / (p[0] - p[-1])
    x = float(((count - expect) ** 2 / expect).sum())
    z = (count - expect) / np.sqrt(expect)
    print(
        f"half cells: chi-square {x:.1f} for {count.size - 1}; ground {z[0]:+.2f} SE, top {z[-1]:+.2f}"
    )
    assert pwm.chi2_sf(x, count.size - 1) > LEVEL, z


# ---------------------------------------------------------------------------
# The default configuration: the criterion fails, by what the operator predicts
# ---------------------------------------------------------------------------


# The departure of the 10-40 m share after one event, as a fraction, from the exact operator
# (no sampling) with the default configuration of December 2026. The particles are compared
# with an operator built from the same ``src/``, so only these numbers fix the defect's size.
FIRST_EVENT_10_40_M = {
    ("deep", "backward"): 0.0622,
    ("deep", "forward"): 0.0462,
    ("real", "backward"): 0.0509,
}
# 0.1 percentage point, about 2% of the departure. The value involves no random numbers;
# float32 rounding noise on t, q and p at every level (equal pressures kept equal) moves it
# by less than 0.001 point.
FIRST_EVENT_TOLERANCE = 1e-3


@pytest.mark.parametrize(
    ("name", "levels", "direction"),
    [("deep", 40, "backward"), ("deep", 40, "forward"), ("real", 40, "backward")],
)
def test_default_departs_from_the_criterion_as_the_operator_predicts(
    name: str, levels: int, direction: str
) -> None:
    """A known defect, documented: with the default configuration the ensemble does not stay
    well mixed. One event raises the 10-40 m share by 4.6% to 6.2% in these cases, and
    200 events without turbulence to refill the layers leave 10-40 m with two to three times
    its air mass. Asserted: the criterion is rejected, the particles' departure is the exact
    operator's, and the operator's first event has the known size. When the default
    becomes ``mass_consistent_layers: true`` this test fails and must be rewritten."""

    r = _run(name, levels, direction, DEFAULT, FAST, seed=400_000)
    print(_table(r))
    assert r["mean"]["p"] < 1e-12 and r["first"]["p"] < 1e-12
    assert r["mean"]["rel"][1] > 0.5  # 10-40 m holds more than 1.5 times its share
    for k in ("first", "mean", "final"):
        assert r[k]["p_operator"] > LEVEL, _table(r)
    size, known = float(r["first"]["operator"][1]), FIRST_EVENT_10_40_M[name, direction]
    assert abs(size - known) < FIRST_EVENT_TOLERANCE, (
        f"the default's first event moves the 10-40 m share by {100 * size:+.3f}%, known "
        f"{100 * known:+.2f}%: the defect's size has changed"
    )


# ---------------------------------------------------------------------------
# Through the runtime's loop
# ---------------------------------------------------------------------------


def _model(tmp_path: Path, option: dict, *, static: bool, device: str = "cpu", n: int = 60_000):
    """24 hours of ``lpdm.main._run`` on the real columns, no wind and no turbulence, so one
    convection event an hour is the only transport; the configured scheme, backward."""

    cols, _ = _columns("real", 40)
    raw = pwm.run_model(
        cols,
        tmp_path / f"{'static' if static else 'dynamic'}_{len(list(tmp_path.iterdir()))}",
        n=n,
        releases=2,
        hours=24,
        turbulence=False,
        dt=1800,
        seed=5 if option["mass_consistent_layers"] else 6,
        device=device,
        static=static,
        options={f"convection.emanuel.{k}": v for k, v in option.items()},
    )
    assert raw["runtime"]["mass_consistent_layers"] is option["mass_consistent_layers"]
    assert raw["runtime"]["exponential_events"] == 24
    op = pwm.operator_shares(cols, pwm.DirectedConvection(reuse=False, **option), 24)
    return raw, pwm.summarise({**raw, "events": 24}, pwm.reference_shares(cols), op)


def test_option_stays_well_mixed_through_the_model_on_both_step_paths(tmp_path: Path) -> None:
    """960,000 particles through the cursor loop, 24 events. The dynamic and the static path
    must give the same particles: with every particle active and nothing but convection
    moving them, they make the same draws."""

    z = {}
    for static in (False, True):
        raw, r = _model(tmp_path, OPTION, static=static)
        print(_table(r))
        assert r["final"]["p"] > LEVEL, _table(r)
        z[static] = raw["z"]
    assert np.array_equal(z[False], z[True])


def test_default_departs_through_the_model_as_the_operator_predicts(tmp_path: Path) -> None:
    """The known defect in the model's own loop: after 24 events the shares are those of 24
    applications of the exact operator (see
    ``test_default_departs_from_the_criterion_as_the_operator_predicts``; rewrite both when
    the default changes)."""

    _, r = _model(tmp_path, DEFAULT, static=False)
    print(_table(r))
    assert r["final"]["p"] < 1e-12
    assert r["final"]["p_operator"] > LEVEL, _table(r)


@slow
@cuda
def test_option_stays_well_mixed_through_the_model_on_cuda(tmp_path: Path) -> None:
    for static in (False, True):
        _, r = _model(tmp_path, OPTION, static=static, device="cuda", n=500_000)
        assert r["final"]["p"] > LEVEL, _table(r)
