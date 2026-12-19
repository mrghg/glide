"""The convergence grades of the A5 study (``scripts/validation/convergence/grading.py``).

The rules are those of docs/validation-plan.md §3 (Tier 0, convergence). These
tests fix what the grading functions compute, on numbers made by hand: a rate
is fitted only over the points above the particle noise, passes within 25% of
the predicted rate, and is "cannot be evaluated" with fewer than three such
points; a setting without a predicted rate passes when its error does not rise
under refinement and the default is within the noise of finer settings.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation" / "convergence")
)

import grading  # noqa: E402


def test_paired_ratio_uses_the_pairing() -> None:
    rng = np.random.default_rng(0)
    common = rng.normal(0.0, 1.0, 400)
    b = 10.0 + common
    a = 1.02 * b + rng.normal(0.0, 0.05, 400)
    paired = grading.paired_ratio(a, b)
    assert paired["rel"] == pytest.approx(0.02, abs=3 * paired["se"])
    assert paired["corr"] > 0.99
    unpaired = grading.unpaired_ratio(a.mean(), a.std(ddof=1) / 20, b.mean(), b.std(ddof=1) / 20)
    assert paired["se"] < 0.1 * unpaired["se"]
    with pytest.raises(ValueError, match="matched"):
        grading.paired_ratio([1.0, 2.0], [1.0])


def test_rate_is_fitted_over_the_points_above_the_noise_only() -> None:
    x = np.array([15.0, 30.0, 60.0, 120.0, 240.0, 480.0])
    err = 1e-4 * x  # first order
    se = np.full(x.size, 2.5e-3)  # 15, 30 and 60 are inside 2 standard errors (5e-3)
    err_noisy = err.copy()
    err_noisy[:3] = [4e-3, -3e-3, 1e-3]  # what noise would put there
    fit = grading.fit_rate(x, err_noisy, se)
    assert fit["evaluable"] and fit["x_used"] == [120.0, 240.0, 480.0]
    assert fit["slope"] == pytest.approx(1.0, abs=1e-9)
    grade = grading.grade_rate(fit, 1.0)
    assert grade["verdict"] == "pass" and grade["allowed"] == [0.75, 1.25]


def test_rate_with_too_few_points_above_the_noise_cannot_be_evaluated() -> None:
    x = np.array([30.0, 60.0, 120.0, 300.0])
    err = np.array([1e-4, 2e-4, 4e-4, 2e-2])
    fit = grading.fit_rate(x, err, np.full(4, 1e-3))
    assert not fit["evaluable"] and fit["n_points"] == 1
    grade = grading.grade_rate(fit, 1.0)
    assert grade["verdict"] == "cannot be evaluated" and "1 point" in grade["reason"]


@pytest.mark.parametrize(
    ("slope", "predicted", "verdict"),
    [(1.249, 1.0, "pass"), (0.751, 1.0, "pass"), (1.251, 1.0, "fail"), (0.749, 1.0, "fail"),
     (-0.376, -0.5, "pass"), (-0.624, -0.5, "pass"), (-0.374, -0.5, "fail"),
     (-0.626, -0.5, "fail"), (2.0, 1.0, "fail"), (1.6, 2.0, "pass")],
)  # fmt: skip
def test_rate_passes_within_a_quarter_of_the_predicted_rate(slope, predicted, verdict) -> None:
    x = np.array([1.0, 2.0, 4.0, 8.0])
    fit = grading.fit_rate(x, x**slope, np.zeros(4), use=np.ones(4, dtype=bool))
    assert fit["slope"] == pytest.approx(slope, abs=1e-9)
    assert grading.grade_rate(fit, predicted)["verdict"] == verdict


def test_slope_uncertainty_follows_the_noise_of_the_points() -> None:
    rng = np.random.default_rng(1)
    x = np.array([60.0, 120.0, 240.0, 480.0, 960.0])
    truth, se = 2e-4 * x, np.full(5, 1e-3)
    slopes = [grading.fit_rate(x, truth + rng.normal(0, 1e-3, 5), se)["slope"] for _ in range(400)]
    one = grading.fit_rate(x, truth, se)
    assert np.std(slopes) == pytest.approx(one["slope_se"], rel=0.3)


def test_finite_reference_fit_recovers_the_order() -> None:
    x = np.array([30.0, 60.0, 90.0, 180.0, 300.0, 450.0, 900.0])
    x_ref = 15.0
    err = -3e-5 * (x**1.0 - x_ref**1.0)
    se = np.full(x.size, 1e-4)
    plain = grading.fit_rate(x, err, se)
    assert plain["slope"] > 1.0  # the log-log slope against a finite reference is biased up
    fit = grading.fit_rate_finite_reference(x, err, se, x_ref)
    assert fit["evaluable"] and fit["slope"] == pytest.approx(1.0, abs=1e-3)


def _refinement(err, se, step, to_finest, production_noise):
    return grading.grade_refinement(
        ["40", "80", "160"], err, se, default="40",
        step={"rel": step[0], "se": step[1]}, to_finest={"rel": to_finest[0], "se": to_finest[1]},
        production_noise=production_noise,
    )  # fmt: skip


def test_refinement_grade_needs_a_falling_error_and_a_default_within_the_noise() -> None:
    # Falls, and the default is inside this study's noise: passes under both readings.
    g = _refinement([0.002, 0.001, 0.0], [0.002, 0.002, 0.0], (0.001, 0.002), (0.002, 0.002), 0.02)
    assert g["falls"] and g["verdict_study_noise"] == "pass"
    assert g["verdict_production_noise"] == "pass"
    # A change the study resolves but one production release would not: the two
    # readings of "the particle noise" disagree, and both are reported.
    g = _refinement([0.010, 0.004, 0.0], [0.001, 0.001, 0.0], (0.006, 0.001), (0.010, 0.001), 0.02)
    assert g["falls"]
    assert g["verdict_study_noise"] == "fail" and g["verdict_production_noise"] == "pass"
    # The error rises under refinement by more than its noise: fails whatever the default.
    g = _refinement([0.002, 0.010, 0.0], [0.001, 0.001, 0.0], (0.0, 0.001), (0.0, 0.001), 0.02)
    assert not g["falls"] and g["rises"]
    assert g["verdict_study_noise"] == "fail" and g["verdict_production_noise"] == "fail"
    # A rise inside the noise is not a rise.
    g = _refinement([0.002, 0.003, 0.0], [0.001, 0.001, 0.0], (0.0, 0.001), (0.0, 0.001), 0.02)
    assert g["falls"]


def test_two_order_fit_separates_a_first_and_a_second_order_term() -> None:
    x = np.array([15.0, 30.0, 60.0, 90.0, 180.0, 300.0, 900.0])
    ref = 15.0
    err = -2e-5 * (x - ref) - 3e-8 * (x**2 - ref**2)
    fit = grading.fit_two_orders(x, err, np.full(x.size, 1e-4), ref)
    assert fit["evaluable"] and fit["n_points"] == 6  # the reference itself carries nothing
    assert fit["first"] == pytest.approx(-2e-5, rel=1e-6)
    assert fit["second"] == pytest.approx(-3e-8, rel=1e-6)
    assert fit["chi2"] == pytest.approx(0.0, abs=1e-12) and fit["dof"] == 4
    assert not grading.fit_two_orders(x[:3], err[:3], np.full(3, 1e-4), ref)["evaluable"]


def test_a_fit_over_errors_of_both_signs_is_flagged() -> None:
    x = np.array([10.0, 25.0, 50.0, 100.0])
    se = np.full(4, 1e-5)
    one_sign = grading.fit_rate(x, -1e-6 * x**2, se)
    both = grading.fit_rate(x, np.array([2e-3, 1e-3, -2e-2, -8e-2]), se)
    assert one_sign["evaluable"] and not one_sign["mixed_signs"]
    assert both["evaluable"] and both["mixed_signs"]
    graded = grading.grade_rate(both, 2.0)
    assert graded["mixed_signs"]
    # an error that changes sign has no slope on logarithmic axes: no rate, whatever the
    # slope of its absolute value happens to be
    assert graded["verdict"] == "cannot be evaluated" and "one sign" in graded["reason"]
    assert grading.grade_rate(one_sign, 2.0)["verdict"] == "pass"
