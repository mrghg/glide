"""The convergence grades of docs/validation-plan.md §3 (Tier 0), made computable.

The plan's rules are not changed here. Its terms are given one meaning each,
fixed before the sweeps were run (docs/validation/convergence-design.md, "Grading"):

- the *error* at a setting is the relative difference from the reference;
- the *particle noise* of an error is its standard error, and an error is
  *above the noise* when it exceeds ``NOISE_SIGMAS`` (2) standard errors;
- a *rate* is the weighted least-squares slope of log |error| against
  log setting over the points above the noise, and passes when it is within
  ``RATE_TOLERANCE`` (25%) of the predicted rate;
- a setting with no predicted rate (sub-step count, vertical levels) passes
  when its error does not rise under refinement and the default sits where
  refining further changes the result by less than the particle noise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

NOISE_SIGMAS = 2.0
RATE_TOLERANCE = 0.25
MIN_POINTS = 3


def paired_ratio(a: Sequence[float], b: Sequence[float]) -> dict:
    """``mean(a) / mean(b) − 1`` from matched samples, with its standard error.

    ``a[i]`` and ``b[i]`` are estimates of the same member (same release seed) at
    two settings. The ratio estimator's standard error is that of the mean of
    ``a − R·b`` over ``mean(b)``, which is right whether or not the pairs are
    correlated; ``corr`` says how much the pairing bought."""

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size < 2:
        raise ValueError("paired_ratio needs two matched samples of two or more members")
    r = a.mean() / b.mean()
    se = float(np.std(a - r * b, ddof=1) / math.sqrt(a.size) / b.mean())
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"rel": float(r - 1.0), "se": se, "n": int(a.size), "corr": corr}


def unpaired_ratio(a: float, a_se: float, b: float, b_se: float) -> dict:
    """``a / b − 1`` of two independent estimates, with its standard error."""

    r = a / b
    return {"rel": float(r - 1.0), "se": float(abs(r) * math.hypot(a_se / a, b_se / b))}


def above_noise(err: Sequence[float], se: Sequence[float]) -> np.ndarray:
    err, se = np.asarray(err, dtype=float), np.asarray(se, dtype=float)
    return np.abs(err) > NOISE_SIGMAS * se


def fit_rate(x: Sequence[float], err: Sequence[float], se: Sequence[float], *,
             use: Sequence[bool] | None = None) -> dict:  # fmt: skip
    """The slope of log |err| against log x over the points above the noise.

    Weighted least squares with weights ``(|err| / se)²`` (the inverse variance
    of log |err|). ``use`` replaces the above-noise selection. With fewer than
    ``MIN_POINTS`` points there is no rate: ``evaluable`` is False."""

    x, err, se = (np.asarray(v, dtype=float) for v in (x, err, se))
    sel = above_noise(err, se) if use is None else np.asarray(use, dtype=bool)
    sel &= (np.abs(err) > 0) & (x > 0)
    signs = np.sign(err[sel])
    out = {"n_points": int(sel.sum()), "x_used": x[sel].tolist(), "evaluable": False,
           "slope": None, "slope_se": None, "prefactor": None,
           "mixed_signs": bool(signs.size and signs.min() != signs.max())}  # fmt: skip
    if sel.sum() < MIN_POINTS:
        return out
    lx, ly = np.log(x[sel]), np.log(np.abs(err[sel]))
    with np.errstate(divide="ignore"):
        w = np.where(se[sel] > 0, (np.abs(err[sel]) / se[sel]) ** 2, 0.0)
    if not np.all(w > 0):  # no noise estimate: equal weights, no slope uncertainty from them
        w = np.ones_like(lx)
        known = False
    else:
        known = True
    sw, sx, sy = w.sum(), (w * lx).sum(), (w * ly).sum()
    sxx, sxy = (w * lx * lx).sum(), (w * lx * ly).sum()
    det = sw * sxx - sx * sx
    slope = (sw * sxy - sx * sy) / det
    icpt = (sy - slope * sx) / sw
    resid = ly - (icpt + slope * lx)
    # Slope uncertainty: from the weights when they are noise estimates, never
    # smaller than the scatter about the line implies.
    se_w = math.sqrt(sw / det) if known else 0.0
    dof = int(sel.sum()) - 2
    se_scatter = math.sqrt((w * resid**2).sum() / dof * sw / det) if dof > 0 else 0.0
    out.update(evaluable=True, slope=float(slope), slope_se=float(max(se_w, se_scatter)),
               prefactor=float(math.exp(icpt)),
               chi2=float((w * resid**2).sum()) if known else None, dof=dof)  # fmt: skip
    return out


def fit_rate_finite_reference(x: Sequence[float], err: Sequence[float], se: Sequence[float],
                              x_ref: float) -> dict:  # fmt: skip
    """Fit ``err = c·(x^p − x_ref^p)``: the error against a reference that is itself
    the scheme at the finite setting ``x_ref``. Over the points above the noise.
    Reported beside ``fit_rate``; it is not the plan's graded slope."""

    from scipy.optimize import curve_fit

    x, err, se = (np.asarray(v, dtype=float) for v in (x, err, se))
    sel = above_noise(err, se) & (x != x_ref)
    out = {"n_points": int(sel.sum()), "evaluable": False, "slope": None, "slope_se": None}
    if sel.sum() < MIN_POINTS:
        return out

    def model(xx, c, p):
        return c * (xx**p - x_ref**p)

    sign = 1.0 if np.median(err[sel]) > 0 else -1.0
    try:
        popt, pcov = curve_fit(model, x[sel], err[sel], p0=(sign * 1e-4, 1.0), sigma=se[sel],
                               absolute_sigma=True, maxfev=20000)  # fmt: skip
    except (RuntimeError, ValueError):
        return out
    out.update(evaluable=True, slope=float(popt[1]), slope_se=float(math.sqrt(pcov[1, 1])),
               prefactor=float(popt[0]))  # fmt: skip
    return out


def fit_two_orders(x: Sequence[float], err: Sequence[float], se: Sequence[float],
                   x_ref: float) -> dict:  # fmt: skip
    """Fit ``err = a·(x − x_ref) + b·(x² − x_ref²)`` by weighted least squares over
    every point (noise-dominated ones included, with their weights): the sizes of
    a first-order and a second-order term against a finite reference. Reported
    beside the graded slope; not part of the grade."""

    x, err, se = (np.asarray(v, dtype=float) for v in (x, err, se))
    keep = (x != x_ref) & (se > 0)
    if keep.sum() < 3:
        return {"evaluable": False}
    a = np.vstack([x[keep] - x_ref, x[keep] ** 2 - x_ref**2]).T / se[keep, None]
    coef, *_ = np.linalg.lstsq(a, err[keep] / se[keep], rcond=None)
    cov = np.linalg.inv(a.T @ a)
    chi2 = float((((err[keep] - coef[0] * (x[keep] - x_ref)
                    - coef[1] * (x[keep] ** 2 - x_ref**2)) / se[keep]) ** 2).sum())  # fmt: skip
    return {"evaluable": True, "first": float(coef[0]), "first_se": float(math.sqrt(cov[0, 0])),
            "second": float(coef[1]), "second_se": float(math.sqrt(cov[1, 1])),
            "chi2": chi2, "dof": int(keep.sum()) - 2, "n_points": int(keep.sum())}  # fmt: skip


def grade_rate(fit: dict, predicted: float) -> dict:
    """Pass when the fitted slope is within 25% of the predicted rate."""

    lo, hi = sorted((predicted * (1 - RATE_TOLERANCE), predicted * (1 + RATE_TOLERANCE)))
    if not fit.get("evaluable"):
        verdict = "cannot be evaluated"
        reason = (f"{fit.get('n_points', 0)} point(s) above the particle noise; "
                  f"a rate needs {MIN_POINTS}")  # fmt: skip
    elif fit.get("mixed_signs"):
        # The plan measures the rate as "the slope of the error against the setting on
        # logarithmic axes". An error that changes sign over the fitted range has no such
        # slope; the slope of its absolute value is kept and reported, not graded.
        verdict = "cannot be evaluated"
        reason = ("the errors above the particle noise do not all have one sign, so the error "
                  "has no slope on logarithmic axes; the slope of its absolute value is "
                  f"{fit['slope']:+.2f} ± {fit['slope_se']:.2f}"
                  + (f" (χ² {fit['chi2']:.0f} on {fit['dof']} degrees of freedom)"
                     if fit.get("chi2") is not None and fit.get("dof") else "")
                  + f", which would lie {'inside' if lo <= fit['slope'] <= hi else 'outside'} "
                  f"the allowed {lo:g} to {hi:g} and is not a rate")  # fmt: skip
    else:
        verdict = "pass" if lo <= fit["slope"] <= hi else "fail"
        reason = (
            f"slope {fit['slope']:+.3f} ± {fit['slope_se']:.3f}; allowed {lo:+.3f} to {hi:+.3f}"
        )
    return {"predicted": predicted, "allowed": [lo, hi], "verdict": verdict, "reason": reason,
            **{k: fit.get(k) for k in ("slope", "slope_se", "n_points", "x_used",
                                       "mixed_signs", "chi2", "dof")}}  # fmt: skip


def grade_refinement(labels: Sequence[str], err: Sequence[float], se: Sequence[float], *,
                     default: str, step: dict, to_finest: dict,
                     production_noise: float) -> dict:  # fmt: skip
    """The plan's rule for a setting without a predicted rate.

    ``labels`` run from coarse to fine and the last is the reference; ``err`` and
    ``se`` are each setting's relative difference from it (0 for the last).
    ``step`` and ``to_finest`` are the default's relative difference from the next
    finer setting and from the finest (``{"rel", "se"}``). ``production_noise``
    is the relative standard error of the observable from one release at the
    production particle count.

    (a) *falls*: |err| does not rise from one refinement to the next by more
    than 2 standard errors of the change. (b) *default*: both of the default's
    differences are below the particle noise, judged twice, because the plan
    does not say which noise: against this study's own (2 standard errors of
    the difference) and against one production release's (2 × its standard
    error)."""

    err, se = np.asarray(err, dtype=float), np.asarray(se, dtype=float)
    rises = []
    for i in range(1, len(labels)):
        rise = abs(err[i]) - abs(err[i - 1])
        if rise > NOISE_SIGMAS * math.hypot(se[i], se[i - 1]):
            rises.append(f"{labels[i - 1]} → {labels[i]}: |error| rises by {rise:.3%}")
    falls = not rises

    def below(d: dict, noise: float) -> bool:
        return abs(d["rel"]) < NOISE_SIGMAS * noise

    study = below(step, step["se"]) and below(to_finest, to_finest["se"])
    production = below(step, production_noise) and below(to_finest, production_noise)

    def verdict(default_ok: bool) -> str:
        return "pass" if falls and default_ok else "fail"

    return {
        "default": default,
        "falls": falls,
        "rises": rises,
        "default_vs_next": step,
        "default_vs_finest": to_finest,
        "production_noise": production_noise,
        "default_within_study_noise": study,
        "default_within_production_noise": production,
        "verdict_study_noise": verdict(study),
        "verdict_production_noise": verdict(production),
    }
