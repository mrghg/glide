# 0044 — The order of advection and turbulence within an outer step (proposed; option added, default unchanged)

**Context.** Each outer step of GLIDE splits the resolved advection $A$ from the
turbulence step $T$ and applies $A$ then $T$, on every path and in both
directions: the advection wind is taken at the height the particle starts the
step at, and the turbulence column is read at the advected position. The
independent review of task A6TABLE (PR #109, 19 Dec 2026) found that this order
produces most of the along-wind pattern in the steady reciprocity test: the
forward reference ran in the same order as the backward run, so the two
directions differed by $\Delta t\ [U(z_S) - U(z_R)]$ per path. Task SPLITORDER
(exploratory, not in the pre-approved list) derived the error of each order,
put the alternatives behind one option and measured them
([docs/validation/step-splitting.md](../../docs/validation/step-splitting.md)).

**Decision (proposed, for Matt's review).**

- Add `simulation.step_splitting: advect_first | turbulence_first | symmetric`,
  default `advect_first` (unchanged behaviour, the same code path, bit-identical
  outputs). `turbulence_first` runs $T$ then $A$ (the exact time reverse of the
  default); `symmetric` runs half of $A$, then $T$, then the other half (Strang
  splitting). On every path: the dynamic path's runtime legs, the static path's
  fold in `HannaScheme._step_core` (a construction-time constant, still one
  graph), the runtime's legs for a scheme that does not fold advection, and the
  forward reciprocity harness. Done in this task.
- The reciprocity test should compare the backward run with its true mirror:
  backward `advect_first` against forward `turbulence_first` (or `symmetric`
  against `symmetric`), not the same order both ways. Left for the human: the
  test file is shared with A6 (PR #109), and changing what it compares changes
  its verdicts.
- The ground, for every arrangement: a crossing of the ground by the resolved
  $w$ during an advection leg is mirrored jointly in $z$ and $w'$ (the smooth
  wall) before the next node and the next sub-step read the position. Under
  `advect_first` the following turbulence step does this at the end of its first
  sub-step. A leg that ends the step (`turbulence_first`, the second half leg of
  `symmetric`) gets the same map right after it
  (`TurbulenceScheme.ground_after_advection`; folded into `_step_core` on the
  static path). Done in this task (commit 36fbc83), after a defect was found
  (below).
- Keep `advect_first` as the default unless `symmetric` can go into the same
  fixture regeneration as the adoption in draft PR #113 (decision 0043), which
  is the human's choice. Production's splitting error measured on real
  footprints at 60 s, after the fixes, is at most about 0.5% in a 0–40 m total
  and 0.15% in a first moment in five receptor-cases. That is within a 1%
  tolerance, so `symmetric` is not needed to meet it there, but adopting it
  after #113 would mean a second regeneration.

**Defects found and fixed in this task.** (1) Found at about 01:50 UTC on 20
December with a diagnostic column: under `turbulence_first` and `symmetric` the
last leg came after the ground reflection, so the resolved $w$ could leave a
node below the ground, where the gridder did not count it (up to 4% of
near-ground particles for $w = 0.03$ m s⁻¹ in a stable column; none under
`advect_first`). (2) Found at about 03:05 UTC by the independent review: on
the static path `HannaScheme._half_leg_alphas` took no shift when the step's
midpoint weight was exactly 0 or 1 (a midpoint on a met timestamp, Δt with
$7200/\Delta t$ odd), so the static and runtime paths disagreed there. Both are
fixed (commit 36fbc83) and tested; the tests fail on the unfixed code. The
first real-meteorology comparison included defect 1. It was repeated after the
fix with the same cases and seeds, and the conclusions rest only on the
repeated runs.

**Rationale** (derivation in [physics.md §6](../../docs/physics.md), "The order of
advection and turbulence"; numbers in the validation page).

- With $U$ depending on height, the backward node positions are the left
  Riemann sum of $U$ over the step heights under `advect_first` and the right
  sum under `turbulence_first`; each differs from the continuous path by
  $\pm\tfrac12\Delta t\ [U(z_n) - U(z_0)]$: first order, opposite signs, a
  boundary term that does not grow with travel time and depends only on the
  current and the release height. `symmetric` is the trapezoid, second order
  (derived; tested exactly with a prescribed vertical path,
  `tests/test_step_splitting.py`).
- Neither one-sided order is more accurate than the other for a backward
  footprint; the reverse order fixes nothing on its own, it only mirrors the
  error.
- Measured in the steady reciprocity cases (three seeds, 60 s; the validation
  page): the same order both ways produces, paired against the true mirror,
  +9.6% near and −2.9% far in the convective upper rows and −3.3% far in the
  stable case, reversed in sign by the reverse order, halved at 30 s; the two
  mirror pairs and `symmetric` against itself agree to 0.1%; the sums do not
  move. The stable low-row far deficit (about −3%) remains in the mirror: it is
  not the splitting.
- Production's own error from the order, backward `advect_first` against
  backward `symmetric` in the same column at 60 s: −1.0% (convective) and
  −1.7% (stable) in the far columns over all rows, +4.5% and +7.8% in the
  upper rows' near columns, 0.1–0.8% in the lowest three rows; half at 30 s.
- Real footprints (January 2024, 16 paired members, MHD 10 m and TAC 185 m,
  day and night; after the fixes): from `advect_first` to `symmetric` the 0–40 m
  total changes by at most 0.53 ± 0.10% (TAC at night) and the first moment by
  at most 0.15%; systematic per-cell changes are up to 0.9%. `turbulence_first`
  moves about twice as far, the other way from production's error. Two of the
  pre-stated expectations failed and survive the fix: a shift of the MHD
  footprint on the 25 January night (+1.6 km under `turbulence_first`; +2.4 km
  before the fix, a third of which was defect 1), and totals up to 1.0%.
  The shift remains with the resolved $w$ set to zero (+3.8 km) and at a second
  seed (+1.5 ± 0.5 km). With $w = 0$ the total changes can come only from the
  turbulence column being read one advection step apart (argued). Whether the
  shift within each age band comes from the column read or from the
  non-telescoping advection-height term is not identified.
- `symmetric` costs one extra RK2 advection per step (two extra wind
  evaluations): +1.7% per step on the CPU static path in the reciprocity
  column (measured); not resolved on the GPU in runs that shared the device.

**Rejected alternatives.**

- *Advecting with the wind averaged over the heights before and after the
  turbulence step.* Also second order in this column, but it needs the wind at
  both heights at the same horizontal probe, mixing the RK2 in $x$ with a
  trapezoid in $z$; the Strang form keeps each leg an ordinary RK2 at its own
  time and also centres the turbulence column. Not implemented.
- *Turning the forward harness's order round only* (the review's diagnostic).
  It makes the test compare true mirrors, but leaves production's own first-order
  error untouched; the option covers both.

**Status.** Proposed; option added, default `advect_first` unchanged (CPU
smoke golden bit-identical; seeded digests of the default path equal to
`main`'s). Both defects of the non-default arrangements are fixed. Left for the
human: (1) whether the reciprocity test compares the true mirror (backward
`advect_first` against forward `turbulence_first`; recommended, it tests
production's backward scheme) or `symmetric` against itself. The test file is
shared with A6 (draft PR #109, the reciprocity tables), whose verdicts would
change. (2) Whether `symmetric` becomes the v1 default. If so, it should join
the fixture regeneration of decision 0043 (draft PR #113) rather than need a
second one.
