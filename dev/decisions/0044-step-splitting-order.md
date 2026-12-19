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
- Whether `symmetric` becomes the v1 default is left open: see Status.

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
- `symmetric` costs one extra RK2 advection per step (two extra wind
  evaluations).

**Rejected alternatives.**

- *Advecting with the wind averaged over the heights before and after the
  turbulence step.* Also second order in this column, but it needs the wind at
  both heights at the same horizontal probe, mixing the RK2 in $x$ with a
  trapezoid in $z$; the Strang form keeps each leg an ordinary RK2 at its own
  time and also centres the turbulence column. Not implemented.
- *Turning the forward harness's order round only* (the review's diagnostic).
  It makes the test compare true mirrors, but leaves production's own first-order
  error untouched; the option covers both.

**Status.** Proposed; option added, default `advect_first` unchanged. See the
validation page for the measured size of the effect on the reciprocity cases
and on real footprints, and the open questions.
