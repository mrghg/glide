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
  is the human's choice. Production's splitting error on real footprints at
  60 s, after the fixes, has point estimates of at most about 0.5% in a 0–40 m
  total and 0.3 km (0.15%) or 0.7–0.8 km (0.10–0.12%) in a first moment in five
  receptor-cases: below 1%. The per-cell systematic rms reaches
  0.85 ± 0.20% and approaches 1%. This is not a bound (one seed per case, two
  January days, eager CUDA only). So `symmetric` is not needed to meet 1% on
  totals there, but adopting it after #113 would mean a second regeneration.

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
  stable case, reversed in sign by the reverse order, halved at 30 s. Against
  the true mirror the pattern falls to within noise; it does not vanish
  (+3.6 ± 2.8% remains in the convective upper rows near the receptor).
  `symmetric` against itself agrees with the mirror to 0.1%, and the two mirror
  pairs agree with each other to 0.4%. The sums do not move. The stable low-row
  far residual of −3.2 ± 1.5% (t = 2.1 on 2 dof, per seed −4.6, −4.7, −0.2%) is
  not significant; it is common to every splitting-consistent pairing, so it is
  not the splitting.
- Production's own error from the order, backward `advect_first` against
  backward `symmetric` in the same column at 60 s: −1.0% (convective) and
  −1.7% (stable) in the far columns over all rows, +4.5% and +7.8% in the
  upper rows' near columns, 0.1–0.8% in the lowest three rows; half at 30 s.
- Real footprints (January 2024, 16 paired members, MHD 10 m and TAC 185 m,
  day and night; after the fixes): from `advect_first` to `symmetric` the 0–40 m
  total changes by at most 0.53 ± 0.10% (TAC at night) and the first moment by
  at most 0.32 km (0.15%, at 1.9 SE); systematic per-cell changes reach
  0.85 ± 0.20%. `turbulence_first` moves about twice as far, the other way from
  production's error. The two estimators of production's error (minus
  `symmetric` − `advect_first`, and minus half of `turbulence_first` −
  `advect_first`) disagree at 2.3–2.6 SE in two of the five receptor-cases (MHD
  and TAC by day on 17 January): a part of the difference between the orders,
  up to about 0.1%, that is not antisymmetric. Two of the
  pre-stated expectations failed and survive the fix: a shift of the MHD
  footprint on the 25 January night (+1.6 km under `turbulence_first`; +2.4 km
  before the fix, a third of which was defect 1), and totals up to 1.0%.
  The shift remains with the resolved $w$ set to zero (+3.8 km) and at a second
  seed (+1.5 ± 0.5 km). Its mechanism is mostly identified, by the PR's
  independent reviewer (measured; I reproduced it): it is the order term
  itself. `turbulence_first` particles end about 1 km further upwind at 6 h,
  with unchanged heights. About 0.6–0.7 km of that is the telescoped term, from
  12 m s⁻¹ at the receptor and 22 m s⁻¹ upstream; the rest does not telescope.
  In the footprint it is about half a re-weighting of the 0–3 h near field
  (attributed by argument to the column read, one advection step apart) and half
  a within-band shift growing with age. The prediction of no shift failed
  because it assumed the same near-ground wind at both ends of the path.
- `symmetric` costs one extra RK2 advection per step (two extra wind
  evaluations): +1.7% per step on the CPU static path in the reciprocity
  column (measured; paired SE 0.55%); not resolved on the GPU in runs that
  shared the device.

**Rejected alternatives.**

- *Advecting with the wind averaged over the heights before and after the
  turbulence step.* Also second order in this column, but it needs the wind at
  both heights at the same horizontal probe, mixing the RK2 in $x$ with a
  trapezoid in $z$; the Strang form keeps each leg an ordinary RK2 at its own
  time and also centres the turbulence column. Not implemented.
- *Turning the forward harness's order round only* (the review's diagnostic).
  It makes the test compare true mirrors, but leaves production's own first-order
  error untouched; the option covers both.

**Proposed addition to the evidence (task COMBO, 21 Dec 2026; status unchanged).** From
`docs/validation/options-and-step-order.md` (draft PR #115; M measured):
- `symmetric` with all four options of 0043 on: no interaction beyond 3 SE in any
  receptor-case (I on the 0–40 m total from −0.01% to +0.21%; mean +0.11 ± 0.03%, post
  hoc); totals within ±0.33% and first moments within 0.16% in six cases with their own
  seeds; near-receptor sources change by up to +5.6% (Tacolneston 185 m at night, as
  without the options) and −1.5% (Mace Head, 25 January; no options-off arm for that
  case) (M).
- *Not checked* above is now checked: all four + `symmetric` on the compiled CUDA path
  ran to completion (smoke, seed 42: `compiles=2`, no graph break or recompile; cold
  compile 16.0 min), and so did all four + `advect_first` (M).
- Reciprocity with all four on is `half` alone in the harness (records identical to the
  step-order study's `half` ones); at four seeds, `advect_first` against
  `turbulence_first` and `symmetric` against itself agree within 0.01 and within 2 SE of
  the exact null in each case (M).
- Sub-steps with all four on, two cases with their own seeds (a stable night and a day at
  three receptors): 32 within 0.3% of 128 under both orders as point estimates (at two
  receptors the 2-SE intervals pass 0.3%); D = r_SYM − r_AV within 2 SE, |D| ≤ 0.14%,
  not resolved (M).
- Near-receptor change at Tacolneston 185 m (follow-up, 21 Dec 22:15 UTC; all four on;
  0–40 m within 50 km): on the 17 January night `turbulence_first` mirrors
  `advect_first` about `symmetric` (SYM/AV − 1 = +3.3 ± 0.5%, SYM/TF − 1 = −2.8 ± 0.3% at
  0–3 h, 60 s), and halving the outer step to 30 s (16 sub-steps, the same sub-step
  length) shrinks SYM/AV − 1 to +2.1 ± 0.3% (ratio 0.64 ± 0.11; first order 0.5);
  `symmetric` at 30 s agrees with the Δt → 0 extrapolation of `advect_first`
  (−0.3 ± 1.2%). `advect_first` at 60 s is 3.2 ± 0.4% below `symmetric` at 60 s and
  4.5 ± 1.3% below it at 30 s near the receptor on that night (M; one night). With a second seed at
  30 s (3051), D30/D60 = 0.55 ± 0.08 over two seeds at each step (M). On two more stable nights chosen by a meteorology-only rule the change has the
  same sign but is +0.9% and +0.2% (M). The §2 formula's horizontal term predicts the sign
  and +0.2–0.3% at 0–3 h; most of the 17 January change is a first-order change of the
  0–40 m residence in the first hours, which the formula does not cover (M/derived). The
  prose under the §2 formula ("toward the receptor for `advect_first`") has the opposite
  sign to the formula; the measured along-wind moment agrees with the formula (A).
- Cost with all four on, step phase, 3 interleaved runs per arm: SYM/AV − 1 = +2.6 ± 5.1%
  eager and +1.6 ± 2.0% compiled, not resolved (M).

**Proposed addition to the evidence (task NEARREC, 22 Dec 2026, corrected after an
independent review; status unchanged).** From `docs/validation/near-receptor-step-order.md`
(draft PR #120 against `agent/COMBO`; M measured, D derived, A argued):
- The near-receptor step-order change at Tacolneston 185 m is made of three first-order
  splitting terms of the one-sided orders: *where the turbulence column is read* (h,
  read once per step at the post-leg position), the *non-commutation of the resolved
  vertical motion and the turbulence* (the w term), and the horizontal boundary term of
  step-splitting.md §2 (M, D).
  - On 17 January reading the column half way along the `advect_first` leg closes
    0.93 ± 0.07 of SYM − AV near the receptor; h alone suffices. Other runs give 0.87 ±
    0.06 at a second seed, 0.97 ± 0.05 at the reviewer's seed, and 0.81 ± 0.07 at 30 s.
    Reading the column at the start reproduces TF (M).
  - That term accounts for all of the whole-domain +2.0% at 0–3 h, with 10–35% to spare
    (share 1.10 ± 0.09 to 1.34 ± 0.11 over three seeds) (M).
  - The release is above h on 17 January (168 m at 06 UTC). The 0–40 m residence there
    changes by 10% per metre of h, so the 0.24 m offset in the h that AV uses gives
    +2.5% against +3.0 ± 0.4% measured (D).
  - On 29 and 5 January SYM's half of the w term (the leg's vertical move split around
    the sub-steps) closes about two-thirds of SYM − AV: 0.69 ± 0.03 and 0.57–0.72 (M).
    An earlier reading of a different variant as this term (0.98 and 1.38) applied it
    twice (A, M).
  - What the column and w terms leave is positive, +0.07% to +0.48%, on every night
    decomposed except 17 January, and about the edge-flux estimate of the boundary term
    (M, D).
  - On 17 January the column and w terms overshoot SYM by 0.23 ± 0.06 of the change
    (not understood) (M).
- No defect: H3 (counting), H4 (leg ground crossings) and H5 (met time) are eliminated
  (M, A). A one-line change that reads the column half way along the leg inside
  `advect_first` (scratch copy, never committed) brings 17 January to
  SYM/AV − 1 = +0.23 ± 0.25% (M).
  - It removes the column term only.
  - As written it touches only the static (CUDA) path. Applied to a scratch copy, it
    fails 11 existing static/dynamic parity tests (M, review).
  - A real version would need an option and the same change on the CPU path. Its cost
    is one extra interpolation of positions, with no extra met lookup (A).
- The prose under step-splitting.md §2's formula had the sign wrong; corrected there (A).
- Eleven January 2024 nights at Tacolneston 185 m (AV and SYM, 60 s, 24 h, own seeds) (M):
  - SYM/AV − 1 near the receptor at 0–3 h is positive on all 11 (10 beyond 3 SE), with
    median +0.55%. It is never of the opposite sign.
  - It is above 1% on 2 (95% interval 2–52%), or 1 to 3 counting 19 January
    (+1.05 ± 0.04%) and 29 January (+0.92 ± 0.06%), which are not resolved from 1%.
  - At 10 m, |SYM/AV − 1| < 0.3%.
  - These are every qualifying night at one site, one inlet and one month, and they are
    not independent. Nothing carries to other inlets, sites, seasons, daytime or outer
    steps.
  - Reading −(SYM/AV − 1) as production's error assumes `symmetric` is converged in the
    outer step, which is not shown (at 30 s the change is +2.13 ± 0.25% against the
    +1.67% that halving would give).
- A met-only predictor committed before eight of the nights ran failed by its own
  criterion (sign wrong on 3). Post hoc, the three largest changes are on the three
  nights with h within 25 m of the inlet at the receptor (M, post hoc).

**Proposed addition to the evidence (task OUTERSTEP, 22 Dec 2026; status unchanged, no
recommendation).** From `docs/validation/outer-step-convergence.md` (draft PR #121 against
`agent/NEARREC`; M measured, D derived, A argued). For these cases it answers the open point above,
whether `symmetric` is converged in the outer step. The reference is `symmetric` at 15 s; the four options
of the proposed v1 configuration are on; sub-steps of 1.875 s throughout; 24 h back, 16 × 20,000
particles, two to six seeds per case; criterion (1% with 2 SE added) and predictions committed first.
The cases were chosen because the orders differ there, plus one control. Reviewed independently
(`outputs/agents/OUTERSTEP/review/REVIEW.md`); new seeds on 17 January agree (M, review).
- `symmetric` at 60 s meets the criterion for every core quantity in all six receptor-cases
  (Tacolneston 185 m and 10 m on 17 and 29 January, Tacolneston 10 m on 18 January by day, Mace Head
  on 25 January by day). Within 50 km at 0–3 h its departure is +0.02 ± 0.29% on 17 January at
  185 m (95% bound 0.75%) and at most 0.13 ± 0.05% in size in the others (M).
- `advect_first` at 60 s, against the same reference, does not meet it in three of the six: within
  50 km at 0–3 h −3.28 ± 0.28% (17 January, 185 m), −1.02 ± 0.06% (29 January, 185 m), +1.07 ±
  0.05% (Mace Head); a source in the receptor's cell −5.64 ± 0.28%, −4.51 ± 0.16%, +1.37 ± 0.06%.
  Its 0–40 m totals are within 0.5% and it meets the criterion at the 10 m Tacolneston inlet (M).
  Mace Head is a 10 m inlet by day, so inlet height is not the dividing line.
- Near the receptor `advect_first` is first order: its departure at 30 s is 0.49–0.56 of that at 60 s in
  the six rows examined (three cases; second order would give 0.25). In those rows its own first-order limit
  agrees with `symmetric` at 15 s within about 1.5 SE; of all 27 core entries two are at 2.2 and 2.7 SE (M). The order of `symmetric`
  on real meteorology is not resolved: its error is too small (M).
- In an idealised column `symmetric` is second order with neither boundary in play (1.91 [1.54,
  2.31], 2.12 [1.46, 3.01]; exaggerated forcing) and `advect_first` first order. With all particles near h the
  error of `symmetric` is larger (−0.58 ± 0.14% at 60 s, against +3.47 ± 0.12% for `advect_first`) (M).
- Open: in a shallow idealised layer with the ground and h both in play, the mean height after 3 h is off by
  +1.05 ± 0.07% with `symmetric` at 60 s and +0.94 ± 0.06% with `advect_first`; it is gone by 15 s. The
  symmetric order does not reduce it and its cause is not known (M).
- Cost: 30 s with 16 sub-steps takes 1.09 ± 0.03 of the step phase of 60 s with 32 (eager, alone
  on the GPU, three interleaved runs) (M); 30 s with 32 sub-steps would take about twice (D).
- Not covered: other months (summer above all), sites and inlets, 240 levels, horizons beyond 24 h, the
  compiled path, and the error of the sub-step length, which is common to every run here:
  "converged" says nothing about the chosen sub-step count.

**Status.** Proposed; option added, default `advect_first` unchanged (CPU
smoke golden bit-identical; compiled CUDA smoke golden bit-identical at a commit
with the head's `src/`, measured by the coordinating session; seeded digests of the default path equal to
`main`'s). Both defects of the non-default arrangements are fixed. Left for the
human: (1) whether the reciprocity test compares the true mirror (backward
`advect_first` against forward `turbulence_first`; recommended, it tests
production's backward scheme) or `symmetric` against itself. The test file is
shared with A6 (draft PR #109, the reciprocity tables), whose verdicts would
change. (2) Whether `symmetric` becomes the v1 default. If so, it should join
the fixture regeneration of decision 0043 (draft PR #113) rather than need a
second one. Not checked: `symmetric` and `turbulence_first` on the compiled CUDA path to
completion (a compiled `symmetric` smoke ran 900 of about 1500 steps with no
graph break or recompile logged, then hit its hold's time limit).
