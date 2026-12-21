# The order of advection and turbulence within a step (task SPLITORDER)

An exploratory study, not in the human's pre-approved task list: nothing here is
adopted without him. It adds one option, off by default
(`simulation.step_splitting: advect_first | turbulence_first | symmetric`;
[decision 0044](../../dev/decisions/0044-step-splitting-order.md), proposed), and
measures what the order of the advection and the turbulence step does to the
reciprocity test and to real footprints. The derivation is in
[physics.md §6, "The order of advection and turbulence"](../physics.md). Each
number is labelled **measured**, **derived** or **argued**; ± is one standard
error over seeds (reciprocity) or over the 16 members (real meteorology, paired
member by member). Records are under `outputs/agents/SPLITORDER/` of the main
checkout, maps under `/scratch/u6za/chxmr.u6za/SPLITORDER/`; the commands are
under "Reproducing". The expectations were committed before any run
(`dev/agent/progress/SPLITORDER.md`, commit 3bd94fa; for the post-fix runs
98d8c79, for the $w = 0$ and replicate runs a3642d0).

## Summary

- **The order matters at first order, and the test measured it** (derived and
  measured). Each step advects with the wind at the starting height, then runs
  the turbulence step at the advected column. Under vertical shear this errs by
  $\pm\tfrac12\Delta t\ [U(z_n) - U(z_0)]$ (opposite signs for the two orders),
  and the Strang split (`symmetric`) is second order. The reciprocity test ran
  the forward reference in the same order as the backward run, so the two
  differed by $\Delta t\ [U(z_S) - U(z_R)]$.
- **Reciprocity, three seeds at 60 s** (measured): the same order both ways
  gives, paired against the true mirror, +9.6% near and −2.9% far in the
  convective upper rows and −3.3% far in the stable case. The reverse order
  reverses it at the same size, and it halves at 30 s. Against the true mirror
  the pattern falls to within noise; it does not vanish (+3.6 ± 2.8% remains in
  the convective upper rows near the receptor). `symmetric` against itself
  agrees with the mirror to 0.1%; the two mirror pairs (AV:TF and TF:AV) agree
  with each other to 0.4%. The sums do not move. A shift of
  each row by $\Delta t\ [U(z_r) - U(z_R)]$ predicts the same-order pairs from
  the mirror to about a tenth of the effect.
- **The stable low-row far deficit of about −3% is not the splitting** (as
  expected), and it is not significant: −3.2 ± 1.5% in the mirror is t = 2.1 on
  2 degrees of freedom (per seed −4.6, −4.7 and −0.2%; reviewer's check). It is
  the same in every splitting-consistent pairing, and the same order adds −1.6%.
- **Production's own error from the order** in the same column at 60 s,
  backward `advect_first` against backward `symmetric`: −1.0% (convective) and
  −1.7% (stable) far, up to +8% in the upper rows near, under 1% in the lowest
  rows, half at 30 s (measured).
- **Two defects of the option, found during the study and fixed** (commit
  36fbc83). (1) Under `turbulence_first` and `symmetric` the last advection leg
  came after the ground reflection, so the resolved $w$ could leave a node below
  the ground, uncounted (up to 4% of near-ground particles in a test column;
  found with a diagnostic at about 01:50 UTC on 20 December). A leg that ends
  the step now gets the joint smooth-wall reflection that the turbulence step
  gives the leading leg under `advect_first`. (2) The static path's half-leg
  time weights disagreed with the runtime's when a step's midpoint fell on a met
  timestamp (Δt with $7200/\Delta t$ odd; found by the independent review at
  about 03:05 UTC). Both are tested and fail on the unfixed code.
- **Real footprints, after the fix** (January 2024; 16 paired members; MHD 10 m
  and TAC 185 m, two days): TAC 185 m shifts toward the receptor at night by
  0.4 km under `turbulence_first`, as predicted. Two predictions failed and
  survive the fix. MHD 10 m on the 25 January night moves +1.6 km further away
  under `turbulence_first` (+2.4 km before the fix; a third of that was the
  defect) and +0.7 km under `symmetric`. Totals change by up to +1.0% under
  `turbulence_first` and +0.5% under `symmetric` (predicted under 0.2%).
  The MHD shift is mostly identified (the PR's independent reviewer measured
  it; I reproduced the numbers): it is the order term of §2. Per particle,
  `turbulence_first` ends about 1 km further upwind at 6 h with unchanged
  heights. About 0.6–0.7 km of that is the telescoped term with 12 m s⁻¹ at the
  receptor and 22 m s⁻¹ upstream, and the rest is the part that does not
  telescope. In the footprint it is about half a re-weighting of the 0–3 h near
  field (by argument from the column read) and half a shift within age bands that
  grows with age. My prediction of no shift failed because it assumed the same
  near-ground wind at both ends of the path.
- **Production's splitting error at 60 s in real footprints** (post-fix runs
  only; argued from measured differences): point estimates of at most about 0.5%
  in a 0–40 m total (TAC at night) and 0.3 km (0.15%) or 0.7–0.8 km (0.10–0.12%)
  in a first moment, below 1% in these five receptor-cases. The per-cell
  systematic rms reaches 0.85 ± 0.20% and approaches 1%. The two estimators
  disagree at 2.3–2.6 SE in two cases. This is not a bound: one seed per case,
  two January days, eager CUDA only, and 30 s not repeated after the fix.
- **Recommendation** (argued): keep `advect_first` unless `symmetric` can
  join the fixture regeneration of draft PR #113 (decision 0043); make the
  reciprocity test compare backward `advect_first` with forward
  `turbulence_first`. The option is off by default; the CPU smoke golden and
  the compiled CUDA smoke golden are bit-identical.

## 1. What the code does (read)

Per outer step, backward from `t_cursor` to `t_cursor − Δt`, on every path:

| | dynamic CPU path | static / compiled path | forward reciprocity harness |
| --- | --- | --- | --- |
| node deposit (`trapezoid`, decision 0029) | before anything moves, at the step's upper node | same | counted after each step (`run_particles`) |
| advection | `main._run`: RK2 on the active subset (`_advect_active_particles`) | folded into `HannaScheme._step_core` (`_advect_rk2`), full buffer, gated back for inactive particles | `_advect_active_particles` on the wind-negated window |
| turbulence | `HannaScheme.step` at the advected column | same core, at the advected column | `HannaScheme.step` with `_forward_in_time` |
| convection | first step of each met bracket, after the turbulence | same | none |
| `endpoint` deposit, escape check | after convection | same | — |

The advection's two RK2 stages take the wind at the step's midpoint time (both
directions alike, so time is symmetric under reversal); its probe moves the
height by the resolved $w$ only. The turbulence step then reads the column
($h$, $u_\ast$, σ, the wind axes) at the advected position and moves the
particle vertically by its sub-steps. So the advection uses the height at the
start of the step and the turbulence the column at its end, each in the
direction of integration. The forward harness used the same order as the
backward run.

## 2. The error of each order (derived)

With $U$ a function of height (horizontally uniform, steady), the backward
node positions are $x_n = x_0 - \Delta t\sum_{j<n} U(z_j)$ for `advect_first`
(left Riemann sum over the step heights) and $x_0 - \Delta t\sum_{1\le j\le n} U(z_j)$
for `turbulence_first` (right sum). The continuous path is the trapezoid rule
to $O(\Delta t^2)$ per step, and the sums telescope:

$$
x_n^{\rm AV} - x_n = +\tfrac12\Delta t\ [U(z_n) - U(z_0)], \qquad
x_n^{\rm TF} - x_n = -\tfrac12\Delta t\ [U(z_n) - U(z_0)].
$$

- First order in Δt, equal and opposite. Neither order is more accurate for a
  backward footprint; turning the order round only mirrors the error.
- A boundary term: with $U$ a function of height alone it does not grow with
  travel time, and at a node depends only on the current height and the release
  height. A particle counted near the ground from a surface receptor then
  carries almost none of it, and one counted near the ground from a tall-tower
  inlet carries $\tfrac12\Delta t\ [U(z_{\rm sfc}) - U(z_{\rm inlet})]$: with $x$
  downwind and the wind falling toward the ground this is negative, so the
  `advect_first` node lies *upwind* of the trapezoid path, away from the receptor
  (it used the faster inlet wind half a step too long), and the `turbulence_first`
  node the same distance toward it. (Corrected 21 Dec 2026, task NEARREC: this
  sentence said "toward the receptor for `advect_first`", the opposite of the formula,
  of physics.md §6 and of the measured along-wind moments.) That
  "almost none" holds only if the near-surface wind is the same at both ends and
  the profile does not change along the path. In real meteorology the term is
  $\tfrac12\Delta t$ times the difference between the wind at the node and at
  the release, plus the part that does not telescope (below). At MHD on the
  25 January night neither condition held, and that is why the prediction of no
  shift failed (§5).
- `symmetric` (Strang: half leg, turbulence, half leg) is the trapezoid,
  $O(\Delta t^2)$. Its legs take the wind at their own midpoint times and the
  turbulence column at the half-advected position, which makes the column read
  second order too (first order, of opposite sign, for the two one-sided
  orders where $h$ varies along the wind; argued).
- With $U(x, z, t)$ the same holds at leading order: RK2 handles the horizontal
  and time variation inside each leg; the splitting error is the vertical
  increment of $U$ across the turbulence step, $\mp\tfrac12\Delta t\ \delta_z U$
  per step, whose sum is the wind difference between the current and the
  release height less the change of the profile along the path, integrated at
  the particle's height (argued). That second part does not telescope; where
  the profile changes along the path it need not be small (see the MHD night
  in §5).
- Reciprocity test: forward `advect_first` errs by
  $-\tfrac12\Delta t\ [U(z_R) - U(z_S)]$ in its own direction, so the two
  directions differ by $\Delta t\ [U(z_S) - U(z_R)]$ (the review's number);
  backward `advect_first` is the exact mirror of forward `turbulence_first`,
  and `symmetric` of `symmetric`.
- Cost: `symmetric` takes two RK2 legs, four wind evaluations per step against
  two; `turbulence_first` none extra.

## 3. The option and its tests

`simulation.step_splitting` (default `advect_first`, the code path as before):

- *Dynamic path* (`main._run`): the runtime's advection legs
  (`lpdm.turbulence.base.advection_legs`) before and after `scheme.step`; the
  turbulence step and the surface fields keep the step's midpoint weight
  (`_advection_alpha_wind_mean`), as does the grid-mean wind diagnostic.
- *Static path* (`HannaScheme._step_core`): the same legs inside the folded
  core; the arrangement is a construction-time constant and the half legs'
  time weights are 0-d tensor inputs (stable buffers), so the core still traces
  as one graph and does not recompile per step. A scheme that does not fold
  the advection gets the runtime's legs with the where-gate.
- *Forward reciprocity harness* (`tests/test_reciprocity.py::run_particles`):
  the runtime's legs, so the forward run can take any arrangement.

*The ground.* An advection leg moves the height by the resolved $w$ and
does not clamp it. Under `advect_first` the turbulence step that follows the
leg reflects a particle the leg took below the ground. Its sub-step loop applies
the smooth-wall map $(z, w') \to (-z, -w')$ to every particle below the ground
at the end of a sub-step, so the leg's crossing is mirrored at the end of the
first sub-step and no node is below the ground (read from the code). A leg that
ends the step (`turbulence_first`, and the second half leg of `symmetric`) has
no turbulence step after it. It gets the same joint map right after it, on the
active particles it took below the ground: `TurbulenceScheme.ground_after_advection`
for the runtime's legs, and folded into `_step_core` on the static path. The
rule is the same in every arrangement: a crossing of the ground by the resolved $w$ is
mirrored jointly in $z$ and $w'$ before the next node and the next sub-step
read the position. Mirroring before the next step's first sub-step rather than
after it gives the same position and the same $w'$ when that sub-step does not
cross the ground again (argued). The OU update then starts from $-w'$ rather
than $w'$: equal in distribution for the odd part of the update, different
over one sub-step by the drift term's even part (argued). Time reversal: the
map acts only below the ground, so paths that stay above it, which the reversal
tests check, are unchanged (measured: those tests pass unchanged). A path that
touches the ground is not exactly reversible in any arrangement, the default
included, because the reflection acts at the end of a sub-step; that is not
changed. At the model top nothing is needed: the escape check
(`_within_met_domain`, $z \le$ `alt_max_m`) runs once at the end of the step,
after convection, in every arrangement. The boundary-layer-top interface rule
(decision 0028) acts only on the turbulent sub-step displacements, comparing
each sub-step's start height with $h$ read at the same horizontal position. A
crossing of $h$ by a leg's resolved $w$ is seen by it in no arrangement, and the
next step starts from the position the leg left (read from the code).
This was a defect of the option until the fix (commit 36fbc83): see §5.

*What the ground treatment does to the near-ground profile* (measured by the
PR's reviewer, `outputs/agents/SPLITORDER/review/REVIEW.md` §(b), with the
near-surface well-mixed harness and a uniform resolved $w$ added, 20 000
particles, 6 h; a synthetic $w$ that is not mass-consistent, so nothing is
exactly well mixed). With a downward resolved $w$ of 0.01 m s⁻¹ (backward
$w > 0$) in the stable column, `turbulence_first` raises the share in the lowest
5% of the boundary layer by 0.049 ± 0.001 over `advect_first` at 60 s (three
seeds, on a base of about 1.75), and `symmetric` by about half that. The gap
shrinks to +0.020 at 30 s and +0.011 at 15 s (one seed each). That is a
step-size effect, first order in Δt, not a fixed bias of the reflection rule.
With $w = -0.01$ m s⁻¹ (no crossings) the gap is −0.012. The shipped
near-surface well-mixed gate has no resolved wind ($u = v = w = 0$), so the legs
are the identity there and it cannot test this: all three arrangements give
its numbers bit for bit (reviewer, measured).

*Assumption of the static path.* `HannaScheme._half_leg_alphas` puts the first
half leg nearer the step's upper time, which is right for backward time only.
A forward `symmetric` run on the static path (only the reciprocity harness runs
forward) with time-varying meteorology would swap the two half legs' times. The
harness's meteorology is steady, so it is unaffected (reviewer; code read).

Tests (`tests/test_step_splitting.py`, 38 tests, and
`tests/test_step_splitting_coverage.py`, 9 tests added after the review, all in
the default suite):

- **Exact time reversal with shear.** With the sub-step loop replaced by a
  prescribed vertical move (heights rising 300–600 m in 30 steps, with a
  wiggle), forward under one arrangement and then backward under its mirror,
  the moves replayed in reverse, returns every particle to its start within
  0.2 m (float32 rounding), on both paths and for all three arrangements;
  backward under the same order misses by exactly
  $\Delta t\ [U(z_0) - U(z_n)]$ (−25 to −70 m) for the one-sided orders and
  returns for `symmetric`.
- **Convergence order.** A smooth known path
  $z(s) = 700 + 500 \sin(2\pi s/4800)$ m backward over an hour against
  $-\int U(z(s))\ ds$: the `advect_first` and `turbulence_first` errors are
  $\pm\tfrac12\Delta t\ [U(z(T)) - U(z(0))]$ (±60, ±30, ±15 m at 240, 120,
  60 s; ratio 2.0 per halving), their difference exactly
  $\Delta t\ [U(z(T)) - U(z(0))]$, and the `symmetric` error falls 4 times per
  halving (6.3 m at 240 s), on both paths.
- The static and dynamic paths agree for each arrangement (production
  sub-steps, sheared column, both directions), and the arrangements differ.
- The static core traces as one graph with the option on.
- **The ground** (task SPLITORDER, second round). With a uniform downward
  resolved $w$ (backward, $w$ = +0.03 m s⁻¹, stable column, particles started
  in 0–40 m), no particle is below the ground after any of 10 steps, for each
  arrangement on both paths. Through `main._run` (Hanna, $w$ = +0.05 m s⁻¹,
  residence in plain seconds), the footprint's total is the same in the three
  arrangements on both paths (to $10^{-5}$), so the gridder loses no node.
- **Half-leg weights at a met timestamp.** At Δt = 480 s, a step whose midpoint
  is a met timestamp: the static path's half-leg weights equal the runtime's,
  and in a window whose wind doubles over the hour the static and dynamic paths'
  longitudes agree to $10^{-6}$ degrees.
- With `hanna.py` and `main.py` at the commit before the fix, 6 of these 10
  tests fail (measured): the ground test for `turbulence_first` and `symmetric`
  on the static path, the footprint-total test on both paths and both half-leg
  tests. The ground test's dynamic cases call `ground_after_advection` from the
  test's own step loop, so they pass either way. The runtime's call in
  `main._run` is tested by the footprint-total test.
- `main._run` advects once per step in every arrangement, on both paths, for a
  folding (Hanna) and a non-folding scheme.
- **After the review** (`tests/test_step_splitting_coverage.py`). (1) The
  reviewer's test of the runtime's own ground hook: six cases through
  `main._run` (`turbulence_first` and `symmetric` × Hanna dynamic, placeholder
  static, placeholder dynamic), with no endpoint particle below the ground. The
  placeholder-static cases cover the static branch's call for schemes that do
  not fold the advection. (2) A field whose wind grows along x and doubles over
  the hour, and whose $h$ and $u_\ast$ change along x: for each arrangement, the
  position where the sub-step loop starts (where the column is read) and the
  step's end position equal positions built from legs written out in the test,
  each an RK2 at its own midpoint time; and the static and dynamic paths give the
  same heights, latitudes and longitudes. Mutations in a scratch copy of `src/`
  each fail them (measured, `outputs/agents/SPLITORDER/mutations_coverage.log`):
  - the static half-leg weights swapped fails the `symmetric` case;
  - the static core reading the column before the leading leg fails
    `advect_first` and `symmetric`;
  - the runtime's static-branch ground hook removed fails the two
    placeholder-static cases.
  The reviewer measured that removing both runtime hook calls fails all six
  hook cases.
- With the option at its default the CPU smoke golden is bit-identical
  (measured: `compare_golden.py tests/golden/smoke_mhd_single_release/cpu`,
  records `outputs/agents/SPLITORDER/golden/smoke_cpu_*.out`; recomputed by the
  reviewer). The compiled CUDA smoke golden at 06d72e7, whose `src/` is
  identical to the head's, is also bit-identical: 0 cells differ, the endpoints
  are identical, and no graph break or recompile was logged (measured by the
  coordinating session, hold 06:08:22–06:11:13 UTC on 20 December, warm inductor
  cache; `outputs/agents/MAIN/golden_cuda_compiled_splitorder.txt`). Every
  existing test passes; one, which lists every keyword forwarded to the scheme
  (`tests/test_main_config.py::test_scheme_kwargs_forwards_meander_only_for_hanna`),
  gained the new key with its default. The forward `turbulence_first`
  reciprocity maps equal the A6TABLE review's hand-reordered forward runs
  (`cf_VA`) bit for bit at seed 1 (run with 4 threads, as the review) and to
  $10^{-11}$ relative at seeds 4 and 7 (run with 2 threads; measured).

## 4. The reciprocity cases

The steady reciprocity cases of `tests/test_reciprocity.py` (surface receptors,
rows $h/10$ deep, columns 3 km wide, 120 steps of 60 s, 32 sub-steps; the
review's setting `turbulence.drift_displacement: half`), the backward run under
one arrangement against the forward run under another, seeds 1, 4 and 7 (the
test's own seed scheme: backward generator 2000 + 21 + s, forward 1000 + s), so
each pair at a seed shares its backward or its forward particles with the
others. Records: `outputs/agents/SPLITORDER/recip/<case>_s<seed>_half_b<B>_f<F>.json`
and `.npz`; tables `recip/tables_60s.txt`, `.json`. "b/f − 1" is the backward
over the forward map less one over the tested cells of a row group, near
(columns $k$ = 0–1) or far ($k$ = 10–12). ± over the three seeds; the "paired"
column is the difference from the mirror pair (backward `advect_first`,
forward `turbulence_first`) at the same seed, whose seed-to-seed scatter is
small because one of the two maps is shared.

**Expected** (written before the runs): the mirror pairs and `symmetric`
against itself flat within noise; `advect_first` against itself the review's
pattern; `turbulence_first` against itself the pattern reversed; the stable
low-row far deficit left in every mirrored pair; the sums unchanged; at 30 s
the same-order pattern halved.

Measured, convective surface receptor (b/f − 1, three seeds):

| backward : forward | agreement | rows 7–12 near | rows 7–12 far | all rows near | all rows far | rows 0–2 far |
| --- | --- | --- | --- | --- | --- | --- |
| AV : AV (today's test) | 0.872 ± 0.025 | +13.3 ± 3.4% | −2.5 ± 1.1% | +1.2 ± 0.5% | −2.1 ± 0.7% | −1.3 ± 1.4% |
| AV : TF (mirror) | 0.921 ± 0.016 | +3.6 ± 2.8% | +0.4 ± 1.1% | +0.2 ± 0.5% | −0.0 ± 0.7% | −0.8 ± 1.4% |
| TF : AV (mirror) | 0.916 ± 0.019 | +4.1 ± 3.2% | +0.4 ± 1.1% | +0.1 ± 0.5% | −0.0 ± 0.7% | −0.8 ± 1.4% |
| SYM : SYM | 0.924 ± 0.012 | +3.7 ± 3.0% | +0.4 ± 1.1% | +0.1 ± 0.5% | −0.0 ± 0.7% | −0.8 ± 1.4% |
| TF : TF | 0.926 ± 0.012 | −4.8 ± 2.7% | +3.4 ± 1.1% | −0.9 ± 0.5% | +2.1 ± 0.8% | −0.2 ± 1.4% |

Stable surface receptor (rows 7–12 have no tested near cells):

| backward : forward | agreement | rows 3–6 near | rows 7–12 far | all rows near | all rows far | rows 0–2 far |
| --- | --- | --- | --- | --- | --- | --- |
| AV : AV (today's test) | 0.898 ± 0.037 | +3.0 ± 2.5% | −5.2 ± 0.5% | +0.3 ± 0.2% | −4.1 ± 0.8% | −4.7 ± 1.4% |
| AV : TF (mirror) | 0.919 ± 0.029 | −0.4 ± 2.5% | −1.8 ± 0.5% | −0.2 ± 0.2% | −0.8 ± 0.9% | −3.2 ± 1.5% |
| TF : AV (mirror) | 0.929 ± 0.034 | −0.2 ± 2.4% | −1.9 ± 0.5% | −0.2 ± 0.2% | −0.8 ± 0.9% | −3.4 ± 1.4% |
| SYM : SYM | 0.926 ± 0.028 | −0.4 ± 2.5% | −2.0 ± 0.5% | −0.2 ± 0.2% | −0.9 ± 0.9% | −3.2 ± 1.4% |
| TF : TF | 0.916 ± 0.011 | −3.5 ± 2.4% | +1.6 ± 0.6% | −0.6 ± 0.2% | +2.6 ± 0.9% | −1.8 ± 1.5% |

Paired differences from the mirror (same seeds; ± from the three paired
differences):

| case | pair − mirror | rows 7–12 near | rows 7–12 far | all near | all far | rows 0–2 far |
| --- | --- | --- | --- | --- | --- | --- |
| convective | AV:AV | +9.6 ± 0.6% | −2.9 ± 0.1% | +1.04 ± 0.02% | −2.05 ± 0.06% | −0.51 ± 0.01% |
| convective | SYM:SYM | +0.1 ± 0.2% | +0.0 ± 0.1% | −0.01 ± 0.01% | −0.01 ± 0.01% | +0.02 ± 0.01% |
| convective | TF:TF | −8.4 ± 0.1% | +3.0 ± 0.0% | −1.04 ± 0.01% | +2.09 ± 0.01% | +0.57 ± 0.01% |
| stable | AV:AV | — | −3.3 ± 0.1% | +0.47 ± 0.02% | −3.30 ± 0.04% | −1.6 ± 0.1% |
| stable | SYM:SYM | — | −0.13 ± 0.05% | +0.00 ± 0.01% | −0.07 ± 0.01% | −0.08 ± 0.11% |
| stable | TF:TF | — | +3.4 ± 0.0% | −0.45 ± 0.00% | +3.39 ± 0.03% | +1.3 ± 0.1% |

Column profile, b/f by $k$ averaged over the three seeds (convective, all
rows): AV:AV runs from 1.018 at $k = 0$ to 0.942 and 0.907 at $k$ = 12–13;
the mirror and SYM:SYM stay within 1.004 and 0.986 to $k = 12$; TF:TF runs
from 0.990 to 1.033 and 1.083. Stable: AV:AV 1.007 to 0.910 at $k = 12$;
mirror and SYM:SYM 1.001 to 0.984; TF:TF 0.995 to 1.066.

What this shows:

- **The splitting order is most of the test's along-wind pattern** (measured):
  backward and forward in the same order differ, paired, by +9.6% near and
  −2.9% far in the convective upper rows and by −3.3% far in every stable row
  group; reversing both orders reverses the sign at the same size (TF:TF
  −8.4%, +3.0%, +3.4%). Both mirror pairs and `symmetric` against itself agree
  with one another as the derivation says they must: `symmetric` with the
  mirror to 0.1% (paired), the two mirror pairs with each other to 0.4%.
- **Derived check.** Shifting each row of the mirror pair's maps by
  $\varepsilon_r = \Delta t\ [U(z_r) - U(z_R)]/\Delta x$ columns (the
  displacement the derivation gives, $U$ at the row centres) predicts the
  same-order pairs' row-group values from the mirror's within about a tenth of
  the effect: convective rows 7–12 near, AV:AV predicted +9.8, +7.8, +18.5%
  against measured +11.1, +8.9, +19.9% (seeds 1, 4, 7); TF:TF −5.8, −7.3,
  +1.2% against −6.7, −8.2, +0.5%; stable all-rows far, AV:AV −5.6, −3.6,
  −2.8% against −5.7, −3.7, −2.9% (`analysis.py`, "predicted_from_mirror").
- **The sums do not move** with the arrangement (sum ratios identical to
  0.0001 within a seed, measured): the error displaces material along the
  wind, it does not create or remove it.
- **What remains** in the mirror and in `symmetric` against itself: the
  pattern falls to within noise, it does not vanish. Convective rows 7–12 near
  +3.6 ± 2.8% (not resolved), stable rows 7–12 far −1.8 ± 0.5% (resolved) and
  stable rows 0–2 far −3.2 ± 1.5%. The last is t = 2.1 on 2 degrees of freedom
  (p ≈ 0.17; per seed −4.6, −4.7, −0.2%), so it is **not significant**; it is
  the same in every splitting-consistent pairing, so it is not the splitting
  (expected). The same-order pair adds −1.6 ± 0.1% to it (paired). Convective rows 0–2 far
  is −0.8 ± 1.4% in the mirror, not resolved.
- **The agreement fraction** rises from 0.872 to 0.921 (convective) and from
  0.898 to 0.919 (stable) with the mirrored forward run, but it scatters from
  0.83 to 0.95 between seeds, so a single run's pass or fail says little.
- **A pre-stated expectation that failed:** TF:TF's agreement was expected to
  be about AV:AV's. It is 0.926 ± 0.012 (convective; AV:AV 0.872, paired
  difference +0.054) and 0.916 (stable; AV:AV 0.898). The pattern did reverse
  at the same size as predicted; the agreement differs because the residual
  pattern of the mirror (convective upper rows +3.6% near) adds to AV:AV's
  splitting pattern and partly cancels TF:TF's (argued).

**At 30 s** (seeds 1 and 4, 240 steps of 30 s, the same 32 sub-steps per step;
records `recip/<case>_s<seed>_half_dt30_*`), the splitting effect, paired
against the mirror at the same step and seed, halves (measured; expected):

| case | pair − mirror | group | 60 s (s1, s4) | 30 s (s1, s4) |
| --- | --- | --- | --- | --- |
| convective | AV:AV | rows 7–12 near | +9.44, +8.81% | +4.47, +4.31% |
| convective | AV:AV | all rows far | −1.99, −1.99% | −1.04, −1.08% |
| convective | TF:TF | rows 7–12 near | −8.33, −8.26% | −4.25, −4.21% |
| convective | TF:TF | all rows far | +2.08, +2.08% | +1.03, +1.08% |
| stable | AV:AV | all rows far | −3.22, −3.34% | −1.70, −1.82% |
| stable | TF:TF | all rows far | +3.33, +3.42% | +1.72, +1.83% |

`symmetric` against itself stays with the mirror at 30 s (paired differences
0.08% or less). What the mirror leaves is noisy at two seeds and says nothing
about its own dependence on Δt: convective rows 7–12 near +1.6, +0.0% at 60 s
and +3.1, +2.6% at 30 s (seeds 1, 4); stable rows 0–2 far −4.6, −4.7% at 60 s
and −4.0, −0.7% at 30 s (measured; not resolved).

## 5. Real footprints

January 2024 EUROPE ERA5 store (development data), the convergence study's
real-meteorology runner (`scripts/validation/convergence/run_realmet.py`: 40
levels, 32 sub-steps, 16 members of 20 000 particles each, seed 42, CUDA,
eager), with `simulation.step_splitting` set; the members are paired across
arrangements (same seeds, same batch layout). Cases: `jan17`, MHD 10 m and TAC
185 m released 13–14 UTC 17 January (day) and TAC 185 m 06–07 UTC (night);
`jan25n`, MHD 10 m and TAC 185 m released 06–07 UTC 25 January (the stable
night: at 06 UTC the nearest grid point has an upward heat flux of −11 W m⁻²,
$h$ = 103 m and $u_\ast$ = 0.18 m s⁻¹ at TAC, and −44 W m⁻², $h$ = 990 m and
$u_\ast$ = 0.60 m s⁻¹, windy and near neutral, at MHD; on 17 January at 06 UTC
TAC had −12 W m⁻² and $h$ = 168 m, at 13 UTC +14 W m⁻² and $h$ = 690 m; read
from the cached met windows). 24 h back at 60 s; jan17 also at 30 s, 12 h back,
compared with the 60 s runs over the ages below 12 h (per-age maps; the jan25n
runs at 30 s were cancelled). Observables of the 0–40 m footprint per member,
as the arrangement minus `advect_first`: the total, the first moment (mean
distance from the receptor), the centroid (east, north), the share within 100
km, and over the cells holding 90% of the mean `advect_first` footprint the rms
relative change per cell, split into the members' noise (the paired SE per
cell) and the remainder ("systematic"). Records:
`outputs/agents/SPLITORDER/realmet/realmet_*.json`; maps
`/scratch/u6za/chxmr.u6za/SPLITORDER/maps/`; tables `realmet/tables*.txt`.

**Expected** (written before the runs): total |Δ| < 0.2% everywhere; MHD
(released and counted near the ground) no shift; TAC 185 m `turbulence_first`
100–350 m toward the receptor and `symmetric` half of it; first moment within
0.1%, near/far split within 0.1 percentage point; systematic per-cell rms
≲ 0.5%; at 30 s the differences halve. Counts against: a resolved (> 3 SE)
change above 0.5% in the total or the first moment.

**Two defects of the option, found during the study and fixed in its second
round (commit 36fbc83).**

*Defect 1, the ground (found at about 01:50 UTC on 20 December with the diagnostic
below; measured).* Before the fix, under `turbulence_first` and for the second
half leg of `symmetric`, the advection came after the turbulence step and its
ground reflection, so the resolved vertical wind could leave a particle below
the ground at the step's node. There the footprint gridder (layers $[0, 40)$ m,
…) did not count it, and the next turbulence step reflected it back. Under
`advect_first` the reflection follows the advection and no node is below the
ground. In the reciprocity column with a uniform $w$ added
(`outputs/agents/SPLITORDER/diag/below_ground.py`, `.json`; 20 000 particles
started in 0–40 m, 20 steps of 60 s), the share of particles below the ground
at the nodes before the fix was:

| column | $w$ (m s⁻¹) | `advect_first` | `turbulence_first` | `symmetric` |
| --- | --- | --- | --- | --- |
| stable | +0.01 | 0 | 1.1% | 0.6% |
| stable | +0.03 | 0 | 4.2% | 2.1% |
| convective | +0.01 | 0 | 0.4% | 0.2% |
| convective | +0.03 | 0 | 1.4% | 0.7% |
| either | 0 or −0.03 | 0 | 0 | 0 |

(Backward advection moves the particle by $-w\ \Delta t$, so $w > 0$ takes it
down.) The reciprocity runs have $w = 0$ and are unaffected. The fix and its rule
are in §3 ("The ground"). After it, no node is below the ground in any arrangement
(tested).

*Defect 2, the static path's half-leg weights (found at about 03:05 UTC by an
independent code review, which measured it on the CPU; the code read confirms
it).* Before the fix, `_half_leg_alphas` took no shift when the step's midpoint
weight was exactly 0 or 1. A midpoint exactly on a met timestamp gives weight 0,
and both half legs then used it, where the runtime path shifts the later half by
$\Delta t/(4\ \text{span})$. It needs $7200/\Delta t$ odd (Δt = 160, 480, 800 s,
…), so none of the 60 s or 30 s runs here was affected (argued). The guard is
removed and the clamp kept; tested at Δt = 480 s.

The first real-meteorology runs (below, "before the fix") were made with defect
1 present, so their `turbulence_first` and `symmetric` columns mix the order's
effect with the loss of near-ground nodes where the resolved flow takes particles
down. The runs were repeated after the fix with the same cases, seeds and member
layout ("after the fix"). The `advect_first` runs do not change with the fix (the
default path is bit-identical), so they were not rerun, and both comparisons pair
against the same `advect_first` maps.

### After the fix (commit 36fbc83; the results this page's conclusions rest on)

Measured, the arrangement minus `advect_first`, paired over the 16 members
(± SE), at 60 s, all ages (24 h), seed 42 as before; in brackets the same
quantity before the fix. Records `outputs/agents/SPLITORDER/realmet_fix1/`
(`tables_all_ages.txt`; the change from the fix by age band, paired member by
member, in `before_after.txt`); maps
`/scratch/u6za/chxmr.u6za/SPLITORDER/realmet_fix1/maps/`.

| case | receptor | arrangement | 0–40 m total | first moment | systematic cell rms (noise) |
| --- | --- | --- | --- | --- | --- |
| jan25n | MHD 10 m | `turbulence_first` | +0.27 ± 0.03% [−0.07] | +1.62 ± 0.14 km, +0.23% [+2.44 km] | 1.2% (1.3%) |
| jan25n | MHD 10 m | `symmetric` | +0.14 ± 0.02% [−0.03] | +0.69 ± 0.15 km, +0.10% [+1.07 km] | 0.9% (1.3%) |
| jan25n | TAC 185 m | `turbulence_first` | −0.39 ± 0.09% [−0.42] | −0.45 ± 0.14 km, −0.10% [−0.41 km] | 0.8% (0.8%) |
| jan25n | TAC 185 m | `symmetric` | −0.21 ± 0.08% [−0.23] | −0.09 ± 0.10 km, −0.02% [−0.07 km] | 0.5% (0.7%) |
| jan17 | MHD 10 m, 13 UTC | `turbulence_first` | +0.04 ± 0.07% [−0.05] | +0.12 ± 0.18 km, +0.06% [+0.08 km] | 0.5% (0.7%) |
| jan17 | MHD 10 m, 13 UTC | `symmetric` | −0.05 ± 0.06% [−0.10] | +0.32 ± 0.16 km, +0.15% [+0.29 km] | 0.3% (0.6%) |
| jan17 | TAC 185 m, 13 UTC | `turbulence_first` | +0.30 ± 0.06% [+0.09] | −0.26 ± 0.16 km, −0.09% [−0.49 km] | 0.8% (0.5%) |
| jan17 | TAC 185 m, 13 UTC | `symmetric` | +0.08 ± 0.05% [−0.02] | −0.39 ± 0.13 km, −0.14% [−0.48 km] | 0.5% (0.5%) |
| jan17 | TAC 185 m, 06 UTC | `turbulence_first` | +0.98 ± 0.10% [+0.78] | −0.38 ± 0.04 km, −0.19% [−0.38 km] | 1.1% (0.4%) |
| jan17 | TAC 185 m, 06 UTC | `symmetric` | +0.53 ± 0.10% [+0.41] | −0.19 ± 0.03 km, −0.09% [−0.19 km] | 0.7% (0.4%) |

What the fix changed (measured, the post-fix minus the pre-fix run of the same
arrangement, paired member by member):

- It raised every `turbulence_first` total, by 0.03% (TAC, jan25n) to 0.34%
  (MHD, jan25n), and every `symmetric` total by 0.01–0.17%. No total fell
  beyond its SE: restoring uncounted nodes can only add (argued before the run).
- At MHD on the 25 January night the loss was concentrated near the receptor
  in age: the fix added 0.59 ± 0.01% to the 0–3 h total and 0.54 ± 0.02% to
  3–6 h, against 0.14–0.25% at later ages. Removing near mass moves an
  all-ages first moment outward, so the fix took 0.82 ± 0.04 km off the
  `turbulence_first` shift. The shift within each age band hardly changed: 0–3 h
  +0.70 ± 0.02 km (+0.77 before), 3–6 h +0.37 (+0.38), 6–12 h +0.44 (+0.50),
  12–18 h +1.02 (+0.93), 18–24 h +1.12 ± 0.10 km (+1.16).

**Do the two failed predictions survive the fix?**

- *The MHD shift on 25 January survives at two thirds of its size* (measured):
  +1.62 ± 0.14 km under `turbulence_first` (12 SE; +2.44 before) and
  +0.69 ± 0.15 km under `symmetric` (+1.07). About a third of the old shift was
  defect 1, through the near-receptor mass it lost. The rest is about half a
  re-weighting toward less near-field (0–3 h) residence and half a shift within
  the age bands that grows with age. It is the order term of §2, of the expected
  size, and it does not need the resolved $w$ (below, "The MHD night shift").
- *The TAC night total change on 17 January survives and grows* (measured):
  +0.98 ± 0.10% under `turbulence_first` (+0.78 before) and +0.53 ± 0.10% under
  `symmetric` (+0.41). Defect 1 had lowered it. It is concentrated at young
  ages: +3.8 ± 0.3% at 0–3 h, +0.9–1.2% at 3–12 h. It is not the ground.

### Before the fix (affected by defect 1)

Measured, the arrangement minus `advect_first`, paired over the 16 members
(± SE). jan25n (night) at 60 s, all ages (24 h):

| receptor | arrangement | 0–40 m total | first moment | centroid east, north | share < 100 km (rel.) | systematic cell rms |
| --- | --- | --- | --- | --- | --- | --- |
| MHD 10 m | `turbulence_first` | −0.07 ± 0.03% | +2.44 ± 0.15 km (+0.35%) | −1.41 ± 0.07, −1.93 ± 0.13 km | −1.33 ± 0.04% | 1.2% (noise 1.3%) |
| MHD 10 m | `symmetric` | −0.03 ± 0.02% | +1.07 ± 0.16 km (+0.15%) | −0.62 ± 0.07, −0.85 ± 0.14 km | −0.57 ± 0.04% | 0.7% (noise 1.3%) |
| TAC 185 m | `turbulence_first` | −0.42 ± 0.09% | −0.41 ± 0.14 km (−0.09%) | +0.44 ± 0.14, −0.07 ± 0.02 km | — | 0.7% (noise 0.8%) |
| TAC 185 m | `symmetric` | −0.23 ± 0.08% | −0.07 ± 0.10 km (−0.02%) | +0.08 ± 0.10, −0.03 ± 0.02 km | — | 0.5% (noise 0.7%) |

(The mean first moment under `advect_first` is 699 km at MHD and 437 km at
TAC; the TAC night footprint has nothing within 100 km. Cells holding 90%: 367
at MHD, 71 at TAC. The records' relative TAC share within 100 km,
+7.9 ± 8.7% on 25 January, is a ratio of near-zero shares; in percentage points
it is 0.000 ± 0.003, on an `advect_first` share of 0.04%.) The age bands below
leave out the 24 h+ bin (1.5% of the MHD footprint, 2.5% of TAC's), so they do
not sum to the all-ages values; the decomposition in "The MHD night shift"
includes it. By age band at MHD (`turbulence_first` − `advect_first`),
the first-moment shift is +0.77 ± 0.02 km at 0–3 h (mean distance 57 km),
+0.38 ± 0.05 km at 3–6 h, +0.50 ± 0.06 km at 6–12 h, +0.93 ± 0.09 km at
12–18 h and +1.16 ± 0.10 km at 18–24 h, and the total is −0.90 ± 0.05% at
0–3 h; at TAC it is −0.23 ± 0.11, −0.14 ± 0.04 and −0.10 ± 0.07 km at 6–12,
12–18 and 18–24 h.

jan17 at 30 s over ages below 12 h (MHD and TAC by day, TAC at night; before the fix):

| receptor | arrangement | 0–40 m total | first moment | systematic cell rms |
| --- | --- | --- | --- | --- |
| MHD 10 m, 13 UTC | `turbulence_first` | +0.04 ± 0.08% | +0.05 ± 0.03 km (+0.06%) | 0.2% (noise 0.4%) |
| MHD 10 m, 13 UTC | `symmetric` | +0.04 ± 0.10% | +0.04 ± 0.03 km (+0.04%) | 0.0% (noise 0.4%) |
| TAC 185 m, 13 UTC | `turbulence_first` | +0.13 ± 0.04% | −0.02 ± 0.02 km (−0.02%) | 0.5% (noise 0.2%) |
| TAC 185 m, 13 UTC | `symmetric` | +0.05 ± 0.03% | +0.01 ± 0.01 km (+0.01%) | 0.2% (noise 0.2%) |
| TAC 185 m, 06 UTC | `turbulence_first` | +0.42 ± 0.11% | −0.11 ± 0.04 km (−0.08%) | 0.5% (noise 0.3%) |
| TAC 185 m, 06 UTC | `symmetric` | +0.18 ± 0.08% | −0.08 ± 0.04 km (−0.06%) | 0.1% (noise 0.4%) |

jan17 at 60 s, all ages (24 h; before the fix):

| receptor | arrangement | 0–40 m total | first moment | systematic cell rms |
| --- | --- | --- | --- | --- |
| MHD 10 m, 13 UTC | `turbulence_first` | −0.05 ± 0.07% | +0.08 ± 0.18 km (+0.04%) | 0.4% (noise 0.7%) |
| MHD 10 m, 13 UTC | `symmetric` | −0.10 ± 0.06% | +0.29 ± 0.16 km (+0.14%) | 0.2% (noise 0.6%) |
| TAC 185 m, 13 UTC | `turbulence_first` | +0.09 ± 0.05% | −0.49 ± 0.15 km (−0.17%) | 0.7% (noise 0.5%) |
| TAC 185 m, 13 UTC | `symmetric` | −0.02 ± 0.04% | −0.48 ± 0.13 km (−0.17%) | 0.4% (noise 0.5%) |
| TAC 185 m, 06 UTC | `turbulence_first` | +0.78 ± 0.10% | −0.38 ± 0.04 km (−0.19%) | 1.0% (noise 0.4%) |
| TAC 185 m, 06 UTC | `symmetric` | +0.41 ± 0.10% | −0.19 ± 0.04 km (−0.09%) | 0.6% (noise 0.4%) |

**Δt, jan17 over ages below 12 h** (before the fix; the 60 s runs cut at 12 h
against the 30 s runs; measured; the 30 s runs were not repeated after the fix):

| receptor | arrangement − `advect_first` | total, 60 s → 30 s | first moment, 60 s → 30 s |
| --- | --- | --- | --- |
| TAC 185 m, 06 UTC | `turbulence_first` | +0.97 ± 0.10% → +0.42 ± 0.11% | −0.22 ± 0.04 → −0.11 ± 0.04 km |
| TAC 185 m, 06 UTC | `symmetric` | +0.48 ± 0.11% → +0.18 ± 0.08% | −0.12 ± 0.05 → −0.08 ± 0.04 km |
| TAC 185 m, 13 UTC | `turbulence_first` | +0.24 ± 0.03% → +0.13 ± 0.04% | −0.01 ± 0.02 → −0.02 ± 0.02 km |
| TAC 185 m, 13 UTC | `symmetric` | +0.14 ± 0.03% → +0.05 ± 0.03% | +0.04 ± 0.02 → +0.01 ± 0.01 km |
| MHD 10 m, 13 UTC | `turbulence_first` | −0.03 ± 0.11% → +0.04 ± 0.08% | +0.12 ± 0.04 → +0.05 ± 0.03 km |
| MHD 10 m, 13 UTC | `symmetric` | −0.17 ± 0.09% → +0.04 ± 0.10% | +0.09 ± 0.04 → +0.04 ± 0.03 km |

Before the fix the resolved differences roughly halved with the step
(expected), so they are first-order terms of the splitting, and in every case
`symmetric` sat about halfway between `advect_first` and `turbulence_first`, as
a first-order difference between the one-sided orders requires (argued). After
the fix `symmetric` is again at 43–54% of `turbulence_first` where both are
resolved (MHD jan25n, TAC jan17 night). The halving with Δt was measured only
before the fix and is not used for the conclusions below.

Against the expectations (written before the first runs; verdicts on the
post-fix runs, with the pre-fix value where it differs):

- **TAC 185 m, the along-wind shift:** toward the receptor at night, as
  predicted: −0.45 ± 0.14 km (jan25n) and −0.38 ± 0.04 km (jan17) under
  `turbulence_first`; by day −0.26 ± 0.16 km (not resolved).
- **MHD 10 m:** predicted no shift. jan17 agrees (+0.12 ± 0.18 km). On the
  jan25n night `turbulence_first` moves the footprint +1.62 ± 0.14 km further
  away (+2.44 km before the fix) and `symmetric` +0.69 ± 0.15 km. **The
  prediction failed, before and after the fix.** It assumed the boundary term
  is small for a receptor and a counted layer both near the ground (at most
  $\tfrac12\Delta t\ \Delta U \approx$ 30–60 m). That holds only if the
  near-ground wind is the same at both ends of the path and the profile does
  not change along it, and on this night neither held: the shift is the order
  term itself, of size $\Delta t \times$ 10–17 m s⁻¹ (see "The MHD night shift"
  below).
- **Totals:** predicted |Δ| < 0.2%. After the fix, resolved changes of
  +0.98 ± 0.10% (TAC, jan17 night), −0.39 ± 0.09% (TAC, jan25n), +0.30 ± 0.06%
  (TAC, jan17 day) and +0.27 ± 0.03% (MHD, jan25n), all `turbulence_first`; for
  `symmetric` the largest is +0.53 ± 0.10% (TAC, jan17 night). **The
  prediction failed.**
- No change in the first moment reaches 0.5% (largest +0.23%, MHD jan25n,
  `turbulence_first`; for `symmetric` +0.15%, MHD jan17, not resolved, and
  −0.14%, TAC by day).

### The MHD night shift

Two runs after the fix tested it (expectations committed first, a3642d0):
the 25 January case again with a second seed (2042, 16 members), and with the
resolved $w$ set to zero in every met window (seed 1042;
`runner.py realmet --zero-w`). Each pair is `turbulence_first` − `advect_first`
at 60 s over all ages, measured. Records `realmet_fix1/tables_maps_s*.txt` and
`bands_maps_s*.txt`.

| MHD 10 m, 25 January | 0–40 m total | first moment | 0–3 h total | first moment by age band, 0–3 / 3–6 / 6–12 / 12–18 / 18–24 h |
| --- | --- | --- | --- | --- |
| seed 42 | +0.27 ± 0.03% | +1.62 ± 0.14 km | −0.31 ± 0.05% | +0.70 / +0.37 / +0.44 / +1.02 / +1.12 km |
| seed 2042 | +0.18 ± 0.09% | +1.49 ± 0.49 km | −0.34 ± 0.04% | +0.73 / +0.45 / +0.62 / +1.29 / +1.03 km |
| seed 1042, $w = 0$ | −0.35 ± 0.03% | +3.79 ± 0.18 km | −1.71 ± 0.06% | +0.83 / +0.46 / +0.97 / +1.09 / +1.58 km |

- *The replicate gives the same shift* (measured): +1.49 ± 0.49 km against
  +1.62 ± 0.14 km. Its SE is larger because the pairing between its two runs
  was lost (below, "The pairing at seed 2042"). The two seeds are not pooled.
- *The resolved $w$ is not the mechanism* (measured): with $w = 0$ the shift is
  still there in every age band, at about the same size or larger. The
  all-ages shift is larger (+3.8 km) because the 0–3 h total falls by 1.7%.
  The expectation that the shift does not need $w$ is met.

**What the shift is: mostly identified, by the PR's independent reviewer**
(`outputs/agents/SPLITORDER/review/REVIEW.md` §(c); measured by the reviewer
unless marked "reproduced"). It is the order term derived in §2, of the expected
size $\Delta t \times$ 10–17 m s⁻¹, and not something else that changes with the
arrangement.

- *Per particle* (reviewer: paired CPU runs on the static path, jan25n, one
  member of 2000 particles, 6 h, seed 42): the `turbulence_first` endpoints lie
  +1.01 ± 0.12 km further upwind than the `advect_first` ones. The mean heights
  are the same (493.24 against 493.19 m). The 11% of particles whose height
  changed by less than 1 m shift as much (+0.89 km). So the shift is not the
  column read changing heights (my candidate (a) is ruled out). With $w = 0$ the
  per-particle shift is +1.10 ± 0.11 km.
- *Size.* The telescoped term $\Delta t\ [U(x_N, z_N) - U(x_0, z_0)]$ uses the
  wind at MHD at 10 m when the particles are released (12.2 m s⁻¹) and the wind
  at the endpoints 6 h earlier (22.5 m s⁻¹ on average, about 500 m up). It
  predicts +0.61 km, and the remaining +0.40 ± 0.12 km is the part that does
  not telescope, from profiles that change along the path (reviewer).
  Reproduced with my own runs and code (`outputs/agents/SPLITORDER/mechanism/`:
  the same 6 h CPU pair rerun, `telescoped.py` with bilinear rather than
  nearest-column winds). The per-particle shift is +1.01 ± 0.12 km, identical
  to the reviewer's, since the runs are deterministic. The telescoped term is
  +0.69 km, with 10.8 m s⁻¹ at MHD at 10 m and 22.5 m s⁻¹ at the endpoints. That
  leaves +0.31 ± 0.12 km not telescoping. The split between the two parts depends
  on how the receptor's wind is interpolated (0.61 against 0.69 km); the total
  does not.
- *Synthetic checks through `main._run`* (reviewer): with uniform wind and
  fields the arrangements give the same footprint (to 4e-5 in the total). With
  shear $u = 4 + 0.004 z$ the mean endpoint shift is −159.1 m against the
  telescoped prediction of −159.1 m. Adding $h$ and $u_\ast$ gradients along x
  leaves the endpoint shift equal to the prediction.
- *The footprint shift* splits into two halves (exact midpoint decomposition
  over 3 h age bands plus the 24 h+ bin, per member; reviewer's subagent, and
  reproduced with my own code, `outputs/agents/SPLITORDER/mechanism/decompose.py`):

  | run | re-weighting between age bands | shift within bands | total |
  | --- | --- | --- | --- |
  | seed 42 | +0.86 ± 0.14 km | +0.76 ± 0.02 km | +1.62 ± 0.14 km |
  | seed 2042 | +0.72 ± 0.52 km | +0.76 ± 0.11 km | +1.48 ± 0.49 km |
  | seed 1042, $w = 0$ | +2.77 ± 0.18 km | +1.02 ± 0.03 km | +3.79 ± 0.18 km |

  The re-weighting comes mostly from the 0–3 h weight (mean distance 57 km
  against a 699 km moment): `turbulence_first` puts less residence in the near
  field. With $w = 0$ that total change can come only from where the column is
  read (argued from the code). Without $w$ an advection leg does not move the
  height, so the heights at the nodes depend on the order only through the
  horizontal positions at which the turbulence column ($h$, $u_\ast$, σ,
  stability, wind axes) and the convection column are read. The 0–40 m total
  summed over the grid depends only on those heights, on staying inside the
  output grid and on the dry-air density, which changes by much less than 1%
  over a kilometre. The two orders read the column one advection step apart,
  $U\Delta t \approx$ 0.7–1.3 km at MHD that night, near a coast. The shift
  within bands grows with age (+0.70 km at 0–3 h to about +1.1 km at 18–24 h),
  as the non-telescoping advection term does in a flow whose wind strengthens
  upstream.
- *Why my prediction of no shift was wrong.* It used the boundary term for a
  receptor and a counted layer both near the ground, as if the near-ground wind
  were the same at both ends and the profile did not change along the path
  ("carries almost none of it", §2). On this night the 10 m wind at MHD is
  12 m s⁻¹, and the winds the particles travel in upstream are about 20 m s⁻¹.
  So the near-ground particles far upwind carry a term of order
  $\Delta t \times$ 10 m s⁻¹, about 0.6 km, and the non-telescoping part adds to
  it. In addition, the column read changes the near-field weight, which moves a
  first moment dominated by its 1000–2000 km cells. The prediction stays recorded
  as failed.
- *Not identified:* how much of the within-band shift is the non-telescoping
  term and how much is re-weighting within each band. In the reviewer's 6 h pair
  the particles below 40 m at the end moved only +0.08 km (telescoped prediction
  +0.13 km), less than the +0.37 km footprint shift of the 3–6 h band in the
  full runs. So the within-band footprint shift is not simply the displacement
  of the particles being counted, and re-weighting within the band may be part
  of it (argued); the near-field weight
  change is attributed to the column read by argument, not by a variant that
  moves only the column read.

**The pairing at seed 2042.** At seed 2042 the two arrangements' member first
moments correlate at r = 0.06, against 0.98 at seed 42 and 0.975 at seed 1042
(reviewer, reproduced). The records show the same settings, seeds, source tree
and member layout, and both runs read the same 26 met windows from the same
cache. The likely cause is in the code (read): the run's turbulence and convection
noise all comes from one stream, torch's default generator seeded once with the
release seed (`main._seed_global_generators`; `simulation.rng_streams: legacy`).
The convection draws a uniform per particle only when some particle is eligible
in a firing column, and a second one only when at least one particle actually
moves (`emanuel.py`, about lines 1845–1882). Whether either happens depends on
where the particles are, which differs between the arrangements. Once one
arrangement makes a draw the other does not, every later random number in the
run differs, for every member, because they share the stream. The static path's
turbulence draws are full-buffer and do not depend on the arrangement. The
maps show the signature of such a desynchronisation (measured): at seed 2042 the
two arrangements' member maps differ by an L1 fraction of 0.03 at ages 6–9 h and
0.08 at 9–12 h, in all 16 members at once, against 0.03 and 0.04 at seed 42.
So the paired runs share their noise for the first 9 hours back, then stop. The
specific event was not found. A small CPU pair at seed 2042 (4 members of 2000
particles, 24 h, static path; `outputs/agents/SPLITORDER/pairing/`) made the
same sequence of convection draws in both arrangements (29 calls), so it did not
reproduce the desynchronisation at that size. The convection draw is the only
draw whose count depends on positions that I found on the static path; that it
is the cause here is argued, not shown.
The paired SE from seed 2042 is still a valid SE of the mean difference: the 16
member differences are independent and exchangeable, and losing the pairing only
inflates their spread. Reported unpaired (TF mean minus AV mean, SE from the
two member spreads), seed 2042 gives at MHD +1.49 ± 0.51 km in the first moment
and +0.18 ± 0.11% in the total, and at TAC −0.03 ± 0.38 km and −0.39 ± 0.29%:
the same as the paired values within their SEs. The same mechanism can loosen
the pairing in any of these runs once convection fires differently, so a high
member correlation (seed 42, seed 1042) is what shows that a paired SE is the
efficient one.

## 6. Conclusions

**Is the effect material against the 1% tolerance?** For the reciprocity
test, yes: the same order both ways is most of its along-wind pattern (up to
+10–13% near and −3 to −5% far in row groups), so the test as written measures
the splitting more than reciprocity. In the column, the error of production's
`advect_first` from the order, against the second-order `symmetric` at 60 s, is
about −1% to −1.7% in the far columns and up to +8% in the upper rows' near
columns, under 1% in the lowest rows, and half at 30 s (measured).

**Production's splitting error in real footprints at 60 s** (resting only on
the post-fix runs). Two estimators are possible. E1 is minus the
`symmetric` − `advect_first` difference, taking the second-order `symmetric` as
the reference; its own error is of second order (derived, and tested in the
column), but it was not measured on real meteorology. E2 is minus half the
`turbulence_first` − `advect_first` difference, which is right if the two
one-sided errors are equal and opposite, as derived. Paired member by member
(`outputs/agents/SPLITORDER/mechanism/estimators.json`; the reviewer found the
same), they agree at both TAC nights and at MHD on the 25 January night, but
**disagree at 2.3–2.6 SE in two of the five receptor-cases**. At MHD by day on
17 January the first moment is −0.145 ± 0.076% (E1) against −0.028 ± 0.041%
(E2), a difference of −0.12 ± 0.05%. At TAC by day the total is
−0.080 ± 0.045% against −0.147 ± 0.028% (difference +0.067 ± 0.025%) and the
first moment +0.135 ± 0.047% against +0.045 ± 0.028%. E1 − E2 is how far
`symmetric` lies from the midpoint of the two one-sided orders. Where it is not
zero, the difference between the orders has a part that is not antisymmetric
(second-order terms, or a first-order part that does not change sign with the
order, such as the column read near a coast or the ground treatment), so at
least one estimator is biased there by that amount, up to about 0.1%.
Production's error from the order at 60 s, in the five receptor-cases (MHD
10 m and TAC 185 m on 17 and 25 January; measured differences, argued
interpretation):

- 0–40 m total: at most 0.53 ± 0.10% (E1) or 0.49 ± 0.05% (E2), at TAC 185 m
  on the 17 January night; elsewhere ≤ 0.21%. 2 SE above the point estimate is
  0.6–0.7%, and SECHECK's possible understatement of member SEs by 1.5–2 at TAC
  185 m at night still leaves it below 1%.
- First moment: at most 0.32 km (E1, MHD by day on 17 January, 0.15% of its
  218 km, at 1.9 SE; E2 gives 0.06 km there) and 0.69–0.81 km (0.10–0.12% of
  699 km) at MHD on the 25 January night, the best-determined case. With 2 SE
  the relative figure stays below about 0.3%.
- Systematic per-cell rms in the cells holding 90% of the footprint: 0.85% (E1,
  MHD on the 25 January night, with a bootstrap SD over members of 0.20%, so
  2 SD reaches about 1.25%) and 0.65 ± 0.15% (TAC, 17 January night). The rms is
  unweighted over those cells, with the member noise removed in quadrature
  (`mechanism/cell_rms_bootstrap.txt`).

So **the point estimates are below 1% for totals and first moments in these
cases; the per-cell changes approach 1% and do not clear it with margin; this is
not a bound.** Coverage: one seed per case (16 members; a replicate seed only
for 25 January, `turbulence_first` only), two January days, two receptors, eager
CUDA only (the CPU and compiled paths did not run real meteorology), 0–40 m
footprints only, and the 30 s runs were not repeated after the fix.

**Which arrangement for v1, at what cost?** `symmetric` is the principled
arrangement: second order, its own time reverse and a centred column read. With
the two defects fixed it treats the ground as the default does. It is cheap:
+1.7% per step on the CPU static path in the column (measured; SE 0.9%
unpaired, 0.55% paired over five interleaved repeats, the reviewer's
recomputation; 50 000 particles, 2 threads,
`outputs/agents/SPLITORDER/cost/cpu_static_n50k.json`), four wind evaluations
per step against two. On the GPU the arrangements' runs, sharing the device in
one hold, took the same wall time (563, 561, 562 s before the fix; 692–694 s for
four runs after), which does not isolate the cost. The error it removes is at
most about 0.5% in a total in the cases measured (above), so it is not needed to
meet a 1% tolerance there (argued). Adopting it changes every output, so it
needs a fixture regeneration. Draft PR #113 (decision 0043) proposes adopting
the four other options in one regeneration. Adopting `symmetric` after that
would mean a second regeneration, so if the human wants it for v1 it should go
in the same flip PR (argued). Otherwise keep `advect_first`. `turbulence_first`
has no advantage over `advect_first`: the same error with the other sign.

**What should the reciprocity test compare?** The backward run with its true
mirror: backward `advect_first` (production) against forward
`turbulence_first`. That tests production's backward scheme itself;
`symmetric` against itself tests a different scheme and gives the same verdict
as the mirror to 0.1% in these cases (measured; the two mirror pairs differ by
up to 0.4%). The test file is shared with task A6 (PR
#109), so the change is left to the human.

**What is still unknown or not done.**

- How the within-band part of the MHD night shift divides between the
  non-telescoping advection term and re-weighting within each band; and a
  variant that moves only the column read, to confirm by measurement that it
  drives the near-field weight change (argued here from the code).
- What remains in the mirrored reciprocity pairs: the stable lowest rows' far
  deficit (−3.2 ± 1.5% over three seeds, t = 2.1 on 2 dof, not significant) and
  the convective upper rows' near excess (+3.6 ± 2.8%, not resolved). Not the
  splitting.
- More days, seasons and receptors; more than one seed per case; the 30 s runs
  after the fix; real meteorology on the compiled and CPU paths.
- `symmetric` and `turbulence_first` on the compiled CUDA path to completion: the
  reviewer's compiled `symmetric` smoke ran 900 of about 1500 steps with no graph
  break or recompile logged, at the default's speed, and was stopped by its
  hold's timeout, so its footprint and compile count were not checked.

## Reproducing

From a checkout of this branch, with `PYTHONPATH=src` and the GPU hidden for
CPU work (`CUDA_VISIBLE_DEVICES=""`); `OUT` is a records directory.

```bash
# tests
python -m pytest -q tests/test_step_splitting.py
# reciprocity, one case and seed, all five pairs (about 40 min on 2 threads)
python scripts/validation/step_splitting/runner.py recip OUT/recip \
    --case convective_surface --seed 1 --pairs AV:TF,AV:AV,TF:TF,SYM:SYM,TF:AV --threads 2
# the same at 30 s
python scripts/validation/step_splitting/runner.py recip OUT/recip \
    --case convective_surface --seed 1 --dt 30 --pairs AV:TF,AV:AV,SYM:SYM,TF:TF
python scripts/validation/step_splitting/analysis.py recip OUT/recip --json OUT/recip/tables.json
# real meteorology (January 2024 store; one run per arrangement, case and step;
# `gpu` takes the shared lock and runs several side by side in one hold)
python scripts/validation/step_splitting/runner.py realmet OUT/realmet \
    --case jan17 --split symmetric --dt 60 --hours 24 --device cuda
python scripts/validation/step_splitting/analysis.py realmet MAPS_DIR --json OUT/realmet.json
# several runs in one hold of the GPU lock; a spec is case:split:dt:hours[:seed[:w0]]
# (w0: resolved w set to zero after the met cache); each seed or variant gets OUT/maps_*
python scripts/validation/step_splitting/runner.py gpu OUT LOG \
    jan25n:advect_first:60:24:1042:w0 jan25n:turbulence_first:60:24:1042:w0
# cost of a step per arrangement (CPU)
python scripts/validation/step_splitting/runner.py cost OUT/cost.json --threads 4
```
