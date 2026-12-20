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
(`dev/agent/progress/SPLITORDER.md`, commit 3bd94fa).

## Summary

RESULTS-SUMMARY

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
- A boundary term: it does not grow with travel time, and at a node depends
  only on the current height and the release height. A particle counted near
  the ground from a surface receptor carries almost none of it; one counted
  near the ground from a tall-tower inlet carries
  $\tfrac12\Delta t\ [U(z_{\rm sfc}) - U(z_{\rm inlet})]$, toward the receptor
  for `advect_first` when the wind falls toward the ground.
- `symmetric` (Strang: half leg, turbulence, half leg) is the trapezoid,
  $O(\Delta t^2)$. Its legs take the wind at their own midpoint times and the
  turbulence column at the half-advected position, which makes the column read
  second order too (first order, of opposite sign, for the two one-sided
  orders where $h$ varies along the wind).
- With $U(x, z, t)$ the same holds at leading order: RK2 handles the horizontal
  and time variation inside each leg; the splitting error is the vertical
  increment of $U$ across the turbulence step, $\mp\tfrac12\Delta t\,\delta_z U$
  per step, whose sum is the wind difference between the current and the
  release height less the slow change of the profile along the path (argued;
  bounded by the shear across the heights visited).
- Reciprocity test: forward `advect_first` errs by
  $-\tfrac12\Delta t\,[U(z_R) - U(z_S)]$ in its own direction, so the two
  directions differ by $\Delta t\,[U(z_S) - U(z_R)]$ (the review's number);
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

Tests (`tests/test_step_splitting.py`, 28 tests, all in the default suite):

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
  $\pm	frac12\Delta t\ [U(z(T)) - U(z(0))]$ (±60, ±30, ±15 m at 240, 120,
  60 s; ratio 2.0 per halving), their difference exactly
  $\Delta t\ [U(z(T)) - U(z(0))]$, and the `symmetric` error falls 4 times per
  halving (6.3 m at 240 s), on both paths.
- The static and dynamic paths agree for each arrangement (production
  sub-steps, sheared column, both directions), and the arrangements differ.
- The static core traces as one graph with the option on.
- `main._run` advects once per step in every arrangement, on both paths, for a
  folding (Hanna) and a non-folding scheme.
- With the option at its default every existing test passes unchanged and the
  CPU smoke golden is bit-identical (measured: `compare_golden.py
  tests/golden/smoke_mhd_single_release/cpu`, record
  `outputs/agents/SPLITORDER/golden/smoke_cpu_1.out`). The forward
  `turbulence_first` reciprocity maps equal the A6TABLE review's hand-reordered
  forward runs (`cf_VA`) bit for bit at every seed compared (measured).

## 4. The reciprocity cases

RESULTS-RECIP

## 5. Real footprints

RESULTS-REALMET

## 6. Conclusions

RESULTS-CONCLUSIONS

## Reproducing

RESULTS-REPRO
