# 0036 — Release timing: each particle starts at the step boundary nearest its release time (`trapezoid`)

**Context.** The runtime moves every particle of a batch on one step grid: the
steps end on the batch terminus (its earliest release start minus the run length)
plus whole steps, with a short step first, at the top, when the span is not a
whole number of steps. A particle released at time $r$ inside its release window
became active in the first step whose upper end $c$ satisfies
$r \ge c$ (`release_time_offsets_s >= cursor_offset_s` in `main._run`), so it
started at the boundary **at or before** its release, on average half a step
($\Delta t/2$) earlier in forward time, i.e. its path is $\Delta t/2$ older.

- Under `endpoint` this cancels by accident: `endpoint` counts each step at its
  end, which lags the ages it stands for by $\Delta t/2$ the other way.
- Under `trapezoid` (decision 0029, the default since 30 Nov 2026) nothing
  cancels it. The independent review of PR #87 modelled the uniform-wind tracer
  case exactly (`outputs/agents/FIXREGEN/review/exact.py`,
  `exact_nearest.py`): moving each release by $+\Delta t/2$, i.e. activating at
  the nearest boundary, took `trapezoid` at 1.0°, 60 s from +1.89% to +0.13%
  against the continuous answer on the sample the box edge cuts. Reproduced in
  FIXREGEN.
- The emission-pulse study (PR #89, `dev/agent/progress/PULSE.md`) found that a
  1-h receptor window is sampled half a step early, which raised the predicted
  enhancement by +0.65–0.67% (*measured* on the forward side there).

**Decision.**
- With `trapezoid`, each particle starts from its **release node**: the boundary
  of the batch's step grid (terminus + $k\Delta t$) nearest its release time, a
  release exactly at a midpoint going to the later node, capped at the last
  boundary at or before its release window's end. It is active in the steps whose
  upper ends $c$ satisfy node − length $< c \le$ node, so it is counted for
  exactly the run length when that is a whole number of steps, which the config
  requires (`simulation.length_seconds` a multiple of `dt_seconds`; otherwise it
  would be counted for $\lceil L/\Delta t\rceil\Delta t$, e.g. 7,500 s for
  $L$ = 7,320 s at $\Delta t$ = 300 s, found in the #91 review)
  (`lpdm.main._nearest_release_node_offsets`, once per
  batch, a per-particle tensor op; the per-step mask compares that tensor with the
  cursor instead of the release time). The cap keeps every counted age
  non-negative: ages run from the window's end (decision 0016), and a node after
  the window's end would count negative ages, which the gridder drops in a
  multi-bin footprint. The upper end of a short first step is not on the grid, so
  no particle starts there; the step runs with nothing active, as before for all
  but a measure-zero set of releases.
- **`endpoint` keeps the boundary at or before the release**, bit-identical
  (decision 0029 keeps `endpoint` available and unchanged; under it the old rule
  is the one that cancels its own half-step lag).
- No host synchronisation and no new shapes: the nodes are computed once per
  batch, and the step's mask is the same two comparisons as before. The static
  (CUDA graph, compiled) and dynamic paths share the mask code; the activation is
  outside the captured step. The runtime integrates backward only; the forward
  tracer of the PULSE harness (PR #89) is a test harness with its own release
  sampling and is not changed here.
- The nodes are whole steps from the grid origin, exact in float32 for integer
  seconds (below 2²⁴ s, about 190 days from the batch start), so the comparisons
  with the cursor are exact; the rounding to the nearest node is in float32, so
  only a release within about 10⁻³ s of a midpoint can go either way.

**Why (a), not a partial first step.** Both options the task offered remove the
mean offset; (a) is the simpler.
- *(a) The nearest boundary* changes only which step a particle starts in. It is
  one tensor op per batch and changes nothing inside the step.
- *(b) A partial first step* of length (node − release) per particle is exact,
  but the step length would become per particle inside the captured step: the RK2
  advection, the turbulence sub-steps and the exact-OU update would each take a
  per-particle $\Delta t$, the compiled graph would change, and the first deposit
  would need per-particle half lengths. That is a change to the physics kernel
  just before the freeze, for a residual that (a) already makes second order
  (below). *Rejected* for v1; worth revisiting with decision 0011's per-particle
  outer step if that is ever built.
- *(c) Leaving the rule and shifting the counted ages by $\Delta t/2$*: it would
  fix the time-ago axis but not the path, which would still see meteorology half
  a step older. *Rejected.*
- *(d) The nearest boundary for `endpoint` too*: it would add $+\Delta t/2$ of
  bias to `endpoint`, whose end-of-step count the old rule compensates.
  *Rejected*; `endpoint` stays bit-identical.

**Does (a) leave a half-step jitter that matters?** (*derived*, unless marked.)
- Each particle's start moves by $\delta = \text{node} - r \in [-\Delta t/2,
  \Delta t/2)$. For a release window of duration $D$ whose ends lie on the grid,
  the snapped release times are exactly the trapezoid rule on the window (weight
  $\Delta t/2$ at each end node, $\Delta t$ at interior nodes), so any footprint
  quantity linear in the release time is unbiased, and the error is the
  trapezoid rule's, $O\big((\Delta t)^2 f''\big)$ over the window, against the
  old rule's $O(\Delta t\, f')$ (a left-rectangle rule). For a 1-h window and
  60 s steps the relative scale is $(\Delta t / D)^2 \approx 3\times10^{-4}$.
- Per particle the jitter is a random start-time shift with standard deviation
  $\Delta t/\sqrt{12} \approx 17$ s at 60 s: noise, not bias, small beside the
  turbulent spread of the particles' paths.
- An instantaneous release (duration 0) puts every particle on one node, a
  deterministic shift of at most $\Delta t/2$ either way (before: up to
  $\Delta t$, always older). That matters only when the footprint is cut to
  emissions resolved below the step length, and it is now the smaller of the two.
- Windows that start or end off the grid have partly covered end cells; the cap at
  the window's end keeps ages non-negative, and the time-ago axis keeps the extra
  bin decision 0029 added for a start above the grid (an upper bound now: a start
  half a step or more above the grid needs none).
- *Measured* (below): on the tracer benchmark the remaining error at 1.0°, 60 s is
  +0.04% and +0.13% against the continuous answer, −0.04% and −0.10% against the
  particles' own exact answer; at 0.25°, 10 s, −0.22% and +0.04% against the
  continuous answer. So the residual is within the particle-sampling noise of the
  test (its particles' own exact answer is up to 2.1% off the continuous one at
  0.25°).

**Evidence** (outputs in `outputs/agents/FREEZE/timing/`; script
`tracer_timing.py` runs the cases of
`tests/test_tracer_benchmark.py::test_backward_prediction_matches_the_forward_solution`
with a given `src/`; GLIDE's prediction, per sample, against the continuous
forward answer and the particles' exact answer; samples 1–3, the first never cut
by the box edge).

| case | rule | before (at or before) vs continuous | after (nearest) vs continuous | after vs particle-exact |
| --- | --- | --- | --- | --- |
| 1.0°, 60 s | `trapezoid` | 0.000 / +0.547 / +1.888% | 0.000 / +0.043 / +0.133% | 0.000 / −0.040 / −0.104% |
| 0.25°, 10 s | `trapezoid` | +0.183 / +1.579 / –% | −0.221 / +0.035 / –% | −0.201 / −0.766 / –% |
| 1.0°, 60 s | `endpoint` | 0.000 / +0.048 / +0.107% | unchanged (bit-identical) | 0.000 / −0.034 / −0.130% |

(*Measured*; "before" is the merged-deposit code of 4d0b9ba, "after" adds this
decision; the review predicted +0.13% for the 1.0° case.) The test now models the
nearest node in the same float32 arithmetic and still requires GLIDE to match its
discretised model to 1e-6, for both rules; it adds a check that `trapezoid` is
within 1% of the particles' exact answer, and
`test_release_timing_removes_the_half_step_bias` pins the model's improvement
(within 0.2% of the particles' exact answer at 1.0°, 60 s). The stationary
misaligned-window test (`test_misaligned_release_residence_and_one_bin_emission_are_exact`,
both step paths) now models each rule's activation and still requires the exact
seconds per age bin. The PULSE study's +0.65% from sampling the receptor window
half a step early is the same offset (*argued*); with the nearest node the mean
offset is zero, so that bias should go, but the pulse harness (PR #89) was not
rerun here.

**Consequences.** Every `trapezoid` footprint changes: each particle's path starts
on average half a step later (younger) than before. The golden fixtures and the
benchmark are regenerated with this change (task FREEZE, with decision 0027's
move to 32 sub-steps). Docs: [docs/physics.md](../../docs/physics.md) §7.

**Status.** Accepted, 30 Nov 2026 (Matt approved the change; task FREEZE).
