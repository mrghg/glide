# Convergence studies (task A5): design, stated order and grading terms

Hand-written companion to the generated results page
[convergence.md](convergence.md). It holds what task A5 (18 Dec 2026, PR #98)
fixed before or around its sweeps: the order of the stepping scheme, stated from
the code before any time-step sweep; the terms in which the grading rule of
[validation-plan.md §3](../validation-plan.md) was made computable, with the
amendments made at review; and the sweep design. What the results mean for the
v1 defaults is in
[decision 0038](../../dev/decisions/0038-v1-numerical-defaults.md) (proposed; no
default was changed). The task's progress record, with its incidents, is
[dev/agent/progress/A5.md](../../dev/agent/progress/A5.md).

The text below was moved here from that progress file on 19 Dec 2026 with light
edits only; its dates, and which parts were written before the sweeps and which
after, are as originally recorded. The verifiable record of the next section is
its first commit, 515a151 (author and committer date 2026-12-18 09:03:19 UTC,
seven minutes before the "09:10 UTC" written in it); "pre-registered" here
means written before the sweeps, not the project's validation pre-registration
(A8b).

## The order of the stepping scheme, stated from the code before any Δt sweep

Written 2026-12-18 09:10 UTC, before any Δt sweep was run, from `src/lpdm/main.py`
(`_run`, `_advect_active_particles`, `_advection_alpha_wind_mean`),
`src/lpdm/gpu_engine.py` (`rk2_advect_backward`) and
`src/lpdm/turbulence/hanna.py` (`step`, `_integrate_vertical_substeps`) at
c6a7634. It is a pre-registered prediction and is not edited after the fact. The
only measurements seen before writing it are the pilot runs made to time the
sweeps (`outputs/agents/A5/logs/pilot1.log`: the pulse at Δt = 15, 60 and 300 s
at one sub-step length, 4 M particles, one seed, and the horizontal-h case at
60 s). They show the size of the effect at 300 s (backward −0.8% ± 0.2% against
15 s) and, with three steps and that noise, resolve no rate.

One outer step of length Δt, for every active particle, in this order:

1. *Residence, first half* (`_deposit_trapezoid_node`): the trapezoid rule over the step nodes
   ([decision 0029](../../dev/decisions/0029-trapezoid-residence-counting.md)), with the release
   moved to the nearest node
   ([decision 0036](../../dev/decisions/0036-release-at-the-nearest-step-boundary.md)). Second
   order in Δt for a path that is smooth between nodes.
2. *Resolved advection* (`rk2_advect_backward`): the midpoint rule in space, with the wind
   interpolated linearly in time and taken at the middle of the step for both stages. Second
   order.
3. *Turbulence* (`HannaScheme.step`), after the advection, not interleaved with it: Lie
   splitting, not Strang. The column quantities (h, u*, L, w*, surface pressure and
   temperature) are read once, at the particle's horizontal position after the advection and
   at the middle of the step in time, and held through all n sub-steps; the horizontal position
   used for the free-troposphere and density lookups is held too. Then n equal sub-steps of
   Δt/n: σ, T_L, ∂σ_w²/∂z and the density drift at the particle's height at the start of the
   sub-step (explicit), the velocity by the exact OU update for those frozen coefficients, the
   drift explicit, the position moved by the new velocity times the sub-step (Euler), the
   boundary-layer-top interface and the ground reflection inside the sub-step.
4. *Meander*: one exact OU velocity update over Δt, then a displacement of that velocity times
   Δt, with σ_m at the step's starting position.
5. *Convection*: once per meteorology interval, independent of Δt.

What each piece contributes to the error in Δt (derived, not measured):

- The sub-step integrator is weak first order in Δt/n in inhomogeneous turbulence (explicit
  coefficients and drift), largest where T_Lw is shortest. In homogeneous turbulence it is
  second order: the displacement variance of "exact OU velocity, then the new velocity times
  the step" is the exact one times 1 + (Δt/T_L)²/12 + … at long times (derived from the
  stationary autocorrelation of the sampled velocity).
- The splitting of advection from turbulence is first order in Δt wherever the two do not
  commute: wind that changes with height (a particle's turbulent vertical displacement within
  the step does not change the wind it was advected with) and turbulence that changes along the
  wind (the column is read after the whole advection: the offset of U·Δt between the backward
  and the forward read that HXREC measured).
- Advection alone, the meteorology's time interpolation at the middle of the step, the
  residence rule and the receptor-window sampling are second order.

**Predicted order in Δt: 1**, for the emission-pulse, horizontal-h and real-meteorology cases,
in both ways of treating the sub-step count:

- *fixed sub-step length* (n = Δt / 1.875 s, so the turbulence integrator's error does not
  change): what remains is the splitting, the column freeze and the meander, first order;
- *fixed count* (n = 32, so the sub-step length is Δt/32): the sub-step error and the
  splitting error both scale with Δt, first order.

They answer different questions: the first isolates the outer step (what a longer or shorter
Δt costs at the validated sub-step length); the second is what a user gets who changes
`dt_seconds` and leaves `n_substeps` alone. Both are reported.

**For the analytic plume the predicted order is 2**, not 1: its turbulence is homogeneous and
its wind uniform, so there is no splitting error and no coefficient freeze, and the only error
is the displacement-variance factor above. (The plume test deposits by the endpoint rule and
production by the trapezoid; in one time bin they differ only at the first and last node,
which lie outside the band scored, so the rule does not enter. Checked: identical to all
printed digits at Δt = 10 and 50 s.)

How the prediction fared is reported on the results page and in decision 0038: the emission
pulse measured second order (the prediction was wrong for that case, since its meteorology is
horizontally uniform and the first-order terms listed need turbulence that changes along the
wind), and the analytic plume as designed showed a first-order error of the case's quadrature.
Both are recorded as incidents in the progress file.

## Grading (validation-plan §3; the rule is not changed, its terms are made computable here)

Fixed before the sweeps, in `scripts/validation/convergence/analyse.py`:

- *Error*: X(setting) − X(reference), relative to the reference. For the plume the reference is
  the exact solution. For the pulse and the horizontal-h case two are reported: the forward
  tracer at the same setting (the reciprocity gap), and the backward prediction at the finest
  setting of the sweep. For real meteorology only the finest setting, which bounds nothing
  beyond itself.
- *Particle noise of an error*: its standard error (from members or seeds; paired where the
  settings share seeds and noise streams). "Above the particle noise" is |error| > 2 standard
  errors, the figure library's band.
- *Rate* (time step, particle count): the weighted least-squares slope of log |error| against
  log setting over the points above the noise, as the plan words it; pass if within 25% of the
  predicted rate (0.75–1.25 for first order, 1.5–2.5 for the plume, −0.625 to −0.375 for the
  particle count). Fewer than three points above the noise: "cannot be evaluated", reported as
  the finding. Reported beside it, not graded: the fit of c·(Δt^p − Δt_ref^p), which removes
  the bias of measuring against a finite reference.
- *Particle count*: the error of an N-particle estimate is itself particle noise, so "above
  the particle noise" cannot be applied to it as written. The slope is fitted to the RMS error
  of independent N-particle estimates against the reference over every N, and again over the
  N where the RMS error is at least twice the bias floor (|mean error| at the largest N), and
  both are reported.
- *Sub-step count and vertical levels*: (a) |error against the finest setting| does not rise
  from one refinement to the next by more than 2 standard errors; (b) the default's difference
  from the next finer setting, and from the finest, is below the particle noise. "The particle
  noise" in (b) is ambiguous in the plan: the noise of this study's comparison (which shrinks
  as more particles are run) or the noise of one production release (20,000 particles). Both
  are computed and reported (recorded as an incident in the progress file).

**Amended at review, 18 Dec 2026 about 17:00 UTC, after every table had been seen** (so these
are not pre-registered; the first tables, at 848ff01, were made without them):

- *Errors of both signs.* The plan measures the rate as "the slope of the error against the
  setting on logarithmic axes". The task had made that computable as the slope of log |error|
  without saying what happens when the error changes sign over the fitted range, and the page
  printed "pass" for the one such fit (the plume as designed: +1.67 ± 0.03, χ² 514 on 4 degrees
  of freedom). An error of both signs has no slope on logarithmic axes, so the verdict is now
  "cannot be evaluated", with the slope of |error| printed beside the reason. One grade
  changes: that one, from pass to cannot be evaluated.
- *The finite-reference fit on real meteorology.* The *Rate* term above promises it beside
  every graded slope; `realmet_dt_block` did not compute it. It does now. No verdict changes:
  the graded number stays the plan's log-log slope.
- *The note on uncertainty* ("the slope's uncertainty spans a bound") is now printed for a
  pass as for a fail, and the page's reading guide says that the fit is weighted by
  (|error| / s.e.)², how the slope's standard error is formed, and that the verdict ignores
  it.

## Sweep design (seeds, particle counts, expected runtime and memory)

Outputs: `outputs/agents/A5/` in the main checkout (records, logs, GPU time log). GPU runs are
eager (no `torch.compile`), one lock hold per job, each stopped at twice its estimate.

| sweep | case | settings | particles per setting | device | estimate |
| --- | --- | --- | --- | --- | --- |
| S (fixed sub-step length 1.875 s) | pulse | (Δt, n) = (15, 8), (30, 16), (60, 32), (90, 48), (180, 96), (300, 160), (450, 240), (900, 480) | seeds 0–2, each 20 members × 400,000 backward and 8 M forward: 24 M each way | GPU | 200 s a job, 24 jobs, 80 min; < 8 GB device |
| S | horizontal-h (near case) | (15, 8), (30, 16), (60, 32), (90, 48), (180, 96) | seeds 0–1, each 8 members × 1 M backward and 8 M forward per patch: 16 M | GPU | 200 s a job, 10 jobs, 35 min; < 8 GB |
| N (fixed count 32) | pulse | Δt = 15, 30, 90, 180, 300 (60 shared with S) | seeds 0–1, 20 × 200,000 and 4 M forward: 8 M | GPU | 25 min in all |
| N | horizontal-h | Δt = 15, 30, 90, 180 | seed 0, 8 × 1 M and 8 M forward: 8 M | GPU | 20 min in all |
| time step, particle count | analytic plume | Δt = 2.5, 5, 10, 25, 50, 100, 200 s at 3.2 M particles, 8 seeds; N = 2,000 … 2,048,000 at Δt = 5 s, 16 seeds | as given | CPU, 8 threads | 30 min; < 4 GB |
| vertical grid | real met | 23-level ladder (pre-A01), 40 (default), 60, 80, 120, 160 stretched levels | 3 receptor-hours × 16 members × 20,000; members and noise streams shared across grids | GPU | 6–8 min a run; device < 10 GB, host < 20 GB (estimated before each run from the level count) |
| time step | real met | fixed count 32: Δt = 30, 60, 120, 300; fixed length: (30, 16), (120, 64), (300, 160) | as above | GPU | 45 min in all |
| particle count | real met | 1,250, 5,000, 20,000, 80,000 per release, 16 members | as given | GPU | 20 min in all |

Not all of this was run (the pulse's third seed and the second seeds of the count-32 sweeps
were not), and some runs were added after results were seen; what was run is given in each
table of [convergence.md](convergence.md) ("particles × seeds") and in the progress file. The
real-meteorology runs took about twice the estimate above, so the real-meteorology time-step
and particle-count sweeps were run 24 hours back rather than 48.

The pulse and horizontal-h harnesses are those of `tests/test_reciprocity_pulse.py` and
`tests/test_reciprocity_hx.py` with only `dt_s` replaced (`run_synthetic.py`). The steps are
chosen to divide the pulse's 900 s age bins, its 2,700 s emission and the 3,600 s receptor
window. The horizontal-h sweep stops at 180 s: the forward reference counts residence in a
500 m box, and at Δt = 180 s a particle already moves 900 m a step.

Real meteorology (`run_realmet.py`): Mace Head 10 m at 13:00 UTC, Tacolneston 185 m at 13:00
UTC (daytime) and at 06:00 UTC (a stable night; ERA5's boundary-layer height at the nearest
grid point is 168 m at 06 UTC and 153 m at 07 UTC, 17 to 32 m below the inlet, and 230 to 510 m
in the twelve hours before; corrected at review from "130–170 m", which could not be traced to
a record), all on 17 January 2024, one-hour windows, 48 h back, shipped physics with
convection. The meteorology box is lon −60…30, lat 30…75 (part of the store, to keep the read
short; particles leaving it stop, at every setting alike). Observables: the footprint by layer,
the 0–40 m footprint by distance ring (0–50, 50–200, 200–800, > 800 km) and time-ago band
(0–3, 3–12, 12–24, > 24 h), and the 0–40 m footprint times a fixed synthetic emission map. The
met windows of each vertical grid are read once on CPU and kept on disk for the GPU runs
(`install_met_cache`: the production reader's own output, saved and read back). The data are
the January 2024 EUROPE ERA5 development store, not the 2019 case library, which is the
validation set and is not opened before the pre-registration.

GPU budget: 6 GPU-hours (spec); planned about 4. Used: 4.29 h of lock holds
(`outputs/agents/A5/gpu_time.log`).

## Follow-ups proposed by A5 (not started)

As task A5 left them on 18 Dec 2026. The first two are also the open questions of decision
0038, and task A5a later took both up (see 0038, "Qualified, 19 Dec 2026"); the list is kept
here as A5 wrote it.

- **The sub-step length on stable nights** (bears on decision 0027 and on the freeze), in
  order of cost. (a) The same three counts plus 256 on the stable receptor, 12 h back: one more
  run of about 35 minutes eager (two GPU holds at 6 h back), to see whether the step 64 → 128
  (+0.9%) keeps shrinking; this bounds the default's error at that receptor. (b) The
  32 / 64 / 128 trio on four or five other stable nights and at a surface inlet (three runs of
  5, 10 and 19 minutes each): how common the regime is. (c) A synthetic reciprocity case with
  an elevated receptor above a shallow stable boundary layer, in the A6 harness (CPU): the only
  one of the three with an exact reference, so the only one that says which count is right and
  where the error comes from. The exceedance counter of 0027 does not flag the regime and would
  need a second diagnostic if the count stays at 32.
- **Where the vertical-grid dependence comes from**: one real-meteorology run per grid with the
  free-troposphere diffusivity held to a common field (or the closure evaluated on ERA5's own
  levels and interpolated), to test the argued cause; until then no grid is a converged
  reference.
- The plan's convergence grades need four clarifications in `docs/validation-plan.md` §3 (which
  noise; the particle-count rate; a reference that is a finite step; an error that changes
  sign), and its first-order prediction for the time step holds only where the turbulence
  changes along the wind.
- The design's remaining seeds (pulse seed 2; horizontal-h and count-32 second seeds) if a
  tighter rate for the horizontal-h case is wanted: it sits on the bound of the allowed range
  (1.253 ± 0.130 against 1.25 at a count of 32).
- A line about the /home quota and the scratch area in `dev/agent/INSTRUCTIONS.md`.
