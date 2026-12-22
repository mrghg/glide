# 0038 — The v1 numerical defaults after the convergence study (proposed; no default changed)

**Context.** [validation-plan.md §3](../../docs/validation-plan.md) asks for the
error against each numerical setting as it is refined, and says the results set
the v1 defaults. Task A5 (18 Dec 2026, PR #98) measured it for the outer time
step, the vertical grid and the particle count, on the model source of `main`
at c6a7634; the sub-step count was decided in
[0027](0027-fixed-substep-count.md) and was to be cited only. Every number
below is in
[docs/validation/convergence.md](../../docs/validation/convergence.md), which is
generated from the run records; the order of the stepping scheme was written
down from the code before any time-step sweep
([docs/validation/convergence-design.md](../../docs/validation/convergence-design.md)). The defaults today:
a 60 s outer step and 20,000 particles per release (the shipped configurations;
the code has no default for either), 32 sub-steps (0027), 40 stretched levels
to 15 km ([0017](0017-model-levels-default.md)).

**Decision (proposed, for Matt's review; this task changes no default).**

- Keep the 60 s outer step and 20,000 particles per release. The study gives no
  reason to change either.
- Keep 40 levels for v1, on the record that the vertical grid is **not shown
  to be converged**: the study found no finer grid that is.
- **Look again at the sub-step count before the physics freeze; 0027 is not
  changed here.** It was decided on the emission pulse (32 against 128
  sub-steps: −1.0%). On real meteorology the same comparison is
  +3.4% ± 0.4% in the surface footprint of a stable night-time receptor and
  −0.5% to −0.6% at two daytime ones (item 2). This study was not asked to
  settle the count and does not; it shows that the evidence 0027 rests on does
  not cover that regime.

**Rationale, setting by setting.** *Measured* unless a line says otherwise;
± is one standard error; "above the noise" means more than 2 standard errors.

1. **Outer time step: 60 s.** With the sub-step length held at 1.875 s
   (n = Δt / 1.875 s), so that only the outer step changes:
   - *Real meteorology* (24 h back, 3 receptors × 16 releases of 20,000
     particles): the 0–40 m footprint at 60 s against 30 s differs by
     −0.04% ± 0.13% (Mace Head, 10 m), −0.13% ± 0.11% (Tacolneston 185 m, day)
     and −0.11% ± 0.24% (Tacolneston, a stable night): nothing above the noise.
     At 300 s it is +0.27%, −0.46% and −1.8%.
   - *Emission pulse*: 60 s against 15 s is −0.04% ± 0.08%; 300 s is
     −0.55% ± 0.08%; 900 s is −4.4%.
   - *Horizontal change in h* (an elevated receptor downwind of a deepening
     boundary layer, the hardest reciprocity case), upwind patch: 60 s against
     15 s is −0.54% ± 0.09%, and 180 s is −2.3%. The backward prediction
     against the forward tracer at the same setting (the reciprocity gap) is a
     straight line in the step: −1.12% ± 0.05% per 60 s, reaching
     −0.86% ± 0.07% at a zero step, which is the sub-step's share (with the
     count held at 32 instead, the line reaches −0.10% ± 0.09% at zero). On the
     downwind patch the step has no effect of any size: one of four steps is
     just above the noise (+0.23% ± 0.11% at 90 s) and the gap does not change
     with the step (+0.03% ± 0.09% per 60 s).
   - *The stated order of the scheme was 1; the plan's grade fails.* The pulse
     measures 1.92 ± 0.11 (allowed 0.75 to 1.25), with a first-order
     coefficient of −0.011% ± 0.018% per 60 s: second order. The statement was
     wrong for that case, not the scheme: the first-order terms it listed need
     turbulence that changes along the wind, and the pulse's meteorology is
     horizontally uniform (*argued*). The horizontal-h case, which has such a
     change, measures 1.30 ± 0.12 against the finest step and 1.17 ± 0.14 when
     the finite reference is allowed for: first order within its uncertainty,
     but a fail as the rule is written. On real meteorology no rate can be
     evaluated at a fixed sub-step length (fewer than three steps above the
     noise).
   - *Every time-step grade, the fails included* (the page's first table has
     them all; the graded number is the plan's log-log slope, and beside it,
     not graded, the exponent that allows for the finite reference, because an
     exactly first-order error measured against a 30 s run has a log-log slope
     of 1.2 to 1.6 (*derived*)):
     - sub-step length held: pulse 1.92 ± 0.11 **fail** (1.95 ± 0.10);
       horizontal-h upwind 1.30 ± 0.12 **fail** (1.17 ± 0.14); horizontal-h
       downwind and all six real-meteorology series: cannot be evaluated;
     - count held at 32: pulse 1.33 ± 0.05 **fail** (1.27 ± 0.06);
       horizontal-h upwind 1.253 ± 0.130 **fail** (1.14 ± 0.11); horizontal-h
       downwind 0.91 ± 0.12 pass (0.67 ± 0.19); real meteorology, Tacolneston
       by day 1.30 ± 0.13 and 1.27 ± 0.13 **fail** (1.11 ± 0.11, 1.08 ± 0.10)
       and on the stable night 1.31 ± 0.09 and 1.30 ± 0.07 **fail**
       (1.07 ± 0.06, 1.05 ± 0.06), for the footprint and the concentration;
       Mace Head cannot be evaluated;
     - analytic plume (derived order 2): as designed, cannot be evaluated (the
       error changes sign; the slope of its absolute value, 1.67 ± 0.03 with
       χ² 514 on 4 degrees of freedom, is not a rate); with centred nodes
       (post hoc) 2.09 ± 0.06 and 1.75 ± 0.09, pass.
     The verdicts compare the fitted slope with the range and ignore its
     uncertainty; the real-meteorology and horizontal-h fails are within one
     standard error of the bound, the pulse fails are not.
2. **Sub-step count: 32 (decision 0027), which this study puts in question.**
   - What 0027 rests on (cited; not rerun): on the emission pulse, 32 against
     128 sub-steps is −1.00% ± 0.15%. This study's sweep with the count held at
     32 reproduces it from another direction: a 60 s step against a 15 s one
     (sub-step 1.875 s against 0.47 s) is −0.91% ± 0.14%.
   - What is new: *on real meteorology the sub-step length is the largest
     numerical error found, and at the stable night-time receptor it has the
     other sign.* At a 30 s outer step, 32 sub-steps (0.94 s) against 16
     (1.875 s, the default length) changes the 0–40 m footprint by
     +0.22% ± 0.11% and +0.15% ± 0.11% at the two daytime receptors and by
     **−1.73% ± 0.19%** at Tacolneston 185 m at 06 UTC; the same receptor's
     concentration from a
     fixed emission map changes by −2.4% ± 0.3%. The dependence there is close
     to linear in the sub-step: against 1.875 s, a 3.75 s sub-step is
     +4.1% ± 0.3% and a 9.4 s one +16.6% ± 0.3%, that is about 4% of surface
     footprint per 1.875 s of sub-step (4.1% and 4.2%; 3.5% from the halving
     to 0.94 s) (*derived*). One production release has a standard error of
     0.6% in that footprint, so the change from halving the default sub-step is
     above the noise of a single release.
   - A direct sweep of the count at the default 60 s step, run after seeing
     this and not part of the design (12 h back, the same receptors and
     releases): against 128 sub-steps, 32 sub-steps is **+3.41% ± 0.35%** in
     the 0–40 m footprint of the stable night-time receptor (+3.68% ± 0.33% in
     its concentration) and 64 sub-steps is +0.94% ± 0.21%; at the two daytime
     receptors 32 sub-steps is −0.53% ± 0.15% and −0.60% ± 0.14%, and 64 is
     within the noise (−0.13% ± 0.13%, −0.09% ± 0.15%). The steps 32 → 64 → 128
     shrink (2.5%, then 0.9%, at night), so the error is converging, but 128 is
     a finite refinement. What is *measured* is 32 against 128: +3.41% ± 0.35%.
     That the default's error is at least that, and about 4% if the steps keep
     shrinking at that ratio, is *derived*: it assumes the error at 128 has
     the same sign.
   - *Replicated by the independent review of PR #98* (the reviewer's runs and
     records, in `outputs/agents/A5/review/rerun/`, not this task's): the same
     comparison at seed 1042 gives +2.94% ± 0.32%, and pooled over the
     reviewer's and this task's releases +3.33% ± 0.21% (daytime −0.46% ± 0.10%
     and −0.63% ± 0.11%). The review also found that the three runs'
     configurations differ only in `n_substeps`, that no particle stopped
     early in any of them, and no excess scatter between separate runs.
   - *The regime.* ERA5's boundary-layer height at the grid point nearest
     Tacolneston (52.50° N, 1.25° E) is 168 m at 06 UTC and 153 m at 07 UTC
     (*measured* from the store; the review found the same), so the 185 m
     inlet is 17 to 32 m above it during the release hour and sits at the
     interface, not well above it. It is above it only around that hour: the
     height was 195 m at 05 UTC and 230 to 510 m from 17 to 04 UTC, the period
     most of the footprint comes from.
   - *What this does and does not show.* It is one receptor-hour (17 January
     2024, 06 UTC) at one site, 16 releases, one vertical grid. The counts do
     not share a noise stream, so the differences are unpaired in effect (the
     members' correlation is −0.3 to 0.3). It shows the dependence on the
     sub-step, in two sets of runs that share no run (12 h and 24 h back);
     all of this task's runs use seed 42, the reviewer's do not. It does
     not show how common the regime is, where the error comes from, or that
     128 sub-steps is right: real meteorology has no exact reference.
   - `runtime.substep_exceedance` does not see it: at the default the fraction
     of sub-steps longer than 0.5 T_Lw is zero in the boundary layer and in the
     free troposphere at every receptor (largest ratio 0.13). The counter
     guards the ratio of the sub-step to the Lagrangian time scale, and this
     error is not of that kind. *Not diagnosed.* The receptor sits at the top
     of a shallow stable boundary layer, so the treatment of the
     boundary-layer top within a sub-step is the first place to look
     (*argued*); whether this is a discretisation error or a defect of that
     treatment is open.
   - Under the plan's rule the pulse result fails against this study's noise
     and passes against the noise of one production release (± 2.0% on the
     pulse at 20,000 particles).
3. **Vertical grid: 40 levels, not shown to be converged.** On real
   meteorology (48 h back, members and noise shared across grids) the 0–40 m
   footprint at 40 levels is above its value at 160 levels by +0.64% ± 0.04%
   (Mace Head), +0.50% ± 0.05% (Tacolneston, day) and +0.24% ± 0.10%
   (Tacolneston, stable night). At Mace Head the change from each grid to the
   next finer one grows instead of shrinking: +0.01%, +0.10%, +0.21% and
   +0.32% (± 0.05%) for 40 → 60 → 80 → 120 → 160. The finest grid is therefore
   not a converged reference, and the default's error is not bounded by this
   sweep. A 240-level grid, run after seeing this and not part of the designed
   sweep, continues the trend at the two daytime receptors: 160 → 240 is
   +0.40% ± 0.05% at Mace Head and +0.17% ± 0.03% at Tacolneston, which puts
   the 40-level default +1.04% ± 0.05% and +0.67% ± 0.05% above 240 levels
   (stable night: +0.23% ± 0.12%).
   - Under the plan's rule the default fails against this study's noise at all
     three receptors, and against the noise of one production release (2
     standard errors: 0.56%) at Mace Head; it passes that reading at
     Tacolneston.
   - The 23-level ladder that was the default before task A01 differs more:
     +1.5% and +1.7% at Tacolneston against 160 levels (+0.50% at Mace Head).
   - *Argued, not measured:* the grids differ little near the ground (10 m
     first layer in all; 23 m against 12 m spacing at 100 m) and most aloft
     (212 m against 44 m at 1.5 km). ERA5's own model levels are 135 m apart
     at 1.5 km and 278 m at 5 km (*measured* from the store's geopotential), so
     from 80 levels the grid is as fine as the meteorology everywhere below
     5 km and a finer one adds no information from it. Yet the largest changes
     are from 80 to 120 and from 120 to 160 levels. What still changes there is
     what the model computes from differences between grid levels, of which the
     gradient-Richardson closure of the free troposphere is the obvious
     candidate (a finer grid finds thinner layers below the critical Richardson
     number). The footprint moves accordingly: from 40 to 160 levels, 0.3% to
     1.7% more residence lies between 1 and 5 km and less below 1 km.
   - A finer default is not proposed: the run's host memory grows with the
     level count (6 GiB at 40 levels, 21 GiB at 160, 30 GiB at 240, in this
     configuration),
     and no finer grid of the sweep is itself converged.
4. **Particles per release: 20,000.** The RMS error of an N-particle estimate
   falls at the predicted rate of −1/2:
   - analytic plume (2,000 to 2 M particles): −0.52 ± 0.03, pass;
   - emission pulse (2,000 to 128,000; a sweep added after the designed ones,
     not in the design): −0.52 ± 0.02, pass;
   - real meteorology (1,250 to 20,000 particles against 16 releases of
     80,000; three points, so little power): the 0–40 m footprint −0.52,
     −0.60 and −0.53 (± 0.09) at the three receptors, pass; the concentration
     −0.52 and −0.60, pass, and on the stable night −0.628 ± 0.090, a **fail**
     against the bound of −0.625.
   At 20,000 particles one release of the pulse has an RMS error of 1.9%, and
   one release on real meteorology an RMS error of 0.4% (day) to 0.7% (stable
   night) in the 0–40 m footprint summed over the domain. The count sets the
   noise and nothing else found here, so it is a cost choice, not an accuracy
   threshold.

**What this means for the tolerances of the ladder.** At the shipped defaults
the measured numerical errors of a footprint's surface sensitivity are
systematic, not noise. The largest is the sub-step: about −1% on the synthetic
cases, −0.5% by day on real meteorology, and +3.4% ± 0.4% against 128
sub-steps at the stable night-time receptor (about 4% if it converges as its
last two steps suggest, *derived*). The others are of the order of 1% or
less: the outer step where the boundary layer changes along the wind (about
−0.5% on the synthetic case; not seen on real meteorology) and the vertical
grid (+0.2% to +1.0% against 240 levels, not converged; one day, and −0.52% to
+4.39% over six, see the note of 21 Dec 2026 below). A comparison against
another model at the 1% level would see all three, and at night the first of
them at several per cent.

**Rejected alternatives.**
- *A longer outer step with more sub-steps* (for example 300 s with 160
  sub-steps): −0.5% on the pulse and up to −1.8% on real meteorology for the
  same number of sub-steps, so it saves only the per-step overheads. Not
  proposed before the comparisons of Tier 2.
- *A shorter outer step* (30 s): no measurable gain on real meteorology at
  1.3 times the cost of the eager runs here; it halves the horizontal-h gap's
  step part and leaves the sub-step part.
- *More vertical levels now*: see item 3.
- *Changing the sub-step count in this task*: out of its scope, and the
  evidence here is one stable night at one site. 64 sub-steps would cost about
  1.9 times the eager run time recorded here (573 s against 301 s, in runs
  that shared the GPU two at a time, so not a clean cost).

**Status.** Proposed, 18 Dec 2026 (task A5). Open, in the order they bear on
the freeze: (1) the sub-step count on stable nights: how common the regime is, where the
error comes from, and whether 0027 stands (the cheapest next runs are in the
follow-ups in [docs/validation/convergence-design.md](../../docs/validation/convergence-design.md)); (2) whether the grid dependence of item 3 comes from the
free-troposphere closure (one run with that closure's diffusivity held fixed
across grids would tell).

**Qualified, 19 Dec 2026 (task A5a, PRs #102 and #103).** Both open questions
above were studied. What was found, and what was not:

- *Sub-step count.* On the nights studied the dominant mechanism is a
  first-order error of the sub-step itself: the drift kick is counted twice in
  the displacement. Changing that displacement removed 88% to 89% of the
  32-versus-128 difference at the 185 m Tacolneston inlet on two nights
  (measured, paired; one seed, qualified in the note of 21 Dec 2026 below). A
  residual of 0.3% to 0.4% remained there and not at 10 m;
  its cause is open, and the boundary-layer-top interface is a candidate, shown
  small in one synthetic case and not excluded (later refuted as its source by
  task HALFKICK; note of 21 Dec 2026 below). The stable-night sensitivity
  appeared on every stable Tacolneston night tested (+1.0% to +2.7% at 32
  against 128, five further nights).
- *128 sub-steps is a finite reference, not the converged answer.* The modified
  step and production differ by 0.6% to 1.2% at 128 on those two nights. That is
  the difference between the two schemes at that count; reading it as
  production's error needs evidence that they share a limit, which does not yet
  exist. See [dev/agent/progress/A5A-SUB.md](../agent/progress/A5A-SUB.md).
  *Reframed, 22 Dec 2026:* evidence of that kind now exists, for the nights only. On six
  stable nights at Tacolneston the default is +2.71% ± 0.09% above the half kick at 128 at 32
  sub-steps and +0.65% ± 0.02% at 128, a ratio of 4.2 ± 0.2, as a first-order error with the
  half kick's limit would give (derived; seed 42). Against that reference the default at 32
  is +1.3% to +5.0%, not the +1.0% to +3.7% it shows against its own 128
  ([substep-error.md](../../docs/validation/substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)).
- *Vertical grid.* The free-troposphere closure does not explain the grid
  dependence. In the one case studied (17 Jan 2024) the convection scheme
  explains it at Mace Head and most of it at Tacolneston by day; at Tacolneston
  at 06 UTC it persists with convection off, and that cause is open. The study
  also found two defects in the convection scheme (placement of moved particles,
  and the mass of the bottom layer). See
  [docs/validation/grid-sensitivity.md](../../docs/validation/grid-sensitivity.md).
  *Reframed, 22 Dec 2026:* the grid numbers of item 3 compare the default with its own
  240-level run, which carries the same placement defect, so in 17 of 18 entries they
  understate the default's distance from the reference used here. Against the convection option's 240-level run (the best available reference, not a
  converged or independent one) the default at 40 levels is +0.03% to +7.23% over six days
  ([convection.md §6](../../docs/convection.md#the-default-and-the-option-against-a-reference)).

The proposal to retain 32 sub-steps for now stands, with the stable-night
sensitivity above documented; so do the 60 s outer step and 20,000 particles.
Whether the sub-step count or the 40-level grid should change is to be decided
after the turbulence step and the convection scheme have been corrected and the
two studies repeated. The two linked files arrive with PRs #103 and #102.

**Qualified, 21 Dec 2026 (tasks HALFKICK, SECHECK, HKLOOSE, CONVFIX, CONVDAYS; PRs
#105, #107, #110–#112).** Status unchanged (proposed). What the later studies change
in the evidence above:

- *The 88% to 89%* is a point estimate from one seed (42), and the residual of 0.3% to
  0.4% at 185 m is not established as a sub-step error. The interface was refuted as
  its source (HALFKICK). At Tacolneston 185 m seed 42 sits +0.32% ± 0.12% above six
  independent seeds per night in the 32-against-128 ratio, a high draw that every
  seed-42 entry there shares, production and modified step alike (argued), and the
  pooled residual, +0.18%, is 2.2σ once the nights' shared random numbers are allowed
  for
  ([docs/validation/standard-errors.md](../../docs/validation/standard-errors.md)).
  The stable-night error itself reproduces at independent seeds (A5's +3.41% ± 0.35%
  at seed 42 and +2.94% ± 0.31% at 1042 on 17 January; six new seeds on each of 19 and
  29 January). The modified step is now the option of
  [0042](0042-half-kick-drift-displacement.md) (proposed); its data do not show that
  fewer than 32 sub-steps suffice.
- *Vertical grid.* "In the one case studied" is now six January days
  ([grid-sensitivity.md §7](../../docs/validation/grid-sensitivity.md)): production's
  40-against-240 difference runs from −0.52% to +4.39% (median +0.45%); convection
  carries all of it at Mace Head and half to all at Tacolneston by day on the four
  days with convection off at both grids, and a mixed share at night. Both convection defects
  are corrected behind the option of [0041](0041-convection-mass-consistent-layers.md)
  (proposed), which does not remove the grid sensitivity (see 0041).
- [docs/validation/convergence.md](../../docs/validation/convergence.md) is generated
  from the A5 records and is not edited by hand; its seed-42 sub-step entries at
  Tacolneston 185 m (32 against 128) carry the shared draw above (argued).
