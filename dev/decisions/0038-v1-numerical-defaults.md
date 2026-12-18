# 0038 — The v1 numerical defaults after the convergence study (proposed; no default changed)

**Context.** [validation-plan.md §3](../../docs/validation-plan.md) asks for the
error against each numerical setting as it is refined, and says the results set
the v1 defaults. Task A5 (18 Dec 2026, PR #98) measured it for the outer time
step, the vertical grid and the particle count, on the model source of `main`
at c6a7634; the sub-step count was decided in
[0027](0027-fixed-substep-count.md) and is cited. Every number below is in
[docs/validation/convergence.md](../../docs/validation/convergence.md), which is
generated from the run records; the order of the stepping scheme was written
down from the code before any time-step sweep
([dev/agent/progress/A5.md](../agent/progress/A5.md)). The defaults today:
a 60 s outer step and 20,000 particles per release (the shipped configurations;
the code has no default for either), 32 sub-steps (0027), 40 stretched levels
to 15 km ([0017](0017-model-levels-default.md)).

**Decision (proposed, for Matt's review; this task changes no default).**
Keep all four for v1. The study gives no reason to change the time step, the
sub-step count or the particle count. It does not show the vertical grid to be
converged, and says so below; it also gives no finer grid that is.

**Rationale, setting by setting.** *Measured* unless a line says otherwise;
± is one standard error.

1. **Outer time step: 60 s.**
   - With the sub-step length held at 1.875 s, the emission pulse's predicted
     enhancement at 60 s is +0.10% ± 0.11% from its value at 15 s, and stays
     within 0.5% up to 300 s (−0.44% ± 0.14%); at 900 s it is −4.3%. The
     horizontal-h case (an elevated receptor downwind of a deepening boundary
     layer, the hardest reciprocity case) is −0.45% ± 0.17% at 60 s against
     15 s, upwind patch, and −2.2% at 180 s.
   - The backward prediction against the forward tracer at the same setting
     (the reciprocity gap) on the horizontal-h upwind patch is linear in the
     step: −1.10% ± 0.07% per 60 s with the sub-step length held, and −1.91% ±
     0.08% per 60 s with the count held at 32, where it extrapolates to
     −0.09% ± 0.13% at a zero step. So of the −1.9% gap at the shipped 60 s
     and 32 sub-steps, about half comes from the outer step and half from the
     sub-step, and both vanish under refinement.
   - The stated order of the scheme was 1. The pulse at a fixed sub-step length
     measures 1.98 ± 0.14: a fail of the plan's grade (0.75 to 1.25), because
     the statement was wrong for that case, not because the error is large.
     *Argued, not checked numerically:* advection followed by turbulence is the
     symmetric (second-order) splitting shifted by half a step of advection at
     the two ends of a path, so the first-order term is an offset of U·Δt/2
     between the wind and the turbulence columns. It matters where the
     turbulence changes along the wind (the horizontal-h case, where the gap is
     linear in the step) and cancels where it does not (the pulse).
   - With the count held at 32 (what a user gets who changes `dt_seconds`
     alone) the pulse is −0.91% ± 0.14% at 60 s against 15 s and −8.5% at
     300 s: the sub-step, not the outer step, is what limits a longer step.
     A longer outer step is therefore usable only with the sub-step length kept
     (n = Δt / 1.875 s), which costs the same number of sub-steps.
   - Real meteorology: see the results page (24-hour runs, 30 to 300 s).
2. **Sub-step count: 32** (decision 0027, cited; not rerun). Task RERUN's
   emission-pulse study: 32 against 128 sub-steps is −1.00% ± 0.15%, and 32
   against 64 is −0.64% ± 0.23%. This study's own sweep reproduces it from
   another direction: at 32 sub-steps, a 15 s step (sub-step 0.47 s, that of
   128 sub-steps at 60 s) against 60 s differs by −0.91% ± 0.14%. Under the
   plan's rule the default fails against this study's noise and passes against
   the noise of one production release (± 2.0% for 20,000 particles); the
   exceedance counters are zero in the boundary layer at every sweep point.
3. **Vertical grid: 40 levels, not shown to be converged.** On real
   meteorology (48 h back, 3 receptors × 16 releases of 20,000 particles,
   members and noise shared across grids) the 0–40 m footprint at 40 levels is
   above its value at 160 levels by +0.64% ± 0.04% (Mace Head, 10 m inlet),
   +0.50% ± 0.05% (Tacolneston, 185 m, day) and +0.24% ± 0.10% (Tacolneston, a
   stable night). At Mace Head the change from each grid to the next finer one
   grows instead of shrinking: +0.01%, +0.10%, +0.21% and +0.32% (± 0.05%) for
   40 → 60 → 80 → 120 → 160. The finest grid is therefore not a converged
   reference, and the default's error is not bounded by this sweep.
   - Under the plan's rule the default fails against this study's noise at all
     three receptors, and against the noise of one production release (2
     standard errors: 0.56%) at Mace Head; it passes that reading at
     Tacolneston.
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
     number). The footprint moves accordingly: with 120 and 160 levels, 0.2% to
     1.7% more residence lies between 1 and 5 km and less below 1 km.
   - A finer default is not proposed: the run's host memory grows with the
     level count (6 GiB at 40 levels, 21 GiB at 160, in this configuration),
     and no finer grid of the sweep is itself converged.
4. **Particles per release: 20,000.** The RMS error of an N-particle estimate
   falls at the predicted rate: −0.52 ± 0.03 for the analytic plume (2,000 to
   2 M particles) and −0.52 ± 0.02 for the emission pulse (2,000 to 128,000);
   both pass. At 20,000 particles one release of the pulse has an RMS error of
   1.9%, and one release on real meteorology a standard error of 0.3% to 0.6%
   in the 0–40 m footprint summed over the domain. The count sets the noise
   and nothing else, so it is a cost choice, not an accuracy threshold.

**What this means for the tolerances of the ladder.** At the shipped defaults
the measured numerical errors of a footprint's surface sensitivity are of the
order of 1%: the sub-step (about −1%), the outer step where the boundary layer
changes along the wind (about −1%), the vertical grid (+0.2% to +0.6% against
160 levels, not converged). They are systematic, not noise, and of the same
sign in the reciprocity cases (the backward prediction is low). A comparison
against another model at the 1% level would see them.

**Rejected alternatives.**
- *A longer outer step with more sub-steps* (for example 300 s with 160
  sub-steps): −0.4% on the pulse for the same number of sub-steps, so it saves
  only the per-step overheads, and the horizontal-h gap grows with the step
  (−2.2% at 180 s). Not proposed before the comparisons of Tier 2.
- *A shorter outer step* (30 s): halves the horizontal-h gap's step part at
  twice the cost; the sub-step part stays.
- *More vertical levels now*: see item 3.

**Status.** Proposed, 18 Dec 2026 (task A5). Open: whether the grid dependence
of item 3 comes from the free-troposphere closure (one run with that closure's
diffusivity held fixed across grids would tell), and whether it should be
settled before the physics freeze.
