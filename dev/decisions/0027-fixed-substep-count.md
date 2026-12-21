# 0027 — Hanna turbulence: one fixed sub-step count for every particle, coefficients re-evaluated every sub-step

**Context.** The Hanna scheme sub-steps the turbulence inside each 60 s outer
step. Until this change each particle chose its own count,
$k_p = \lceil \Delta t / (c\,T_{Lw,p}) \rceil$ with $c = 0.5$, capped at
`max_substeps` (6 in every shipped config), from $T_{Lw}$ at its starting
height, and held $\sigma$, $T_L$, $\partial\sigma_w^2/\partial z$ and the
density drift at their starting-height values across the sub-steps. B7 (PR #67)
found that a horizontally uniform neutral boundary layer then holds 1.67 times
its well-mixed share of particles in its lowest 5% at $\Delta t = 60$ s (stable
1.78), and that more sub-steps made it worse. The WM investigation
(`outputs/agents/WM/`, branch `agent/WM-near-surface`) isolated two causes, each
by switching it alone in a prototype that reproduced the production scheme bit
for bit: the frozen coefficients (mostly $T_L$), and a sub-step length that
depends on the particle's height. It affects every GLIDE footprint made so far,
including the golden fixtures. Matt approved the fix before the physics freeze
on 25 Nov 2026 (coordinator's note `outputs/agents/WM/SUBSTEPPING-SUMMARY.md`
§9 and §12, and the review `SUBSTEPPING-REVIEW.md`).

**Decision.**
- Every particle takes the same number of equal sub-steps,
  `turbulence.n_substeps`, in every outer step. The count is a constant of the
  run: never chosen per particle, per step or per batch. It is the compiled
  loop's trip count, so the CUDA-graph step keeps static shapes and no host
  synchronisation (decision 0004), and with every particle active the dynamic
  CPU path and the static path are bit-identical
  (`test_static_and_dynamic_steps_bit_identical_when_all_active`).
- At the start of every sub-step after the first, $\sigma_{u,v,w}$,
  $T_{Lu,v,w}$, $\partial\sigma_w^2/\partial z$ and the density drift are
  re-evaluated at the particle's current height. The gradient's two
  finite-difference probes evaluate $\sigma_w$ only, bit-identical to taking it
  from the full profile.
- **Default $n = 16$** (until 30 Nov 2026; **32 for v1**, see "Revised for v1" below): a 3.75 s sub-step at the shipped 60 s outer step.
  Chosen from the accuracy study (physics.md §6): with the boundary-layer top a
  reflecting lid inside every sub-step, 5 seeds of 20,000 particles, the
  lowest 5% and the 0–40 m layer hold 1.035 / 1.035 (stable), 1.006 / 1.008
  (neutral) and 0.994 / 0.987 (convective) times their well-mixed share, the
  only count tested that is within the ±0.05 target in all three regimes;
  $n = 8$ leaves +0.074 ± 0.005 (stable lowest 5%) and −0.060 ± 0.006
  (convective 0–40 m), $n = 4$ +0.156 and −0.185. Fine-step references
  (1.875 s and 0.9375 s) agree with 1 to within 0.025. On the reference GPU benchmark the step costs 11.7 ms
  against 4.5 ms before, about 11% of the run's wall time (5.2 ms at $n = 4$,
  9.7 ms at $n = 8$).
- `turbulence.substep_c` and `turbulence.max_substeps` are removed; a config
  that sets either is refused with a message naming the replacement. The
  shipped and validation configs no longer set a count and take the default.
- Every active particle-sub-step is counted against
  $\Delta t_{\mathrm{sub}} > 0.5\,T_{Lw}$ and $\Delta t_{\mathrm{sub}} > T_{Lw}$,
  boundary layer and free troposphere separately, with the denominators, inside
  the step and without host synchronisation; the runtime reads the counts once
  per met window into `run_metadata.json` `runtime.substep_exceedance`. This
  replaces task A1's count of particle-steps reaching the old cap
  (`runtime.substep_saturation`, removed). On the reference run at $n = 16$: no boundary-layer sub-step
  and 0.00005% of free-troposphere sub-steps exceed $0.5\,T_{Lw}$ (at $n = 8$,
  0.0039%; A1's cap count had been 2.6% of particle-steps).
- The basal-clamp gradient is left as it was: below $z_{\mathrm{ubl}}$ the
  stencil returns the gradient just above the clamp. Zeroing it there
  (`basal_zero_gradient`, kept as a constructor switch for comparisons) changed
  the lowest 5% and 0–40 m occupancy by at most 0.003 in every regime (same
  seeds), within particle noise.

**Measured, not decided here.** (1) A per-particle count that only *adds*
sub-steps near the ground, $k_p = \max(n, \lceil 60/(0.125\,T_{Lw,p}) \rceil)$,
moves the neutral lowest 5% towards the ground: +0.052 ± 0.006 ($n = 4$) and
+0.017 ± 0.007 ($n = 8$) against the fixed count, above the fixed $n = 16$ it
refines to. That holds **for the neutral column only**: in the stable and
convective columns the same refinement brings the lowest 5% *closer* to 1
(stable −0.044 ± 0.005 from 1.156 at $n = 4$, −0.001 at $n = 8$; convective
+0.136 ± 0.003 from 0.882 and +0.033 ± 0.008 from 0.970), because there the
fixed count's under-resolution at the ground dominates. So adaptivity can
bias (neutral), as argued for A3 (decision 0011), but it is not shown to bias
in every regime. (2) The open-top result recorded here when this decision was
first written (too many particles leaving a convective boundary layer at
practical sub-steps, none at 0.9375 s, removed by a 10 m finite difference) was
wrong in its premises: the boundary-layer top was not well mixed at any
sub-step, the 0.9375 s "reference" was itself biased, and the 10 m probe
reversed the bias rather than removing it (independent review of PR #69,
re-measured with 3 seeds). Settled by decision 0028, which treats $h$ as an
interface. (3) On the reference config, with the code of this decision alone,
the 0–40 m footprint moved by −28%, −16%, +15% and +81% (median over releases,
single seed) at $n$ = 4, 8, 16 and 32 against the old code: not converged in
$n$, as (2) explains. With decision 0028 see that record.

**Revised with decision 0028 (25 Nov 2026).** The closed-column numbers above
were measured with the drift stencil that straddled $h$, which in the closed
column acts at the lid (reverting only the stencil reproduces them: convective
0.994 / 0.987 at $n = 16$, 5 seeds, `study/closed_nostencil.jsonl`). With the one-sided stencil of decision 0028 (5 seeds of 20,000, 2–6 h;
`outputs/agents/WM/interface/study/tables.md`) the lowest 5% / 0–40 m are
1.039 / 1.040 (stable), 1.004 / 1.007 (neutral) and 0.971 / 0.964 (convective) at
$n = 16$; 1.078 / 1.068, 1.011 / 1.009 and 0.938 / 0.910 at $n = 8$; 1.021 /
1.022, 1.006 / 1.009 and 0.987 / 0.983 at $n = 32$. $n = 16$ is still the
smallest count tested within ±0.05 in every regime, and remains the default.
On real meteorology the near-surface footprint is now converged between
$n = 8$ and 16 (reference config, 3 seeds: 0–40 m within 0.4% median, at most
1.2% in any site's day or night releases), so the closed-column criterion,
not the footprints, is what sets the count; 16 costs 4.7 ms more per step than
8 (13.4 against 8.7 ms, about 80 s or 7% of the reference run's wall time;
decision 0028 adds 1.6 ms per step at $n = 16$).
*Qualified, 21 Dec 2026:* "converged between 8 and 16" holds for that reference
config's medians only. On stable nights at Tacolneston the 0–40 m footprint at 32
sub-steps is +1% to +3.7% above 128 (tasks A5 and A5A-SUB, seed 42, reproduced at
independent seeds; [0038](0038-v1-numerical-defaults.md),
[docs/validation/substep-error.md](../../docs/validation/substep-error.md)), mostly a
first-order error of the sub-step itself, which the proposed option of
[0042](0042-half-kick-drift-displacement.md) removes.
The BL half of the exceedance counter is structurally zero under the defaults
($T_{Lw} \ge 30$ s in the boundary layer, so $\Delta t_{\mathrm{sub}} > 0.5\,T_{Lw}$
needs $\Delta t/n > 15$ s, i.e. $n < 4$ at 60 s); it is kept for runs with
`flexpart_tl_floors: false`, a longer step or fewer sub-steps, where it is not.

**Revised for v1: the default is 32 (30 Nov 2026, Matt; task FREEZE).**
`turbulence.n_substeps` now defaults to **32**, a 1.875 s sub-step at the 60 s
outer step. The closed-column criterion above is met at 16 and at 32; what moves
the default is the error on what an inversion uses.
- *The observable and the reference the 1% applies to:* the **predicted receptor
  enhancement computed from the written footprint** (the store × an emission
  pulse, in the documented units), for the emission-pulse case of PR #89
  (merged), **relative to the same prediction at 64 sub-steps**. Matt's
  tolerance is 1% on that quantity. It is not a statement about any other
  observable (the reciprocity sum below, cell-wise footprints, other cases).
- *Measured on the v0-physics candidate code* (task RERUN, PR #93: `src/` of
  agent/FREEZE 910e002, with decisions 0036 and 0037; runs made at a73716b,
  same model code; `outputs/agents/RERUN/pulse`, tables by
  `run_pulse.py --table [--ref 128] --legacy-forward trap outputs/agents/RERUN/pulse`,
  reproduced in docs/VALIDATION.md §3).
  6 seeds matched across counts, 3 M backward and 3 M forward particles per
  count, CPU. Paired differences of the backward-predicted enhancement:
  - 16 vs 64: −2.12%, 95% interval −2.65 to −1.59%.
  - **32 vs 64: −0.64%, 95% interval −1.23 to −0.05%.**
  - 64 vs 128: −0.37%, 95% interval −0.77 to +0.03%.
  - **32 vs 128: −1.00%, 95% interval −1.40 to −0.61%.**
  - Backward against the forward tracer (trapezoid receptor sampling, decision
    0036, read from the records' `forward_trap`): within 0.6% at every count
    (+0.45, +0.54, +0.06, +0.32% ± 0.21% at 16, 32, 64, 128).
  The earlier figures on the code of PR #89 (32 vs 64 −0.70%, 32 vs 128
  −0.96%; `outputs/agents/PULSE/tables.md`) predate 0036 and 0037 and are
  superseded by these; they agree within their noise.
- *What this says about 32 (derived from the above):* **we retain 32 sub-steps
  for v1. On the emission-pulse case, the predicted enhancement is about 1%
  below the 128-sub-step result, the finest count tested. The 32-versus-64
  interval crosses the 1% tolerance.** 128 is a finite reference: 64 against
  128 (−0.77 to +0.03%) is another finite refinement and bounds nothing beyond
  128. On the tall-inlet downwind patch of the HXREC near case 32 is about
  −1.1% against 64 (−1.07%, 64 the reference, only 2 seed pairs;
  docs/VALIDATION.md §3). Under a strict rule that the **whole 95%
  interval must lie inside ±1%**, 32 is **not shown to meet the tolerance**:
  the interval against 64 reaches −1.23%, and against 128 it is centred on −1%.
- *Accepted for v1 as a known limitation (Matt, 1 Dec 2026).* The default stays
  at 32 for v1, with this error documented (STATUS.md, docs/VALIDATION.md §3)
  rather than hidden behind the tolerance.
- *A different observable* (A6, PR #88, docs/VALIDATION.md §3): the
  moving-column reciprocity diagnostic measures the **reciprocity sum ratio**
  (backward footprint against forward concentration over the tested cells), not
  the predicted enhancement. On the candidate code (RERUN, 3 seeds, surface
  receptor moving and steady pooled, measured) the surface excess is +1.45%
  at 16, +0.68% at 32 and +0.78% at 64 (each ±0.39%), with 3, 0 and 3 failing
  runs of 9 (all three cases). PR #88's apparent plateau from 16 to 32 (+1.8%,
  +1.7%, against +0.2% at 64) did not reproduce; sampling variability is a
  plausible explanation. The ± omits the covariance of the moving and steady
  cases, which share seeds; paired by seed (moving and steady averaged within
  each seed), 32 − 16 is −0.78 points, 95% interval −4.73 to +3.18 (PR #93
  review, 2 d.o.f.), so the slope from 16 to 32 is unresolved. The 0/9 at 32
  is from runs with `run_moving_h.py --production-start`; the slow test below
  now uses the same start (Dec 2026). The slow test
  (`test_moving_h_backward_footprint_equals_forward_concentration`) still
  asserts its regression bound (≥ 0.8 of the cells agree, sum in 0.99–1.05)
  before the imperative xfail; the marker stays, with its reason updated to
  this evidence, because a seeded pass with a +0.7% excess is not a reliable
  pass. The entrained receptor, which passes seed 0 by one cell (31 of 34),
  has no measured excess and keeps no marker: it must pass the plan's
  criteria, and a failure is looked at by a person (Matt, 18 Dec 2026).
- *Fallback:* **64**, within about 0.4% of 128 on the pulse (−0.37%, 95%
  interval −0.77 to +0.03%), at a higher step cost (the sub-step loop's trip
  count doubles; argued, not benchmarked here).
- *Long-term fix:* a better integrator that reaches the accuracy of 64 or 128
  at fewer sub-steps (*After v1* below), not a higher count.
- *Cost:* at 32 the step is measured in the reference benchmark regenerated with
  this change (docs/VALIDATION.md §8, `dev/agent/progress/FREEZE.md`).
- *After v1:* a better integrator could reach the same accuracy with fewer
  sub-steps; Codex's study
  (`glide-paper/reviews/2026-11-30-turbulence-integrator-study-gpt6-codex.md`:
  symmetric splitting, a joint velocity–displacement update) is on the post-v1
  roadmap ([dev/roadmap.md](../roadmap.md) §5).
The golden fixtures and the benchmark baseline are regenerated at 32 together
with decision 0036 and the merged trapezoid deposit (task FREEZE). The
well-mixed sub-step length the run compares against
(`main.VALIDATED_SUBSTEP_SECONDS`, 60 s / default) is now 1.875 s, so a run at
16 sub-steps logs the warning that its sub-step is longer.

**Rejected alternatives.**
- *The largest per-particle count over the batch* (the WM prototype, commit
  7c756ae). It removed the bias as well, but a release's footprint then depends
  on which other releases share its batch, and on the reference config a single
  free-troposphere particle in an inversion would set the count for everyone
  almost every step (A1: 2.6% of particle-steps reached the old cap of 6).
- *Keeping the per-particle adaptive count with the coefficients re-evaluated*,
  or a FLEXPART-like count re-chosen every sub-step. Both left the neutral
  lowest 5% at 1.31-1.37 at $c = 0.5$ (WM `exp2`, `exp3`), falling only in
  proportion to $c$.
- *Reinterpreting `max_substeps` as the fixed count.* Every shipped config sets
  it to 6 and the code default was 50; reinterpreting it would silently change
  what those numbers mean. A new key, with the old keys refused by name, makes
  a config that set them choose again.
- *A configurable reporting threshold.* The exceedance threshold is a
  diagnostic, not physics; it is a scheme constant (0.5, the old target), and
  the run records it next to the counts.
- *Changing the free-troposphere integration now* (a $T_{Lw}$ floor above the
  boundary layer, or the exact joint OU velocity-displacement update of
  Gillespie 1996). Out of scope here; the exceedance counts are the measurement
  that decides it.

**Status.** Accepted, 25 Nov 2026 (task WM); default raised to 32 on 30 Nov 2026 (task FREEZE);
32 kept for v1 with its about-1% error a documented limitation on 1 Dec 2026 (task RERUN). The golden fixtures and the
benchmark baseline are not regenerated here; they are regenerated once, after
the residence-counting decision (A2), as planned. Docs:
[physics.md](../../docs/physics.md) §6 and §8,
[turbulence.md](../../docs/turbulence.md) §5 and §9.
