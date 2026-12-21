# 0046 — The steady reciprocity gate: keep it, add a proposed gate alongside it, or replace it (proposed; nothing adopted)

**Context.** Task A6's steady reciprocity check (`tests/test_reciprocity.py`,
the slow `test_backward_footprint_equals_forward_concentration` and its
companions) asks that at least 90% of the jointly selected cells, and their sum,
agree within 95% bootstrap ranges. Three things are known about it (measured
19–20 December, tasks A6TABLE and SPLITORDER and their reviews): a perfect model
fails it in 7.5–14% of single runs; its forward reference runs in the backward
run's own step order, which is not the time reverse of it and differs along the
wind by $\Delta t\ [U(z_S) - U(z_R)]$; and its planted `straddling_stencil` fault
is not detected, because the joint ≥ 50-particle selection removes every cell
where the fault shows and the coverage verdict counts only backward sensitivity
lost to the forward rule. The review of PRs #108–114 asked for a test that
detects the interface defect with the proposed ordering, seeds and coverage
requirements, or else an explicit record of the gap. Task RECIPGATE wrote a
specification first and measured a proposed gate against the present one
([docs/validation/reciprocity-gate.md](../../docs/validation/reciprocity-gate.md)).

**The proposed gate** (in `tests/test_reciprocity_gate_v2.py`, new file):

- the forward reference in the true mirror arrangement (backward
  `advect_first` against forward `turbulence_first`, through
  `simulation.step_splitting` of decision 0044, proposed);
- per-particle sums over 20 fixed blocks of the section, pooled over $k$ seeds;
  a block $\chi^2$ against its analytic null on the blocks both directions
  sample, the total over every cell as a $z$, and a one-sided presence test for
  blocks only one direction samples; no selection runs;
- a designed false-positive rate of 0.2% per case, at most 1% for the five
  cases;
- pathwise identities with sheared wind in the default suite (exact): the sign
  construction of the whole step in every arrangement, and the time reversal
  of the advection along recorded turbulent paths.

The evidence (null calibration, power against eleven planted faults, the four
model configurations, the run time) is in the page's Part B; the summary is in
"Evidence" below.

**Options for the human** (not chosen here):

1. **Keep the present gate as it is.** A6 stays open against its criterion. The
   known facts stay recorded: its chance failure rate, the same-order reference,
   and the undetected `straddling_stencil` (the direct unit test
   `tests/test_hanna.py::test_drift_stencil_stays_on_the_particles_side_of_h`
   covers the stencil itself; a mutation that lets it straddle h fails it). Cost:
   nothing new; the gate's verdict stays hard to read (a single seed's pass or
   fail says little) and blind to one-way interface faults.
2. **Adopt the proposed gate alongside the present one.** The new slow tests
   (release check, `GLIDE_SLOW_TESTS=1`) and the fast pathwise tests run; the
   present gate stays, unchanged, as a descriptive cell-level check. A6 is then
   judged on the proposed gate, with the present one reported. Cost: the slow
   tier grows by the new tests' run time; two gates to explain.
3. **Replace the present gate by the proposed one.** The present slow case and
   companion tests would be removed or re-marked by the human (this task does
   not touch them). Closing A6 would then require: the proposed gate passing in
   all five cases at the chosen configuration (it passes with the half kick and
   the true mirror, and it fails today's defaults, which are not reciprocal at
   the sub-step: see Evidence); the four planted gross faults detected; the
   choice of the model's configuration (decisions 0042, 0044) made first, since
   the gate's verdict depends on it; and the moving-$h$ and other reciprocity
   cases, which this task did not redesign, judged separately.

Any option needs, from the human: which model configuration the gate is run at
(today's full kick fails it; the half kick passes it); whether the forward
reference is the true mirror (needs decision 0044's option, or the hand-written
`--forward-order va`); and the seed count of the slow tier (the false-positive
rate does not depend on it; the power does).

**Evidence.** See the page's Part B. (Summary filled in at the end of the task.)

**Rejected alternatives** (argued): loosening the 90% criterion or the
coverage cap of the present gate (not done: those are gates, and tuning them to
a model is circular); a band calibrated on the code it gates (circular, as for
the row diagnostic of §3); a per-cell rule pooled by Fisher's method (the cells
are correlated, so its null is not known without a covariance, which the block
statistic estimates directly).

**Status.** Proposed, 21 December 2026 (task RECIPGATE, draft PR #118). Nothing
is adopted; task A6 stays open.
