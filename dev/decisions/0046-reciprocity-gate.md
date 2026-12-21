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
   A variant: keep it, with its coverage verdict made symmetric (candidate d:
   forward sensitivity lost to the backward rule, and either direction's mass
   in cells neither rule selects, also capped at 10%). That would make the
   straddling stencil "insufficient" at every seed (13–14% lost) and leaves the
   correct model's verdicts unchanged (measured); it changes an existing test's
   rule, so only the human can make it.
2. **Adopt the proposed gate alongside the present one.** The new slow tests
   (release check, `GLIDE_SLOW_TESTS=1`) and the fast pathwise tests run; the
   present gate stays, unchanged, as a descriptive cell-level check. A6 is then
   judged on the proposed gate, with the present one reported. Cost: the slow
   tier grows by the new tests' run time; two gates to explain.
3. **Replace the present gate by the proposed one.** The present slow case and
   companion tests would be removed or re-marked by the human (this task does
   not touch them). Closing A6 would then require: the proposed gate passing in
   all five cases at the chosen configuration (it passes with the half kick and
   the true mirror; it fails today's defaults, whose full kick is not
   reciprocal at first order and whose reference is in the same order: see
   Evidence); the four planted gross faults detected; the
   choice of the model's configuration (decisions 0042, 0044) made first, since
   the gate's verdict depends on it; and the moving h and other reciprocity
   cases, which this task did not redesign, judged separately.

Any option needs, from the human: which model configuration the gate is run at
(today's full kick fails it; the half kick passes it); whether the forward
reference is the true mirror (needs decision 0044's option, or the hand-written
`--forward-order va`); the seed count of the slow tier (the false-positive
rate does not depend on it; the power does); whether to take the gate's
thresholds from a bootstrap of each comparison (its block test's tail is about
2.5 times nominal in the bootstrap, below); and whether the structured fit
(reported now) joins the verdict.

**Evidence** (the page's Part B; seeds 0–23 at the test's counts):

- Null calibration (measured): 240 split-half exact nulls reject at 5% at the
  designed rate (block 13/240, total 12/240) and never fail the gate (0/240).
  A bootstrap of the mixed design (4,000 replicates) puts the block test's
  0.1% tail at 0.25% (0.12–0.46%) and the total's 0.05% at 0.10%, so the
  delivered rate is perhaps 0.35–0.5% per case and 2–2.5% for the suite
  (derived).
- The correct model (half kick, true mirror) passes in all five cases: 0/120
  single comparisons, 0/30 at four seeds, all five with 24 seeds pooled. The
  present criterion fails the same comparisons 12/120 times (10%).
- Today's defaults (full kick, same order) fail the proposed gate at the
  convective surface, stable surface and stable below-h receptors; the half
  kick alone in the same order fails the same three; the full kick with the
  mirror fails four; symmetric both ways passes all five.
- Planted faults, proposed gate: sign flip, no interface, straddling stencil
  and valve 0.2 detected at every seed (8/8 each); the counting error 16/16;
  the full kick and the same-order step at 2–4 pooled seeds; the valve 0.05
  at about 6–8; a 2% drift error at about 8–12; a 1% drift error not at 8
  (caught exactly by the pathwise sign-construction test). The present
  criterion misses the straddling stencil at every seed (0/8).
- The far-upwind deficit in the stable low rows: −1.2 ± 1.1% (24 seeds, the
  mirror, 2 h) and +0.1 ± 0.4% in 4 h runs (8 seeds): not real at 1%.
- Run time: the new slow tests (five cases at four seeds, four faults) and
  the fast tests are in the page's B7.

**Rejected alternatives** (argued): loosening the 90% criterion or the
coverage cap of the present gate (not done: those are gates, and tuning them to
a model is circular); a band calibrated on the code it gates (circular, as for
the row diagnostic of §3); a per-cell rule pooled by Fisher's method (the cells
are correlated, so its null is not known without a covariance, which the block
statistic estimates directly).

**Status.** Proposed, 21 December 2026 (task RECIPGATE, draft PR #118). Nothing
is adopted; task A6 stays open.
