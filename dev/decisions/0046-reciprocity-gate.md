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

- the forward reference in the true mirror arrangement of the outer splitting
  (backward `advect_first` against forward `turbulence_first`, through
  `simulation.step_splitting` of decision 0044, proposed). The vertical chain
  inside the step is shared code, its own reverse in law and to first order
  only;
- per-particle sums over 20 fixed blocks of the section, pooled over $k$ seeds;
  a block $\chi^2$ against its analytic null on the blocks both directions
  sample, the total over every cell as a $z$, and a one-sided presence test for
  blocks only one direction samples; no selection runs;
- a designed false-positive rate of 0.2% per case, at most 1% for the five
  cases;
- four verdicts: "pass"; "fail" (a test rejects); "insufficient" (no block both
  directions sample, or too much mass untested); "invalid" (a non-finite value,
  a direction with no sensitivity, or a degenerate variance: a broken run, not
  evidence about the model). Only "pass" passes;
- four seeds pooled per case in the slow tier, each case with its own seeds
  and forward and backward never sharing a torch seed (the new tests' default
  scheme);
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
rate does not depend on it; the power does, see "What the gate cannot see");
and whether the structured fit (reported now) joins the verdict. An option, not
recommended on the present evidence: thresholds from a bootstrap of each
comparison (the bootstrap tail is at nominal, below).

**What the gate cannot see at its recommended setting** (four seeds; derived
from the correct model's runs, the review's figures reproduced):

- a uniform error in the total below about 0.5–1.0% passes more often than
  not (detected 50% of the time at 0.54% at the convective surface receptor,
  0.73–0.96% elsewhere; 80% at 0.67–1.19%);
- an error confined to one block below about 6 of that block's standard
  errors (0.15–0.8% of its mass);
- so the full kick's known first-order error at the stable below $h$
  receptor (+0.5%) passes 4 of 4 groups of four seeds, as does the same-order
  step there; a 2% backward drift error fails 1 of 8 groups of four seeds
  (two cases), a 1% error none of 4;
- an error both directions share is invisible to the default-tier tests and
  is left to this gate at those sizes (a shared drift sign flip and a reversed
  sub-step order fail it at four seeds; the review's mutations);
- anything that needs wind varying in time or space, meander (off, and of
  zero size in this column), and `ground_after_advection` (inert: no vertical
  wind); the case with a moving $h$.

**Evidence** (the page's Part B; revised after the independent review of
PR #118):

- Null calibration (measured): split-half exact nulls reject at 5% at the
  designed rate and never fail the gate. They are not independent across the
  cases of a regime, which share runs and (in the study's inherited seeds)
  seeds; with one case per regime they are consistent with 5%. A4's KS check
  failed once ($k$ = 8, $p$ = 0.004; judged chance, argued). A bootstrap of
  the mixed design at $k$ = 1 and 4 fails the gate in 0.13% of replicates
  per case (95% interval 0.08–0.20%; 15,000 replicates), against the designed
  0.2%; at most about 0.6% for the suite (union bound). An earlier "2.5 times
  nominal" (one run of 4,000 replicates) did not reproduce and is withdrawn.
- At the gate's own setting (seeds 0–3): the correct model (half kick, true
  mirror) passes all five cases, and 0 of 30 disjoint groups of four seeds
  fail; symmetric both ways passes all five. Today's defaults (full kick,
  same order), the half kick in the same order, and the full kick with the
  mirror each fail two cases, the convective and stable surface receptors.
  With all seeds pooled (8–24, not the proposed gate) they fail three or four.
  The present criterion fails the correct model's single comparisons 12/120
  times (10%).
- Planted faults, proposed gate: sign flip, no interface, straddling stencil
  and valve 0.2 detected at every seed (8/8 each); the counting error 16/16;
  the full kick and the same-order step at 2–4 pooled seeds; the valve 0.05
  at about 6–8 (16 seeds run); a 2% drift
  error at about 8–12; a 1% drift error not at 8 (caught exactly by the
  pathwise sign-construction test, which also catches 0.1%). The present
  criterion misses the straddling stencil at every seed (0/8); candidate (d)
  was defined after that result was seen.
- The far-upwind deficit in the stable low rows is unresolved: −1.2 ± 1.1%
  (24 seeds, the mirror, 2 h; 95% interval −3.5% to +1.1%). The 4 h runs do
  not test the 2 h quantity. Resolving 1% at 3 standard errors needs about
  264 seeds at the test's counts, or about 76 at four times the particles
  (derived; command in B6; not run).
- Run time and the departures from the specification: the page's B7 and B9.

**Rejected alternatives** (argued): loosening the 90% criterion or the
coverage cap of the present gate (not done: those are gates, and tuning them to
a model is circular); a band calibrated on the code it gates (circular, as for
the row diagnostic of §3); a per-cell rule pooled by Fisher's method (the cells
are correlated, so its null is not known without a covariance, which the block
statistic estimates directly).

**Status.** Proposed, 21 December 2026 (task RECIPGATE, draft PR #118). Nothing
is adopted; task A6 stays open.
