# A reciprocity gate with a true mirror, a multi-seed rule and a fault it can detect (task RECIPGATE, proposal)

A proposal, not an adopted gate. It adds new tests in new files and a study; it
changes no existing test, tolerance, expected value or marker, and no `src/`.
Task A6 stays open. Which gate to use is the human's decision
([decision 0046](../../dev/decisions/0046-reciprocity-gate.md), proposed).
Labels: **measured** (run here; record named), **derived** (shown), **argued**.

Part A, the specification, was committed before any run of this task (commit
named in `dev/agent/progress/RECIPGATE.md`). Part B holds the results.

## Part A. Specification (written before any run)

### A1. What the gate is for

The steady reciprocity comparison of `tests/test_reciprocity.py` sets the
backward footprint of a receptor against the forward concentration from each
source cell, in a steady, horizontally uniform, sheared column. It is a
statement about the backward operator and the scheme both directions share. The
gate must **detect** these classes of defect:

1. **A wrong sign or a missing or mis-scaled term in the backward operator**
   (the backward drift with the forward sign; a drift term scaled by a few
   percent; advection with the wrong sign). Such a defect makes the backward run
   a different process from the mirrored forward one.
2. **An interface rule that is not reciprocal**: a crossing rule at $h$ (or at
   the ground) whose transfer up differs from its transfer down beyond what the
   density and σ jump require; the boundary-layer top as a one-way valve (the
   `straddling_stencil` fault is a gross example).
3. **A counting or normalisation error** of the footprint: a residence counted
   over a step too many or too few, a wrong density weight.
4. **A first-order asymmetry of the step** that breaks the scheme's transfer
   symmetry (the full-kick displacement's near-surface well-mixed error; a
   step order that is not mirrored between the two runs).

It must **not flag**:

- sampling noise (the false-positive rate below);
- the declared first-order splitting error of the model's own step order, if
  the model keeps it. The backward run in production order and the forward run
  in the mirrored order are each other's exact time reverse in the advection
  (docs/validation/step-splitting.md §2), so comparing them cancels the order
  term identically; the model's own splitting error is then not a reciprocity
  defect and is tested elsewhere (the convergence of the step).

### A2. The arrangement: the true mirror

The forward reference runs in the arrangement whose time reverse is the
backward run's: backward `advect_first` against forward `turbulence_first`,
`symmetric` against `symmetric`, backward `turbulence_first` against forward
`advect_first` (`simulation.step_splitting`, draft PR #114). The present gate
runs both in the same order, which differ by $\Delta t\ [U(z_S) - U(z_R)]$
along the wind.

*Note added after the review (not part of the specification):* "true mirror"
means the outer splitting only. The vertical chain inside the step (the
sub-step update-then-move order, the half kick, the interface rule, the
ground reflection) is the same code in both directions. It is its own reverse
in law and to first order only (B5).

### A3. Candidates compared

- **(a)** The present criterion (at least 90% of the jointly selected cells
  inside their 95% bootstrap range, and the sum over them too; the coverage
  verdict as coded) with the true-mirror forward run.
- **(b)** Multi-seed rules, on $k$ seeds of one case:
  - **(b1)** the mean agreement fraction over $k$ seeds against its
    perfect-model distribution (mean 0.943–0.944 and per-run sd 0.020–0.025
    from the A6TABLE review's double bootstrap; recomputed here from the null
    runs);
  - **(b2)** a **block $\chi^2$**: the section cut into fixed blocks (row
    groups 0–2, 3–6, 7–9, 10–12 of the rows $h/10$ deep, × column groups
    $k \le 0$, 1–2, 3–5, 6–9, 10–20: 20 blocks), the backward-minus-forward
    difference $d$ per block pooled over the $k$ seeds' particles, and
    $T^2 = d^\top \Sigma^{-1} d$ with $\Sigma$ the covariance of $d$ estimated
    from the particles themselves (backward: the covariance of the per-particle
    block sums over the backward particles; forward: the same within each
    source row, rows independent). Under exact reciprocity and the central
    limit theorem $T^2 \sim \chi^2(B)$, $B$ the number of tested blocks (both
    arms at least 50 contributing particles), plus the **total** over all
    cells (no selection) as a two-sided $z$;
  - **(b3)** a **structured** statistic: the generalised-least-squares fit of
    the block differences on (1, along-wind position, height, their product),
    $\hat\beta^\top (X^\top\Sigma^{-1}X)\hat\beta \sim \chi^2(4)$, which puts
    all its power on smooth patterns such as the along-wind gradient.
- **(c)** Pathwise identities with sheared wind, exact and needing no
  statistics, in the default suite: what they can and cannot cover (A6).
- **(d)** A coverage verdict that also counts forward sensitivity lost to the
  backward selection rule and cells either selection excludes: in (b2), a
  block that one arm samples (at least 50 contributing particles) and the
  other does not gets a one-sided **presence test**: under reciprocity its
  sparse arm's expected mass equals the well-sampled arm's, each particle's
  contribution to a block is bounded by
  $c_{\max} = N_{\rm steps}\ \Delta t / \rho_{\min}$
  (times $\Delta z_S / \Delta z_R$ forward), so the sparse arm's
  number of contributing particles is at least Poisson with mean
  $\lambda_{\min} = N\ (\hat m - 2\hat\sigma)/c_{\max}$; observing fewer than
  its $\alpha$ quantile rejects. Blocks that neither arm samples carry the
  rest; if they hold more than 10% of either arm's total, the verdict is
  "insufficient".

### A4. Null distribution and false-positive rate

- (b2), (b3) and the total: the analytic $\chi^2$ and normal nulls, **checked**
  (not assumed) on exact nulls: every run is split into two independent halves
  of its particles (forward against forward, backward against backward), each
  half scored by the same statistic, at least 20 seeds per case; and on a
  bootstrap of the mixed (backward against forward) design. The check: the null
  $p$-values are uniform (Kolmogorov–Smirnov $p > 0.01$ pooled over cases) and
  the rejection rate at $\alpha = 0.05$ is consistent with 5% (binomial).
- (a) and (b1): the existing exact-null records (A6TABLE, 8 per case), the
  A6TABLE review's double bootstrap, and this task's runs.
- **Designed false-positive rate: 0.2% per case** for the proposed gate (the
  three tests of (b2)/(d) Bonferroni-split 0.1% block $\chi^2$, 0.05% total,
  0.05% presence), so **at most 1% for the five-case suite** (union bound; the
  cases of one regime share their forward runs, so they are not independent,
  and the bound does not need them to be). A tail as small as 0.2% cannot be
  verified with 20 null runs per case; what is verified is the shape of the
  null distribution (above), and the 0.2% rests on it (argued).

### A5. Power required, faults and seeds

Faults (each test-local, a subclass or harness switch that cannot reach
`src/` behaviour):

| Fault | Where | Class | Size |
| --- | --- | --- | --- |
| `no_backward_sign_flip` | backward only | 1 | gross |
| `no_interface` | both | 2 | gross |
| `straddling_stencil` | both | 2 | gross |
| valve at $h$ | both: an upward crossing of $h$ in the run's own time direction, transmitted by the production rule, is reflected instead with probability $p$ | 2 | $p$ = 0.05 and 0.2 |
| backward drift error | backward only: both drift pieces × $(1+\varepsilon)$ | 1 | $\varepsilon$ = 1%, 2%, 5% |
| counting error | backward only: the release node counted with an extra half step, $\tfrac12\Delta t/\rho$ | 3 | 0.42% of the 2 h total, at the receptor |
| full-kick displacement | both (today's default, `drift_displacement: full`) | 4 | known first order |
| same-order step | the forward run in the backward run's order (today's test) | 4 | known first order |

- **Required**: detection probability at least 90% at the designed
  false-positive rate for the gross faults (sign flip, no interface, straddling
  stencil, valve $p$ = 0.2) at the slow tier's seed count, on the case the
  fault is planted in.
- **Reported, not required**: for each graded fault (drift 1/2/5%, valve
  0.05, counting, full kick, same order) the detection probability at 1, 2, 4
  and 8 pooled seeds, with its binomial uncertainty, and the seed count at
  which it reaches 90%. The full kick and the same-order step **should** be
  flagged at some seed count; the drift error at 1% may not be, and that is a
  statement of the gate's resolution, not a failure.
- Each fault and candidate over at least 8 seeds; detection probability with
  its binomial (Clopper–Pearson) interval.
- **Seeds**: this task's seeds 0–23 per case at the test's counts (40,000
  backward particles, 10,000 forward per source row), the test's own seed
  scheme (so seeds 0–7 reproduce the A6TABLE and SPLITORDER records where they
  overlap). Candidate (a) takes its cell selection from an independent run
  (the next seed's maps) instead of separate selection runs, which is the same
  rule at half the cost.

### A6. Pathwise coverage (candidate c), stated before testing

Argued, to be checked by tests:

- **Exact pathwise**: (i) the sign construction of the whole step with sheared
  wind, in each arrangement: the backward run with noise $\eta$ equals the
  forward run in the same arrangement with $-\eta$ and negated start
  velocities, heights bit for bit and along-wind displacement mirrored
  (interface, ground, half kick, meander included); (ii) the time reversal of
  the advection given the vertical path in the mirror arrangement (the
  step-splitting tests' version), extended to vertical paths taken from real
  turbulent runs that cross $h$ and reflect at the ground.
- **Statistical only**: the reversibility in law of the vertical turbulent
  chain (the Langevin sub-step with its drift, the randomised interface rule,
  the sub-step's first-order errors). A reversed path is generated by
  different noise, so no replay makes it pathwise; that is what the
  statistical gate is for. With the mirror arrangement, (i) and (ii) reduce
  the cell-level reciprocity exactly to this reversibility (argued).

*Note added after the review (not part of the specification):* "meander
included" in (i) was wrong. Meander is off in every run and test of this task
(the scheme's default), so it is not exercised; in this horizontally uniform
column its $\sigma$ would be zero anyway. `ground_after_advection` is inert in
this column, which has no vertical wind (B5).

### A7. Run-time budget

- **Slow tier**: at most **45 minutes on 8 CPU threads** for the five cases at
  the chosen seed count, no selection runs.
- **Fast tier** (default suite): the pathwise tests (seconds each) and, if one
  has real power, a cut-down statistical check under **2 minutes**.

### A8. Expectations (written before the runs)

- The block $\chi^2$ and the total are calibrated on the exact nulls.
- Correct model (half kick, true mirror): passes the proposed gate in all five
  cases at the slow tier's seed count, except possibly the stable surface
  receptor if its far-upwind deficit is real.
- The present criterion with the mirror still fails a perfect model in
  7.5–14% of single runs; (b1) at $k$ = 4 has little power against the valve.
- Gross faults: detected by (b2)+(d) in every seed; `straddling_stencil` by
  the presence test, not by the cell agreement.
- Same order: detected by (b2)/(b3) at a few seeds; full kick: detected at the
  surface receptors by the total; drift 5% detected, 1% not at 8 seeds.
- What would count against the proposal: a null rejection rate above about
  twice nominal; the correct model failing the gate in a case at more than the
  designed rate; a gross fault missed.

## Part B. Results

### B0. In brief

Revised after an independent review of PR #118. What changed, and why, is in
the progress file; the departures from Part A are in B9.

- **The proposed gate is calibrated.** On split-half exact nulls it rejects
  at 5% as designed and never fails. In the bootstrap of the mixed design it
  fails 0.13% of replicates per case (95% interval 0.08–0.20%, 15,000
  replicates at $k$ = 1 and 4), against the designed 0.2% (measured, B2). An
  earlier figure of "2.5 times nominal" came from one run that does not
  reproduce, and is withdrawn. The null counts pooled over cases are not
  independent: cases of a regime share runs and seeds. With one case per
  regime they are consistent with 5%. A4's KS criterion failed once ($k$ = 8,
  $p$ = 0.004), which I judge chance (argued, B2).
- **At its own setting** (four seeds, seeds 0–3) **the correct model passes
  all five cases** (half kick, true mirror; 0 of 30 disjoint groups of four
  fail), **and so does symmetric both ways**. **Today's defaults, the half
  kick in the same order, and the full kick with the mirror each fail two
  cases**: the convective and stable surface receptors (measured, B3). With
  all seeds pooled, which is not the proposed gate, they fail three or four
  cases.
- **Until 22 December the gate passed invalid comparisons.** NaN, infinite or
  empty maps, and pairs with no jointly sampled block, returned "pass" (found by
  an external review). They now return "invalid" or "insufficient". No stored
  run was affected (B10).
- **What a pass at four seeds means**: a uniform error in the total is caught
  80% of the time from 0.7% (convective surface) to 1.2% (stable below $h$),
  and a single block's error from about 6 of its standard errors. The full
  kick's +0.5% at stable below $h$ passes 4 of 4 groups (derived, B3).
- **It detects every gross planted fault at every seed, the straddling
  stencil included** (through the presence test and the total over every
  cell), and the half-step counting error at every seed. The full kick and
  the same-order step need 2–4 pooled seeds; a 2% backward drift error about
  8–12; a 1% drift error is beyond it at 8 seeds and is caught exactly by the
  pathwise test (measured, B4, B5).
- **The default-tier tests catch one-direction errors and the advection
  arrangement, not errors both directions share.** A shared drift sign flip
  or a reversed sub-step order passes every default-tier test, and fails the
  slow gate at four seeds (the review's mutations, B5). Meander is not
  exercised anywhere (off by default).
- **The present criterion cannot see the straddling stencil at any seed
  count**, for a structural reason: its joint selection drops every cell where
  the fault acts. Making its coverage symmetric (candidate d, defined after
  the straddling results) turns it "insufficient" at every seed, by a small
  margin (13–14% against a 10% cap). The stencil has its own direct unit test
  (measured, B4a, B4b).
- **The far-upwind deficit in the stable low rows is unresolved**:
  −1.2 ± 1.1% at 24 seeds in the 2 h runs, a 95% interval of −3.5% to +1.1%
  that contains −1% and reaches −3%. The 4 h runs do not test it (their first
  two hours carry 1.8% of that region's 4 h mass), and the earlier "not real
  at 1%" is withdrawn. Resolving 1% at 3 standard errors needs about 264 seeds
  at the test's counts, or about 76 with four times the particles (derived,
  B6). Not run.
- **Against A8's expectations**: A4's KS check failed at $k$ = 8 (above). The
  tail is at nominal, so A8's first "against" criterion (a null rejection rate
  above twice nominal) does not apply. (b1)
  had more power against the small valve than A8 expected, at a
  false-positive rate it does not control.

### B1. What was run

- **Runs** (measured): the steady cases of `tests/test_reciprocity.py` at the
  test's counts (40,000 backward particles, 10,000 forward per source row, 2 h
  at 60 s, 32 sub-steps), through the test's own `run_particles` and seed
  scheme, by `scripts/validation/reciprocity/run_gate.py` from a frozen copy of
  commit b2cd14b (`src/` identical to this branch's). Each run stores per-particle
  sums over every row × six column groups, the cell means, the contributing
  particles per cell and 400 bootstrap deviations per cell, so every candidate
  is scored on the same runs. Records: `outputs/agents/RECIPGATE/` (task lists,
  logs, analysis JSON and tables); arrays under `/scratch/u6za/chxmr.u6za/RECIPGATE/runs/`.
- **Pairings** (backward : forward): the correct model, half kick, backward
  `advect_first` : forward `turbulence_first` (seeds 0–23); today's test, full
  kick, AV : AV, and half kick, SYM : SYM (seeds 0–7); half kick, AV : AV, and
  full kick, AV : TF (seeds 0–15); the gross faults and the 1% drift error
  (seeds 0–7); the valve 0.05, the 2% and 5% drift errors and the counting
  error (seeds 0–15); the stable variants of B6.
- **Reproduction** (measured): at seed 0 the half-kick, same-order backward and
  forward maps equal the A6TABLE record (`halfkick_d64c1aa/convective_surface_n32.npz`)
  bit for bit; at seed 1 the true-mirror maps equal SPLITORDER's
  (`recip/convective_surface_s1_half_bAV_fTF.npz`) bit for bit. The new
  `run_cases.py --forward-split turbulence_first` reproduces that record's
  verdict (0.8951 of 143 cells, sum 0.99625) and its forward map to $3\times10^{-11}$
  relative (3 threads against 4).
- Candidate (a) takes its cell selection from the next seed's run of the same
  pairing (the test's rule, ≥ 50 different particles in an independent run of
  the same size in each direction), not from dedicated selection runs; so a
  seed's verdict can differ from `run_cases.py`'s at the same seed (seed 1 above:
  0.902 against 0.895), with the same distribution.

### B2. Null calibration (measured)

**Split-half exact nulls** of the proposed statistic: every run of the correct
model split into its even and odd particles, forward against forward and
backward against backward (each half 20,000 backward or 5,000 forward per
source row), seeds 0–23, so 48 nulls per case at $k$ = 1 (24 forward, 24
backward). Rejections at the 5% level and the gate's own verdict at its
designed 0.2%, with 95% Clopper–Pearson intervals; KS is the Kolmogorov–Smirnov
$p$ against a uniform distribution.

| Case | $k$ | Nulls | Block $\chi^2$: $p$ < 0.05 | Total: $p$ < 0.05 | Structured: $p$ < 0.05 | Gate fails (0.2%) | KS $p$ (block, total) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| convective_surface | 1 | 48 | 4/48 (0.02–0.20) | 4/48 (0.02–0.20) | 1/48 (0.00–0.11) | 0/48 (0.00–0.07) | 0.79, 0.98 |
| convective_above_h | 1 | 48 | 0/48 (0.00–0.07) | 1/48 (0.00–0.11) | 0/48 (0.00–0.07) | 0/48 (0.00–0.07) | 0.70, 0.08 |
| stable_surface | 1 | 48 | 3/48 (0.01–0.17) | 3/48 (0.01–0.17) | 3/48 (0.01–0.17) | 0/48 (0.00–0.07) | 0.38, 0.40 |
| stable_below_h | 1 | 48 | 3/48 (0.01–0.17) | 2/48 (0.01–0.14) | 2/48 (0.01–0.14) | 0/48 (0.00–0.07) | 0.66, 0.86 |
| stable_above_h | 1 | 48 | 3/48 (0.01–0.17) | 2/48 (0.01–0.14) | 2/48 (0.01–0.14) | 0/48 (0.00–0.07) | 0.10, 0.76 |
| **all five** | 1 | 240 | 13/240 (0.03–0.09) | 12/240 (0.03–0.09) | 8/240 (0.01–0.06) | 0/240 (0.00–0.02) | 0.18, 0.69 |
| **all five** | 2 | 120 | 4/120 (0.01–0.08) | 3/120 (0.01–0.07) | 6/120 (0.02–0.11) | 0/120 (0.00–0.03) | 0.19, 0.34 |
| **all five** | 4 | 60 | 3/60 (0.01–0.14) | 2/60 (0.00–0.12) | 2/60 (0.00–0.12) | 0/60 (0.00–0.06) | 0.96, 0.63 |
| **all five** | 8 | 30 | 2/30 (0.01–0.22) | 1/30 (0.00–0.17) | 1/30 (0.00–0.17) | 0/30 (0.00–0.12) | 0.22, 0.004 |

- **The rows "all five" are not independent counts.** The cases of one
  regime share their forward runs (by design) and, under the inherited seed
  scheme, their backward torch seed and release-height generator. The
  split-half null $z$ of the backward halves correlates at $r$ = 0.61 between
  stable surface and stable below $h$ (−0.45 surface against above $h$); the
  forward halves at −0.35 between the convective cases (measured,
  `review_response.py indep`, reproducing the review). Their intervals are
  too narrow. **With one case per regime** (independent units, 96 nulls at
  $k$ = 1): surface cases 7/96 block and 7/96 total below 0.05 (3–14%), KS
  $p$ 0.85 and 0.41; cases above $h$ 3/96 and 3/96 (0.6–9%), KS $p$ 0.17 and
  0.18 (measured). Consistent with 5%.
- **A4's criterion failed at $k$ = 8**: the total's KS $p$ = 0.004 against
  the specified $p$ > 0.01. Its values are bimodal: forward halves average
  $z$ = −0.33 and backward halves +0.45, the per-seed offsets at $k$ = 1
  scaled by $\sqrt 8$. With independent units those offsets are −0.20 ± 0.16
  (forward, surface pair) and +0.03 ± 0.15 (backward), 1.3 and 0.2 standard
  errors. (The earlier ±0.09 on this page used 120 dependent values.) The
  variance of null $z$ at $k$ = 1, 2, 4, 8 is 0.95, 0.90, 0.85, 1.16 (the
  review). I judge the KS failure chance (argued): the 30 values at $k$ = 8
  re-pool the same particles as the rows above across dependent cases, so
  their effective number is far below 30. Even and odd particles are
  exchangeable. No offset reaches 2 standard errors with independent units.
  The bootstrap at $k$ = 4 below agrees. It remains a failure of the check as
  specified.
- The smallest of the 240 $k$ = 1 null $p$-values: 0.009 (block), 0.004
  (total); the presence test never fires ($p$ = 1 in every null; on average
  0.2 blocks per null are sampled by one half only).
- **The designed 0.2% per case cannot be verified from 240 nulls** (0/240
  bounds the gate's null failure rate at 1.2% per comparison, one-sided 95%);
  it rests on the null shape above (argued, as specified in A4).
- **The correct model's own comparisons** (backward against forward, true
  mirror, 24 seeds × 5 cases at $k$ = 1) behave as nulls too: 5/120 block
  $p$-values and 2/120 total $p$-values below 0.05, KS $p$ 0.34 and 0.07, the
  smallest block $p$ 0.0013 and total $p$ 0.037; mean $T^2 - B$ between −0.8
  and +1.2 per case.

**Bootstrap of the mixed design** (backward against forward; each arm's
particles resampled, the difference recentred on the run's own so the truth is
exact reciprocity; `analyse_gate.boot_null`, and the same algorithm pooled
over seeds in `review_response.py boot`). Three runs of mine and the review's,
block test at its 0.1%, total at its 0.05%, with 95% Clopper–Pearson
intervals:

| Run | Seeds, $k$ | Generator seed | Replicates | Block $p$ < 0.001 | Total $p$ < 0.0005 | Gate fails (0.2%) | $p$ < 0.05 (block, total) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| first (this page, earlier) | 0–3, $k$ = 1 | 12345 | 4,000 | 10 (0.25%, 0.12–0.46%) | 4 (0.10%) | — | 5.1%, 5.4% |
| the review | 0–3, $k$ = 1 | 99 | 8,000 | 6 (0.08%) | 7 (0.09%) | — | 5.2%, 5.0% |
| the review | 4–7, $k$ = 1 | — | 6,000 | 4 (0.07%) | 3 (0.05%) | — | — |
| the review | 0–3, $k$ = 4 | — | 5,000 | 2 (0.04%) | 2 (0.04%) | — | — |
| rerun | 4–7, $k$ = 1 | 20261222 | 10,000 | 10 (0.10%, 0.05–0.18%) | 2 (0.02%, 0.00–0.07%) | 12 (0.12%, 0.06–0.21%) | 4.8%, 4.9% |
| rerun | 0–3, $k$ = 4 | 20261222 | 5,000 | 5 (0.10%, 0.03–0.23%) | 2 (0.04%, 0.01–0.14%) | 7 (0.14%, 0.06–0.29%) | 4.8%, 5.0% |

Per case, the reruns range from 0 to 4 block failures in 1,000–2,000
replicates (measured, `outputs/agents/RECIPGATE/review_response.json`). The
review also ran permutation nulls (4 and 7 block, 4 and 3 total below the
levels per 10,000).

- **The first run's 10 of 4,000 does not reproduce.** The same seeds and the
  same algorithm with another generator give 6 of 8,000 (the review). Every
  other run sits at or below nominal. The tail counts are clustered: the
  replicates of one seed share their base sample, so one heavy particle can
  produce several extremes. The first run's count is a high draw, not a
  property of the test (argued from the reruns; against the reruns alone,
  Fisher's $p$ = 0.03, which assumes independent replicates and so overstates
  the discrepancy).
- **The false-positive rate, one figure:** the gate fails 19 of 15,000
  bootstrap replicates in my reruns, at $k$ = 1 and 4: **0.13% per case (95%
  interval 0.08–0.20%)**, against the designed 0.2% (measured). Over the
  five cases that is at most 0.63% (upper about 1.0%, union bound; derived).
  The interval is optimistic, because replicates within a seed are not
  independent. The review's pooled block 0.11% and total 0.08% agree.
- Withdrawn: "about 2.5 times nominal", "0.35–0.5% per case" and "2–2.5% for
  the suite". They rested on the first run alone and do not reproduce. The two
  remedies once offered for that tail (thresholds from a bootstrap of each
  comparison, or the block test at 0.04%) are not needed on this evidence.
- The split-half nulls cannot see the tail (0 of 240 below 0.001; 0.24
  expected at the nominal rate).

### B3. The correct model and the four configurations (measured)

**At the proposed gate's own setting** (four seeds pooled, seeds 0–3, as
`test_proposed_gate_passes_with_the_true_mirror` runs it). The next column
counts the disjoint groups of four seeds that fail. The last column is not the
proposed gate: it pools every seed run (8, 16 or 24), which has more power.

| Configuration (backward : forward) | Case | **Proposed gate, seeds 0–3**: $T^2$ / blocks, total b/f, $z$ | **verdict** | Disjoint groups of four that fail | Not proposed: all seeds pooled (seeds), verdict |
| --- | --- | --- | --- | --- | --- |
| today: full kick, AV : AV | convective_surface | 154.5 / 19, 1.0073, +4.7 | **fail** | 2/2 | fail (8) |
| today: full kick, AV : AV | convective_above_h | 16.7 / 19, 1.0001, +0.1 | **pass** | 0/2 | pass (8) |
| today: full kick, AV : AV | stable_surface | 106.6 / 14, 0.9896, -5.0 | **fail** | 2/2 | fail (8) |
| today: full kick, AV : AV | stable_below_h | 27.6 / 17, 1.0053, +1.9 | **pass** | 1/2 | fail (8) |
| today: full kick, AV : AV | stable_above_h | 29.7 / 13, 1.0002, +0.1 | **pass** | 0/2 | pass (8) |
| half kick, AV : AV | convective_surface | 129.7 / 19, 1.0002, +0.1 | **fail** | 4/4 | fail (16) |
| half kick, AV : AV | convective_above_h | 27.1 / 19, 0.9989, -0.5 | **pass** | 0/4 | pass (16) |
| half kick, AV : AV | stable_surface | 62.9 / 14, 1.0013, +0.6 | **fail** | 4/4 | fail (16) |
| half kick, AV : AV | stable_below_h | 28.8 / 17, 1.0003, +0.1 | **pass** | 0/4 | fail (16) |
| half kick, AV : AV | stable_above_h | 28.8 / 13, 0.9991, -0.4 | **pass** | 0/4 | pass (16) |
| half kick, AV : TF (true mirror) | convective_surface | 22.0 / 19, 1.0002, +0.1 | **pass** | 0/6 | pass (24) |
| half kick, AV : TF (true mirror) | convective_above_h | 19.6 / 19, 0.9989, -0.5 | **pass** | 0/6 | pass (24) |
| half kick, AV : TF (true mirror) | stable_surface | 10.7 / 14, 1.0013, +0.6 | **pass** | 0/6 | pass (24) |
| half kick, AV : TF (true mirror) | stable_below_h | 12.9 / 17, 1.0003, +0.1 | **pass** | 0/6 | pass (24) |
| half kick, AV : TF (true mirror) | stable_above_h | 28.9 / 13, 0.9991, -0.4 | **pass** | 0/6 | pass (24) |
| half kick, SYM : SYM | convective_surface | 21.3 / 19, 1.0002, +0.1 | **pass** | 0/2 | pass (8) |
| half kick, SYM : SYM | convective_above_h | 20.0 / 19, 0.9989, -0.5 | **pass** | 0/2 | pass (8) |
| half kick, SYM : SYM | stable_surface | 10.8 / 14, 1.0013, +0.6 | **pass** | 0/2 | pass (8) |
| half kick, SYM : SYM | stable_below_h | 12.8 / 17, 1.0003, +0.1 | **pass** | 0/2 | pass (8) |
| half kick, SYM : SYM | stable_above_h | 28.8 / 13, 0.9991, -0.4 | **pass** | 0/2 | pass (8) |
| full kick, AV : TF (mirror) | convective_surface | 52.8 / 19, 1.0073, +4.7 | **fail** | 4/4 | fail (16) |
| full kick, AV : TF (mirror) | convective_above_h | 12.8 / 19, 1.0002, +0.1 | **pass** | 0/4 | pass (16) |
| full kick, AV : TF (mirror) | stable_surface | 45.7 / 14, 0.9896, -5.0 | **fail** | 4/4 | fail (16) |
| full kick, AV : TF (mirror) | stable_below_h | 10.8 / 17, 1.0053, +1.9 | **pass** | 0/4 | fail (16) |
| full kick, AV : TF (mirror) | stable_above_h | 29.7 / 13, 1.0002, +0.1 | **pass** | 0/4 | fail (16) |

- **Half kick with the true mirror passes all five cases**, at seeds 0–3 and in
  every disjoint group of four (0 of 30). **Symmetric both ways passes too.**
- **Today's defaults fail two cases** at seeds 0–3 (convective surface:
  total +0.73%, $T^2$ 155 on 19 blocks; stable surface: total −1.04%,
  $T^2$ 107 on 14). Stable below $h$ passes at seeds 0–3 (total +0.53%,
  $z$ = +1.9) and fails in the other group of four.
- **The half kick in the same order fails the same two**, through the block
  $\chi^2$ only: the same-order reference shifts each row along the wind.
- **The full kick with the mirror fails the same two**, through both the
  totals (+0.73%, −1.04%) and the block $\chi^2$. It passes at stable below $h$ (+0.53%) and stable above
  $h$ in every group of four, though both fail with 16 seeds pooled.
- **What "passes" means at four seeds** (derived from the correct model's
  runs; the review's figures, reproduced by
  `scripts/validation/reciprocity/review_response.py power`): the total's test
  at 0.05% and the block test at 0.1% catch

| Case | Total's relative s.e. at four seeds | Uniform total error caught 50% / 80% of the time | Blocks tested | One block's error caught 80% of the time |
| --- | --- | --- | --- | --- |
| convective_surface | 0.16% | 0.54% / 0.67% | 19 | 6.0 of its standard errors |
| convective_above_h | 0.21% | 0.75% / 0.93% | 19 | 6.0 of its standard errors |
| stable_surface | 0.21% | 0.73% / 0.90% | 14 | 5.7 of its standard errors |
| stable_below_h | 0.28% | 0.96% / 1.19% | 17 | 5.9 of its standard errors |
| stable_above_h | 0.23% | 0.80% / 0.99% | 13 | 5.7 of its standard errors |

  So a uniform non-reciprocity below about 0.5–1% of the total, or a
  one-block error below about 6 of its standard errors, passes more often
  than not. The full kick's known first-order error is of that size: its
  +0.49–0.53% at stable below $h$ passes 4 of 4 groups, and the same-order
  shift there passes 4 of 4 too. A pass at four seeds does not exclude a
  non-reciprocity of the size the full kick is known to have. Whether four
  seeds are enough is the human's decision (0046).

The earlier table of this section, with all seeds pooled and fail counts at
$k$ = 1 and 4 (every value reproduced by the review), is kept below for
reference; its last four columns are the not-proposed pooled variant.

| Configuration (backward : forward) | Case | Seeds | Gate fails, k = 1 | k = 4 | seeds 0–7 pooled | All seeds pooled: $T^2$ / blocks (null 95%) | total b/f (null ±) | $z$ | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| today: full kick, AV : AV | convective_surface | 8 | 7/8 | 2/2 | fail | 254.7 / 19 (9–33) | 1.0070 (±0.0022) | +6.3 | **fail** |
| today: full kick, AV : AV | convective_above_h | 8 | 0/8 | 0/2 | pass | 22.1 / 19 (9–33) | 0.9998 (±0.0029) | -0.2 | **pass** |
| today: full kick, AV : AV | stable_surface | 8 | 3/8 | 2/2 | fail | 192.8 / 15 (6–27) | 0.9880 (±0.0029) | -8.2 | **fail** |
| today: full kick, AV : AV | stable_below_h | 8 | 1/8 | 1/2 | fail | 73.3 / 18 (8–32) | 1.0066 (±0.0038) | +3.4 | **fail** |
| today: full kick, AV : AV | stable_above_h | 8 | 0/8 | 0/2 | pass | 27.4 / 13 (5–25) | 1.0010 (±0.0032) | +0.6 | **pass** |
| half kick, AV : AV | convective_surface | 16 | 7/16 | 4/4 | fail | 377.3 / 19 (9–33) | 1.0003 (±0.0015) | +0.4 | **fail** |
| half kick, AV : AV | convective_above_h | 16 | 0/16 | 0/4 | pass | 33.9 / 19 (9–33) | 0.9989 (±0.0021) | -1.0 | **pass** |
| half kick, AV : AV | stable_surface | 16 | 3/16 | 4/4 | fail | 152.8 / 15 (6–27) | 0.9994 (±0.0020) | -0.6 | **fail** |
| half kick, AV : AV | stable_below_h | 16 | 0/16 | 0/4 | fail | 73.9 / 18 (8–32) | 0.9999 (±0.0028) | -0.1 | **fail** |
| half kick, AV : AV | stable_above_h | 16 | 0/16 | 0/4 | pass | 27.7 / 14 (6–26) | 1.0007 (±0.0022) | +0.6 | **pass** |
| half kick, AV : TF (true mirror) | convective_surface | 24 | 0/24 | 0/6 | pass | 37.0 / 19 (9–33) | 1.0010 (±0.0012) | +1.6 | **pass** |
| half kick, AV : TF (true mirror) | convective_above_h | 24 | 0/24 | 0/6 | pass | 19.7 / 19 (9–33) | 0.9989 (±0.0017) | -1.2 | **pass** |
| half kick, AV : TF (true mirror) | stable_surface | 24 | 0/24 | 0/6 | pass | 16.4 / 15 (6–27) | 1.0002 (±0.0017) | +0.2 | **pass** |
| half kick, AV : TF (true mirror) | stable_below_h | 24 | 0/24 | 0/6 | pass | 16.0 / 18 (8–32) | 0.9992 (±0.0022) | -0.7 | **pass** |
| half kick, AV : TF (true mirror) | stable_above_h | 24 | 0/24 | 0/6 | pass | 23.9 / 14 (6–26) | 1.0009 (±0.0018) | +0.9 | **pass** |
| half kick, SYM : SYM | convective_surface | 8 | 0/8 | 0/2 | pass | 27.1 / 19 (9–33) | 0.9998 (±0.0022) | -0.2 | **pass** |
| half kick, SYM : SYM | convective_above_h | 8 | 0/8 | 0/2 | pass | 17.8 / 19 (9–33) | 0.9982 (±0.0030) | -1.2 | **pass** |
| half kick, SYM : SYM | stable_surface | 8 | 0/8 | 0/2 | pass | 16.3 / 15 (6–27) | 0.9994 (±0.0029) | -0.4 | **pass** |
| half kick, SYM : SYM | stable_below_h | 8 | 0/8 | 0/2 | pass | 13.6 / 18 (8–32) | 1.0016 (±0.0038) | +0.8 | **pass** |
| half kick, SYM : SYM | stable_above_h | 8 | 0/8 | 0/2 | pass | 22.9 / 13 (5–25) | 1.0003 (±0.0032) | +0.2 | **pass** |
| full kick, AV : TF (mirror) | convective_surface | 16 | 2/16 | 4/4 | fail | 141.2 / 19 (9–33) | 1.0076 (±0.0015) | +9.8 | **fail** |
| full kick, AV : TF (mirror) | convective_above_h | 16 | 0/16 | 0/4 | pass | 15.1 / 19 (9–33) | 0.9993 (±0.0021) | -0.6 | **pass** |
| full kick, AV : TF (mirror) | stable_surface | 16 | 5/16 | 4/4 | fail | 191.4 / 15 (6–27) | 0.9878 (±0.0020) | -11.7 | **fail** |
| full kick, AV : TF (mirror) | stable_below_h | 16 | 0/16 | 0/4 | pass | 55.1 / 18 (8–32) | 1.0049 (±0.0027) | +3.5 | **fail** |
| full kick, AV : TF (mirror) | stable_above_h | 16 | 0/16 | 0/4 | pass | 43.0 / 14 (6–26) | 1.0014 (±0.0022) | +1.2 | **fail** |

- **All four options on: not run.** The other three options (independent
  release streams, stationary meander start, mass-consistent convective
  layers) act on parts of the model this harness does not use (its release
  heights come from the test's own generator, there is no convection scheme,
  and the column is horizontally uniform), so with the half kick they should
  give the half-kick result; argued, not checked.

### B4. Power against the planted faults (measured)

Each fault on the case it acts in, the correct model's rows first (its
false-positive rate). Candidates: (a) the present criterion, selection from
the next seed's runs; (d) the same with the coverage made symmetric; (b1) the
seed-mean of the agreement fraction against the A6TABLE exact-null reference,
one-sided at 0.2%; (b2) the proposed gate; (b3) the structured $\chi^2(4)$ at
0.2% (reported only). Detection counts with 95% Clopper–Pearson intervals;
"seeds for 80%" is derived from all the seeds run (a plug-in: the block
noncentrality and the total's mean $z$ from the all-seed comparison, scaled
with $k$; `analyse_gate.derived_power`), noisy when the effect is small.

| Fault | Case | Seeds | (a) fail / insufficient, k = 1 | (d) not pass, k = 1 | (b1), k = 1 · 2 · 4 · 8 | (b2) gate, k = 1 | k = 2 | k = 4 | k = 8 | (b2) seeds for 80% (derived) | (b3), k = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| correct (half, AV:TF) | convective_surface | 24 | 0 / 0 | 0 | 0/24 · 0/12 · 0/6 · 0/3 | 0/24 (0.00–0.14) | 0/12 (0.00–0.26) | 0/6 (0.00–0.46) | 0/3 (0.00–0.71) | — | 0/24 |
| correct (half, AV:TF) | convective_above_h | 24 | 4 / 0 | 4 | 1/24 · 0/12 · 0/6 · 0/3 | 0/24 (0.00–0.14) | 0/12 (0.00–0.26) | 0/6 (0.00–0.46) | 0/3 (0.00–0.71) | — | 0/24 |
| correct (half, AV:TF) | stable_surface | 24 | 3 / 0 | 3 | 1/24 · 0/12 · 0/6 · 0/3 | 0/24 (0.00–0.14) | 0/12 (0.00–0.26) | 0/6 (0.00–0.46) | 0/3 (0.00–0.71) | — | 0/24 |
| correct (half, AV:TF) | stable_below_h | 24 | 1 / 0 | 1 | 0/24 · 0/12 · 0/6 · 0/3 | 0/24 (0.00–0.14) | 0/12 (0.00–0.26) | 0/6 (0.00–0.46) | 0/3 (0.00–0.71) | — | 0/24 |
| correct (half, AV:TF) | stable_above_h | 24 | 4 / 0 | 4 | 2/24 · 0/12 · 0/6 · 0/3 | 0/24 (0.00–0.14) | 0/12 (0.00–0.26) | 0/6 (0.00–0.46) | 0/3 (0.00–0.71) | — | 0/24 |
| signflip | convective_surface | 8 | 8 / 0 | 8 | 8/8 · 4/4 · 2/2 · 1/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | 8/8 |
| nointerface | convective_above_h | 8 | 8 / 0 | 8 | 8/8 · 4/4 · 2/2 · 1/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | 8/8 |
| straddling | convective_above_h | 8 | 0 / 0 | 8 | 0/8 · 0/4 · 0/2 · 0/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | n/a |
| straddling, full kick | convective_above_h | 8 | 1 / 7 | 8 | 0/8 · 0/4 · 0/2 · 0/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | n/a |
| valve 0.2 | convective_above_h | 8 | 8 / 0 | 8 | 8/8 · 4/4 · 2/2 · 1/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | 8/8 |
| valve 0.05 | convective_above_h | 16 | 12 / 0 | 12 | 3/16 · 4/8 · 4/4 · 2/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 1/4 (0.01–0.81) | 2/2 (0.16–1.00) | 6 | 0/16 |
| drift +1% | convective_surface | 8 | 0 / 0 | 0 | 0/8 · 0/4 · 0/2 · 0/1 | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | 0/1 (0.00–0.97) | 24 | 0/8 |
| drift +1% | stable_surface | 8 | 1 / 0 | 1 | 1/8 · 0/4 · 0/2 · 0/1 | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | 0/1 (0.00–0.97) | 96 | 0/8 |
| drift +2% | convective_surface | 16 | 1 / 0 | 1 | 0/16 · 0/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 2/2 (0.16–1.00) | 12 | 0/16 |
| drift +2% | stable_surface | 16 | 4 / 0 | 4 | 3/16 · 1/8 · 1/4 · 1/2 | 0/16 (0.00–0.21) | 2/8 (0.03–0.65) | 1/4 (0.01–0.81) | 2/2 (0.16–1.00) | 8 | 0/16 |
| drift +5% | convective_surface | 16 | 7 / 0 | 7 | 1/16 · 1/8 · 2/4 · 2/2 | 1/16 (0.00–0.30) | 5/8 (0.24–0.91) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 3 | 0/16 |
| drift +5% | stable_surface | 16 | 15 / 0 | 15 | 14/16 · 8/8 · 4/4 · 2/2 | 10/16 (0.35–0.85) | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 2 | 3/16 |
| count +half step | convective_surface | 16 | 7 / 0 | 7 | 0/16 · 0/8 · 0/4 · 0/2 | 16/16 (0.79–1.00) | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1 | 13/16 |
| count +half step | stable_surface | 16 | 4 / 0 | 4 | 2/16 · 1/8 · 0/4 · 1/2 | 16/16 (0.79–1.00) | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1 | 3/16 |
| full kick, AV:TF | convective_surface | 16 | 11 / 0 | 11 | 0/16 · 0/8 · 0/4 · 0/2 | 2/16 (0.02–0.38) | 4/8 (0.16–0.84) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 3 | 0/16 |
| full kick, AV:TF | convective_above_h | 16 | 3 / 0 | 3 | 0/16 · 0/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | > 256 | 0/16 |
| full kick, AV:TF | stable_surface | 16 | 14 / 0 | 14 | 5/16 · 2/8 · 2/4 · 2/2 | 5/16 (0.11–0.59) | 7/8 (0.47–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 2 | 1/16 |
| full kick, AV:TF | stable_below_h | 16 | 2 / 0 | 2 | 0/16 · 0/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | 16 | 1/16 |
| full kick, AV:TF | stable_above_h | 16 | 2 / 0 | 2 | 1/16 · 1/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | 24 | 0/16 |
| half kick, AV:AV | convective_surface | 16 | 4 / 0 | 4 | 1/16 · 1/8 · 1/4 · 2/2 | 7/16 (0.20–0.70) | 7/8 (0.47–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 2 | 6/16 |
| half kick, AV:AV | convective_above_h | 16 | 3 / 0 | 3 | 2/16 · 0/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | 48 | 0/16 |
| half kick, AV:AV | stable_surface | 16 | 4 / 0 | 4 | 2/16 · 2/8 · 1/4 · 1/2 | 3/16 (0.04–0.46) | 2/8 (0.03–0.65) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 4 | 2/16 |
| half kick, AV:AV | stable_below_h | 16 | 0 / 0 | 0 | 0/16 · 0/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 1/2 (0.01–0.99) | 12 | 0/16 |
| half kick, AV:AV | stable_above_h | 16 | 2 / 0 | 2 | 1/16 · 0/8 · 0/4 · 0/2 | 0/16 (0.00–0.21) | 0/8 (0.00–0.37) | 0/4 (0.00–0.60) | 0/2 (0.00–0.84) | 48 | 0/16 |

What the table says:

- **False positives on the correct model** (rows 1–5, $k$ = 1): (a) and (d)
  12 of 120 (10%, interval 5.3–16.8%); (b1) 4 of 120 (3.3%: its A6TABLE null
  reference is from same-direction nulls with 8 seeds per case, so its 0.2%
  is not what it delivers); (b2) 0 of 120; (b3) 0 of 120.
- **Gross faults** (sign flip, no interface, straddling stencil, valve 0.2):
  (b2) detects each at every seed (8/8, interval 0.63–1.00, $p$-values
  effectively 0), so the A5 requirement (90% at the slow tier's seed count) is
  met with a large margin in effect size (measured), though 8 seeds cannot
  bound the rate above 0.63 by themselves. (a) misses the straddling stencil
  at every seed (B4b); at today's full kick it returns "insufficient" for it
  in 7 of 8 seeds and "fail" in 1: there the fault works the other way (the
  backward total exceeds the forward by 12.8%), and the forward rule drops
  11.5–11.6% of the backward sensitivity, just over the 10% cap.
- **Counting error** (half a step at the release node, 0.4% of the total):
  (b2) 16/16 at $k$ = 1 in both cases, through the block $\chi^2$ (the error
  sits in one block); (a) 7/16 and 4/16.
- **Same-order step** (half kick, AV : AV): (b2) flags the convective surface
  in 7/16 single comparisons, 7/8 at $k$ = 2 and 4/4 at $k$ = 4; the stable
  surface 3/16, 2/8, 4/4; derived 80% at 2–4 seeds. Not flagged above $h$.
- **Full kick** (with the mirror): (b2) 2/16, 4/8, 4/4 at the convective
  surface and 5/16, 7/8, 4/4 at the stable surface; derived 80% at 2–3 seeds.
  (a) flags it more often in single runs (11/16, 14/16), at its 10%
  false-positive rate.
- **Valve 0.05**: (b2) 0/16, 0/8, 1/4, 2/2 (derived 80% at 6 seeds); (a)
  12/16 single runs, at its 10–17% false-positive rate for that case (4/24);
  (b1) 3/16, 4/8, 4/4 but at a false-positive rate it does not control.
- **Backward drift error**: 5% flagged by (b2) at 2–4 seeds; 2% at about 8–12
  seeds (2/2 at $k$ = 8); 1% not flagged at 8 seeds in either case (derived
  80% at 24 and 96 seeds, not reliable at this effect size). **The pathwise
  sign-construction test catches a 1% backward drift error exactly** in one
  run (B5), so the statistical gate does not need to.
- (b3), the structured fit, is reported, not part of the verdict. It flags
  13 comparisons that (b2) passes. Twelve are in the configurations with a
  known first-order error (same order or full kick; 8 of them at stable below
  $h$, at $k$ = 1–4). It flags no comparison of the half kick with the true
  mirror at 32 sub-steps, at any $k$, but the thirteenth is that configuration
  at 64 sub-steps: 1 of the 24 single seeds at the stable surface receptor,
  where 0.2% would give 0.05 (this page omitted it until 22 December). Adding it
  to the verdict would add power against smooth errors and would take a
  share of the false-positive budget (a decision for the human).

### B4a. The straddling stencil's own unit test

`tests/test_hanna.py::test_drift_stencil_stays_on_the_particles_side_of_h`
(three regimes) tests the stencil directly. Measured, in a scratch copy of
`src/` (records `mutation_stencil.diff`, `.log`, `mutation_stencil2.diff`,
`.log`): with the two lines that keep the probes on the particle's side of $h$
removed, all three cases fail (`assert torch.equal(grad, one_sided)`); with the
probes also taking each side's own profile (the planted fault's stencil, which
differences the jump), the three fail and so does
`tests/test_sigma_floor_gradient.py::test_stencil_defects_at_a_stable_top[0.0001]`.
So the stencil itself is covered by a direct test in the default suite, whatever
the end-to-end gate does.

### B4b. Why the present gate cannot see `straddling_stencil`, and which candidates can

Measured (receptor just above the convective $h$, half kick, true mirror;
particle counts from seeds 0–3, verdicts from seeds 0–7; at today's full kick
the fault acts the other way, B4):

- With the stencil straddling $h$ the backward particles released above $h$
  almost never enter the boundary layer: 6–14 of the 40,000 particles reach
  each of the row groups 0–2, 3–6 and 7–9 (distinct particles with a positive
  sum there, seeds 0–7), carrying 0.8–2.2 of 6,778 units of sensitivity,
  against 5,100–7,400 particles and 730–743 units in the correct model. The
  forward particles from the boundary-layer sources still reach the receptor:
  750–1,300 per row group (1,700–2,780 in the correct model), carrying
  1,040–1,130 units (13.3–14.3% of the forward total) against 711–759 in the
  correct model. So the fault is a barrier to the backward particles and also
  raises the forward sensitivity of the boundary layer by about 45%; applied
  alike in both directions, its effect is far from reciprocal (measured,
  `review_response.py straddle`, which reproduces the review's counts). An
  earlier version of this paragraph gave 20–57, 9,000–17,000 and 1,750–3,460:
  all three were sums over the five column blocks of each row group of the
  per-block contributor counts (a particle counted once for every block it
  reaches; the forward one under the fault, not the correct model's, as the
  review suspected), not distinct particles.
- **Candidate (a), the present criterion, passes it at every seed (8/8, agreement
  0.91–1.00 on 32 cells), for three reasons that hold at any seed count.** (1) The joint
  selection needs at least 50 backward particles in a cell; no cell of rows 0–9
  has them, so only the 32 cells of rows 10–11 are scored, where the fault does
  not act. (2) The sum criterion is over the scored cells only, so it never sees
  the missing 14%. (3) The coverage verdict counts only the backward sensitivity
  that the forward rule drops (0 here); the forward sensitivity that the
  backward rule drops (13–14%) is not counted. More seeds do not help: each
  seed is scored alone, and more particles would only add rows 0–9 to the
  scored cells if the backward run carried 50 particles there, which the fault
  prevents.
- **Candidate (d), the same scoring with the coverage made symmetric** (the
  forward sensitivity the backward rule drops, and either direction's mass in
  cells neither rule selects, also capped at 10%), returns "insufficient" at
  every seed (forward lost 13.1–14.2%), and its coverage check passes the
  correct model (forward lost 0.0%, either direction's mass in unselected
  cells at most 0.1%; its other verdicts are (a)'s). Its
  margin is small (13% against a 10% cap), and it reports "insufficient", not
  "fail": a reader has to treat insufficient as not passing.
- **Candidate (b), the proposed gate**, fails it at every seed: the total over
  every cell is 0.864 of the forward total ($z \approx -75$ at four seeds), and
  the presence test finds 13 blocks that the forward arm samples and the
  backward arm cannot ($p_\text{presence} = 0$). The block $\chi^2$ alone does
  not see it in one seed or four ($T^2$ 0.3–12.9 on the 5 blocks both arms
  sample in single seeds, 6.8 at four); pooled over eight seeds more blocks
  reach 50 backward contributors and it does (19,418 on 14).
- **Candidate (c), pathwise**, cannot see it: the fault is applied alike in both
  directions, so the sign construction holds exactly (argued from B5's table).

### B5. Pathwise coverage (candidate c)

Two new default-suite tests (`tests/test_reciprocity_gate_v2.py`), measured
passing. (The numbers in the next paragraph are those of the first version,
1,500 particles, with the review's corrections; the test now runs 300
particles; at that count, measured by `scripts/validation/reciprocity/pathwise_numbers.py`:
mirror error 0.02–0.15 m, error against the arrangement's own sum 0.17–2.4 m,
other arrangements missing by 53.7–169 m, heights agreeing to 5 mm, every path
shared. The stable cases' 53.7 m is close to the test's 50 m threshold,
because the miss is a maximum over fewer particles. A cut to 15 steps halved
it, and those cases failed, so 30 steps were kept and no threshold changed.)

- `test_sign_construction_holds_with_sheared_wind_in_every_arrangement`
  (12 cases: two regimes × three arrangements × two step paths, half kick,
  30 steps, through crossings of $h$ and ground reflections).
  The backward run with noise $\eta$ and the forward run in the same
  arrangement with $-\eta$ give the same heights and opposite $w'$, and are
  mirrored along the wind: each run's displacement less the same run's without
  wind is the advection, equal and opposite (to 0.03–0.16 m of 11 km), and
  equal to the arrangement's $\Delta t \sum U$ at the shared heights (within
  2.6 m; the other arrangements miss by 66–180 m; the review measured 0.03–0.10,
  2.5–2.6 and 65.6–171 m on three of the twelve cases, where this page had
  0.16, 2.4 and 70–180 m from all twelve). Not bit for bit as the no-wind identity
  of `test_reciprocity.py` is: the two runs read the uniform column at mirrored
  horizontal positions, whose interpolation rounds differently (heights agree to
  at most 7 mm over 30 steps, measured; one path in the full-kick convective
  `turbulence_first` run separated by 38 m after a rounding-flipped interface
  draw, so 99% of paths are required). **A backward drift scaled by 1% breaks it
  for 79–80% of the paths** (more than 1 cm), where the statistical gate does
  not resolve it at 8 seeds (B4); the test's teeth now use 0.1%, which
  separates 75–78% of the paths (the review's measurement at 1,500 particles;
  73–76% at 300, and 1% separates 77–78%).
- `test_mirror_arrangement_reverses_the_advection_along_turbulent_paths`
  (both step paths): vertical paths recorded from a production backward run
  (half kick, `advect_first`, convective, crossing $h$ and reflecting at the
  ground), replayed backward under `advect_first` and then in reverse forward
  under `turbulence_first`, return to the start along the wind within 0.2 m;
  forward under `advect_first` misses by exactly $\Delta t\ [U(z_n) - U(z_0)]$.

What is exact and what is statistical (argued, with the tests as evidence):

| Part of the model | Pathwise (exact) | Statistical only |
| --- | --- | --- |
| sign of every backward term (drift pieces, displacement, advection), any arrangement, both paths, wind and shear | yes: any backward-only change breaks the sign construction (a 1% drift error, the sign flip) | — |
| advection legs and their order, given the vertical path | yes: the mirror arrangement reverses them exactly | — |
| ground reflection (deterministic map) | its sign construction, yes | its reversibility, with the velocity |
| boundary-layer-top interface (randomised transmission) | its sign construction, yes (shared draws) | its reciprocity: a rule applied alike in both directions (the valve, the straddling stencil, no interface) keeps the sign construction exactly and is invisible to any pathwise test |
| the Langevin sub-step (drift, update-then-move order, half or full kick) | its sign construction, yes | its reversibility in law: a reversed path needs different noise ($\eta' = a\eta - (1-a^2)w/b$ for the exact OU update) and the update-then-move order is not its own reverse, so no replay reproduces it |
| counting and normalisation (Δt/ρ at the nodes) | no (not a path property) | yes |
| meander (horizontal OU) | **not exercised**: off in every run and test here (`meander_enabled=False`, the scheme's default; `Config.scheme` does not set it). A6 (i) of Part A claimed it as covered; that was wrong. Switching it on would not help in this column: its $\sigma$ is the wind's horizontal standard deviation over a stencil (`_meander_sigma_fields`, `_windowed_std`), zero in a horizontally uniform column up to rounding (argued from the code; the review expected it to displace along the wind here, which I think it would not) | not tested |
| `ground_after_advection` (the ground map after a trailing leg) | inert here: the column has no vertical wind, so no leg moves a particle vertically | not tested |

So the pathwise tests cover defect class 1 (a wrong or mis-scaled term in
the backward direction only) at any size, and the arrangement of the outer
advection legs. **An error in code that both directions share** (a drift
term's sign or size, the sub-step order, the interface rule) keeps the sign
construction exactly and **passes every default-tier test**; classes 2–4 are
left to the slow statistical gate, at the sizes B3 gives.

**"True mirror" means the outer splitting only.** Given the vertical path,
backward `advect_first` and forward `turbulence_first` advect at mirrored
heights, exactly. The vertical chain is the same code in both directions:
the sub-step update-then-move order, the half kick, the interface rule and
the ground reflection. It is its own reverse only in law, and to first order
in the sub-step. The column is steady and horizontally uniform, so the wind's
time interpolation and horizontal gradients, where the arrangement matters in
production, are not tested.

**Mutations** (the review's runs on scratch copies of `src/`; the 17 default
tests of the first version each; the slow gate at four seeds on two of them;
measured by the review, records under `outputs/agents/RECIPGATE/review/`):

| Mutation | Default-tier tests that fail | Slow gate (seeds 0–3) |
| --- | --- | --- |
| M1 forward density drift keeps the backward sign (one direction) | all 12 sign-construction tests | not run |
| M2 density drift sign flipped in both directions | **none** (17/17 pass) | fails: convective surface totals +10.6 to +11.2% per seed ($T^2$ 5,863), stable surface +1.4 to +1.9% ($T^2$ 97, $z$ = +7.9) |
| M3 ½∂σ_w²/∂z coefficient × 1.01, both directions | **none** | not run (likely passes at four seeds, from B4's 2% result; argued) |
| M4 `turbulence_first` advection leg moved before the turbulence step | sign construction [convective-TF-dynamic], [stable-TF-dynamic], mirror [dynamic] | not run |
| M5 displacement with the pre-update velocity (sub-step order reversed, both directions) | **none** | fails: convective surface total −1.22% ($T^2$ 89, $z$ = −7.9), stable surface −3.0 to −3.5% per seed ($T^2$ 360) |

The slow gate is the only test here that sees errors in the step both
directions share. The two shared errors run through it fail at its own four
seeds.



### B6. The stable low-row far-upwind deficit (task item 5)

The quantity: backward over forward − 1 in rows 0–2 (below $0.3h$), columns
$k$ = 10–12, stable surface receptor, half kick, true mirror; over all cells of
that region (no selection), per seed, then the mean over seeds with its
seed-to-seed standard error. SPLITORDER measured −3.2 ± 1.5% there with 3 seeds
(t = 2.1 on 2 degrees of freedom, not significant).

| Variant | Seeds | All cells | Cells the present rule tests | Pooled over seeds (particle-noise s.e.) |
| --- | --- | --- | --- | --- |
| 2 h, 60 s × 32 sub-steps (the test's) | 24 | −1.2 ± 1.1% | −1.9 ± 1.1% | −1.4 ± 1.1% |
| the same, seeds 0–7 only | 8 | −1.5 ± 1.3% | −2.1 ± 1.2% | — |
| 2 h, 60 s × 64 sub-steps | 24 | +0.5 ± 1.3% | +0.7 ± 1.4% | +0.2 ± 1.1% |
| 2 h, 30 s × 16 sub-steps (the same sub-step, half the outer step) | 8 | −1.3 ± 1.4% | −2.0 ± 1.3% | −1.4 ± 2.0% |
| 4 h, 60 s × 32 sub-steps (a different quantity, see below) | 8 | +0.1 ± 0.4% | +0.2 ± 0.4% | +0.1 ± 0.4% |

(Measured; the review reproduces every row.) Row by row in the 2 h runs at
24 seeds: −0.4 ± 2.5% (row 0), −1.7 ± 1.7% (row 1), −0.4 ± 1.7% (row 2). The
nearer column groups of rows 0–2 agree to 0.3% or better.

- **Unresolved.** The only runs that measure the quantity, the test's 2 h
  runs, give −1.20 ± 1.10% at 24 seeds: no evidence of a deficit, and a 95%
  interval (−3.5% to +1.1%, t on 23 degrees of freedom) that contains −1%
  comfortably and reaches −3% at its edge. A deficit of up to about 3% is not
  excluded (measured). An earlier version of this page called it "not real at
  the 1% level" on the strength of the 4 h runs; that was wrong, and is
  withdrawn (next point).
- **The 4 h runs do not test it.** They use the same seeds, particles and
  steps, so their first two hours are the 2 h runs, and those two hours carry
  1.77% of the 4 h forward mass in that region (12.9 of 733 units; measured by
  the review). At 4 h the region is mid-footprint, reached by later and more
  mixed paths; a −3% deficit confined to the 2 h edge would move the 4 h ratio
  by about −0.05% (derived), far inside its ±0.37%. The 4 h result
  (+0.1 ± 0.4%) is evidence of reciprocity in that region at 4 h, not at 2 h.
- **The sub-step hypothesis of Part A is not supported, nor excluded**: 64
  sub-steps give +0.5 ± 1.3% (paired difference from 32 sub-steps
  +1.7 ± 1.7%, 24 seeds); halving the outer step at the same sub-step changes
  it by +0.16 ± 0.12% (paired, 8 seeds; the runs are nearly path-identical).
  At 8 seeds the 64 − 32 difference was +4.1 ± 1.5% (2.7 standard errors),
  which regressed to 1 standard error at 24: why one entry under 3 standard
  errors is not a conclusion (measured).
- **What resolving 1% costs** (derived from the 24 runs,
  `scripts/validation/reciprocity/review_response.py deficit`): the per-seed
  standard deviation of the ratio is 5.4%, 77% of its variance from the
  forward arm. At the test's counts, 3 standard errors of 1% needs
  $(3 \times 5.4)^2 \approx 264$ seeds. With four times the particles in both
  arms (`@nb160000@nf40000`) the per-seed deviation falls to about 2.9%
  (derived from the arm variances) and about 76 seeds suffice, at about 12
  minutes per seed on 4 threads, so about 4 hours on 16 threads. That does not
  fit this task's time, so it was not run. The command (independent seeds per
  case and direction, a fresh root):

  ```
  for s in $(seq 0 75); do
    echo "fwd:stable@nb160000@nf40000:half_TF:$s"
    echo "bwd:stable_surface@nb160000@nf40000:half_AV:$s"
  done > tasks_deficit.txt
  python scripts/validation/reciprocity/run_gate.py worker ROOT tasks_deficit.txt \
      --threads 4 --seed-scheme independent   # four such workers
  ```

  then `analyse_gate.deficit(ROOT, range(76), "@nb160000@nf40000")`.
  Prediction, if the deficit is real at the size the 24 seeds suggest:
  about −1.2%, about 3.6 standard errors (0.33%) from zero; if it is not,
  within about ±0.7% (two standard errors).
- The seed mean of the per-seed ratio is biased upward by its own noise by
  about +0.3% (half the particles gives +0.32 ± 0.12% more; derived), small
  against the standard error. The cells the present rule tests sit about 0.7%
  lower than all cells (the selection keeps the better-sampled cells), part of
  why the earlier figure, on tested cells, was more negative (measured).
- The proposed gate does not flag the stable surface receptor ($T^2$ = 16.4
  on 15 blocks, total 1.0002, $z$ = +0.20 at 24 seeds pooled): the region is
  one part of one block, and a deficit of this size is far below the gate's
  resolution at any seed count tested (B3).

### B7. The design recommended for adoption, its tests and its cost

**Recommended, if a statistical gate is adopted** (the human decides, 0046):
candidate (b2), the proposed gate, at the half kick with the true mirror, four
seeds pooled per case in the slow tier, together with the pathwise tests
(candidate c) in the default suite. Candidate (d) is the smallest change that
would let the present gate see the straddling stencil; (a) alone cannot, and
(b1) does not control its false-positive rate. Reasons, from B2–B6: (b2) holds
its false-positive rate where (a) does not (0/120 against 12/120); it detects
every gross fault at every seed; its power grows with seeds while (a)'s does
not (each seed is scored alone); it needs no selection runs.

**Tests** (`tests/test_reciprocity_gate_v2.py`, new; all pass at that
configuration, measured):

| Test | Tier | What it checks | Time (measured) |
| --- | --- | --- | --- |
| `test_sign_construction_holds_with_sheared_wind_in_every_arrangement` (12) | default | B5: the sign construction with wind and shear, three arrangements, two step paths, 300 particles, 30 steps; a 0.1% backward drift error breaks it | 9–11 s each, 110 s in all |
| `test_mirror_arrangement_reverses_the_advection_along_turbulent_paths` (2) | default | B5: the mirror arrangement reverses the advection along recorded turbulent paths; the same order misses by $\Delta t\ [U(z_n) - U(z_0)]$ | 3 s each |
| `test_gate_null_is_calibrated_on_synthetic_particles` | default | the statistic's rejection rate on synthetic exact nulls (200 per arm kind) and the uniformity of its $p$-values | 5 s |
| `test_gate_never_passes_an_invalid_comparison` (16), `test_verdict_rejects_a_statistic_that_is_not_a_number` (7), `test_structured_fit_is_not_reported_where_the_blocks_do_not_determine_it`, `test_a_particle_lost_to_nan_stops_the_run` (2) | default | B10: invalid input never passes | 0.5 s in all |
| `test_gate_detects_a_one_way_block_and_reports_insufficient_coverage` | default | presence and coverage logic on synthetic arms | under 1 s |
| `test_straddling_stencil_is_detected_quick` | slow (was default) | the correct model passes and the straddling stencil fails (presence test), receptor above a convective $h$, 1 h, a quarter of the particles | about 100 s |
| `test_proposed_gate_passes_with_the_true_mirror` (5) | slow | the proposed gate on each case at four pooled seeds (0–3) | see below |
| `test_proposed_gate_detects_the_planted_faults` (4) | slow | sign flip, no interface, straddling stencil, valve 0.2, one seed each | see below |

**Seeds of the new tests.** They now default to an independent scheme
(`SEED_SCHEME = "independent"`, `seeds_for`). Each case's backward runs have
their own run seed and release-height generator, at bases 1,000 apart
(100,000 + 1,000 × case and 200,000 + 1,000 × case, plus the seed). The
forward runs are shared by the cases of a regime, by design, and draw from
disjoint bases (300,000 and 400,000 + 1,000 × regime). So no two cases share
a backward stream, and no forward and backward run share a torch seed. The
study's records (B2–B6) were made under the inherited scheme, which matches
the A6TABLE and SPLITORDER records. `run_gate.py` keeps it by default (`--seed-scheme
independent` selects the new one), and `seeds="inherited"` reproduces a stored
record bit for bit (checked: backward stable above $h$, seed 1). The slow
tier's verdicts under the new scheme are new runs, reported below.

- **Default tier, after the first review** (the 26 regression tests of B10,
  added since, take 0.5 s; all 42 now take 129 s): the 16 default tests of the new file
  take **127 s** at 4 threads (measured 22:41, node load about 14;
  `outputs/agents/RECIPGATE/tests/fast2.log`). Before, it was 264.6–279 s:
  the quick straddling test (about 100 s) has moved to the slow tier, and the
  sign-construction tests run at 300 particles instead of 1,500. Their cost
  is in the 30 steps, not the particles, which is why the saving is small
  (14 s to 9 s each). Halving the steps failed the stable cases (above), so
  they were kept. A further 54 s could come from moving the six static-path
  variants to the slow tier. That loses default-tier coverage of the scheme's
  own fold of the legs; it is the human's choice.
- **Slow tier** (ten tests, independent seeds, all passing; rerun on the
  fixed gate 22 December 07:02–07:32, two processes of 4 threads each beside a
  full suite): the stable cases 21.1 min, the convective cases, the four
  faults and the quick straddling test 29.2 min. That is **50.3 min of test
  time** (52.3 min on 21 December in three processes). The verdicts, at the
  gate's own setting and with seeds the study did not use (measured):

  | Test | $T^2$ / blocks ($p$) | Total, b/f | $z$ ($p$) | Verdict |
  | --- | --- | --- | --- | --- |
  | convective_surface | 18.5 / 19 (0.49) | 1.0025 | +1.6 (0.11) | pass |
  | convective_above_h | 21.3 / 19 (0.32) | 0.9966 | −1.6 (0.11) | pass |
  | stable_surface | 11.4 / 14 (0.66) | 0.9971 | −1.4 (0.17) | pass |
  | stable_below_h | 27.8 / 17 (0.047) | 1.0063 | +2.3 (0.023) | pass |
  | stable_above_h | 10.2 / 13 (0.68) | 0.9993 | −0.3 (0.75) | pass |
  | sign flip, 1 seed | 26,902 / 18 (0) | 0.9845 | −5.0 (7 × 10⁻⁷) | fail |
  | no interface, 1 seed | 100,537 / 18 (0) | 0.2435 | −298 (0) | fail |
  | straddling stencil, 1 seed | 8.9 / 5 (0.11) | 0.8612 | −38.8 (0) | fail |
  | valve 0.2, 1 seed | 74.7 / 18 (7 × 10⁻⁹) | 1.0139 | +3.2 (0.0012) | fail |

  The smallest of the ten $p$-values of the pass cases is 0.023; ten
  independent nulls give one that small about one time in five (derived).
- **Over A7's 45 minutes run serially. What I would cut, in order** (derived
  from the per-test times; none of it done):
  (1) the quick straddling test, which duplicates the straddling fault test
  and the stencil's direct unit test (−1.7 min);
  (2) the sign flip, no-interface and straddling tests at the quick test's
  reduced counts (a quarter of the particles, 1 h), about −5 min.
  Together these bring the tier to about 44 min. **Not the valve test**: until
  22 December this page put all four faults at $|z|$ 39–840, but one seed of
  the valve gives $z$ = +3.2 and $T^2$ = 75, which a quarter of the particles
  would probably not detect. Three seeds instead of four would save about 9
  more minutes, at the cost of power for the graded errors (B3), which is
  already the gate's weak side. I would not cut the seeds.
- The five pass tests share their forward runs, two per seed (one per
  regime). The four fault tests each need a backward and a forward run. Eight
  threads barely help over four: the runs are 40,000- and 130,000-particle
  loops, not thread-bound.
- **Configurations not tested, documented here** (B3): today's defaults, the
  half kick in the same order, and the full kick with the mirror all fail the
  gate, as a correct gate should for a model with a first-order
  non-reciprocity. No test of them was added and none is marked xfail.
- `scripts/validation/reciprocity/run_cases.py` gains one flag,
  `--forward-split`, that runs the forward reference under another
  `step_splitting` arrangement. Without it the output is unchanged: the
  `--table A6TABLE/main A6TABLE/null` output is identical before and after (the
  diff, `outputs/agents/RECIPGATE/table_before_after.diff`, is empty). With
  `--forward-split turbulence_first --scheme-option drift_displacement=half`
  it reproduces SPLITORDER's mirror record at seed 1.

### B8. What was not done

- **All four proposed options on together**: not run (argued in B3 that the
  three besides the half kick do not act in this harness; not checked).
- **The designed 0.2% tail** is checked by bootstrap and permutation only
  (B2: 0.13% per case, 0.08–0.20%). Exact nulls in that number (several
  thousand per case) were not run.
- **The far-upwind deficit at 1%** (B6): it needs about 76 seeds at four times
  the particles (about 4 hours on 16 threads). The command is in B6. Not run.
- **Meander-on cases**: none, pathwise or statistical. Not added: in this
  column meander's $\sigma$ (the wind's horizontal standard deviation over a
  stencil) is zero, so a meander-on run would exercise the code path with no
  displacement. A meaningful test needs horizontally varying wind, a new
  column (argued from the code).
- **The mutation M3** (a shared 1% drift coefficient) and M1 and M4 were not
  run through the slow gate.
- **Wind varying in time or space**, where the arrangement matters in
  production, is not tested; only the steady uniform column.
- **The moving h reciprocity case** and the other reciprocity tests were
  not redesigned; only the five steady cases were.
- **CUDA**: no GPU was used (task limits); every number here is CPU.
- **More seeds for the valve 0.05 and the 2% drift error** (16 each) would
  firm up their seed counts for 80% power, which are derived, not measured,
  above 8 seeds.
- **The present gate with a symmetric coverage verdict (candidate d)** is
  evaluated in the analysis script only; no test of it was added, because it
  would be a changed copy of an existing test's rule (a decision for the
  human, 0046).
- **A cut-down statistical check** exists for the straddling stencil only
  (`test_straddling_stencil_is_detected_quick`, now in the slow tier, because
  the stencil has a direct default-tier test); none for the other faults (the
  pathwise tests cover the backward-only ones).

### B9. Departures from the specification (7eee09b)

The thresholds and the design were fixed before the first run and are
unchanged: `MIN_CONTRIBUTORS`, the 20 blocks, the three α, the presence test,
the 10% coverage cap and the structured fit, all as at b2cd14b (16:52, before
the first worker run). No calibration or power figure rests on a threshold
tuned on the runs it judges (the review checked: `git diff b2cd14b` of the
test file adds and never changes those). What departed from Part A, listed
from the review (F8), with my comments:

1. **`K_SLOW = 4`**, the slow tier's seed count, was fixed at b91f925
   (17:12): after the runs began, before any phase-1 result (18:46). It is
   not in Part A. The risk is low; B3's power table says what four seeds can
   and cannot see.
2. **Candidate (d)** (symmetric coverage) was defined at 7645fcd (17:39),
   after the straddling results were seen. It is post hoc. Its margin,
   13–14% against a 10% cap, is the margin of a rule written to catch that
   fault, and should be weighed as such.
3. **Power was reported at 80%**, where A5 asked for the seed count at which
   graded faults reach 90%. B4's "seeds for 80%" figures are plug-in, from
   pooled comparisons. The 90% figures are larger: about 1.2 times the seed
   count for the total's test, from $((3.48 + 1.28)/(3.48 + 0.84))^2$
   (derived).
4. **Verdicts with all seeds pooled** (8, 16 or 24) were the headline of B0,
   B3 and 0046. That is neither in Part A nor the proposed gate. B3 now leads
   with seeds 0–3 at the gate's own setting, and labels the pooled column.
5. **The bootstrap of the mixed design was run at $k$ = 1 only** at first,
   though $k$ = 4 is what is recommended. It has now been run at both (B2).
6. **A4's KS criterion failed at $k$ = 8** (total, $p$ = 0.004 against a
   criterion of $p$ > 0.01) and was not counted among unmet expectations. It
   is now (B0, B2).
7. **"Seeds 0–23 per case"** (A5) holds for the correct model only. Gross
   faults had 8 seeds; graded faults and the other configurations 16;
   today's defaults and SYM:SYM 8.
8. **A7's budget.** The pathwise tests took 12–14 s each, not "seconds"
   (now about 9–11 s at 300 particles). The slow tier took 45.4 min against
   45 (B7 gives the new figure).
9. **The quick straddling test** (5d9b014, 17:25) uses a single
   deterministic seed. Its counts were set after the first straddling runs
   had started, and I cannot show they were not influenced by them. It is
   used for neither calibration nor power, and is now in the slow tier.
10. **Seeds** (not in the review's list; the review's F4). A5 inherited the
    existing test's seed scheme, so that runs would match the earlier
    records. That breaks the rule that every case has its own seed. The cases
    of one regime share release-height generators and torch seeds (backward
    null $z$ correlates at 0.61 between stable surface and below $h$).
    Backward seed $s$ and forward seed $s+10$ share a torch seed. The study's
    records keep that scheme. The new tests now default to an independent
    one (B7).

### B10. The gate passed invalid comparisons: the defect and its fix (22 December)

**The defect.** Up to 270f93a, `gate()` returned "pass" when the comparison
could not be made. An external review of PRs #114–120 found it with synthetic
arms (its §1); the coordinator and this task reproduced it. Three causes:

- the verdict asked whether any $p$-value was below its level, and a comparison
  with NaN is false, so a NaN $p$-value never rejected;
- a total variance that was not positive (NaN included) set $z$ = 0;
- two empty maps had no untested mass, and nothing required a block that both
  directions sample.

One NaN among 312,000 backward contributions was enough to hide a forward
signal twice too large.

**The fix.** The verdict has a fourth value, "invalid", and the summary names
the arm or statistic. "pass" now needs every number the verdict uses to be
finite, every $p$-value to be in [0, 1] and at or above its level, at least one
jointly sampled block, and the coverage.

| Input (synthetic, one change each) | 270f93a | Now |
| --- | --- | --- |
| unchanged pair (control) | pass | pass |
| forward signal doubled (control) | fail | fail |
| both maps empty | **pass** | invalid |
| one map empty (backward or forward) | fail | invalid |
| both maps NaN | **pass** | invalid |
| one NaN or infinite contribution (backward or forward) | **pass** | invalid |
| one NaN backward, forward signal doubled | **pass** | invalid |
| NaN per-particle bound | **pass** | invalid |
| zero variance in one tested block | stops with an error | invalid |
| no joint block, zero variance, totals a factor of two apart | **pass** | invalid |
| no joint block, presence test silent | **pass** | insufficient |
| no joint block, presence test rejects | fail | fail |

(Measured; `test_gate_never_passes_an_invalid_comparison`, default tier.)

- **Why "invalid" and not "fail".** A fail is evidence about the model. A
  broken run is not, and the planted-fault tests assert "fail": a fault that
  made the model produce NaN would otherwise count as detected. Every test
  asserts "pass", "fail" or "insufficient" by name, so "invalid" satisfies
  none of them, and the analysis scripts stop on it.
- **One empty map is "invalid", though it used to fail.** In these cases a
  particle always counts in its own release cell, so a direction with no
  sensitivity at all means the run is broken.
- **Lost particles.** The existing `run_particles` counts only particles inside
  the section. A particle whose height became NaN was dropped with no trace in
  the contributions, so the gate could not see it. Every scheme built by
  `Config.scheme` now stops the run on a non-finite position.
- **The structured fit** (reported, not in the verdict) was computed for the
  straddling-stencil comparisons although their five tested blocks lie in one
  row group, which cannot determine its four terms. It is now NaN there, and
  B4 shows n/a (it showed 0/8).
- **The runs behind the headline verdicts lost no particle** (measured). The
  stored arrays cannot show a dropped particle, so the 20 backward and 8
  forward runs of the half kick with the true mirror at seeds 0–3 were rerun
  with the position check: none stopped, and every array equals the stored one
  bit for bit. The slow tier ran with the check too. The other stored runs
  (more seeds, other configurations, faults) were not rerun.
- **No stored result changes** (measured). The 1,040 stored run files hold
  2.0 × 10⁹ values: none is non-finite, no contribution is negative or above
  its bound, and no map is empty. The analysis rerun on them gives the same
  51,452 numbers and verdicts, bit for bit, except the structured fit of the
  26 five-block straddling comparisons (above). No comparison is invalid. The
  tables differ in those two B4 cells only
  (`outputs/agents/RECIPGATE/analysis_fix_diff.txt`).

