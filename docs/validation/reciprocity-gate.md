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

- **The proposed gate is calibrated at 5% and nearly so in the tail.** On 240
  split-half exact nulls it rejects at 5% as designed and never fails; a
  bootstrap of the mixed design puts its block test's tail at about 2.5 times
  nominal, so the false-positive rate is perhaps 0.35–0.5% per case rather
  than 0.2% (measured, B2).
- **The correct model passes it in all five cases** (half kick, true mirror;
  0 of 120 single comparisons, 0 of 30 at four seeds, every case with 24 seeds
  pooled), and **so does symmetric both ways** (8 seeds). **Today's defaults
  fail it** in three cases, **the half kick alone (same order)** in the same
  three, and **the full kick with the mirror** in four (measured, B3).
- **It detects every gross planted fault at every seed, the straddling stencil
  included** (through the presence test and the total over every cell), and
  the half-step counting error at every seed. The full kick and the same-order
  step need 2–4 pooled seeds; a 2% backward drift error about 8–12; a 1% drift
  error is beyond it at 8 seeds and is caught exactly by the pathwise test
  (measured, B4, B5).
- **The present criterion cannot see the straddling stencil at any seed
  count**, for a structural reason: its joint selection drops every cell where
  the fault acts, its sum covers only the selected cells, and its coverage
  verdict ignores forward sensitivity lost to the backward rule. Making the
  coverage symmetric (candidate d) turns it into "insufficient" at every seed,
  with a small margin (13–14% against a 10% cap). The stencil has its own
  direct unit test, which fails when the stencil is broken (measured, B4a,
  B4b).
- **The far-upwind deficit in the stable low rows is not real at the 1%
  level**: −1.2 ± 1.1% with the mirror and 24 seeds in the test's 2 h runs,
  and +0.1 ± 0.4% in 4 h runs (8 seeds), which sample that region far better;
  64 sub-steps do not change it (measured, B6).
- **Against A8's expectations**: all met except one. At 5% the null
  rejection rate is nominal, but in the far tail the bootstrap puts the block
  test at about 2.5 times nominal, which is A8's first "against" criterion
  (above about twice nominal) applied to the tail. (b1) had more power against
  the small valve than A8 expected, at a false-positive rate it does not
  control.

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

- The rejection rate at 5% is consistent with 5% for each statistic at every
  $k$, and the $p$-values are consistent with uniform except the total at
  $k$ = 8 (KS $p$ = 0.004; 30 values, which re-pool the same particles as the
  rows above and are not independent across the cases that share forward
  runs). Its values are bimodal: the forward halves average $z$ = −0.33 and the
  backward halves +0.45 at $k$ = 8, the same per-seed offsets as at $k$ = 1
  (−0.12 ± 0.09 and +0.16 ± 0.09, 1.3 and 1.8 standard errors) scaled by
  $\sqrt 8$. Even and odd particles are exchangeable (independent uniform
  heights and noise), so this is chance (argued), but it is the one place the
  null shape is not confirmed.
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
exact reciprocity; seeds 0–3, 200 replicates each, so 800 per case):

| Case | Replicates | Block $\chi^2$: $p$ < 0.05 | $p$ < 0.001 | Total: $p$ < 0.05 | $p$ < 0.0005 |
| --- | --- | --- | --- | --- | --- |
| convective_surface | 800 | 55/800 (0.05–0.09) | 4/800 (0.00–0.01) | 48/800 (0.04–0.08) | 1/800 (0.00–0.01) |
| convective_above_h | 800 | 46/800 (0.04–0.08) | 1/800 (0.00–0.01) | 40/800 (0.04–0.07) | 1/800 (0.00–0.01) |
| stable_surface | 800 | 36/800 (0.03–0.06) | 1/800 (0.00–0.01) | 54/800 (0.05–0.09) | 2/800 (0.00–0.01) |
| stable_below_h | 800 | 28/800 (0.02–0.05) | 0/800 (0.00–0.00) | 35/800 (0.03–0.06) | 0/800 (0.00–0.00) |
| stable_above_h | 800 | 38/800 (0.03–0.06) | 4/800 (0.00–0.01) | 40/800 (0.04–0.07) | 0/800 (0.00–0.00) |

- At 5% the bootstrap agrees with the analytic null (3.5–6.9% per case). **In
  the tail it does not quite**: pooled over the five cases, 10 of 4,000 block
  $p$-values fall below the block test's 0.1% (0.25%, interval 0.12–0.46%),
  and 4 of 4,000 total $p$-values below the total's 0.05% (0.10%, interval
  0.03–0.26%) (measured). If the bootstrap's tail is right, the gate's
  false-positive rate is about 0.35–0.5% per case rather than the designed
  0.2%, and about 2–2.5% for the five cases rather than 1% (derived from the
  measured tail rates and the union bound). The heavy-tailed per-particle
  contributions of the sparse blocks are the likely reason (argued). The
  split-half nulls cannot see this (0 of 240 below 0.001; 0.24 expected at the
  nominal rate). Two remedies, neither applied (that would be tuning on the
  runs being judged): thresholds taken from a bootstrap of each comparison, or
  a block test at 0.04% for the same nominal rate. This is a decision for the
  human (0046).

### B3. The correct model and the four configurations (measured)

The proposed gate (b2) on the correct model at each configuration the task
names, plus the full kick with the mirror. "Gate fails" counts comparisons that
fail at $k$ = 1 and at $k$ = 4 (disjoint groups of seeds); the last columns
pool every seed run (the null 95% range of $T^2$ is that of $\chi^2$ on the
blocks tested; that of the total is ±1.96 standard errors).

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

- **Half kick with the true mirror passes in all five cases**: 0 of 120 single
  comparisons fail, 0 of 30 at $k$ = 4, and every case passes with all 24 seeds
  pooled (largest $T^2$ 37.0 on 19 blocks, $p$ = 0.008, convective surface;
  totals within 0.11% of 1). **Symmetric both ways passes too** (8 seeds).
- **Today's defaults fail** at the convective surface, stable surface and
  stable below $h$ receptors (pooled 8 seeds). Two errors add up there: the
  same-order reference shifts each row along the wind (the block $\chi^2$),
  and the full kick changes the totals (+0.70%, −1.20%, +0.66%).
- **The half kick alone (same order) fails the same three cases**, through the
  block $\chi^2$ only (the totals are within 0.1% of 1): the shift along the
  wind of the same-order reference, which the true mirror removes.
- **The full kick with the mirror fails four cases** through the totals
  (+0.76% convective surface, −1.22% stable surface, +0.49% stable below $h$)
  and the block $\chi^2$ (stable above $h$, $p$ = 8.5 × 10⁻⁵); the two
  stable cases off the surface only with all 16 seeds pooled (they pass at
  seeds 0–7 and in every group of four): a real
  non-reciprocity of the full kick at first order, as decision 0042 states.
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
| straddling | convective_above_h | 8 | 0 / 0 | 8 | 0/8 · 0/4 · 0/2 · 0/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | 0/8 |
| straddling, full kick | convective_above_h | 8 | 1 / 7 | 8 | 0/8 · 0/4 · 0/2 · 0/1 | 8/8 (0.63–1.00) | 4/4 (0.40–1.00) | 2/2 (0.16–1.00) | 1/1 (0.03–1.00) | 1 | 0/8 |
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
  12 comparisons that (b2) passes, all in the configurations with a known
  first-order error (same order or full kick; 8 of them at stable below $h$,
  at $k$ = 1–4), and no comparison of the correct model at any $k$. Adding it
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
  almost never enter the boundary layer: 20–57 of the 40,000 particles in each
  of the row groups 0–2, 3–6 and 7–9, carrying 1.3 of 6,779 units of
  sensitivity, against 9,000–17,000 particles and 742 units in the correct model.
  The forward particles from the boundary-layer sources still reach the
  receptor: 1,750–3,460 contributors per row group, 1,130 units (14% of the
  forward total). The fault is applied alike in both directions, but its effect
  is one-way: a barrier to the backward particles, not to the forward ones.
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
passing:

- `test_sign_construction_holds_with_sheared_wind_in_every_arrangement`
  (12 cases: two regimes × three arrangements × two step paths, half kick,
  30 steps, 1,500 particles, through crossings of $h$ and ground reflections).
  The backward run with noise $\eta$ and the forward run in the same
  arrangement with $-\eta$ give the same heights and opposite $w'$, and are
  mirrored along the wind: each run's displacement less the same run's without
  wind is the advection, equal and opposite (to 0.16 m of 11 km), and equal to
  the arrangement's $\Delta t \sum U$ at the shared heights (within 2.4 m; the
  other arrangements miss by 70–180 m). Not bit for bit as the no-wind identity
  of `test_reciprocity.py` is: the two runs read the uniform column at mirrored
  horizontal positions, whose interpolation rounds differently (heights agree to
  at most 7 mm over 30 steps, measured; one path in the full-kick convective
  `turbulence_first` run separated by 38 m after a rounding-flipped interface
  draw, so 99% of paths are required). **A backward drift scaled by 1% breaks it
  for 79–80% of the paths** (more than 1 cm), where the statistical gate does
  not resolve it at 8 seeds (B4).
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
| meander (horizontal OU, same noise mechanism) | its sign construction, yes (inert in this horizontally uniform column) | its reversibility in law |

So the pathwise tests cover defect class 1 (a wrong or mis-scaled backward
term) completely and at any size, and the arrangement of the advection; classes
2–4 (a non-reciprocal shared rule, counting, a first-order step asymmetry) need
the statistical gate. With the mirror arrangement, the two pathwise properties
reduce the cell-level comparison to the reversibility in law of the vertical
turbulent chain (argued).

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
| **4 h**, 60 s × 32 sub-steps | 8 | **+0.1 ± 0.4%** | +0.2 ± 0.4% | +0.1 ± 0.4% |

(Measured.) Row by row in the 2 h runs at 24 seeds: −0.4 ± 2.5% (row 0),
−1.7 ± 1.7% (row 1), −0.4 ± 1.7% (row 2). The nearer column groups of rows
0–2 agree to 0.3% or better (−0.0 ± 0.1% at $k \le 2$, −0.2 ± 0.2% at 3–5,
+0.3 ± 0.2% at 6–9).

- **It is not real at the 1% level.** In the test's 2 h runs it is
  −1.2 ± 1.1% with 24 seeds (about 1 standard error; 95% range −3.4% to
  +1.0%), which contains both the earlier −3% and zero. The region is the edge
  of a 2 h footprint (30–39 km upwind, against 22–43 km of travel in 2 h at
  3–6 m/s), sampled by few particles in
  each direction (per seed its standard error is 5.4%). **Run for 4 h, the
  same region is sampled far better, and the two directions agree to
  +0.1 ± 0.4%** (8 seeds, per-seed values −2.1% to +1.1%; 95% range −0.7% to
  +1.0% on 7 degrees of freedom), so a deficit of 1% there is excluded at 3.1
  standard errors and an excess of 1% at 2.3 (measured). A mechanism in the stable surface layer that made
  backward and forward differ there at 2 h would act at 4 h too (argued: the
  identity holds at every run length, and the far columns at 4 h include the
  same slow, low paths).
- **The leading hypothesis of Part A** (a first-order sub-step
  non-reversibility in the stable surface layer) **is not supported**: 64
  sub-steps give +0.5 ± 1.3% (the paired difference from 32 is +1.7 ± 1.7%,
  24 seeds), and halving the outer step at the same sub-step changes it by
  +0.16 ± 0.12% (paired, 8 seeds; the runs are nearly path-identical, so the
  outer step's own share is small). At 8 seeds the 64 − 32 difference was
  +4.1 ± 1.5% (2.7 standard errors), which regressed to 1 standard error with
  24: an example of why one entry under 3 standard errors is not a conclusion
  (measured).
- **To resolve 1% at 3 standard errors in the 2 h runs** would take a standard
  error of 0.33%, about 11 times the seeds run here (about 260 seeds; derived,
  the standard error falling as one over the square root of the seeds). The
  4 h runs reach nearly that with 8 seeds.
- The seed mean of the per-seed ratio is biased upward by its own noise (half
  the particles gives +0.32 ± 0.12% more, so the bias at the full count is
  about +0.3%; derived from the halving): small against the standard error.
  The cells the present rule tests sit about 0.7% lower than all cells (the
  selection keeps the better-sampled cells), part of why the earlier figure,
  on tested cells, was more negative (measured).
- The proposed gate does not flag the stable surface receptor at 24 seeds
  ($T^2$ = 16.4 on 15 blocks, total 1.0002, $z$ = +0.20; B3), nor with 64
  sub-steps (16.5 on 15, 24 seeds) or in the 4 h runs (10.9 on 15, 8 seeds).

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
| `test_sign_construction_holds_with_sheared_wind_in_every_arrangement` (12) | default | B5: the sign construction with wind and shear, three arrangements, two step paths; a 1% backward drift error breaks it | 14 s each, 170 s in all |
| `test_mirror_arrangement_reverses_the_advection_along_turbulent_paths` (2) | default | B5: the mirror arrangement reverses the advection along recorded turbulent paths; the same order misses by $\Delta t\ [U(z_n) - U(z_0)]$ | 3 s each |
| `test_gate_null_is_calibrated_on_synthetic_particles` | default | the statistic's rejection rate on synthetic exact nulls (200 per arm kind) and the uniformity of its $p$-values | 5 s |
| `test_gate_detects_a_one_way_block_and_reports_insufficient_coverage` | default | presence and coverage logic on synthetic arms | under 1 s |
| `test_straddling_stencil_is_detected_quick` | default | the correct model passes and the straddling stencil fails (presence test), receptor above a convective $h$, 1 h, a quarter of the particles | 101 s |
| `test_proposed_gate_passes_with_the_true_mirror` (5) | slow | the proposed gate on each case at four pooled seeds (0–3) | see below |
| `test_proposed_gate_detects_the_planted_faults` (4) | slow | sign flip, no interface, straddling stencil, valve 0.2, one seed each | see below |

- The new default-suite tests add 279 s to the CPU suite, measured in the
  full-suite run at 4 threads alongside other jobs. The pathwise tests take
  about 14 s each, not "seconds" as A7 put it; the quick statistical check
  stays inside A7's 2 minutes.
- **Slow tier** (the nine slow tests, all passing): 47.5 min at 4 threads
  with the node loaded by two full suites (load average about 28); **45.4 min
  at 8 threads** with no other job of this task running (load average about
  14 from other users). A7's budget was 45 minutes on 8 threads: the tier is
  at its edge, not inside it. Eight threads barely help over four (the runs
  are 40,000- and 130,000-particle loops, not thread-bound), so the levers
  are the work, not the threads. Split from the test times: the forward runs
  (one per regime and seed) about 8 minutes per regime at four seeds, the
  backward runs about 4 minutes per case, the four fault tests 10 minutes.
  Three seeds would bring the tier to about 37 minutes (derived, not
  measured), at some cost in power for the graded errors (B4). The five pass tests share their forward runs, two per seed (one
  per regime); the four fault tests each need a backward and a forward run.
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
- **The designed 0.2% tail** is not verified directly; the bootstrap suggests
  it is about 2.5 times larger in the block test (B2). No remedy was applied.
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
- **A cut-down statistical check** in the default suite exists for the
  straddling stencil only (`test_straddling_stencil_is_detected_quick`); none
  for the other faults (the pathwise tests cover the backward-only ones).
