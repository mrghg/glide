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
  kick, AV : AV; half kick, AV : AV; half kick, SYM : SYM; full kick, AV : TF
  (seeds 0–7, some 0–15); the faults (seeds 0–7, some 0–15).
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
  0.903 against 0.895), with the same distribution.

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

Measured at seeds 0–3 (receptor just above the convective $h$, half kick, true
mirror; the same pattern at today's full kick, seeds 0–7, in B4):

- With the stencil straddling $h$ the backward particles released above $h$
  almost never enter the boundary layer: 20–57 of the 40,000 particles in each
  of the row groups 0–2, 3–6 and 7–9, carrying 1.3 of 6,779 units of
  sensitivity, against 9,000–17,000 particles and 742 units in the correct model.
  The forward particles from the boundary-layer sources still reach the
  receptor: 1,750–3,460 contributors per row group, 1,130 units (14% of the
  forward total). The fault is applied alike in both directions, but its effect
  is one-way: a barrier to the backward particles, not to the forward ones.
- **Candidate (a), the present criterion, passes it at every seed (4/4, agreement
  0.91–1.00), for three reasons that hold at any seed count.** (1) The joint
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
  every seed (forward lost 13.1–14.2%), and passes the correct model (forward
  lost 0.0%, either direction's mass in unselected cells at most 0.1%). Its
  margin is small (13% against a 10% cap), and it reports "insufficient", not
  "fail": a reader has to treat insufficient as not passing.
- **Candidate (b), the proposed gate**, fails it at every seed: the total over
  every cell is 0.864 of the forward total ($z \approx -75$ at four seeds), and
  the presence test finds 13 blocks that the forward arm samples and the
  backward arm cannot ($p_\text{presence} = 0$). The block $\chi^2$ alone does
  not see it ($T^2$ 6.8 on the 5 blocks both arms sample, $p = 0.24$).
- **Candidate (c), pathwise**, cannot see it: the fault is applied alike in both
  directions, so the sign construction holds exactly (argued from B5's table).
