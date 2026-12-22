# The four proposed options turned on together (task ALLON)

Four options were added on 19 December 2026, each off by default and each tested
and reviewed with the others off:
`simulation.rng_streams: independent`
([decision 0039](../../dev/decisions/0039-independent-release-streams.md), *rng*),
`turbulence.meander.stationary_start: true`
([0040](../../dev/decisions/0040-stationary-meander-start.md), *meander*),
`convection.emanuel.mass_consistent_layers: true`
([0041](../../dev/decisions/0041-convection-mass-consistent-layers.md), *conv*) and
`turbulence.drift_displacement: half`
([0042](../../dev/decisions/0042-half-kick-drift-displacement.md), *half*). This page
is what the model does with all four on and whether they interact. Separately, and not as
evidence about correctness, it records how far output moves from today's defaults. What
adopting them would take is
[decision 0043](../../dev/decisions/0043-adopting-the-four-proposed-options.md)
(proposed). No default was changed and no fixture regenerated.

**References.** "Production", "off" and "all off" are today's defaults. They are the baseline
for the additivity test and for "How far default footprints move", not a standard: two of the
four options correct defects that the defaults have. Whether an option is right is judged
elsewhere, against a known answer or a converged run: the convection option in
[convection.md §6](../convection.md#the-default-and-the-option-against-a-reference), the half kick in
[substep-error.md](substep-error.md#the-default-against-the-half-kick-at-128-sub-steps), the meander start in [VALIDATION.md §3](../VALIDATION.md#3-the-analytic-verification-tests).

Each number is labelled **measured**, **derived** or **argued**; ± is one standard
error, over the 16 members (releases) of a run by the jackknife unless stated (the
convention of tasks A5A-SUB, HALFKICK and CONVFIX; the HALFKICK review found it sound
for seed-to-seed spread, χ²/dof 28.0/24). Records are under `outputs/agents/ALLON/` of
the main checkout; commands under "Reproducing". Nothing here pools over cases that share
a seed. Each receptor-time is analysed on its own: the three receptors of the grid case
share one run and one seed, so their members correlate (task SECHECK, PR #110), and they
are never averaged. The only pooled numbers (the replicate below and the meander harness)
combine runs with different seeds.

## Summary

- **The four options run together without trouble** (measured). With the four as
  defaults, 30 tests fail of 1,168. Every failure is caused by one option alone (the
  review of PR #113 reran them per option). Each is a test that asserts today's default,
  a reference built on the old behaviour, a test helper, or one of two small adoption
  items (below); none is a fault in the model. In the slow tier, 16 pass and
  `[straddling_stencil]` fails, as on `main`, for lack of power. Only hx and pulse
  exercise more than half there; the other gates run half alone by construction. The
  compiled CUDA core is one graph (`compiles=2`, no graph break or recompile). CPU and CUDA
  agree within seed noise at the power of three seeds per device.
- **They are additive, with one small real interaction** (measured, 17 January, three
  receptor-times). On every layer total, the all-on change is the sum of the single changes
  to within 0.36%, where the changes themselves are 2–5% (0–40 m) and 6–14% (1–5 km). The
  concentration-like number at TACn misses by 0.71%: the pre-registered test flagged it at
  −4.1 SE. Its physics component did not reproduce at a second seed (the two seeds disagree
  at 3.0 member SE, at Tacolneston 185 m, where member SEs were once suspected low; task
  SECHECK's merged page finds them sound there, the earlier excess being seed 42's high
  draw, so the disagreement is unexplained), and
  its rng component is argued to be noise and was not replicated. Half × conv at Mace Head
  is real: −0.13% ± 0.04% and −0.21% ± 0.06% at two seeds, pooled −0.15% ± 0.03%, in a
  −3.9% change.
- **Sub-steps and grid with all four on** (measured). Against all four on at 128 sub-steps,
  the 0–40 m footprint at 32 is within 0.3% with all four on, at every receptor on two stable
  nights and a convective day, as point estimates. Today's default at 32 is +2.7% to +4.6%
  from the same runs at Tacolneston at night and +0.2% and +0.7% at Mace Head; on the day it is +1.72% ± 0.09%,
  +1.26% ± 0.11% (Tacolneston 185 m and 10 m) and +0.38% ± 0.14% (Mace Head) (task REFRAME, from the same records). These
  distances include the other options, by day mainly conv (argued): against half alone the
  daytime default is low, not high. This is
  one seed (42) shared by the three cases, whose members correlate across nights at r 0.54–0.64,
  and at Tacolneston 185 m seed 42 sits about 0.3% high in the production 32-against-128
  ratio (SECHECK); the data do not show that fewer than 32 sub-steps suffice.
  The pre-stated sub-step interaction criterion *is met* at Mace Head in the day: all on
  minus half alone is −0.44% ± 0.09% (−5.1 SE) at 32 sub-steps and −4.0 SE at 8.
  Conv is the likely partner (argued, as at the same receptor over 48 hours); the sub-step
  case has no arms that could tell. Against all four on at 240 levels (the best available
  reference, not a converged or independent one), all four on at 40 levels is −1.17% to +0.24%
  and today's default +1.2% to +6.5% (17 and 19 January; table under "Grid"). What is left
  with all four on is conv alone's grid dependence in five of six
  receptor-days. The exception, Tacolneston on the 17 January night (+0.56% ± 0.15%,
  3.8 member SE), is one entry of six; SECHECK's merged page withdraws the caveat for
  that receptor that once put it at about 2 SE.
- **What the defaults get wrong that the options correct.** The default's convective
  placement fails the well-mixed criterion, by +2.4% to +4.3% per event in 10–40 m; conv meets it
  ([convection.md §6](../convection.md#the-default-and-the-option-against-a-reference)). The default's sub-step leaves its stable-night 0–40 m footprint at
  Tacolneston +1.3% to +5.0% above the half kick at 128 sub-steps, the best converged reference; with
  half it is within 0.5%, one noisy entry apart ([substep-error.md](substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)). The
  meander's zero start misses the forward answer by 8–13% on the axis rows and 22–48% on the flanks; the
  stationary start is within its noise of it (synthetic cases, upwind rows; "Meander reciprocity" below). rng corrects a CPU-only coupling and
  has no expected effect on totals.
- **How far output moves if all four are adopted** is recorded in "How far default footprints
  move" (0–40 m −2% to −6% and 1–5 km +4% to +14% over 48 hours). It is for users comparing
  model versions and is not evidence about correctness.
- **Adopting them** needs four small code or fixture changes first: a conditional meander
  default, the scope of a warning, `sp` in a fixture, and test helpers. Then one pull
  request flips the options adopted and regenerates the fixtures once; each option
  adopted later costs another regeneration
  ([decision 0043](../../dev/decisions/0043-adopting-the-four-proposed-options.md),
  proposed). The per-option balance is below. The interaction evidence does not argue for
  splitting the four. The maturity of the evidence for conv does: its operator meets a
  known-answer test that the default fails, but its footprints have not been checked against
  any independent reference. Adopting all four, and
  adopting three while holding conv, are both defensible. The choice is the human's.
- **Missed expectation:** half moves the daytime 0–40 m footprints by +1.0% on 17 January
  (MHD, TACd, both seeds), where I had expected within ±0.7%. On 19 January the non-conv
  remainder at TACd is −1.8%, so the daytime sign is not constant. The 48-hour cases have no
  128-sub-step run, so neither number has a reference. In the 12-hour case of the same day
  (17 January, 12 UTC) the default is 0.35% to 0.85% below the half kick at 128 sub-steps and half is within
  0.2% ([substep-error.md](substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)), the same sign as the +1.0%.

### Per-option balance

Shares are of the all-on 0–40 m change on the 48-hour grid cases (`tables/shares.md`,
member-paired); M = measured, A = argued. A share says which option moves output, not which is
right or wrong; the evidence on correctness is in the "established" and "not established"
columns.

| option | share of the 0–40 m change | established | not established |
| --- | --- | --- | --- |
| rng (0039) | none expected; on CUDA its totals are zero within 1.2 SE (M) | Removes a CPU-only coupling of release times and starting velocities; runs on the compiled path (M) | Nothing physical. Adopting it regenerates the fixtures (work, not physics). It does not stop the sharing of turbulence draws across cases that use one seed: cases must still differ in seed (SECHECK). |
| meander (0040) | ≤ 0.2% on totals (M) | Removes the start-up bias in the synthetic reciprocity rows with half and rng on, at CPU size (axis +8–13% → within 2%; flank −22 to −48% → within 3%) (M) | GPU-size harness rerun; the stable_low and `near` downwind differences at about 2 SE; golden fixtures; needs a code change (§1.1 of 0043). |
| half (0042) | 64% at TACn on the 17 January night; −26% and −49% (opposite sign) at the daytime receptors (M) | Removes a first-order well-mixed error (HALFKICK). Against the half kick at 128 sub-steps, Tacolneston at night on 17 and 19 January is +2.6% to +5.0% with the default at 32 and +0.0% to +0.4% with half (M, one seed) | The daytime sign: +1.0% on 17 January, a −1.8% non-conv remainder at TACd on 19 January. Single-seed sub-step evidence. `[convective_above_h]` (seed noise) and `[straddling_stencil]` (no power) carry over. |
| conv (0041) | 35% (TACn, 17 Jan night); 57–147% in the other five receptor-days; 90–99% of the 1–5 km rise (M) | The placement and bottom-layer mass defects are real. The operator's exact well-mixed test passes, with an independent 137-level reference (0041, the review of PR #107) | Whether its footprints are closer to the truth: no evidence anywhere tonight (no tracer or observation comparison is possible here). Against its own 240-level run it keeps a 40-level grid dependence of up to 1.23%, whose sign depends on the day and which builds up at ages over 12 h (CONVDAYS review); grid-sensitivity.md §7 traces much of it to the cloud diagnosis on grid levels, which the default shares. Its cloud diagnosis still uses the production pressure (0041 measured 11–15% on M_b if switched). The `sp` dependence. |

So, argued: rng, meander and half are small or well understood on totals. Conv's
operator-level correctness is the best established of the four (a known-answer test, with an
independent 137-level reference) and its footprint-level correctness the least. Holding it
keeps a demonstrated well-mixedness defect in the frozen baseline. Adopting it brings in
footprints not checked against any independent reference, with the grid dependence above and
an open choice in the cloud diagnosis.

*Reframed, 22 Dec 2026:* this paragraph also gave conv's being "the largest change" as a point against
it, and another fixture regeneration and "one more change to every downstream footprint" as costs of
adopting it later. The size of a change from the defaults is not evidence about correctness either way. The sizes are in "How far default footprints move". Fixture
regeneration is work to schedule, not a physics argument.

### What all-on does not fix

1. **The step-order asymmetry** between advection and turbulence: the main cause of the
   remaining surface reciprocity cell failures (the review of PR #109). It is now behind
   draft PR #114 (proposed decision 0044, an option off by default). If that option is
   adopted after the four, it is a second default flip and a second fixture regeneration,
   so the order of the decisions matters.
2. **Conv's grid remainder** and the cloud diagnosis on grid levels (production pressure,
   grid-level cloud base and top; 0041's open points).
3. **Cross-case correlation from shared seeds** (SECHECK): rng does not stop it.
4. **The gates' power and seed noise.** `[straddling_stencil]` has no power;
   `[convective_above_h]` fails on `main` at its seed through seed noise; the gates run at
   one seed.
5. **The cold compile time** of the default graph, against 16.7 min with all four on: not
   measured.

## Where the options could interact (read from the code before any run; argued)

1. *Random streams.* rng draws release times (and `samples` heights) from
   `PCG64(SeedSequence(entropy=seed, spawn_key=(1 or 2, release)))`
   (`lpdm.rng_streams`); the meander start draws from
   `SeedSequence(entropy=torch.initial_seed(), spawn_key=(101, release))`
   (`hanna.meander_start_normals`), and the run seeds torch with the same `seed`.
   The keys are disjoint, so the streams share no state. Neither option draws from
   torch's default generators; conv makes the one uniform per mover production
   makes; half draws nothing. So with rng off every arm consumes the default
   generator identically and arms pair member by member. With rng on the release
   times change: an arm with rng and an arm without it differ in every particle's
   release time, so they are only loosely paired.
2. *The Hanna step and the start.* half changes the vertical displacement inside
   the sub-step loop (`_integrate_vertical_substeps`, shared by the dynamic,
   static, compiled and forward paths); meander rescales the stored ξ by σ_m at the
   first active step (`_meander_started`, with the marker `meander_unstarted`, an
   extra input of the static path). They share no state; σ_m is read at the
   particle's horizontal position after advection, so the vertical change reaches
   it only through the particle's level. One compiled graph is expected with both.
3. *Convection and turbulence.* conv acts once per meteorology interval, eagerly,
   outside the compiled step; half changes the near-ground profile the turbulence
   keeps between events. They meet only through the particles' heights: a second-
   order effect (the product of two changes of a few per cent).
4. *Release times.* rng moves the step at which each particle starts (decision
   0036); the meander ξ belong to a particle's place in its release, not to its
   release time, so the meander start does not see rng.

So the expectation was: additive on footprints to within a few tenths of a per
cent, identical to half alone wherever only the Hanna scheme is exercised, and
one graph on CUDA.

## Expectations stated before running

Written in `dev/agent/progress/ALLON.md` before the first run:

- Test suite with the four as defaults: failures only where a test pins today's
  default by design; no gate failure.
- Gates in which only the Hanna scheme runs (well-mixed columns, steady
  reciprocity): identical to half alone.
- 17 January, 0–40 m, all on against off: about the sum of the singles, −4.5%
  (Mace Head 13 UTC), −3% (Tacolneston 13 UTC), −4.5% (Tacolneston 06 UTC),
  from conv −4.8/−3.1/−1.6% (task CONVFIX) and half about −3% on the stable
  night, rng and meander about 0 on totals.
- **Interaction test.** I = (on − rng) − Σ over half, meander, conv of
  (single − off), each term paired by member (all on and rng alone share their
  release times; the singles share the off arm's). An interaction is |I| > 3 SE
  on a 0–40 m total, or a per-cell rms of I beyond noise. rng − off is tested
  separately: its expectation is zero.
- Sub-steps with all on: as half alone; an interaction is all on minus half
  alone (n against 128) beyond 3 SE. Grid with all on: as conv alone; an
  interaction is a difference beyond 3 SE.

## The test suite with the four as defaults

**Method.** `scripts/validation/allon/allon_plugin.py`, loaded with
`pytest -p allon_plugin` and `ALLON_OPTIONS=all`, changes the *defaults* in the test
process and nothing under `tests/` or `src/`: the four configuration fields'
defaults (with `stationary_start` equal to `meander.enabled`, since the option needs
the meander, and the `meander`, `emanuel` and `convection` blocks built afresh so
that a config leaving them out gets the new defaults too), and the defaults of
`HannaScheme`, `EmanuelReducedConvection` and `generate_batch_particles` when a test
builds them directly. A value a test sets explicitly is kept, so a test comparing an
option on and off still compares them; that is what turning the options on by
default would do. A self-check at start-up builds configurations and stops if any
option is off. Per test, the plugin counts the objects built with each option on and
off and how often each option's own code ran: Hanna sub-step loops and steps with
`half`, meander start draws (particles), convective placements by mass, independent
release streams drawn.

**Result** (measured, CPU, 12 threads, `--deselect tests/test_shipped_configs_preflight.py`,
no data links in the worktree; `outputs/agents/ALLON/tests/`): 1,168 tests collected,
30 fail, 1,106 pass, 32 skip. On `main` the same command with the plugin off passes
everything but the 32 skips (HALFKICK's post-merge record). Each option's own code ran
in: half 194 tests, rng 144, meander 56, conv 31; 813 tests touch none of the four
(they test I/O, the grid, the readers and so on), 134 half alone, 28 half with rng, 9
half, meander and rng together. *The first full run showed 42 failures:* the 12 more
were all parametrisations of
`test_main_runtime::test_step_core_does_not_recompile_per_step`, and their cause was the
plugin. Its counter of sub-step loops was a Python dict bumped inside the function
`torch.compile` traces, so dynamo guarded on its value and recompiled at every call. With
the counter skipped while compiling (`torch.compiler.is_compiling()`) and the Hanna
steps counted outside the compiled core instead, all 12 pass with all four on. The 30
others fail again, unchanged, in a rerun of the 30 together with the whole of
`test_main_runtime.py`, `test_physics.py` and `test_density_weighting.py` (the files
that compile; 192 tests, 162 pass).

The 30 failures (`tests/failure_classification.json`), none of them a fault in the model:

| Class | Tests | What fails, and the check |
| --- | --- | --- |
| Asserts today's default, by design | 11 | the three "default is off/legacy" tests (0039, 0040, 0041); `drift_displacement` default and forwarding (2); the meander state keys and kwargs (2); the forward reference of `test_reciprocity_meander` asserting it builds its own start (2); `test_meander_alone_gives_the_exact_ou_displacement_variance` (2), whose formula is for a start from rest: the stationary-start discrete value at t = 300 s, σ²Δt² Σ a^\|i−j\| = 85,400 m², against the 85,819 m² it reports, is 0.5 SE away (derived) |
| Reference built on the old behaviour | 13 | convection (7): matrices compared with the pre-option layer masses (the old matrix, the single-column reference, the pre-0033 matrix, the exponential and sub-step references), and the well-mixed check, which tests stationarity of the *old* masses. With the option's host-cell masses (`_cell_masses_per_area` of `layer_pressure_pa`) the well-mixed check passes, 2 of 2 (measured, scratch copy of the test). Tracer benchmark (6): the exact references redraw the release times with legacy streams; with `rng_streams` and `run_seed` passed to `generate_batch_particles`, and `stream_uniform` in `_particle_answer`, 6 of 6 pass (measured, scratch copy) |
| Test harness | 4 | wrappers of `initialize_state` without `**kw` (2, `test_reciprocity_hx`: the meander start passes `release_idx`; with `**kw` the first passes, the second has the same cause in a second wrapper), a spy without the `layer_mass` keyword (`test_convection`), and `test_static_step_freezes_inactive_particles`, which writes Gaussian noise into every state entry, the boolean start marker included. With the marker set to a valid boolean (half the particles unstarted) it passes: the static path freezes inactive particles exactly with half and meander on (measured, scratch copy) |
| Adoption items | 2 | `test_convection_trigger` real-column fixture has `pressure_hpa` but no `sp`, which the option requires (it raises); and `test_drift_displacement_warns_for_a_scheme_that_ignores_it`: with `half` as the default the "ignored by this scheme" warning would fire for every config with a non-Hanna scheme. Both need a code or fixture change at adoption (decision 0043) |

Scratch copies of tests live under `/scratch/u6za/chxmr.u6za/ALLON/testcopy/` (not
tracked); nothing under `tests/` was edited.

## Gates: well-mixed and reciprocity

The slow tier (`GLIDE_SLOW_TESTS=1`, the seven node IDs HALFKICK ran, CPU, 8 threads)
ran with all four as defaults through the plugin (`tests/slow_allon.log`, `.xml`,
`slow_allon_counts.jsonl`).

**Which options these gates exercise** (measured, the plugin's per-test counts): 16 passed,
1 failed (`[straddling_stencil]`, below), 1 h 35 min. half ran in all 17; the meander's
stationary start and the independent release streams ran only in the hx and pulse
tests (their backward runs go through `lpdm.main._run` with a config: 1.14 million and
0.40 million start draws, 32 and 16 stream draws); conv in none (these synthetic cases
have no convection).

**Values** (measured; agreement = share of tested cells within the gate's band; sum =
backward over forward total, with its 95% range):

| Gate | all four on (seed 0) | half alone, seed 0 (HALFKICK, A6TABLE) |
| --- | --- | --- |
| steady, convective, surface | 0.9034; 1.00195 (−0.0056, +0.0063); pass | 0.9034; 1.00195; pass |
| steady, convective, above h | 0.9062; 0.99425 (−0.0078, +0.0085); pass | 0.9062; 0.99425; pass |
| steady, stable, surface | 0.9528; 0.99937; pass | 0.9528; 0.99937; pass |
| steady, stable, below h | 0.9366; 1.00579; pass | 0.9366; 1.00579; pass |
| steady, stable, above h | 0.9706; 0.99965; pass | 0.9706; 0.99965; pass |
| planted fault: no backward sign flip | 0.0345; 0.98212; fails the gate (as it should) | the same |
| planted fault: no interface | 0.1871; 0.24467; fails the gate (as it should) | the same |
| planted fault: straddling stencil | 1.0; 0.99976; passes the gate (the test fails: the known lack of power) | the same |
| moving h, surface | 0.9714; 0.99695; pass | 0.971; 0.997; pass |
| moving h, entrained | 0.9091; 1.00243; pass | 0.909; 1.002; pass |
| hx, upwind patch | ratio 1.0074 (+0.74% ± 0.86%); pass | 0.9976 (−0.24% ± 0.90%); pass |
| hx, downwind patch | ratio 0.9689 (−3.11% ± 1.27%); pass | 0.9807 (−1.93%); pass |
| hx planted fault: h frozen at the receptor | upwind ratio 1.116; fails the gate (as it should) | fails |
| pulse | ratio 0.9946 (−0.54% ± 0.76%); pass | 0.9927 (−0.73% ± 0.67%); pass |
| pulse planted faults: age bin off by one; density twice | ratios 0.817 and 0.815; both fail the gate | both fail |
| boundary-layer top, full (convective, neutral, stable) | pass, pass, pass | pass |

(half alone: `HALFKICK/gates/pytest_slow_on.log`; hx and pulse at seed 0.) At two more
seeds (the slow tests' counts with only the seed changed, no planted faults,
`scripts/validation/allon/recip_seeds.py` through the plugin, all four on, CPU;
`recip_seeds/`), every comparison passes: hx upwind +0.47% ± 0.87% (seed 1009) and
−0.19% ± 0.80% (7919); hx downwind −1.25% ± 1.28% and −1.10% ± 1.47%; pulse
−0.86% ± 0.55% and −0.39% ± 0.54%. Over the three seeds the means are +0.34% (hx
upwind), −1.82% (hx downwind) and −0.60% (pulse); each seed is within its noise of
those means.

**Reading.** The steady and moving-h harnesses build their particles and scheme directly,
without the config's release streams, the meander or convection. With all four on they
therefore run half alone, and the counts confirm it (only half's sub-step loops ran). Their
values are identical to half alone at the same seed by construction (derived): that
identity tests the plugin, not the other three options. For the same reason A6TABLE's
three-seed half-alone tables (`outputs/agents/A6TABLE/`, PR #109) are also the all-on
tables for these cases, and HALFKICK's values stand for the near-ground well-mixed gates
(`test_near_surface_well_mixed.py`, in the default suite) and the boundary-layer-top gate.

hx and pulse are the only slow tests in which rng and the meander start also run (their
backward runs go through `lpdm.main._run`). Their forward runs use neither, so the forward
values are identical to half alone's to every digit, and the backward runs differ. The
differences from half alone in the backward/forward ratio are +0.98% (hx upwind), −1.2% (hx
downwind) and +0.2% (pulse). Taking the two SEs in quadrature they are 1.4, 0.9 and 0.3 SE,
but that double-counts the noise of the shared forward run, so these z values are lower
bounds. The records keep only the ratio's total SE, so a paired value cannot be given.

`[convective_above_h]` passes at seed 0 (agreement 0.906), as with half alone. On `main`
the same test fails at seed 0 (0.894) through seed noise: HALFKICK's reviewer found that
over seeds 0–5 it fails once in each direction. Turning on all four does not change that.

Some surface reciprocity cases fail on cells at some seeds with half (A6TABLE's tables,
for example the moving-h steady control at seed 0). They have a known cause that none of
the four options touches. Each outer step advects at the height from before the turbulence
step, in both directions, so the backward run is not the time reverse of the forward one
(the review of PR #109, `outputs/agents/A6TABLE/review/REVIEW.md`; reversing the forward
order raises agreement from 0.886 to 0.935; draft PR #114, proposed decision 0044). At
seed 0 with all four on, no surface case failed. Where such failures appear with all on,
they are that asymmetry, as with half alone, and not an interaction of the options.

**Meander reciprocity** (measured; `meander_recip/`). The meander gate has no slow test:
it is task MEANDER's harness, `scripts/validation/meander_start/run_synthetic.py`, which
runs the backward prediction twice from one seed (zero and stationary meander start) and
the forward tracer. It was run through the plugin with rng and half as defaults
(`allon_plugin.py run`; the script sets the meander start itself, and the synthetic cases
have no convection, so this is all four on). CPU, σ_m = 0.45 m s⁻¹, 32 sub-steps,
8 × 25,000 backward and 200,000 forward particles, seeds 101 and 7001 (a tenth of
MEANDER's GPU sizes, so SEs about three times theirs). The plugin's counts confirm half
(Hanna steps), rng (independent release streams) and the stationary start (start draws)
in each run. Upwind rows, (B − F)/F, two seeds:

| case | row | stationary start, all on | zero start, all on | stationary start, half and rng off (VALIDATION.md, MEANDERFIX, seed 3) |
| --- | --- | --- | --- | --- |
| near | wide | −0.95% ± 0.97%; −0.71% ± 0.89% | −0.79%; −0.25% | −0.84% ± 0.24% |
| near | axis | −0.16% ± 1.20%; −0.47% ± 1.15% | +8.34%; +8.94% | −0.84% ± 0.30% |
| near | flank | −2.97% ± 1.46%; −1.22% ± 1.35% | −22.70%; −22.16% | −0.86% ± 0.48% |
| stable_low | wide | +1.14% ± 0.67%; +0.30% ± 0.63% | +1.28%; +0.39% | −0.39% ± 0.22% (no meander) |
| stable_low | axis | +1.76% ± 0.77%; +0.11% ± 0.71% | +12.60%; +10.66% | — |
| stable_low | flank | −1.45% ± 1.59%; +1.28% ± 1.58% | −47.84%; −46.17% | — |

With all four on, the stationary start still puts every upwind row within its noise of
the forward answer, where the zero start misses the axis by 8–13% and the flank by
22–48%. That is the check 0040 rests on, and it holds with half and rng on (measured).
The paired change (B_s − B_z)/B_z, the start's own effect, is −7.8% ± 0.6% and
−8.6% ± 0.3% (near axis) and −9.6% ± 0.1% and −9.5% ± 0.1% (stable_low axis), against
−8.4% ± 0.1% and −9.6% ± 0.0% with half and rng off (MEANDER's table): the same within
noise. Two things are not settled at this size. In stable_low the all-on rows sit at
+0.7% ± 0.5% (wide, pooled), against −0.4% ± 0.2% without the options: 2 SE. In `near`
the downwind rows are +2.0% to +3.6% (± 1.4–1.6%) for both starts, against about −2%
without the options. The two forward runs differ from each other there by 2.4 of their
stated SEs, so the forward's SE may be low. Either difference would come from half or
rng, not from the start, since both starts show it. A GPU run at MEANDER's sizes would
settle them; not done.

## CUDA: graph breaks, compiles, parity and cost

**One graph, no recompiles** (measured).

- *CPU guards.* With the four as defaults, `test_step_core_traces_as_one_graph_no_breaks`
  (`fullgraph=True`) and `test_step_core_does_not_recompile_per_step`
  (`error_on_recompile`) pass in every parametrisation, the latter after the plugin's own
  counter was moved out of the traced code (above).
- *Compiled CUDA smoke.* The smoke configuration (`configs/smoke_mhd_single_release.yaml`'s
  physics, Hanna with the meander, Emanuel convection, the January 2024 store) ran with
  all four on, `GLIDE_COMPILE=1` and `TORCH_LOGS=graph_breaks,recompiles` (seed 42, then
  1042 and 2042): `compiles=2` at the end of the batch, the same count as the default
  configuration's compiled runs in MEANDERFIX's records, and no graph-break or
  recompile line in the log.
- *Compile time.* The first compiled step took 16.7 min (22:24:45 to 22:41:27 UTC) with a
  cold Inductor cache. With the cache warm, the next seed compiled in under a minute. This
  node's cache was empty (it is not the node of the earlier studies), and MEANDERFIX's
  compiled runs on another node took 37 s, probably from a warm cache. The default
  graph's cold compile was not timed on this node: the hold that would have done it ran
  out of time, and I stopped that run myself (see the progress file). A CPU probe, Inductor
  compiling `_step_core` at 32 sub-steps with a fresh cache per run
  (`/scratch/u6za/chxmr.u6za/ALLON/compile_probe/probe.py`), failed for both `full` and
  `half` because the node's system `g++` does not accept `-std=c++20`, so it measured
  nothing. Whether the options lengthen the cold compile is open. It matters only for
  the first run on a node with an empty cache.
- *CUDA-gated tests with all four on.* `test_convection_mass_layers.py::test_cpu_and_cuda_agree_with_the_option`
  and `test_footprint_subsets.py::test_cuda_static_path_matches_and_assignment_is_device_independent`
  pass (2 of 2; rng and conv active by the counts).
- *Default path unchanged.* All off on the CPU reproduces the CPU golden fixture
  bit for bit (`cuda/golden_cpu_off_s42.txt`). The CUDA smoke fixture is a compiled-path
  fixture (`GLIDE_COMPILE=1`, 8 threads). Run compiled at `main` e14c6f2 with every option
  at its default, it passes bit for bit: 0 cells differ, the total relative difference is
  0, and the endpoints are identical (the coordinator's run, hold 04:04:14–04:24:07 UTC;
  `outputs/agents/MAIN/golden_cuda_compiled_e14c6f2.txt`; earlier compiled passes in
  `outputs/agents/A7/golden-cuda-off-compiled.compare.txt` and
  `outputs/agents/MEANDERFIX/golden/smoke_cuda_compiled.log`). This branch's `src/` equals
  `main`'s, so the pass applies to its head. My all-off rerun of the 17 January grid
  case on CUDA (eager) reproduces A5A-GRID's record exactly (largest relative difference
  0.0 on every observable).

**CPU/CUDA parity with all four on** (measured; `scripts/validation/cpu_gpu_parity.py`,
CPU eager against CUDA compiled, smoke configuration, seeds 42, 1042 and 2042 on each;
`cuda/parity_allon.md`):

| summary | CUDA − CPU | SE of difference | z |
| --- | ---: | ---: | ---: |
| total | −0.011% | 0.033% | −0.3 |
| lowest layer | −0.139% | 0.339% | −0.4 |
| 40–1,000 m layer | +0.342% | 0.274% | +1.2 |
| upper layer | −0.372% | 0.355% | −1.0 |
| receptor cell | +0.030% | 0.460% | +0.1 |
| ring around it | −1.563% | 0.949% | −1.6 |

Cell-wise, the lowest layer differs between a CPU and a CUDA run by 0.0415 of its total
(L1, 9 pairs), the same as between two seeds on one device (0.0416, 6 pairs). With all
four on, CPU eager and CUDA compiled agree within seed noise *at the power of three seeds
per device*. The SEs come from 2 degrees of freedom per device, so they are themselves
uncertain by about ±50%, and the 95% band is about 2.8 SE. The test can detect only
layer-sum differences above about 1%. The cell-wise L1 is dominated by noise, so a
systematic device difference smaller than seed noise would not show in it. The s2042
compiled log ends in 49 asyncio "Event loop is closed" tracebacks. They are emitted at
interpreter shutdown, after `run_metadata.json` was written (23:42:04), and the outputs
are complete.

**Cost** (measured; `scripts/agent/benchmark.py`, HALFKICK's configuration, eager, phase
timers synchronised, off, on, off, on in one hold; `bench/eager_{off,on}_{1,2}.md`):

| run | process wall | phase-timer wall | step phase | convection phases |
| --- | --- | --- | --- | --- |
| off 1 | 338.1 s | 329.3 s | 296.8 s | 3.1 s |
| on 1 | 347.2 s | 338.6 s | 308.3 s | 3.1 s |
| off 2 | 338.0 s | 329.7 s | 301.1 s | 3.2 s |
| on 2 | 353.9 s | 345.3 s | 315.0 s | 3.5 s |

All on costs a few per cent more. The step phase is +4.3% on the means, with a crude SE
of about 1.3% from 2 runs per arm (about 3 SE on 2 degrees of freedom; derived). The runs
were interleaved off, on, off, on, and both arms slowed on the second run (by 4.3 s and
6.7 s). A linear drift of that size accounts for about 2.5 s of the 12.7 s difference.
HALFKICK's half-against-full pairs differed by −3.8% to +1.5% on this benchmark. So the
cost is "a few per cent, comparable to run-to-run drift", not a measured 4%. The convection phases are unchanged within noise. A
compiled benchmark was not run: the cold compile does not fit beside it in one hold.

## Real meteorology: are the changes additive?

**Case** (task A5A-GRID's real-meteorology case, `run_realmet` through `run_grid`): 17
January 2024, three receptor-times released together (Mace Head 10 m at 13 UTC, *MHD*;
Tacolneston 185 m at 13 UTC, *TACd*, and at 06 UTC, *TACn*), 48 h backward, 40 levels,
32 sub-steps, 16 members × 20,000 particles, seed 42, CUDA eager. Arms: off, each option
alone, all on, and (to locate an interaction) half+meander+conv, half+meander and
half+conv. Every record carries the options as resolved in the run's config
(`observables.allon.config_options`). The all-off arm reproduces A5A-GRID's production
record exactly, and the conv arm reproduces CONVFIX's exactly (largest relative
difference 0.0 on every layer and receptor; both measured), so the reused records for the
grid comparison below are this case's arms to the bit. Quantities: the
footprint summed over the grid in three layers (0–40 m, 40–1,000 m, 1–5 km), a
concentration-like number (`conc`: the 0–40 m footprint times a fixed synthetic emission
map, a background and six Gaussian sources), the near-receptor 9 × 9 box of 0–40 m cells
time-summed, and regional 0–40 m sums. Records: `real/`; tables: `tables/additivity.md`,
`tables/combos.md`.

**0–40 m, relative to off (measured):**

| | rng | meander | conv | half | sum of the four | all on |
| --- | --- | --- | --- | --- | --- | --- |
| TACn (night) | +0.12% ± 0.10% | +0.18% ± 0.09% | −1.61% ± 0.03% | −2.90% ± 0.09% | −4.21% ± 0.22% | −4.57% ± 0.09% |
| MHD (day) | +0.04% ± 0.07% | +0.03% ± 0.05% | −4.79% ± 0.04% | +1.02% ± 0.05% | −3.70% ± 0.15% | −3.91% ± 0.08% |
| TACd (day) | −0.04% ± 0.05% | −0.00% ± 0.03% | −3.09% ± 0.06% | +1.03% ± 0.07% | −2.11% ± 0.17% | −2.10% ± 0.05% |

**Interaction terms** (measured; I_C = (C − off) − Σ over the options in C of
(single − off), every term exactly paired with off; the first column is the
pre-registered statistic, I = (on − rng) − Σ over half, meander, conv, whose first term
pairs with rng's release times instead):

| receptor | quantity | I (pre-registered) | I[half+meander+conv] | I[half+meander] | I[half+conv] |
| --- | --- | --- | --- | --- | --- |
| TACn | 0–40 m | −0.35% ± 0.18% (−2.0) | −0.17% ± 0.12% (−1.4) | −0.24% ± 0.13% (−1.8) | +0.02% ± 0.04% |
| TACn | conc | **−0.70% ± 0.17% (−4.1)** | −0.32% ± 0.14% (−2.4) | −0.34% ± 0.14% (−2.4) | +0.01% ± 0.01% |
| TACn | 1–5 km | +0.22% ± 0.33% | +0.23% ± 0.21% | +0.28% ± 0.17% | −0.13% ± 0.10% |
| MHD | 0–40 m | −0.21% ± 0.11% (−2.0) | −0.09% ± 0.08% | +0.02% ± 0.07% | **−0.13% ± 0.04% (−3.5)** |
| MHD | 1–5 km | −0.31% ± 0.30% | −0.36% ± 0.21% (−1.7) | −0.05% ± 0.15% | −0.06% ± 0.13% |
| TACd | 0–40 m | +0.01% ± 0.13% | −0.09% ± 0.12% | −0.04% ± 0.06% | −0.08% ± 0.09% |
| TACd | 1–5 km | −0.07% ± 0.28% | +0.11% ± 0.21% | +0.10% ± 0.15% | +0.05% ± 0.16% |

(the 40–1,000 m rows, the receptor cell, the 3 × 3 block and the regional sums are in the
tables; none is beyond 3 SE.)

**Pairing actually obtained** (measured, correlation over the 16 members of the 0–40 m
total, `tables/member_correlation.json`): an option alone against off, 0.74–0.98; rng
against off, 0.76 (TACn), 0.65 (MHD) and 0.85 (TACd); all on against off, 0.77, 0.43 and
0.86; all on against rng, 0.85, 0.71 and 0.92. With rng on, only the release times are
drawn differently; the starting velocities and the step noise still come from the
default generators seeded with the same seed. So the arms with rng stay well paired with
the others, though less than arms without it, and all on pairs better with rng alone
than with off, as the pre-registered statistic assumed. The jackknife over members gives
each comparison the error of the pairing it actually has.

**Reading.**

- *Additive to a few tenths of a per cent.* On every layer total at every receptor, the
  all-on change is the sum of the four single changes to within 0.36% (measured). The
  concentration-like number at TACn is the exception, at 0.71% (next point). The
  changes themselves are 2–5% at 0–40 m and 6–14% at 1–5 km. Per cell, no interaction is
  beyond noise anywhere in the boxes: the rms of I beyond noise is negative (that is,
  inside the noise) or under 1.2%, and one cell in 10 is beyond 3 SE at TACd
  (`tables/combos.md`).
- *The one pre-registered entry beyond 3 SE, TACn `conc` at −4.1 SE, does not survive
  the decomposition.* Its physics part, I[half+meander+conv], is −0.32% ± 0.14%
  (−2.4 SE). The rest is "all on against half+meander+conv" (rng added to the three:
  −0.18% ± 0.13%) minus rng alone against off (+0.22% ± 0.11%). That is −0.40% ± 0.17%,
  a difference between two loosely paired realisations of the release times. rng changes
  no expected value on CUDA (decision 0039, where its only effect is a CPU-only coupling
  and this case ran on CUDA), so that part is argued to be noise; it was not replicated
  (there are no rng or all-on arms at the second seed). The physics part is under 3 SE.
  The candidate in it is half × meander at the night receptor (−0.34% ± 0.14%, against a
  product of the single changes of about −0.01%), tested at a second seed below.
- *One clean entry beyond 3 SE: half × conv at MHD, 0–40 m, −0.13% ± 0.04%* (the same
  in `conc`, which at MHD equals 0–40 m). It is one of about 70 entries, and the product
  of the single changes (−4.79% × +1.02%) is −0.05%, so a real second-order term of this
  size is plausible. Either way it is a tenth of a per cent.
- **Replicate** (measured; the six arms off, half, meander, conv, half+meander and
  half+conv rerun at seed 90001, far from 42 under either release-stream scheme;
  `tables/replicate_s90001.md`; independent runs, so pooled by inverse variance):

  | receptor | quantity | term | seed 42 | seed 90001 | pooled |
  | --- | --- | --- | --- | --- | --- |
  | TACn | `conc` | half × meander | −0.34% ± 0.14% | +0.24% ± 0.13% | −0.02% ± 0.10% |
  | TACn | 0–40 m | half × meander | −0.24% ± 0.13% | +0.01% ± 0.15% | −0.12% ± 0.10% |
  | MHD | 0–40 m | half × conv | −0.13% ± 0.04% | −0.21% ± 0.06% | **−0.15% ± 0.03% (5.0 SE)** |
  | MHD | British Isles | half × conv | −0.11% ± 0.05% | −0.26% ± 0.07% | **−0.16% ± 0.04% (4.1 SE)** |
  | TACd | 0–40 m | half × conv | −0.08% ± 0.09% | +0.09% ± 0.06% | +0.05% ± 0.05% |

  The TACn half × meander signal is not established. The two seeds are mutually
  inconsistent at 3.0 SE (−0.34% ± 0.14% against +0.24% ± 0.13%), so at least one is a
  large fluctuation or the SEs are too small. TACn is Tacolneston 185 m at night, where
  SECHECK puts member SEs 1.5–2 times too small. With a factor of 2, the pre-registered
  −4.1 SE becomes about −2 SE and its physics part −1.2 SE. *(Qualified, 21 Dec 2026:
  that factor was SECHECK's interim reading; its merged page withdraws it, λ̂ 0.99
  (0.63–1.67) at Tacolneston 185 m with new seeds only,
  [standard-errors.md §2](standard-errors.md#2-seed-replicates-does-the-member-se-predict-the-scatter-between-seeds).
  The sentences of this page that divide by it should be read at the member SEs.)* The pooled value, −0.02% ±
  0.10% (± 0.2% with the factor of 2), bounds any half × meander interaction there to a few
  tenths of a per cent. Over all 35 pooled entries with SEs, the two seeds agree with
  χ² = 48.9 on 35 degrees of freedom (P ≈ 0.06, treating the entries as independent; the
  review of PR #113), a hint that the member SEs are about 1.2 times too small overall. The
  half × conv term at Mace Head is real (measured): it has the same sign and size at
  both seeds. It is −0.15%, about three times the product of the two single changes,
  in a total change of −3.9%. Each seed alone is beyond 3 SE, the receptor is not the one of
  SECHECK's caveat, and even with the 1.2 inflation the pooled value is about 4 SE. Of the 36 pooled entries, none beyond 2.1 SE except Mace Head's half × conv (0–40 m, its equal `conc`, and the British Isles sum). The
  single changes reproduce at the second seed (half −3.14%, +1.05% and +0.90% at TACn,
  MHD and TACd, against −2.90%, +1.02% and +1.03%). A plausible mechanism (argued): in
  the daytime convective column at Mace Head, half reshapes the near-ground profile
  the turbulence keeps between convective events, and conv's mass-weighted placement
  then mixes from a slightly different starting profile.

The pre-registered expectation (additive within a few tenths of a per cent) held. Its
numbers held for TACn and TACd within 0.5%, and MHD came out at −3.9% where −4.5% had
been expected, because half moves the daytime receptors by +1.0% rather than about 0
(below).

## Sub-steps and grid with all four on

**Sub-steps** (measured; task A5A-SUB's night case through `substep/runner.py`: 12 h
backward from 06 UTC (nights) or 12 UTC (day), receptors Tacolneston 185 m and 10 m and
Mace Head 10 m, 40 levels, 16 members × 20,000, seed 42, CUDA eager; 0–40 m at n
sub-steps against 128, member-paired; `tables/substep.md`). "All on − half alone" is
paired: one joint jackknife over the members of the four runs. They share seed 42, and
the per-member ratios of all on and half alone correlate at r 0.25–0.90. An earlier version
of this page added the two SEs in quadrature, as if the runs were independent, and so
overstated that column's errors by up to a factor of 2.6. Half alone is HALFKICK's
records (`HALFKICK/item4`); production (all off) is A5A-SUB's (config hashes reproduced).

*17 January, 06 UTC (stable night):*

| receptor | n | all on | half alone | all on − half alone | production (all off) |
| --- | --- | --- | --- | --- | --- |
| TAC 185 m | 8 | +0.69% ± 0.31% | +0.97% ± 0.24% | −0.27% ± 0.19% | |
| | 16 | +0.08% ± 0.28% | +0.73% ± 0.27% | −0.65% ± 0.18% (−3.6) | |
| | 32 | +0.14% ± 0.23% | +0.42% ± 0.18% | −0.29% ± 0.22% | +3.74% ± 0.25% |
| TAC 10 m | 8 | +0.35% ± 0.12% | +0.35% ± 0.11% | +0.00% ± 0.07% | |
| | 16 | +0.04% ± 0.11% | −0.01% ± 0.11% | +0.05% ± 0.05% | |
| | 32 | +0.27% ± 0.09% | +0.13% ± 0.09% | +0.14% ± 0.06% (+2.2) | +2.55% ± 0.10% |
| MHD 10 m | 8 | +0.16% ± 0.15% | −0.00% ± 0.21% | +0.17% ± 0.19% | |
| | 16 | +0.02% ± 0.14% | −0.15% ± 0.15% | +0.18% ± 0.11% | |
| | 32 | −0.11% ± 0.18% | +0.04% ± 0.14% | −0.14% ± 0.20% | −0.04% ± 0.14% |

*19 January, 06 UTC (stable night):*

| receptor | n | all on | half alone | all on − half alone | production (all off) |
| --- | --- | --- | --- | --- | --- |
| TAC 185 m | 8 | +0.14% ± 0.16% | +0.27% ± 0.16% | −0.13% ± 0.09% | |
| | 16 | −0.09% ± 0.10% | +0.03% ± 0.13% | −0.12% ± 0.07% | |
| | 32 | +0.28% ± 0.10% | +0.30% ± 0.10% | −0.01% ± 0.08% | +2.49% ± 0.12% |
| TAC 10 m | 8 | +0.03% ± 0.13% | +0.02% ± 0.14% | +0.01% ± 0.06% | |
| | 16 | −0.06% ± 0.11% | −0.14% ± 0.12% | +0.09% ± 0.04% (+2.2) | |
| | 32 | +0.04% ± 0.10% | +0.02% ± 0.09% | +0.03% ± 0.04% | +1.95% ± 0.10% |
| MHD 10 m | 8 | −0.10% ± 0.14% | +0.10% ± 0.20% | −0.20% ± 0.13% | |
| | 16 | −0.02% ± 0.17% | +0.13% ± 0.19% | −0.15% ± 0.12% | |
| | 32 | +0.04% ± 0.18% | +0.18% ± 0.17% | −0.14% ± 0.13% | −0.52% ± 0.14% |

*17 January, 12 UTC (convective day; the all-off record at 32 sub-steps is a new run,
the day case having no production record):*

| receptor | n | all on | half alone | all on − half alone |
| --- | --- | --- | --- | --- |
| TAC 185 m | 8 | +0.09% ± 0.15% | +0.04% ± 0.14% | +0.05% ± 0.09%
| | 16 | +0.06% ± 0.14% | +0.10% ± 0.12% | −0.04% ± 0.07%
| | 32 | +0.08% ± 0.10% | +0.04% ± 0.10% | +0.04% ± 0.08%
| TAC 10 m | 8 | −0.10% ± 0.12% | −0.10% ± 0.11% | −0.00% ± 0.05%
| | 16 | −0.11% ± 0.12% | −0.12% ± 0.12% | +0.01% ± 0.05%
| | 32 | −0.02% ± 0.12% | −0.04% ± 0.11% | +0.02% ± 0.05%
| MHD 10 m | 8 | −0.32% ± 0.18% | +0.23% ± 0.16% | **−0.55% ± 0.14% (−4.0)**
| | 16 | −0.17% ± 0.23% | +0.14% ± 0.23% | −0.30% ± 0.14% (−2.2)
| | 32 | −0.28% ± 0.12% | +0.15% ± 0.12% | **−0.44% ± 0.09% (−5.1)**

**Reading** (measured, with the caveats below).

- *Convergence.* With all four on, 32 sub-steps are within 0.3% of 128 at every receptor
  of the three cases, as point estimates; production's +2.0% to +3.7% at Tacolneston at
  night is gone. (*Reframed, 22 Dec 2026:* the production column compares production with its
  own 128-sub-step run. Against all four on at 128, production at 32 is +4.56% ± 0.29% and
  +3.44% ± 0.11% at TAC 185 m and 10 m on 17 January, +3.23% ± 0.13% and +2.68% ± 0.10% on 19
  January; measured, paired, `outputs/agents/REFRAME/reference_ratios.md`.) Several entries are 2.3–3 SE from zero (+0.28% ± 0.10%, +0.27% ± 0.09%,
  −0.28% ± 0.12%), so the 95% upper bounds reach about 0.5%.
- *The pre-stated interaction criterion is met at Mace Head in the day.* All on minus half
  alone is −0.44% ± 0.09% (−5.1 SE) at 32 sub-steps and −0.55% ± 0.14% (−4.0 SE) at 8
  (−0.30% ± 0.14% at 16). Before running, I had set an interaction as all on − half alone
  (n against 128) beyond 3 SE. So "the sub-step dependence with all four on is half
  alone's" does not hold there. The runs cannot say which option is involved, because
  there are no combination arms in the sub-step case. Conv is the candidate (argued). It
  is the only option that acts at Mace Head in the day, and the 48-hour case has a
  half × conv term at the same receptor (−0.15% ± 0.03%, above). Its size: 0.4–0.5% in the
  sub-step dependence, against a total 0–40 m change of −0.66% in this case and production's
  own 32-against-128 error of up to 3.7% at Tacolneston. 32 sub-steps are still within 0.3%
  of 128 there (−0.28%).
- *Elsewhere* all on minus half alone is under 3 SE, except Tacolneston 185 m on the
  17 January night at 16 sub-steps (−0.65% ± 0.18%, −3.6 SE). That is the receptor where
  task SECHECK finds member SEs 1.5–2 times too small, so it is about 2 SE after that
  caveat *(withdrawn by SECHECK's merged page; see the qualified note under "Replicate")*. Its neighbours at 8 and 32 sub-steps are −1.2 and −1.3 SE.
- *One seed.* All three cases use seed 42, so member k shares its random numbers across
  cases. With all four on at 32 sub-steps, the member footprints correlate between the two
  nights at r 0.64, 0.54 and 0.56 (TAC 185 m, TAC 10 m, MHD), and the per-member
  32/128 ratios at 0.35, 0.09 and 0.24 (measured; the review of PR #113 found the same).
  "Two nights and a day" is therefore less than three independent replications. Turning on
  `rng_streams: independent` does not stop this sharing: it changes how release times are
  drawn, but the turbulence draws still come from the run seed, so cases must use
  different seeds to be independent.

**Grid** (measured; the grid case above at 40 and 240 levels, 17 and 19 January; the
240-level all-off and conv records and the 19 January 40-level ones are A5's and
CONVFIX's, config hashes reproduced; `tables/grid.md`). 0–40 m at 40 levels against 240
levels, then 1–5 km. The last column is paired (joint jackknife over the four runs' members):

| day | receptor | all on | conv alone | production (all off) | all on − conv alone (0–40 m) |
| --- | --- | --- | --- | --- | --- |
| 17 Jan | TACn | +0.17% ± 0.12%; −0.09% ± 0.15% | −0.39% ± 0.11%; +0.29% ± 0.13% | +0.23% ± 0.12%; −2.30% ± 0.14% | **+0.56% ± 0.15% (3.8 SE)** |
| | MHD | −1.17% ± 0.05%; +3.98% ± 0.09% | −1.23% ± 0.07%; +4.12% ± 0.10% | +1.04% ± 0.05%; −1.90% ± 0.10% | +0.06% ± 0.09% |
| | TACd | −0.91% ± 0.05%; +3.39% ± 0.13% | −0.92% ± 0.04%; +3.52% ± 0.12% | +0.67% ± 0.05%; −0.62% ± 0.12% | +0.01% ± 0.04% |
| 19 Jan | TACn | −0.37% ± 0.04%; +1.40% ± 0.10% | −0.36% ± 0.04%; +1.27% ± 0.09% | +0.44% ± 0.04%; −1.14% ± 0.09% | −0.02% ± 0.06% |
| | MHD | +0.24% ± 0.21%; −0.17% ± 0.06% | +0.70% ± 0.19%; −0.32% ± 0.08% | +4.39% ± 0.21%; −2.85% ± 0.07% | −0.45% ± 0.23% (−2.0) |
| | TACd | −0.74% ± 0.20%; +1.96% ± 0.12% | −0.53% ± 0.14%; +1.93% ± 0.22% | +0.79% ± 0.15%; −2.20% ± 0.20% | −0.21% ± 0.25% |

With all four on, the grid sensitivity is conv alone's in five of six receptor-days.
That is CONVFIX's result: production's 1–5 km differences (−0.6% to −2.9%) become −0.3% to
+4.1%, and at most 1.2% is left at 0–40 m. The exception is the stable night at Tacolneston
on 17 January: +0.17% against −0.39% (paired, +0.56% ± 0.15%, 3.8 SE), back at production's
+0.23%. This is Tacolneston 185 m at night, where SECHECK puts member SEs 1.5–2 times too
small, so it is about 1.9–2.5 SE after that caveat, and one entry of six: not a robust
interaction. *(Qualified, 21 Dec 2026: the caveat is withdrawn by SECHECK's merged page;
the entry stands at 3.8 member SE, one entry of six from one seed.)* There conv does not touch the particles near the receptor (its near-receptor
cells are identical with conv on and off, above), so the candidate is half's own grid
dependence on a stable night. Half alone at 240 levels was not run, so that is not
established. On 19 January the same receptor agrees to 0.02%.

The 240-level production run is not a converged reference for conv (argued). It carries
the same placement defect conv removes: the option still moves the 240-level 0–40 m
footprint by −0.55% to −4.50% (measured in the review of PR #113 from these records). 0041
records that the placement error does not vanish with refinement, and the review of task
CONVDAYS (`outputs/agents/CONVDAYS/review/REVIEW.md`) finds the remaining 40-against-240
difference unexplained and building up at ages over 12 hours. All on at 40 levels is
further from production at 240 levels than production at 40 levels is, in 5 of 6
receptor-days. That shows neither that conv is wrong nor that it is right.

*Reframed, 22 Dec 2026:* the count stands and cannot rank the two. It measures distance from a
run that carries the placement error (and the default's sub-step error), so a run without those errors
is far from it by construction, and production at 40 levels is near it because it shares
them. Against all four on at 240 levels, 0–40 m (measured from the same records; seed 42,
paired member jackknife):

| day | receptor | default, 40 levels | all on, 40 levels | default, 240 levels |
| --- | --- | --- | --- | --- |
| 17 Jan | TACn | +4.96% ± 0.12% | +0.17% ± 0.12% | +4.72% ± 0.12% |
| 17 Jan | MHD | +2.85% ± 0.06% | −1.17% ± 0.05% | +1.79% ± 0.06% |
| 17 Jan | TACd | +1.22% ± 0.08% | −0.91% ± 0.05% | +0.55% ± 0.05% |
| 19 Jan | TACn | +2.69% ± 0.05% | −0.37% ± 0.04% | +2.23% ± 0.06% |
| 19 Jan | MHD | +6.45% ± 0.12% | +0.24% ± 0.21% | +1.97% ± 0.14% |
| 19 Jan | TACd | +3.53% ± 0.14% | −0.74% ± 0.20% | +2.72% ± 0.20% |

"Unexplained" above predates the swap runs of [grid-sensitivity.md §7](grid-sensitivity.md), which trace most of conv's
remainder at three of six entries to the grid-level cloud diagnosis.

The all-on 240-level run is the best available reference, because conv meets the well-mixed criterion and
half leaves no resolved sub-step error in the mean at 32, and the defaults do neither. It is not converged or independent,
and being the all-on configuration's own run it favours all on by construction. In the same way, "back at production's +0.23%" above
compares two self-comparisons that happen to agree; it does not mean all on returns to
production's answer (+0.17% against +4.96% from this reference). Why the convection option is
judged on the criterion and not on these distances:
[convection.md §6](../convection.md#the-default-and-the-option-against-a-reference).

## How far default footprints move

*Label added 22 Dec 2026:* this section is for users comparing model versions. It says how much
output would change if the four options were adopted. It is not evidence about which
configuration is right: the default is the baseline here only because it is what users have.
Without conv, half and meander together would move the 17 January 0–40 m totals by −2.96%, +1.07%
and +0.99%, and 1–5 km by under 1% (measured; moved here from "Per-option balance").

All four on against today's defaults (measured, member-paired; `tables/total.md`). Layer
totals over the grid; the receptor's own 0–40 m cell and its 3 × 3 block (time-summed);
regional 0–40 m sums (British Isles −11 to 2° E, 49.5 to 61° N; NW Europe −15 to 15° E,
42 to 62° N); and the near-receptor 9 × 9 box, as the rms per-cell change beyond noise
over the cells holding at least 1% of the box's largest:

| case | receptor | 0–40 m | 40–1,000 m | 1–5 km | receptor cell | 3 × 3 | British Isles | NW Europe | box cells, rms beyond noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 17 Jan, 48 h | TACn (night) | −4.57% ± 0.09% | −3.06% ± 0.08% | +7.53% ± 0.17% | −3.19% ± 1.60% | −2.50% ± 1.47% | −4.57% ± 0.09% | −4.57% ± 0.09% | 4.8% (12 cells, 8 > 3 SE) |
| | MHD (day) | −3.91% ± 0.08% | −4.82% ± 0.06% | +13.60% ± 0.16% | +0.63% ± 0.16% | −0.08% ± 0.10% | −2.69% ± 0.12% | −2.80% ± 0.10% | 1.8% (8 cells, 4 > 3 SE) |
| | TACd (day) | −2.10% ± 0.05% | −1.81% ± 0.05% | +6.46% ± 0.19% | −0.97% ± 0.24% | −0.86% ± 0.18% | −1.67% ± 0.06% | −1.77% ± 0.06% | 2.6% (10 cells, 6 > 3 SE) |
| 19 Jan, 48 h | TACn (night) | −2.98% ± 0.04% | −2.49% ± 0.05% | +5.57% ± 0.10% | — | — | — | — | — |
| | MHD (day) | −5.83% ± 0.19% | −7.84% ± 0.14% | +4.27% ± 0.09% | — | — | — | — | — |
| | TACd (day) | −4.13% ± 0.20% | −2.59% ± 0.05% | +8.17% ± 0.17% | — | — | — | — | — |
| 17 Jan night, 12 h | TAC 185 m | −4.23% ± 0.15% | +0.47% ± 0.02% | (masked) | — | — | — | — | — |
| | TAC 10 m | −3.07% ± 0.05% | +0.86% ± 0.02% | (masked) | — | — | — | — | — |
| | MHD 10 m | −0.26% ± 0.15% | −0.24% ± 0.01% | (masked) | — | — | — | — | — |
| 19 Jan night, 12 h | TAC 185 m | −2.85% ± 0.06% | +0.21% ± 0.01% | +6.32% ± 0.17% | — | — | — | — | — |
| | TAC 10 m | −2.56% ± 0.03% | +0.33% ± 0.01% | +6.64% ± 0.15% | — | — | — | — | — |
| | MHD 10 m | −0.65% ± 0.08% | −2.17% ± 0.03% | +3.51% ± 0.06% | — | — | — | — | — |
| 17 Jan day, 12 h | TAC 185 m | −1.61% ± 0.07% | −0.53% ± 0.01% | (masked) | +0.11% ± 0.39% | −0.17% ± 0.19% | −1.61% ± 0.07% | −1.61% ± 0.07% | 0.8% (11 cells, 2 > 3 SE) |
| | TAC 10 m | −1.26% ± 0.05% | −0.49% ± 0.01% | (masked) | +0.26% ± 0.11% | +0.19% ± 0.08% | −1.26% ± 0.05% | −1.26% ± 0.05% | 1.1% (11 cells, 2 > 3 SE) |
| | MHD 10 m | −0.66% ± 0.10% | −0.52% ± 0.02% | +28.5% ± 0.8% | +0.42% ± 0.11% | −0.29% ± 0.13% | −0.66% ± 0.10% | −0.66% ± 0.10% | 1.4% (7 cells, 5 > 3 SE) |
| 17 Jan night, 12 h, all on and production both at 128 sub-steps | TAC 185 m | −0.78% ± 0.13% | +0.08% ± 0.02% | (masked) | — | — | — | — | — |
| | TAC 10 m | −0.87% ± 0.04% | +0.24% ± 0.01% | (masked) | — | — | — | — | — |
| | MHD 10 m | −0.20% ± 0.11% | −0.23% ± 0.01% | (masked) | — | — | — | — | — |
| 19 Jan night, 12 h, both at 128 sub-steps | TAC 185 m | −0.71% ± 0.06% | −0.03% ± 0.01% | +4.59% ± 0.13% | — | — | — | — | — |
| | TAC 10 m | −0.71% ± 0.04% | +0.03% ± 0.01% | +4.57% ± 0.18% | — | — | — | — | — |
| | MHD 10 m | −1.21% ± 0.09% | −2.03% ± 0.08% | +3.35% ± 0.14% | — | — | — | — | — |

(*Mask rule:* a layer whose all-off footprint is under 1% of the column's total (the three
layers summed) has a near-zero denominator, and its relative change is shown as
"(masked)". In the 17 January day case, for example, the Tacolneston 1–5 km footprint is
0.2% of the column in production and 0.9% with all four on, from conv. The 19 January
all-off record is CONVFIX's, which predates the near-receptor box and regional sums, so
those columns are empty there. At TACn on 17 January the whole 48-hour 0–40 m footprint
lies inside both regions.)

**Who makes the change** (measured; `tables/shares.md`; ratios of member-paired changes):

| receptor-day | all on, 0–40 m | conv alone / all on | half alone / all on | half+meander / all on | conv alone / all on, 1–5 km |
| --- | --- | --- | --- | --- | --- |
| 17 Jan TACn (night) | −4.57% | 0.35 ± 0.01 | 0.64 ± 0.02 | 0.65 ± 0.02 | 0.90 ± 0.01 |
| 17 Jan MHD | −3.91% | 1.22 ± 0.03 | −0.26 ± 0.02 | −0.27 ± 0.02 | 0.99 ± 0.01 |
| 17 Jan TACd | −2.10% | 1.47 ± 0.03 | −0.49 ± 0.04 | −0.47 ± 0.04 | 0.99 ± 0.02 |
| 19 Jan TACn | −2.98% | 0.59 ± 0.01 | — | — | 0.93 ± 0.02 |
| 19 Jan MHD | −5.83% | 1.04 ± 0.03 | — | — | 0.96 ± 0.02 |
| 19 Jan TACd | −4.13% | 0.57 ± 0.03 | — | — | 0.94 ± 0.03 |

(19 January has no half-alone arm. There, all on minus conv alone is 0.41, −0.04 and 0.43
of the change.) So, for footprints, "adopt all four" is mostly "adopt conv". Conv supplies
57–147% of the 0–40 m fall in five of six receptor-days, and 90–99% of the 1–5 km rise in
all six. Only on the 17 January night at Tacolneston does half supply most of it.

**The 12-hour night totals need that context.** At 32 sub-steps, the −4.23% and −3.07% at
Tacolneston on 17 January (−2.85% and −2.56% on 19 January) are mostly half removing
production's own +2.5% to +3.7% sub-step error. With both arms at 128 sub-steps, all on
against production is −0.78% ± 0.13% and −0.87% ± 0.04% (17 January) and −0.71% and −0.71%
(19 January). That is the change of physics; the rest is a change of discretisation
error. *Reframed, 22 Dec 2026:* most of that −0.7% to −0.9% is discretisation error too, because
production at 128 sub-steps still carries some. Half alone at 128 is −1.16% ± 0.09% and −0.84% ± 0.04%
(17 January) and −0.66% ± 0.03% and −0.63% ± 0.02% (19 January) from production at 128. All on
at 128 is +0.38% ± 0.13%, −0.03% ± 0.05%, −0.06% ± 0.06% and −0.08% ± 0.04% from half alone at 128
(TAC 185 m and 10 m on each night; measured, paired, `outputs/agents/REFRAME/reference_ratios.md`).

**Size by regime** (measured, these cases): near the ground (0–40 m), the default
footprint falls with all four on. Over 48 hours it falls by 2–6%: 3.0–4.6% at Tacolneston
at night, 2.1–5.8% at the daytime receptors. Over the 12-hour cases it falls by 2.6–4.2%
at Tacolneston at night (0.7–0.9% with both arms at 128 sub-steps) and by 0.3–1.6%
elsewhere. The 1–5 km footprint rises by 4–14%, 90–99% of it from conv, which moves
convected air higher. Near the receptor the change is smaller and noisier: the receptor
cell moves −3% ± 2% (night) and −1% to +0.6% (day), with per-cell changes of 2–5% rms
beyond noise in the near-receptor box. The regional sums follow the 0–40 m totals,
slightly smaller in the day (−1.7% to −2.8%) because part of a daytime footprint lies
outside the region. These are the sizes a downstream inversion would see in its
sensitivities, before any change in the inferred fluxes.

## What this study does not cover

- January 2024 only (the development store), three receptor-times for the additivity
  test, two stable nights and one convective day for the sub-step test, two days for the
  grid test. One seed (42) per configuration on real meteorology (16 members), except the
  17 January replicate at 90001 of six arms (not rng and not all on). The sub-step cases
  share that seed, so they are not independent replications. No other month, season or
  site; no tracer experiment, so nothing here shows which option's footprints are closer
  to the truth.
- Member SEs at Tacolneston 185 m at night may be 1.5–2 times too small (SECHECK), and the
  seed χ² of the replicate hints at about 1.2 overall. Entries near 3 SE should be read
  with that in mind. *(Qualified, 21 Dec 2026: SECHECK's merged page withdraws the
  Tacolneston factor, λ̂ 0.99 (0.63–1.67) with new seeds; the earlier excess came from
  seed 42 drawing high. The replicate's hint of 1.2 is this study's own.)*
- Real-meteorology arms that include rng pair only loosely with arms without it
  (different release times), so rng's own effect is tested only for a zero mean.
- The meander reciprocity harness ran at a tenth of MEANDER's sizes on CPU.
- CUDA was run eager for every real-meteorology record (as the earlier studies did) and
  compiled only for the smoke configuration; the compiled benchmark was not run.
- *An eager CUDA run against the compiled CUDA fixture* (my run, kept as a record;
  03:32:55–03:39:38 UTC, `cuda/golden_head_hold.sh`, `cuda/golden_cuda_head.txt`). Run
  eager at 4 threads at branch head ffbdf8a, it differs from the fixture by 8.3e-4 in the
  release total, with 982 cells differing and endpoints diverging. That is the known
  difference between the eager and compiled paths on CUDA, not a regression. The
  comparison's own notes flagged both mismatches ("torch.compile is off in this run but on
  in the fixture's"; threads 4 against 8). I first reported this as a failure of
  unestablished cause; that was wrong (progress file, incidents).
- Exit statuses: until the revision after the review of PR #113, my hold logs recorded the
  status of `date`, not of the job (`"$(date) … $?"`), so every logged "exit 0" or "rc 0"
  for a job was meaningless. I re-read every run I relied on from its own log or outputs.
  Every real-meteorology run log ends in its result line and has no traceback. The three
  compiled all-on smoke runs wrote complete outputs (the s2042 log's 49 tracebacks are
  asyncio shutdown noise after the outputs were written). The CUDA-gated tests log
  "2 passed", and the CPU golden comparison logs "PASS (bit-identical)". Two runs actually
  failed or were stopped: the compiled all-off smoke at seed 42 (I stopped it) and so the
  CUDA golden comparison of 22:44, a `FileNotFoundError`. No reported result depended on
  either. The runner now records each job's own status.
- No default, golden fixture, test, tolerance or shipped config was changed; the test
  suite ran with the defaults changed in the test process only (the plugin), which is
  close to, but not the same as, editing the defaults (a test helper that builds its own
  objects without the config, or a module that copies a default at import before the
  plugin loads, would not see it; the plugin's self-check and per-test counts bound this).

## Reproducing

Records are under `outputs/agents/ALLON/` of the main checkout (maps and caches under
`/scratch/u6za/chxmr.u6za/ALLON/`). The numbers in the notes of 22 Dec 2026 come from
`outputs/agents/REFRAME/reference_ratios.py` (CPU, seconds, records only).

- Test suite with the four as defaults (CPU):
  `ALLON_OPTIONS=all ALLON_COUNTS=counts.jsonl PYTHONPATH=src:scripts/validation/allon
  python -m pytest -p allon_plugin --deselect tests/test_shipped_configs_preflight.py`
  (`ALLON_OPTIONS` also takes a comma list of `rng,meander,conv,half`). The slow tier adds
  `GLIDE_SLOW_TESTS=1` (set in the shell, not here) and the node IDs in
  `tests/slow_tier.sh`.
- Any validation script with the options as defaults:
  `python scripts/validation/allon/allon_plugin.py run SCRIPT ARGS`.
- Real meteorology (GPU, under the shared lock):
  `python scripts/validation/allon/run_allon.py hold OUT JOB ...`, jobs
  `grid:ARM:LEVELS:jan17|jan19` and `night:ARM:DAY:HOUR:N`; arms `off`, `on`, one option,
  or options joined by `+`.
- Tables: `python scripts/validation/allon/analysis.py all outputs/agents/ALLON/real
  outputs/agents/ALLON/tables` (also writes `shares.md` and `member_correlation.json`;
  `analysis.py replicate REAL 90001` writes the replicate table, `corr REAL` and
  `shares REAL` print those alone); `analysis.py tests COUNTS JUNIT`; `analysis.py
  confighash RECORD` (reproduces a reused record's `config_hash` with the four keys and
  A7's key dropped).
