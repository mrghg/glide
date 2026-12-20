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
is what the model does with all four on, whether they interact, and how far default
footprints move. What adopting them would take is
[decision 0043](../../dev/decisions/0043-adopting-the-four-proposed-options.md)
(proposed). No default was changed and no fixture regenerated.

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
  defaults, 30 tests fail of 1,168. Every failure is a test that asserts today's default,
  a reference built on the old behaviour, a test helper, or one of two small adoption
  items (below); none is a fault in the model. The slow tier passes as on `main`
  (`[straddling_stencil]` fails as it does on `main`, for lack of power). The compiled
  CUDA core is one graph (`compiles=2`, no graph break or recompile), and CPU and CUDA
  agree within seed noise.
- **They are additive** (measured, 17 January, three receptor-times). The all-on change
  is the sum of the single changes to within 0.36% on every layer total, where the
  changes themselves are 2–5% (0–40 m) and 6–14% (1–5 km). The one pre-registered
  entry beyond 3 SE (TACn `conc`, −4.1 SE) splits into a physics part under 3 SE and a
  difference between loosely paired release-time realisations. Among the exactly paired
  interaction terms one entry is beyond 3 SE: half × conv at Mace Head. It reproduces
  at a second seed (pooled −0.15% ± 0.03%), so it is a real interaction, of a tenth of a
  per cent in a −3.9% change. The other candidate (half × meander at TACn) changes sign
  at the second seed: noise.
- **With all four on, the sub-step dependence is half alone's and the grid dependence is
  conv alone's** (measured; one exception at 3.5 SE in the grid test, the stable night at
  Tacolneston on 17 January, +0.56% ± 0.16%). At 32 sub-steps the footprint is within
  0.3% of 128 sub-steps at every receptor on two stable nights and a convective day,
  against +2.0% to +3.7% in production at Tacolneston at night.
- **The total change** from today's defaults at 0–40 m is −2% to −6% over 48 hours (−3.0% to −4.6% at
  Tacolneston at night, −2.1% to −5.8% in the day), and −0.3% to −4.2% over the 12-hour
  cases. At 1–5 km it is +4% to +14%. Near the
  receptor the changes are 1–5% per cell (measured; "How far default footprints move").
- **Adopting them** needs four small code or fixture changes first: a conditional
  meander default, the scope of a warning, `sp` in a fixture, and test helpers. Then one
  pull request flipping all four with one fixture regeneration
  ([decision 0043](../../dev/decisions/0043-adopting-the-four-proposed-options.md),
  proposed). Nothing found argues for adopting some but not others. rng should go with
  whichever flip happens first, because it changes nothing physical and only churns
  fixtures.
- **Missed expectation:** half moves the daytime 0–40 m footprints by +1.0% (MHD, TACd),
  where I had expected within ±0.7%.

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

Every steady and moving-h value is identical to half alone at the same seed. In hx and
pulse, rng and the meander start do run, so the backward runs differ from half alone
(the forward runs, which use neither, are identical: the same forward values to every
digit). The differences, +0.98% (hx upwind), −1.2% (hx downwind) and +0.2% (pulse) in
the backward/forward ratio, are 1.4, 0.9 and 0.3 of their combined SE. These
harnesses build their particles and scheme without the config's release streams, the
meander or convection, so with all four on they run half alone, and A6TABLE's three-seed
half-alone tables (`outputs/agents/A6TABLE/`, PR #109) are also the all-on tables. For
the same reason the near-ground well-mixed gates (`test_near_surface_well_mixed.py`, in
the default suite) and the boundary-layer-top gate are half alone (counts: only half's
sub-step loops ran), so HALFKICK's values stand for them. `[convective_above_h]` passes at
seed 0 with 0.906, as with half alone. The surface reciprocity cases that fail on cells at
some seeds with half (A6TABLE's tables, for example the moving-h steady control at seed
0) have a known cause that none of the four options touches: each outer step advects at
the height before the turbulence step in both directions, so the backward run is not the
time reverse of the forward one (the review of PR #109,
`outputs/agents/A6TABLE/review/REVIEW.md`; reversing the forward order raises agreement
from 0.886 to 0.935). At seed 0 with all four on, no surface case failed. Where such
failures appear with all on they are that asymmetry, the same as with half alone, not
an interaction of the options. It fails on `main` at that seed (0.894) by seed
noise (HALFKICK's reviewer: seeds 0–5 fail once each way); all four on do not change
that.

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
  bit for bit (`cuda/golden_cpu_off_s42.txt`). My all-off rerun of the 17 January grid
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
four on, CPU eager and CUDA compiled give the same footprints within seed noise.

**Cost** (measured; `scripts/agent/benchmark.py`, HALFKICK's configuration, eager, phase
timers synchronised, off, on, off, on in one hold; `bench/eager_{off,on}_{1,2}.md`):

| run | process wall | phase-timer wall | step phase | convection phases |
| --- | --- | --- | --- | --- |
| off 1 | 338.1 s | 329.3 s | 296.8 s | 3.1 s |
| on 1 | 347.2 s | 338.6 s | 308.3 s | 3.1 s |
| off 2 | 338.0 s | 329.7 s | 301.1 s | 3.2 s |
| on 2 | 353.9 s | 345.3 s | 315.0 s | 3.5 s |

All on costs about 4% more (step phase +4.3%, wall +3.8%; derived from the means). Two
runs of the same arm differ by 1.4% (off) and 2.2% (on), and HALFKICK's half-against-full
pairs differed by −3.8% to +1.5% on this benchmark, so the cost is a few per cent, of the
same order as run-to-run spread. The convection phases are unchanged within noise. A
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
  and this case ran on CUDA), so that part is noise, and the physics part is under 3 SE.
  The candidate is half × meander at the night receptor (−0.34% ± 0.14%, against a
  product of the single changes of about −0.01%).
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

  The TACn half × meander signal was noise: it changes sign at the second seed. The
  half × conv term at Mace Head is real (measured): it has the same sign and size at
  both seeds. It is −0.15%, about three times the product of the two single changes,
  in a total change of −3.9%. Of the 36 pooled entries, none beyond 2.1 SE except Mace Head's half × conv (0–40 m, its equal `conc`, and the British Isles sum). The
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
sub-steps against 128, member-paired; `tables/substep.md`). Half alone is HALFKICK's
records (`HALFKICK/item4`); production (all off) is A5A-SUB's (config hashes reproduced).

*17 January, 06 UTC (stable night):*

| receptor | n | all on | half alone | all on − half alone | production (all off) |
| --- | --- | --- | --- | --- | --- |
| TAC 185 m | 8 | +0.69% ± 0.31% | +0.97% ± 0.24% | −0.27% ± 0.39% | |
| | 16 | +0.08% ± 0.28% | +0.73% ± 0.27% | −0.65% ± 0.39% | |
| | 32 | +0.14% ± 0.23% | +0.42% ± 0.18% | −0.29% ± 0.29% | +3.74% ± 0.25% |
| TAC 10 m | 8 | +0.35% ± 0.12% | +0.35% ± 0.11% | +0.00% ± 0.16% | |
| | 16 | +0.04% ± 0.11% | −0.01% ± 0.11% | +0.05% ± 0.15% | |
| | 32 | +0.27% ± 0.09% | +0.13% ± 0.09% | +0.14% ± 0.13% | +2.55% ± 0.10% |
| MHD 10 m | 8 | +0.16% ± 0.15% | −0.00% ± 0.21% | +0.17% ± 0.26% | |
| | 16 | +0.02% ± 0.14% | −0.15% ± 0.15% | +0.18% ± 0.20% | |
| | 32 | −0.11% ± 0.18% | +0.04% ± 0.14% | −0.14% ± 0.23% | −0.04% ± 0.14% |

*19 January, 06 UTC (stable night):*

| receptor | n | all on | half alone | all on − half alone | production (all off) |
| --- | --- | --- | --- | --- | --- |
| TAC 185 m | 8 | +0.14% ± 0.16% | +0.27% ± 0.16% | −0.13% ± 0.23% | |
| | 16 | −0.09% ± 0.10% | +0.03% ± 0.13% | −0.12% ± 0.16% | |
| | 32 | +0.28% ± 0.10% | +0.30% ± 0.10% | −0.01% ± 0.14% | +2.49% ± 0.12% |
| TAC 10 m | 8 | +0.03% ± 0.13% | +0.02% ± 0.14% | +0.01% ± 0.19% | |
| | 16 | −0.06% ± 0.11% | −0.14% ± 0.12% | +0.09% ± 0.16% | |
| | 32 | +0.04% ± 0.10% | +0.02% ± 0.09% | +0.03% ± 0.13% | +1.95% ± 0.10% |
| MHD 10 m | 8 | −0.10% ± 0.14% | +0.10% ± 0.20% | −0.20% ± 0.25% | |
| | 16 | −0.02% ± 0.17% | +0.13% ± 0.19% | −0.15% ± 0.26% | |
| | 32 | +0.04% ± 0.18% | +0.18% ± 0.17% | −0.14% ± 0.25% | −0.52% ± 0.14% |

*17 January, 12 UTC (convective day; the all-off record at 32 sub-steps is a new run,
the day case having no production record):*

| receptor | n | all on | half alone | all on − half alone |
| --- | --- | --- | --- | --- |
| TAC 185 m | 8 | +0.09% ± 0.15% | +0.04% ± 0.14% | +0.05% ± 0.21% |
| | 16 | +0.06% ± 0.14% | +0.10% ± 0.12% | −0.04% ± 0.18% |
| | 32 | +0.08% ± 0.10% | +0.04% ± 0.10% | +0.04% ± 0.15% |
| TAC 10 m | 8 | −0.10% ± 0.12% | −0.10% ± 0.11% | −0.00% ± 0.17% |
| | 16 | −0.11% ± 0.12% | −0.12% ± 0.12% | +0.01% ± 0.17% |
| | 32 | −0.02% ± 0.12% | −0.04% ± 0.11% | +0.02% ± 0.16% |
| MHD 10 m | 8 | −0.32% ± 0.18% | +0.23% ± 0.16% | −0.55% ± 0.24% |
| | 16 | −0.17% ± 0.23% | +0.14% ± 0.23% | −0.30% ± 0.32% |
| | 32 | −0.28% ± 0.12% | +0.15% ± 0.12% | −0.44% ± 0.17% |

**Reading** (measured). With all four on, 32 sub-steps are within 0.3% of 128 at every
receptor of the three cases, as with half alone; production's +2.0% to +3.7% at
Tacolneston at night is gone. All on minus half alone is under 3 SE in all 27 entries.
The largest, Mace Head in the day, is −0.44% ± 0.17% (2.6 SE) at 32 sub-steps and
−0.55% ± 0.24% (2.3 SE) at 8: same sign at all three counts, so possibly a small
convection × sub-step term at the one receptor where the day case convects. It is
not established, and at 0.3–0.5% it is below the sub-step error production carries.

**Grid** (measured; the grid case above at 40 and 240 levels, 17 and 19 January; the
240-level all-off and conv records and the 19 January 40-level ones are A5's and
CONVFIX's, config hashes reproduced; `tables/grid.md`). 0–40 m at 40 levels against 240
levels, then 1–5 km:

| day | receptor | all on | conv alone | production (all off) | all on − conv alone (0–40 m) |
| --- | --- | --- | --- | --- | --- |
| 17 Jan | TACn | +0.17% ± 0.12%; −0.09% ± 0.15% | −0.39% ± 0.11%; +0.29% ± 0.13% | +0.23% ± 0.12%; −2.30% ± 0.14% | **+0.56% ± 0.16% (3.5 SE)** |
| | MHD | −1.17% ± 0.05%; +3.98% ± 0.09% | −1.23% ± 0.07%; +4.12% ± 0.10% | +1.04% ± 0.05%; −1.90% ± 0.10% | +0.06% ± 0.09% |
| | TACd | −0.91% ± 0.05%; +3.39% ± 0.13% | −0.92% ± 0.04%; +3.52% ± 0.12% | +0.67% ± 0.05%; −0.62% ± 0.12% | +0.01% ± 0.07% |
| 19 Jan | TACn | −0.37% ± 0.04%; +1.40% ± 0.10% | −0.36% ± 0.04%; +1.27% ± 0.09% | +0.44% ± 0.04%; −1.14% ± 0.09% | −0.02% ± 0.06% |
| | MHD | +0.24% ± 0.21%; −0.17% ± 0.06% | +0.70% ± 0.19%; −0.32% ± 0.08% | +4.39% ± 0.21%; −2.85% ± 0.07% | −0.45% ± 0.28% |
| | TACd | −0.74% ± 0.20%; +1.96% ± 0.12% | −0.53% ± 0.14%; +1.93% ± 0.22% | +0.79% ± 0.15%; −2.20% ± 0.20% | −0.21% ± 0.25% |

With all four on, the grid sensitivity is conv alone's in five of six receptor-days.
That is CONVFIX's result: production's 1–5 km differences (−0.6% to −2.9%) become −0.3% to
+4.1%, and at most 1.2% is left at 0–40 m. The exception is the stable night at Tacolneston
on 17 January: +0.17% against −0.39% (3.5 SE), back at production's +0.23%. There conv
does not touch the particles near the receptor (its near-receptor cells are identical
with conv on and off, above), so the candidate is half's own grid dependence on a stable
night. Half alone at 240 levels was not run, so that is not established. On 19 January
the same receptor agrees to 0.02%.

## How far default footprints move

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
| 17 Jan night, 12 h | TAC 185 m | −4.23% ± 0.15% | +0.47% ± 0.02% | — | — | — | — | — | — |
| | TAC 10 m | −3.07% ± 0.05% | +0.86% ± 0.02% | — | — | — | — | — | — |
| | MHD 10 m | −0.26% ± 0.15% | −0.24% ± 0.01% | — | — | — | — | — | — |
| 19 Jan night, 12 h | TAC 185 m | −2.85% ± 0.06% | +0.21% ± 0.01% | +6.32% ± 0.17% | — | — | — | — | — |
| | TAC 10 m | −2.56% ± 0.03% | +0.33% ± 0.01% | +6.64% ± 0.15% | — | — | — | — | — |
| | MHD 10 m | −0.65% ± 0.08% | −2.17% ± 0.03% | +3.51% ± 0.06% | — | — | — | — | — |
| 17 Jan day, 12 h | TAC 185 m | −1.61% ± 0.07% | −0.53% ± 0.01% | ×4.0 (small base) | +0.11% ± 0.39% | −0.17% ± 0.19% | −1.61% ± 0.07% | −1.61% ± 0.07% | 0.8% (11 cells, 2 > 3 SE) |
| | TAC 10 m | −1.26% ± 0.05% | −0.49% ± 0.01% | ×4.2 (small base) | +0.26% ± 0.11% | +0.19% ± 0.08% | −1.26% ± 0.05% | −1.26% ± 0.05% | 1.1% (11 cells, 2 > 3 SE) |
| | MHD 10 m | −0.66% ± 0.10% | −0.52% ± 0.02% | +28.5% ± 0.8% | +0.42% ± 0.11% | −0.29% ± 0.13% | −0.66% ± 0.10% | −0.66% ± 0.10% | 1.4% (7 cells, 5 > 3 SE) |

(The 19 January all-off record is CONVFIX's, which predates the near-receptor box and
regional sums, so those columns are empty there. The 12-hour night case has almost no
footprint in 1–5 km on 17 January; in the 17 January day case the Tacolneston 1–5 km
footprint is 0.2% of the column in production and 0.9% with all four on, from conv. At TACn on 17 January the whole 48-hour 0–40 m footprint lies inside
both regions.)

**Size by regime** (measured, these cases): near the ground (0–40 m), the default
footprint falls with all four on. Over 48 hours it falls by 2–6%: 3.0–4.6% at Tacolneston
at night, 2.1–5.8% at the daytime receptors. Over the 12-hour cases it falls by 2.6–4.2%
at Tacolneston at night and by 0.3–1.6% elsewhere. The 1–5 km footprint rises by 4–14%, mostly from conv, which moves
convected air higher. Near the receptor the change is smaller and noisier: the receptor
cell moves −3% ± 2% (night) and −1% to +0.6% (day), with per-cell changes of 2–5% rms
beyond noise in the near-receptor box. The regional sums follow the 0–40 m totals,
slightly smaller in the day (−1.7% to −2.8%) because part of a daytime footprint lies
outside the region. These are the sizes a downstream inversion would see in its
sensitivities, before any change in the inferred fluxes.

## What this study does not cover

- January 2024 only (the development store), three receptor-times for the additivity
  test, two stable nights and one convective day for the sub-step test, two days for the
  grid test, one seed per configuration on real meteorology (16 members). No other
  month, season or site; no tracer experiment.
- Real-meteorology arms that include rng pair only loosely with arms without it
  (different release times), so rng's own effect is tested only for a zero mean.
- The meander reciprocity harness ran at a tenth of MEANDER's sizes on CPU.
- CUDA was run eager for every real-meteorology record (as the earlier studies did) and
  compiled only for the smoke configuration; the compiled benchmark was not run.
- No default, golden fixture, test, tolerance or shipped config was changed; the test
  suite ran with the defaults changed in the test process only (the plugin), which is
  close to, but not the same as, editing the defaults (a test helper that builds its own
  objects without the config, or a module that copies a default at import before the
  plugin loads, would not see it; the plugin's self-check and per-test counts bound this).

## Reproducing

Records are under `outputs/agents/ALLON/` of the main checkout (maps and caches under
`/scratch/u6za/chxmr.u6za/ALLON/`).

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
  outputs/agents/ALLON/tables`; `analysis.py tests COUNTS JUNIT`; `analysis.py
  confighash RECORD` (reproduces a reused record's `config_hash` with the four keys and
  A7's key dropped).
