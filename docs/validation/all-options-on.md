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
the main checkout; commands under "Reproducing".

## Summary

TBD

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

TBD
