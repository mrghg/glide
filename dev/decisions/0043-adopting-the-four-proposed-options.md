# 0043 — Turning on the four proposed options together: what it changes, in what order, and what is still missing (proposed)

**Context.** Four options were added on 19 December 2026, each off by default and
each tested and reviewed with the others off:

| Decision | Option | What it does |
| --- | --- | --- |
| [0039](0039-independent-release-streams.md) | `simulation.rng_streams: independent` | a release's times and heights from their own PCG64 streams (removes a CPU-only coupling with the starting velocities, and the sharing of release streams between consecutive seeds) |
| [0040](0040-stationary-meander-start.md) | `turbulence.meander.stationary_start: true` | meander velocities start from N(0, σ_m²), not 0 |
| [0041](0041-convection-mass-consistent-layers.md) | `convection.emanuel.mass_consistent_layers: true` | convective layers are the host cells with their air masses; movers placed by mass |
| [0042](0042-half-kick-drift-displacement.md) | `turbulence.drift_displacement: half` | each sub-step displaces with $w' - A\Delta/2$ instead of $w'$ (removes a first-order well-mixed error) |

Task ALLON ran them together
([docs/validation/all-options-on.md](../../docs/validation/all-options-on.md)). This
record is the checklist for turning them on by default before the physics freeze for v1. It
changes nothing itself: the decision is the human's. Labels: measured (M), derived
(D), argued (A).

**What ALLON found, in brief.** With all four as defaults, 30 of 1,168 CPU tests fail,
none through a fault in the model (M; classified in §2). The slow tier passes as on `main`
(M). The compiled CUDA core stays one graph, and CPU and CUDA agree within seed noise (M).
On real meteorology the all-on change is the sum of the four single changes to within
0.36% of each layer total (M, 17 January). With all four on, the sub-step dependence is
half alone's and the grid dependence is conv alone's (M, one exception at 3.5 SE). All
on moves default footprints by −2% to −6% at 0–40 m and +4% to +14% at 1–5 km (M), and
costs about 4% more run time (M, eager).

## 1. Code changes needed before any default flips (no behaviour change)

These make the flip possible. Each is small, and none changes a footprint with the
options off.

1. **`meander.stationary_start` needs a default that follows `enabled` (A, from the
   code).** `MeanderConfig._stationary_start_needs_meander` raises when the key is true
   and the meander is off, and so does `HannaScheme.__init__`. `enabled` defaults to
   false, so a plain `True` default would reject every configuration without the meander
   (`configs/local_smoke_test.yaml`, any config that leaves the block out). Either a
   tri-state default (`None` = "as `enabled`"), resolved in the validator and in
   `_scheme_kwargs`, or the validator relaxed to raise only when the key is set
   explicitly (`model_fields_set`). The `HannaScheme` constructor needs the same rule.
   ALLON's test plugin used the first form (`stationary_start = enabled`).
2. **The "has no effect" warning for `drift_displacement` (M, test).** `main.py` warns
   when `drift_displacement != "full"` and the scheme is not Hanna. With `half` the
   default it would warn for every placeholder-scheme run. Warn only when the key is set
   explicitly, or compare with the default.
3. **`sp` for the convection option (M, test).** With `mass_consistent_layers` on, a
   met window without the surface-pressure channel raises ("needs the surface pressure
   channel 'sp'"). The production readers load `sp` (`DEFAULT_CHANNEL_NAMES`), but the
   real-column trigger fixture of `test_convection_trigger.py` does not have it. Either
   add `sp` to that fixture (`scripts/validation/conv/trigger/make_trigger_fixture.py`), or
   fall back to the old layer masses with a warning when `sp` is absent. The first keeps
   one code path.
4. **Test helpers (M, scratch copies).** Wrappers of `HannaScheme.initialize_state`
   without `**kw` (`test_reciprocity_hx.release_start.checked_init`, the `leaky` of
   `test_backward_zero_start_check_catches_a_nonzero_start`), the convection spy without
   `layer_mass`, the exact references of `test_tracer_benchmark` that redraw release
   times without `rng_streams` / `run_seed` (and `_particle_answer`'s legacy redraw), and
   `test_static_step_freezes_inactive_particles`, which writes noise into the boolean
   start marker. With those corrected in scratch copies the tests pass with all four on
   (docs/validation/all-options-on.md, "The test suite").

## 2. The flip (one pull request, one regeneration)

Every option changes every footprint, and rng changes every particle's release time, so
flipping them one at a time would regenerate the fixtures four times. One pull request,
after §1, that:

- changes the four defaults (config fields; the `HannaScheme`,
  `EmanuelReducedConvection` and, if wanted, `generate_batch_particles` constructor
  defaults, which tests use directly; `main` passes the config's values explicitly);
- regenerates the golden fixtures: `tests/golden/smoke_mhd_single_release/{cpu,cuda}` and
  `tests/golden/ab_multisite_perf/cuda` (the CUDA ones under the GPU lock, compiled and
  eager, as the fixtures' README says);
- updates the 30 tests that fail (classified in the validation page): 11 that assert
  today's default (turn them into tests of the old value when set explicitly), 13 whose
  reference is built on the old behaviour (convection matrices on the old masses; the
  tracer benchmark's exact references), 4 harness fixes (§1.4) and 2 from §1.2–1.3;
- the docs: README's option rows ("off by default"), `docs/turbulence.md` (§7 meander
  start; the sub-step section), `docs/convection.md` §6, `docs/VALIDATION.md` where a
  number is quoted for the default, `STATUS.md`; and the decisions 0039–0042 status lines;
- shipped configs: none sets any of the four keys (checked with `grep`), so none needs
  editing. Their output changes.

Provenance: adding the keys already changed `resolved_config_sha256` with the options off
(0042); the flip changes it again.

## 3. Evidence still missing, per option

What each decision said it still needed, what ALLON added, and what is still open.

- **rng (0039).** It changes the noise realisation only. Alone, on 17 January, the
  0–40 m totals move +0.12% ± 0.10%, +0.04% ± 0.07% and −0.04% ± 0.05% (M), and no
  near-receptor cell moves beyond 3 SE. It runs on the compiled CUDA path with the other
  three (M). *Open:* nothing physical. The cost is that every particle's release time
  changes, so every fixture and every pinned exact reference that redraws release times
  changes (the six tracer-benchmark tests).
- **meander (0040).** 0040 asked for the well-mixed gates, CPU/GPU and static/dynamic
  parity, and the golden fixtures rerun with it on. ALLON: the near-ground and
  boundary-layer-top well-mixed gates do not exercise the meander (horizontally uniform
  columns; the counts show no start draws), so for them "rerun with it on" is vacuous
  (A). The static path freezes inactive particles exactly with it on (M, scratch copy).
  The compiled CUDA run with all four has `compiles=2` and no graph break (M). In the meander
  reciprocity harness with half and rng on, the stationary start brings the upwind rows
  to within about 3% of the forward run, where the zero start is off by +8% to −22% (M,
  CPU, two seeds). CPU/CUDA parity:
  with all four on, CPU eager and CUDA compiled agree within seed noise (three seeds each, every summary within 1.7 SE, cell-wise L1 across devices equal to that between seeds; M). *Open:* the golden fixtures; a GPU-size rerun of the meander harness with
  all on (the stable_low and downwind differences in the validation page are 2 SE and
  unresolved).
- **conv (0041).** *Open:* the `sp` dependence (§1.3); the remaining grid dependence
  (0041's own open point: the option leaves part of the 40-against-240-level difference,
  and its sign depends on the day); with all four on, the 40-against-240-level difference is conv alone's in five of six receptor-days; on the stable night at Tacolneston (17 January) it is +0.17% against conv alone's −0.39% (3.5 SE, M), plausibly half's own grid dependence (half alone at 240 levels not run).
- **half (0042).** *Open, from 0042:* whether `half` is the v1 default; the slow gate
  `[convective_above_h]`, which fails on `main` at its seed by seed noise (0.906 with all
  four on at that seed, identical to half alone, M); its companion `[straddling_stencil]`, which has no
  power. ALLON adds a missed expectation: half moves daytime 0–40 m footprints by +1.0%
  (MHD and TACd on 17 January, M), where its single-option record had been read as
  within ±0.7%. With all four on, the sub-step dependence on two stable nights and a convective day is half alone's: all 27 differences under 3 SE, the largest −0.44% ± 0.17% at Mace Head in the day (M; validation page).
- **All four together (new).** The compiled CUDA core with all four took 16.7 min to
  compile with a cold Inductor cache on the GPU node (M), and about 1 min warm. The
  default graph's cold compile time on the same node was not measured, so whether the
  options lengthen the compile is not known (a CPU probe of the core failed: the node's
  `g++` is too old for Inductor's CPU backend). Timing the default graph's cold compile
  on a node with an empty cache would settle it; one GPU hold.

## 4. For and against adopting some but not others

- **Interactions do not argue for splitting them (M).** On 17 January, the all-on change
  is the sum of the single changes to within 0.36% on every layer total. The exactly
  paired interaction terms have one entry beyond 3 SE, half × conv at Mace Head, 0–40 m,
  −0.13% ± 0.04%. It reproduces at a second seed (pooled −0.15% ± 0.03%), so it is real.
  It is a tenth of a per cent of a −3.9% change, and only at the receptor that convects. With all four on, the grid sensitivity is conv
  alone's and the sub-step sensitivity is half alone's (one exception each at
  3.5 SE or less, validation page). The one real interaction is too small to change the
  case for or against either option.
- **rng goes with whichever flip happens first (A).** It changes no physics and no
  expected value (its 17 January totals are zero within 1.2 SE). Its whole cost is that
  every fixture and every exact reference that redraws release times changes, and any
  other flip regenerates the fixtures anyway. Adopted later and alone, it would force a
  second regeneration for nothing.
- **meander is small on totals and needs a code change first (M, A).** On 17 January it
  moves 0–40 m totals by +0.18% ± 0.09%, +0.03% ± 0.05% and −0.00% ± 0.03%, with one
  near-receptor cell beyond 3 SE (TACn). What it buys is the right start-up (the
  reciprocity rows of the validation page). §1.1 is the only blocker, and it is small.
- **conv is the largest and carries the most open items (M).** It moves 0–40 m by
  −1.6% (TACn), −4.8% (MHD) and −3.1% (TACd), and 1–5 km by +6.4% to +13.5%: about
  half to all of the all-on change. It needs `sp` handling (§1.3), and 0041 leaves part
  of the grid dependence open. If one option were held back for more evidence, this is
  the one whose change is biggest; but it is also the one whose evidence (CONVFIX's
  well-mixed and grid tests) addresses a defect that otherwise stays in the frozen model.
- **half changes footprints by regime (M).** −2.9% on the stable night at TACn, +1.0% in
  the day at MHD and TACd (0–40 m, 17 January). 0042's open question is the v1 default
  itself; the sub-step evidence is the case for it: with all four on, 32 sub-steps are within 0.3% of 128 at every receptor on the nights of 17 and 19 January and the day of 17 January; production is +2.0% to +3.7% at Tacolneston on those nights (M).
- **Doing nothing has a cost too (A).** Each option fixes a defect found and measured in
  its own task (CPU-only coupling of release times and starting velocities; a meander
  start that biases the near-receptor rows; layer masses inconsistent with the host cells;
  a first-order well-mixed error). A physics freeze without them keeps those defects
  into the baseline that later work compares against.

## Decisions for the human

1. Adopt all four for the physics freeze, a subset, or none (§4). If a subset, include
   rng in it (§4, second point).
2. The form of the meander default (§1.1): `None` meaning "as `enabled`", or the
   validator relaxed to explicit settings only.
3. `sp` (§1.3): add it to the trigger fixture, or fall back to the old masses with a
   warning when a window lacks it.
4. The "no effect" warning (§1.2): explicit settings only, or compare with the default.
5. Carried over from 0042 and unchanged by ALLON: `[convective_above_h]` (seed noise
   on `main`) and `[straddling_stencil]` (no power).
6. Whether to spend one GPU hold on the default graph's cold compile time (§3, last
   point) before the flip.
7. Whether the one grid exception (Tacolneston, 17 January night, all on against conv
   alone, 3.5 SE) needs half alone at 240 levels before the flip (one GPU hold).

**Status.** Proposed, 20 Dec 2026 (task ALLON). Number 0043 was the next free one on
`main` and on the open pull requests when written; renumber if another record takes it
first.
