# 0043 — Turning on the four proposed options together: what it changes, in what order, and what is still missing (proposed)

**Context.** Four options were added on 19 December 2026, each off by default and
each tested and reviewed with the others off:

| Decision | Option | What it does |
| --- | --- | --- |
| [0039](0039-independent-release-streams.md) | `simulation.rng_streams: independent` | a release's times and heights from their own PCG64 streams (removes a CPU-only coupling with the starting velocities, and the sharing of release streams between consecutive seeds; it does not stop cases that use one seed from sharing their turbulence draws, so cases must still differ in seed: SECHECK) |
| [0040](0040-stationary-meander-start.md) | `turbulence.meander.stationary_start: true` | meander velocities start from N(0, σ_m²), not 0 |
| [0041](0041-convection-mass-consistent-layers.md) | `convection.emanuel.mass_consistent_layers: true` | convective layers are the host cells with their air masses; movers placed by mass |
| [0042](0042-half-kick-drift-displacement.md) | `turbulence.drift_displacement: half` | each sub-step displaces with $w' - A\Delta/2$ instead of $w'$ (removes a first-order well-mixed error) |

Task ALLON ran them together
([docs/validation/all-options-on.md](../../docs/validation/all-options-on.md)). This
record is the checklist for turning them on by default before the physics freeze for v1. It
changes nothing itself: the decision is the human's. Labels: measured (M), derived
(D), argued (A).

**What ALLON found, in brief.** With all four as defaults, 30 of 1,168 CPU tests fail,
each through one option alone and none through a fault in the model (M; classified in
§2). The slow tier gives 16 passes and the known `[straddling_stencil]` failure, as on
`main` (M). Only hx and pulse there exercise more than half. The compiled CUDA core stays
one graph, and CPU and CUDA agree within seed noise at the power of three seeds per device
(M). On real meteorology the all-on change is the sum of the four single changes to within
0.36% of each layer total (M, 17 January; the concentration-like number at TACn misses by
0.71%, and that does not reproduce at a second seed). One interaction is real: half × conv
at Mace Head, −0.15% ± 0.03% in a −3.9% change (M, two seeds). With all four on:
- 32 sub-steps are within 0.3% of 128 everywhere (M, one seed shared by three cases).
- The pre-stated sub-step interaction criterion is met at Mace Head in the day: all on
  − half alone is −0.44% ± 0.09%, −5.1 SE (M). Conv is the likely partner (A).
- The grid dependence is conv alone's in five of six receptor-days. The exception is
  3.8 SE, about 2 SE after SECHECK's caveat for its receptor (M).

*Qualified, 21 Dec 2026* (status unchanged): "SECHECK's caveat" here and below, member
SEs 1.5–2 times too small at Tacolneston 185 m, was SECHECK's interim reading. Its merged
page ([docs/validation/standard-errors.md](../../docs/validation/standard-errors.md) §2,
which owns the number) withdraws it: with six new seeds per night λ̂ is 0.99 (0.63–1.67)
there, and the earlier excess came from seed 42 drawing high. So the 3.8 SE grid exception
and the 3.0 SE disagreement of the TACn half × meander seeds stand at their member SEs and
are not explained by an SE inflation; each is still one seed's entry or one pair. Second,
"within 0.3% of 128" is a seed-42 point estimate: at Tacolneston 185 m seed 42 sits
+0.32% ± 0.12% above independent seeds in the production 32-against-128 ratio, a draw
argued there to be shared by every seed-42 entry, and the sub-step data do not show that
fewer than 32 sub-steps suffice.

All on moves default footprints by −2% to −6% at 0–40 m and +4% to +14% at 1–5 km, mostly
through conv (M). (*Reframed, 22 Dec 2026:* that is how far outputs move, for users comparing
versions, not evidence about correctness; see the note at the head of §4.) It costs a few per cent more run time, comparable to run-to-run drift
(M, 2 eager runs per arm). With today's defaults, the CUDA smoke golden fixture (a compiled-path fixture) passes bit
for bit at `main` when run compiled (the coordinator's run); this branch's `src/` equals
`main`'s.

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
5. **The meander forward reference (A, from the code; the review of PR #113).**
   `test_reciprocity_meander.forward_rows` builds a `HannaScheme` with the meander on and
   draws its own N(0, σ_m²) start, then asserts there is no `meander_unstarted` marker (a
   guard against a double start). At the flip it must pass
   `meander_stationary_start=False`. This is a code change to the harness, not a test of
   the old value. The two OU tests of `test_hanna` (`…exact_ou_displacement_variance`) are
   references built on the zero start. With the stationary-start reference they pass at
   all six check times (the same review, measured).

## 2. The flip (one pull request, one regeneration)

Every option changes every footprint, and rng changes every particle's release time, so
flipping them one at a time would regenerate the fixtures four times. One pull request,
after §1, that:

- changes the four defaults: the config fields, and the `HannaScheme` and
  `EmanuelReducedConvection` constructor defaults, which tests use directly (`main` passes
  the config's values explicitly). If the `generate_batch_particles` default also flips
  to `independent`, every caller without `run_seed` raises (`release_generator.py:363`),
  so either keep its default `legacy` or pass `run_seed` at every call;
- regenerates the golden fixtures: `tests/golden/smoke_mhd_single_release/{cpu,cuda}` and
  `tests/golden/ab_multisite_perf/cuda`. The CUDA ones go under the GPU lock, compiled
  (`GLIDE_COMPILE=1`), with the fixture's thread setting (`OMP_NUM_THREADS=8`). A
  `compare_golden.py` note that compile or threads differ from the fixture's is a mismatch
  to fix before reading the result, not something to ignore;
- updates the 30 tests that fail (classified in the validation page): 11 that assert
  today's default (turn them into tests of the old value when set explicitly), 13 whose
  reference is built on the old behaviour (convection matrices on the old masses; the
  tracer benchmark's exact references), 4 harness fixes (§1.4) and 2 from §1.2–1.3;
- the docs: README's option rows ("off by default"), `docs/turbulence.md` (§7 meander
  start; the sub-step section), `docs/convection.md` §6, `docs/VALIDATION.md` where a
  number is quoted for the default, `STATUS.md`; and the decisions 0039–0042 status lines;
- shipped configs: none sets any of the four keys (checked with `grep`), so none needs
  editing. Their output changes.

- keeps today's behaviour reachable and tested: after the flip the pre-flip outputs need
  four explicit keys (`simulation.rng_streams: legacy`,
  `turbulence.meander.stationary_start: false`,
  `convection.emanuel.mass_consistent_layers: false`, `turbulence.drift_displacement:
  full`). Keep one regression test, for example today's CPU smoke fixture kept as a
  "legacy" fixture, proving that those four reproduce today's footprints bit for bit.
  Otherwise the reproducibility of every existing footprint rests on nothing changing
  later;
- adds a migration note for users with existing footprints: the four keys above; the
  expected size of the change by regime (the validation page's table, with the
  sub-step context: at 32 sub-steps, much of the night change is production's own
  sub-step error); and that the legacy closure (pre-0033) now also needs
  `mass_consistent_layers: false`.

Provenance: adding the keys already changed `resolved_config_sha256` with the options off
(0042); the flip changes it again. If draft PR #108 (key-by-key comparison of resolved
configs) has merged by then, a comparison of a regenerated manifest against any pre-flip
fixture will report the four changed defaults as `DIFFERS`. That is correct, and the flip
PR should name the four keys as expected. If the flip goes first, the hash note fires once
more.

**Order of the work.** (1) Decide 0044 (draft PR #114, the order of advection and
turbulence within a step) first, or decide that it waits. Adopting it later is a second
default flip and a second regeneration of every fixture and footprint. (2) Run the CUDA
golden comparisons with today's defaults before the flip, compiled and with the fixture's
threads, as the baseline the regeneration replaces. For the smoke fixture this is done:
it passes bit for bit at `main` e14c6f2 when run compiled (the coordinator's run,
`outputs/agents/MAIN/golden_cuda_compiled_e14c6f2.txt`, M). ALLON's branch `src/` equals
`main`'s, so that holds here. (An eager run differs from it by about 8e-4 in the total, the
known eager-against-compiled difference on CUDA.) (3) §1. (4) The flip PR. (5) After the flip, rerun the slow tier
and the meander reciprocity harness at GPU size on the new defaults.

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
  with all four on, CPU eager and CUDA compiled agree within seed noise at the power of
  three seeds per device (every summary within 1.7 SE on 2 degrees of freedom per device,
  so only layer-sum differences above about 1% would show; M). *Open:* the golden
  fixtures; a GPU-size rerun of the meander harness with
  all on (the stable_low and downwind differences in the validation page are 2 SE and
  unresolved).
- **conv (0041).** *Open:* the `sp` dependence (§1.3); the remaining grid dependence
  (0041's own open point: the option leaves part of the 40-against-240-level difference,
  and its sign depends on the day; the CONVDAYS review finds it builds up at ages over
  12 h, cause unknown). The 240-level production run is not a converged reference: it
  carries the placement defect the option removes (A). Whether conv's footprints are
  closer to the truth is not shown by any evidence here (no tracer or observation
  comparison). Its cloud diagnosis still uses the production pressure (0041: 11–15% on
  M_b if switched), a second pending design choice in the same scheme. With all four on,
  the 40-against-240-level difference is conv alone's in five of six receptor-days. The
  exception, the stable night at Tacolneston on 17 January, is +0.56% ± 0.15% paired
  (3.8 SE, M), about 2 SE after SECHECK's caveat for that receptor (caveat withdrawn,
  note under "What ALLON found"). Half's own grid
  dependence is the candidate (half alone at 240 levels not run).
- **half (0042).** *Open, from 0042:* whether `half` is the v1 default; the slow gate
  `[convective_above_h]`, which fails on `main` at its seed by seed noise (0.906 with all
  four on at that seed, identical to half alone, M); its companion `[straddling_stencil]`, which has no
  power. ALLON adds a missed expectation: half moves daytime 0–40 m footprints by +1.0%
  (MHD and TACd on 17 January, M), where its single-option record had been read as
  within ±0.7%. That holds at both seeds, but on 19 January the non-conv remainder at TACd
  is −1.8%, so the daytime sign is not constant (M). With all four on, 32 sub-steps are
  within 0.3% of 128 everywhere, as point estimates (M, seed 42 shared by the three cases,
  whose members correlate across nights at r 0.54–0.64). All on − half alone (paired) meets
  the pre-stated interaction criterion at Mace Head in the day: −0.44% ± 0.09% (−5.1 SE)
  at 32 sub-steps, −4.0 SE at 8 (M). Conv is the likely partner (A); the sub-step case
  has no combination arms. *Open:* the sub-step result at a second seed.
- **All four together (new).** The compiled CUDA core with all four took 16.7 min to
  compile with a cold Inductor cache on the GPU node (M), and about 1 min warm. The
  default graph's cold compile time on the same node was not measured, so whether the
  options lengthen the compile is not known (a CPU probe of the core failed: the node's
  `g++` is too old for Inductor's CPU backend). Timing the default graph's cold compile
  on a node with an empty cache would settle it; one GPU hold.

## 4. For and against adopting some but not others

The interaction evidence does not argue for splitting the four. The maturity of the
evidence for conv does. Adopting all four, and adopting three while holding conv, are
both defensible. This record recommends neither: the choice is the human's.

*Reframed, 22 Dec 2026.* Several entries below weigh an option by how far it moves today's
defaults, or by a fixture regeneration. Neither is evidence about correctness: the default is
the configuration with the measured defects. The evidence against a reference is this.

- *conv:* the default fails the well-mixed criterion (10–40 m gains 2.4% to 4.3% per event)
  and conv meets it. Against conv's own 240-level run (the best available reference, not a
  converged or independent one) the default at 40 levels is +0.03% to +7.23% and conv −1.23% to
  +0.70%. So "the largest single change" is the size of the default's error if conv is
  right, not a reason to hold it. What stands on the "for holding" side is that no tracer or
  observation comparison exists, that a grid dependence remains, and that the cloud
  diagnosis may still change ([convection.md §6](../../docs/convection.md#the-default-and-the-option-against-a-reference)).
- *half:* against the half kick at 128 sub-steps the default at 32 is +1.3% to +5.0% at Tacolneston
  on six stable nights and half within 0.5%, one noisy entry apart. By day (one day, 12 h) the default is −0.35%
  to −0.85% and half within 0.2%. The 48-hour "+1.0% by day" has no such reference
  ([substep-error.md](../../docs/validation/substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)).
- *"unexplained"* (conv's remainder) predates the swap runs, which trace most of it at three
  of six entries, and about half at a fourth, to the grid-level cloud diagnosis
  ([grid-sensitivity.md §7](../../docs/validation/grid-sensitivity.md)).

The original entries follow unchanged. The choice stays open.

- **Interactions (M).** On 17 January the all-on change is the sum of the single changes
  to within 0.36% on every layer total. One interaction is real: half × conv at Mace Head,
  0–40 m, −0.13% ± 0.04% and −0.21% ± 0.06% at two seeds, pooled −0.15% ± 0.03%. It is a
  tenth of a per cent of a −3.9% change, at the receptor that convects. The paired sub-step
  term at the same receptor by day (−0.44% ± 0.09%) is probably the same pair. Holding any
  one option does not invalidate the others' evidence.
- **Shares of the total change (M; validation page, "Who makes the change").** Conv
  supplies 57–147% of the 0–40 m fall in five of six receptor-days (35% on the 17 January
  night at Tacolneston) and 90–99% of the 1–5 km rise in all six. Half supplies 64% of the
  fall on the 17 January night at Tacolneston and works against it by day (−26%, −49%).
  The meander moves totals by at most 0.2%; rng by nothing expected. For footprints,
  "adopt all four" is mostly "adopt conv". Without conv, the three would move the
  17 January 0–40 m totals by about −3% (stable night) and +1% (day), and 1–5 km by under 1%.
- **rng (A).** It changes no physics and no expected value (its 17 January totals are zero
  within 1.2 SE). Its whole cost is that every fixture and every exact reference that
  redraws release times changes. Any other flip regenerates the fixtures anyway, so rng
  is cheapest adopted alongside whichever flip comes first. Adopted later and alone, it
  would force a regeneration for nothing.
- **meander (M, A).** Small on totals (+0.18% ± 0.09%, +0.03% ± 0.05% and −0.00% ± 0.03%,
  with one near-receptor cell beyond 3 SE at TACn). What it buys is the right start-up
  (the reciprocity rows). §1.1 is its only blocker, and it is small.
- **half (M).** It removes a first-order well-mixed error. Its footprint change depends on
  the regime: −2.9% on the stable night at TACn, +1.0% by day on 17 January, and a −1.8%
  non-conv remainder at TACd on 19 January. The sub-step evidence is the case for it: on
  the nights, production's +2.0% to +3.7% sub-step error at Tacolneston falls to under
  0.3% at 32 sub-steps (one seed; a point estimate, see the note under "What ALLON
  found").
- **conv: for holding it (A).** It is the largest single change to default footprints, and
  the one whose footprint-level correctness is least established. Nothing here shows that
  its footprints are closer to the truth. Its 40-against-240-level remainder is
  unexplained and builds up at ages over 12 h. Its cloud diagnosis may still change
  (production pressure; grid-level cloud base and top). Holding it avoids freezing a
  scheme with two pending design questions.
- **conv: against holding it (A).** Its operator-level correctness is the best
  established of the four: the placement and bottom-layer mass defects are real, and the
  exact well-mixed test passes, with an independent 137-level reference (0041, the review
  of PR #107). Holding it keeps a demonstrated well-mixedness defect in the frozen
  baseline. Adopting it later costs one more fixture regeneration and one more change to
  every downstream footprint.
- **Doing nothing has a cost too (A).** Each option fixes a defect found and measured in
  its own task: a CPU-only coupling of release times and starting velocities; a meander
  start that biases the near-receptor rows; layer masses inconsistent with the host cells;
  a first-order well-mixed error. A physics freeze without them carries those defects
  into the baseline that later work compares against.

## 5. What turning on all four does not fix

1. **The step-order asymmetry** between advection and turbulence: the main cause of the
   remaining surface reciprocity cell failures (the review of PR #109). It is behind draft
   PR #114 (decision 0044, proposed, on that branch: `dev/decisions/0044-step-splitting-order.md`). If 0044's
   option is adopted after the four, that is a second default flip and a second
   regeneration, so decide 0044 first or decide that it waits (§2, "Order of the work").
2. **Conv's grid remainder and its cloud diagnosis on grid levels** (0041's open points;
   CONVDAYS).
3. **Cross-case correlation from shared seeds** (SECHECK): rng does not stop it. Studies
   must still give each case its own seed.
4. **The gates' power and seed noise:** `[straddling_stencil]` has no power;
   `[convective_above_h]` fails on `main` at its seed through seed noise; the slow tier
   runs one seed per gate.
5. **The cold compile time** of the default graph is not measured (all four on: 16.7 min
   with an empty cache).

## Decisions for the human

1. Adopt all four for the physics freeze, three while holding conv, another subset, or
   none (§4). Both of the first two are defensible on this evidence. rng is cheapest
   adopted with whichever flip comes first (§4).
2. When to decide 0044 (step order, draft PR #114) relative to this flip: first, or
   accept a second regeneration (§2, §5).
3. The form of the meander default (§1.1): `None` meaning "as `enabled`", or the
   validator relaxed to explicit settings only.
4. `sp` (§1.3): add it to the trigger fixture, or fall back to the old masses with a
   warning when a window lacks it.
5. The "no effect" warning (§1.2): explicit settings only, or compare with the default.
6. Carried over from 0042 and unchanged by ALLON: `[convective_above_h]` (seed noise
   on `main`) and `[straddling_stencil]` (no power).
7. Whether to spend one GPU hold on the default graph's cold compile time (§3, last
   point) before the flip.
8. Whether the one grid exception (Tacolneston, 17 January night, all on against conv
   alone, 3.8 SE paired, about 2 SE after SECHECK's caveat, which SECHECK's merged page
   withdraws) needs half alone at 240 levels
   before the flip (one GPU hold).

**Status.** Proposed, 20 Dec 2026 (task ALLON; revised after the review of PR #113).
Number 0043 was the next free one on `main` and on the open pull requests when written
(0044 is SPLITORDER's, draft PR #114); renumber if another record takes it first.
