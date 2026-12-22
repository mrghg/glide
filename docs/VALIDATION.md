# Validation

What GLIDE has been checked against, what it has **not**, and how to run the
comparison against another model yourself.

> **The headline: the transport physics has not been validated against external
> references.** The suite below verifies GLIDE against closed-form solutions and
> against its own invariants. That is a strong internal check — it catches
> well-mixed violations, discretisation bias, sign errors and unit errors — but
> it does not establish that the parameterisations are right for the real
> atmosphere. A systematic comparison against NAME and FLEXPART is in progress
> and not signed off. Treat current results as indicative.

**Contents**

1. [Running the suite](#1-running-the-suite)
2. [What the tests cover](#2-what-the-tests-cover)
3. [The analytic verification tests](#3-the-analytic-verification-tests)
4. [Well-mixed and conservation gates](#4-well-mixed-and-conservation-gates)
5. [GPU-capture guards that run on CPU](#5-gpu-capture-guards-that-run-on-cpu)
6. [What is not validated](#6-what-is-not-validated)
7. [Comparing against FLEXPART, NAME and STILT](#7-comparing-against-flexpart-name-and-stilt)
8. [Golden fixtures](#8-golden-fixtures)
9. [Adding a physics test](#9-adding-a-physics-test)
10. [Validation figures and the gallery](#10-validation-figures-and-the-gallery)
11. [Convergence studies](#11-convergence-studies)

---

## 1. Running the suite

```bash
.venv/bin/python -m pytest -q                      # everything
.venv/bin/python -m pytest -q tests/test_physics.py # engine primitives only
GLIDE_SLOW_TESTS=1 .venv/bin/python -m pytest -q   # also the slow full-strength tests
```

Tests marked slow (minutes each on CPU) are skipped unless `GLIDE_SLOW_TESTS=1`
is set; they are full-strength versions of default-suite gates (§4).

**971 tests on `main` at ee2e7a1 (18 Dec 2026): 939 passed and 32 skipped (the slow tier, and tests that need local meteorology or the DATEM and ETEX data), 42 minutes on 16 CPU threads, no network access.** Task A5 adds 27 (998 in all): on its branch at 060838f, in a worktree that links only the two EUROPE ERA5 stores, 959 passed and 39 skipped in 42 minutes; the 7 further skips are tests that need stores not linked there, not tests of the task. Task A7 adds 66 (1034 on its branch at 3d015b3 before the last 3 were added: 987 passed, 47 skipped, in a worktree without the local meteorology links). The merged suite has not yet been run as a whole on `main`. The statement-coverage figure (90%) dates from an earlier, smaller suite and has not been remeasured.
End-to-end tests use synthetic meteorology through `AnalyticMetReader`, so
nothing depends on remote ERA5 or on the restricted validation datasets. Tests
share no state and run order is irrelevant. Stochastic tests are seeded.

---

## 2. What the tests cover

Counts in the table are the tests collected on `main` at ee2e7a1 (18 Dec 2026), slow tier included: 971 in 49 files. The tasks merged on 19 Dec 2026 add 115 in 7 files (A5: 27 in two; A5a grid study: 8 in one; A7: 66 in two; MEANDER: 14 in two), so 1086 tests in 56 files are collected on the merged tree.

| File | Scope | Tests |
| --- | --- | --- |
| `test_met_reader.py` | Reader mechanics: units, ω→w, heat-flux sign, longitude conventions, multi-store stitching, model-level detection, terrain-following wiring | 76 |
| `test_main_config.py` | Config schema, release expansion, batching | 51 |
| `test_main_runtime.py` | End-to-end on synthetic met: trajectories, well-mixed through the production scheme, static/dynamic parity, graph guards (with and without the stationary meander start), outputs, memory-guard aborts | 114 |
| `test_hanna.py` | Regime formulae, stability classification, meander, sub-step machinery, per-window caches, compile gating, static/dynamic equivalence | 73 |
| `test_window_cache.py` | Per-window caches keyed by the window, not its start time alone: a reused `HannaScheme` (both step paths, and through `_run`) and `ParticleDryAirDensity` match fresh instances on a second met source with the same times; static buffer addresses unchanged | 6 |
| `test_vertical_grid.py` | Terrain-following resample kernels: AGL regrid, sub-surface exclusion, slope correction, hydrostatic model-level pressure | 24 |
| `test_download_sample_cube.py` | Meteorology download helper | 23 |
| `test_convection.py` | Emanuel: thermodynamics, LCL/LNB/CAPE, mass-flux matrix non-divergence and well-mixedness | 28 |
| `test_footprint.py` | Gridder: binning, conservation, drop contracts, per-release scatter | 20 |
| `test_comparison.py` | STILT conversion + conservative regridding | 20 |
| `test_release_generator.py` | Point / column / batch particle generation, seeding | 15 |
| `test_physics.py` | Engine primitives: RK2 (incl. convergence order), OU/Langevin, reflection, well-mixed drift, coordinate normalisation | 13 |
| `test_output_writer.py` | Zarr / Parquet output contracts | 9 |
| `test_plume_footprint.py` | Analytic Gaussian-plume footprint (flagship) | 4 |
| `test_dispersion_analytic.py` | OU autocorrelation, Taylor dispersion, solid-body rotation | 4 |
| `test_terrain_transport.py` | Terrain-following transport end-to-end | 2 |
| `test_diffusion_pde.py` | Langevin diffusion limit vs a PDE reference | 2 |
| `test_near_surface_well_mixed.py` | Near-surface well-mixed gate through the production Hanna scheme at $\Delta t = 60$ s, three regimes | 3 |
| `test_bl_top_well_mixed.py` | Boundary-layer-top well-mixed gate: open column uniform in $[0, 2h]$ through the production Hanna scheme at $\Delta t = 60$ s, three regimes; a full-strength copy is slow (`GLIDE_SLOW_TESTS=1`) | 3 + 3 slow |
| `test_reciprocity.py` | Forward–backward reciprocity through the production Hanna scheme (forward-in-time test mode; exact pathwise check of the backward sign construction; the plan's criteria and companions are a slow release check, `GLIDE_SLOW_TESTS=1`; a row-level diagnostic across a stable $h$; the coverage verdict, shared with the moving-$h$ file) | 13 (+8 slow) |
| `test_reciprocity_moving_h.py` | Reciprocity with time-varying meteorology and a moving $h$ (snapshot maps, the backward run on the reversed met; the cases and planted faults are a slow release check; the coverage-verdict logic in the default suite) | 4 (+4 slow) |
| `test_cape_cloud_top.py` | CAPE bounded at the diagnosed cloud top (decision 0031): the review's two soundings (35 J/kg in the cloud, one with 30 J/kg more above its top) neither fires at 50 J/kg; scalar and batched CAPE agree and equal the cloud's positive buoyancy; edge cases (no LNB, LCL at the top level, a weak one-level dip ends the cloud) | 10 |
| `test_convection_closure.py` | Decision 0033: the matrix exponential of the rate generator equals the true exponential, is non-negative, row-stochastic and keeps layer masses stationary; backward = time reversal of forward and the small-step limit of the Euler backward matrix (T1 cycle); 3 h = three 1 h; the scheme's hourly transport within 15% on 23/40/79 levels (old closure ×1.5+ per step); production defaults; the pre-0033 options reproduce the old matrix; Courant numbers beyond the squaring cap counted; the production path runs backward (upper-cloud rows reach the sub-cloud layers backward, not forward); substeps use Δt/n; config and kwargs wiring; ignored options warned | 43 |
| `test_convection_trigger.py` | Decision 0034: the default (FLEXPART cloud-base) trigger fires exactly where the Decision 6 study's did on a fixture of 229 real ERA5 columns (40 levels, stratified near its thresholds), and `glide` where the pre-0034 trigger did; `glide` bit-identical to the pre-0034 expression on 12–80 levels; each FLEXPART skip condition on its own; a parcel 0.5 K colder than the environment at ICB fires and 1.0 K colder does not; glide-only options warned and recorded in run_metadata.json; config default and validation | 16 |
| `test_sigma_floor_gradient.py` | The drift gradient at $h$ and the σ_w floor (decision 0030): analytic gradient in three regimes, bit identity with the stencil elsewhere, static/dynamic parity, transfer-symmetry gate across a stable $h$ | 33 |
| `test_age_bin_pieces.py` | The trapezoid rule's exact split of each half step between time-ago bins, in int64 ticks (no float64 on the device, for MPS); agreement with the float64 arithmetic it replaced | 50 |
| `test_deposition_position.py` | The counting rule `output_grid.deposition.position` (decision 0029): `endpoint` and `trapezoid` through the runtime on both step paths, the first step at the release point, removed rules refused | 32 |
| `test_trapezoid_nodes.py` | The merged trapezoid deposit (one per node) against the per-step reference of two half deposits | 9 |
| `test_density_weighting.py` | Dry-air density weighting of the footprint (decision 0022) through the runtime on both step paths, and the helpers that convert FLEXPART and NAME footprints | 24 |
| `test_hanna_column_pressure.py` | Hanna's density drift and free-troposphere θ from each column's own pressure (decision 0025) | 6 |
| `test_horizontal_frame.py` | Orientation of the horizontal turbulent velocities, `grid` or `wind` (decision 0032) | 23 |
| `test_horizontal_gradient.py` | The σ-ratio rescale of $u'$, $v'$ for the vertical gradient of $\sigma_u$, $\sigma_v$ (decision 0035) | 15 |
| `test_random_start.py` | Released particles start from the local Eulerian velocity distribution (decision 0037), both frames and both step paths | 14 |
| `test_local_frame.py` | Positions in the local metric frame (task A4): conversions, bit identity of the degrees frame, agreement of the two frames; the 16-bit wind gather | 21 |
| `test_model_level_pressure_ab.py` | The hydrostatic model-level pressure against ECMWF's L137 a/b definition (task A01) | 3 |
| `test_reciprocity_pulse.py` | A written footprint times an emission pulse against a forward tracer, through the production run path (task PULSE); planted unit and age-bin faults; the release check is slow, at the default sub-step count | 6 |
| `test_reciprocity_hx.py` | Reciprocity across a horizontal change in boundary-layer depth, for an elevated inlet (task HXREC); the cases are slow | 6 |
| `test_meander_start.py` | The option `turbulence.meander.stationary_start`: $N(0, \sigma_m^2)$ at a particle's first step on both paths and in forward mode, with $\sigma_m$ read at the advected position; late releases; the stationary displacement variance; the default state and random stream untouched with the option off; the configuration key; no correlation with the turbulent start or the release-time draws; the analytic OU displacement through `_run`, option on and off (tasks MEANDER, MEANDERFIX) | 16 |
| `test_reciprocity_meander.py` | The forward/backward harness with a prescribed uniform $\sigma_m$: the checked start, sources split into rows across the wind, the forward tracer with a stationary meander (task MEANDER; the study itself is a script); the mirrored column read and the receptor segment (task MEANDERFIX) | 7 |
| `test_reciprocity_tools.py` | The reciprocity study tools: forward-record summaries, and the checks before run records are pooled | 6 |
| `test_pulse_coverage.py` | The pulse coverage script on the trapezoid runtime: a known hit, a genuine zero, and a hook that was never called | 1 |
| `test_sample_release.py` | The `samples` release kind (task B12): one backward release per measured sample | 14 |
| `test_rng_streams.py` | `simulation.rng_streams` (task RNGSTREAM, decision 0039): default `legacy` leaves the draws unchanged and its values are pinned; the `independent` derivation pinned to fixed values, reproducible, dependent on seed, release and purpose, independent of batch companions, not touching torch's default generator, uniform (KS at n = 20,000); seeds s and s + 1 share streams only under `legacy`; in real CPU runs the release-time / starting-velocity coupling (and `samples` height / v') present under `legacy` (Box-Muller identity, correlations 0.33 and -0.69) and gone under `independent` (identity residual O(1), correlations within 4 standard errors of 0) | 11 |
| `test_tracer_benchmark.py` | The tracer benchmark (task B12): footprint to concentration against hand calculations and the exact forward solution in a uniform wind; OKC80 tests skip without `$GLIDE_DATEM` | 30 |
| `test_tracer_scoring.py` | Tracer readers and DATEM / ATMES-II scoring (task B10); tests that reproduce DATEM's posted statistics skip without `$GLIDE_DATEM` or `$GLIDE_ETEX` | 36 |
| `test_shipped_configs_preflight.py` | Every shipped and validation config passes the spatial preflight against the store it reads (skipped where the store is absent) | 16 |
| `test_footprint_storage.py` | Footprint compression (bit-rounding, zstd) and the sparse layout (task B2) | 10 |
| `test_golden_harness.py` | The golden-fixture comparison and the benchmark parser, on synthetic arrays and log text | 12 |
| `test_golden_archive.py` | The archive made before the reference fixture's data are overwritten: a failed or partial copy stops the caller with the data untouched | 6 |
| `test_convmem_scripts.py` | The convection memory measurement scripts (task CONVMEM) | 5 |
| `test_phase_timers.py` | The whole-run phase accountant (task A1) | 5 |
| `test_validation_figures.py` | The validation figure library (task B7): statistics, provenance stamp, gallery page | 9 |
| `test_convergence_grading.py` | The convergence grading of validation-plan §3 (task A5): the fitted rate over the points above the noise, the 25% tolerance, "cannot be evaluated", the refinement rule under both readings of the noise; the ungraded two-term fit and the mixed-sign flag | 18 |
| `test_convergence_analysis.py` | The convergence analysis end to end on fabricated run records (task A5): a known first-order error recovered, records of two model sources refused, the results page rendered; the record validator on complete, truncated, altered, unlogged and unfinished records; the sub-step counts of a real-meteorology sweep compared; a first-order error against a finite reference reported both ways; every graded line present in the page's table of grades | 9 |
| `test_footprint_subsets.py` | Particle-subset footprints (task A7): off by default and then nothing new in the store; on, the footprint and endpoints bit-identical to a run without them and the subsets summing to the footprint within the float32 bound, on both step paths, both counting rules, time-ago bins and density weighting, `samples` releases; the j mod K assignment independent of batch companions (a release alone or batched, bit-identical subsets) and of the device (CUDA test skipped without a GPU); sparse layout; the subset standard error against the scatter of 30 independent seeds (variance-ratio F test, two-sided false-failure probability 0.001; K = 8 with the placeholder scheme, and K = 10 with Hanna and 503 particles), which also rejects three planted faults (correlated subsets, every particle in one subset, a normalisation slip) and detects only errors in the standard error above about 50%; with a bit-rounded store, the footprint unchanged and the subset sum within the 2^-(b+1) bound | 54 |
| `test_subset_noise.py` | The noise helpers `lpdm.subset_noise`: standard error of the mean for equal subsets, unbiased for unequal ones, Student-t interval coverage, linear functionals of a store, the delete-one-subset jackknife (equal to the standard error for a linear quantity, close to the delta method for a ratio, refused for sizes differing by more than one); sizes applied along the subset axis whatever the array shape; statistical checks at 4.5 standard deviations | 9 |

---

## 3. The analytic verification tests

These are the ones that matter for physics confidence: each compares the model
against a closed-form or independently-computed reference, and each has "teeth" —
a companion test showing the check *fails* when the physics is wrong. One
companion does not: the reciprocity test's `[straddling_stencil]` fault detects
nothing as coded, because the cell selection removes every cell where it shows
(task A6TABLE, "The companions" below).

### OU statistics and Taylor dispersion — `test_dispersion_analytic.py`

| Test | Reference | Tolerance (observed) | Seed |
| --- | --- | --- | --- |
| `test_ou_autocorrelation_and_stationarity` | $R(\tau) = e^{-\tau/T_L}$ at $\tau/T_L \in \lbrace 0.5, 1, 2\rbrace $; stationary $\mathrm{Var} = \sigma_w^2$ | $\lvert R - e^{-\tau/T_L}\rvert < 0.02$ (obs ~0.003); variance ±3% | 4111 |
| `test_solid_body_rotation_advection_returns_to_start` | circular trajectory closes after one period; RK2 second order | error ratio > 3.5× per $\Delta t$ halving (obs 4.00); finest return < $10^{-3} r$ | deterministic |
| `test_taylor_dispersion_curve_ballistic_to_diffusive` | $\sigma_z^2(t) = 2\sigma_w^2 T_L[t - T_L(1-e^{-t/T_L})]$ at 6 checkpoints, plus both asymptotes | curve < 5% (obs ~0.1%); ballistic < 5%; diffusive < 8% | 2201 |
| `test_taylor_dispersion_position_integration_bias_with_dt` | forward-Euler position bias | tight at $\Delta t/T_L = 0.01$ (< 2%), bounded at 0.2 (< 15%) | 71 |

### The flagship: an analytic plume footprint — `test_plume_footprint.py`

One backward-plume simulation ($z_r = 50$ m, $U = 5\ \mathrm{m\ s^{-1}}$,
$\sigma_v = \sigma_w = 0.5\ \mathrm{m\ s^{-1}}$, $T_L = 100$ s, 200k particles,
$\Delta t = 5$ s, ground reflection) compared against the **exact cell-integrated
reflected-Gaussian surface residence**, with $\sigma(t)$ from Taylor. Raw
residence time is asserted first — no unit ambiguity — and the STILT conversion is
then checked as an exact scale factor.

This exercises the whole chain at once: advection, OU turbulence, ground
reflection, the gridder, and the unit conversion.

| Test | Asserts | Tolerance (observed) |
| --- | --- | --- |
| `test_footprint_matches_analytic_gaussian_plume` | crosswind-integrated columns per travel-time band; 2-D correlation | 2–5 $T_L$: max < 5% (obs 0.4%); ≥ 5 $T_L$: max < 15% (obs ≤ 10%: single columns that receive 9 or 11 time samples instead of 10, because along-wind motion is deterministic and particle positions fall on cell edges; not particle noise); corr > 0.995 (obs 0.9985) |
| `test_footprint_absolute_magnitude_matches_plume` | total surface residence vs analytic | ratio within ±3% (obs 0.992) |
| `test_footprint_crosswind_width_matches_taylor` | moment-based $\sigma_y$ (Sheppard-corrected) at ~6 distances | < 5% (obs ≤ 1.1%) |
| `test_stilt_conversion_scales_raw_footprint_exactly` | STILT field = raw × $m_{\mathrm{air}}/(h\rho)$ | exact (rtol $10^{-12}$) |

Seed 9021 throughout.

### The diffusion limit vs a PDE — `test_diffusion_pde.py`

The production OU + Thomson drift + reflection, run with an inhomogeneous
$K(z) = 0.02 + 0.12\min(z, 200\ \mathrm{m})$, compared against a conservative
flux-form Crank–Nicolson solution of
$\partial c/\partial t = \partial_z(K \partial_z c)$. The release slab
(5–15 m) sits deliberately *inside* the low-diffusivity layer — a mid-column
release was measured to be insensitive to near-surface $K$ and would not have
discriminated.

| Test | Asserts | Tolerance (observed) |
| --- | --- | --- |
| `test_langevin_diffusion_limit_matches_pde` | binned density at 300/900/1800 s; near-surface (0–60 m) occupancy | $L_1 < 0.08$ (obs ≤ 0.044); near-surface rel. < 12% (obs ≤ 7.9%) |
| `test_diffusion_pde_discriminates_near_surface_k_errors` | **teeth**: distance to PDEs with near-surface $K$ halved and quartered | half $L_1 > 0.12$–0.25 (obs 0.18–0.33); quarter > 0.30–0.45 (obs 0.46–0.66) |

The teeth test targets exactly the bias class that the $T_L$ floors fixed (see
[turbulence.md §5](turbulence.md#5-the-lagrangian-timescale-floors)) — a
near-surface $K$ that is too small.

### Terrain-following transport — `test_terrain_transport.py`

End-to-end through the **real** `ArcoEra5ZarrReader` resample, on a synthetic
pressure-level store containing a Gaussian hill and the terrain-following
vertical velocity.

| Test | Asserts | Observed |
| --- | --- | --- |
| `test_terrain_following_preserves_agl_crossing_hill` | a near-surface particle holds its AGL crossing an 800 m hill (slope correction cancels the imposed $w$) | max excursion ~2.7 m (limit 25 m) |
| `test_no_slope_correction_lets_particle_ride_the_terrain` | **teeth**: without the resample the particle rides the terrain up | excursion ~784 m ≈ the hill height (limit > 200 m) |

### Forward–backward reciprocity — `test_reciprocity.py`

The backward footprint of a receptor should equal the concentration a forward
run puts at that receptor from a unit source in each cell (Flesch, Wilson &
Yee 1995; [physics.md §4](physics.md#4-running-backward-in-time)). The forward
run uses the production `HannaScheme` with a private flag,
`_forward_in_time`, that no configuration can set: the drift unnegated and the
displacement and advection $+\Delta t$, with reflection, the boundary-layer-top
interface and the velocity carry shared. The column is steady and horizontally
uniform (Hanna profile below $h$, the free-troposphere closure above, a
hydrostatic density, a westerly wind from 3 m s⁻¹ at the ground to 6 m s⁻¹ at
$h$); cells are rows $h/10$ deep up to $1.3h$ and 3 km columns. Both
directions count $\Delta t/\rho_d$ for 2 h at $\Delta t$ = 60 s and the
default sub-step count (32 since 30 Nov 2026, decision 0027; 16 before)
and follow validation plan §3: two selection runs, one backward and
one forward, each with its own seeds, keep the cells that at least 50
different particles pass through in both (the plan states the rule for the
backward run; it is applied to the forward map too); both maps are
bootstrapped (400 resamples); the test passes if at least 90% of the tested
cells and the sum over them agree within their 95% noise range. 40,000
backward particles; 10,000 forward particles per source row (13 rows).

**What it tests.** In a steady, horizontally uniform column the backward step
is, pathwise, the forward step with $w' \to -w'$: a backward run with noise
$\eta$ equals the forward run with $-\eta$ and negated start velocities, bit
for bit (derived; measured over 120 steps, `outputs/agents/A6/review/pathwise.log`;
asserted by the fourth test below). With a start distribution symmetric in
$w'$ the backward run is therefore the forward process in law, so the
comparison checks (i) the sign construction and (ii) the transfer symmetry of
the one discrete scheme both directions share,
$\rho_s K(s \to r) = \rho_r K(r \to s)$ between cells. It cannot say whether
an error is "forward" or "backward". Two limits:

- The harness starts both directions from the equilibrium (Eulerian)
  turbulent velocities, as the theorem assumes. Production releases start from
  the same Eulerian distribution since decision 0037 (#91); before it they
  started at $w' = 0$, which for a 700 m inlet the horizontal-$h$ case below
  measured (a surface source 1–5 km upwind 16% low).
- The column is steady with a fixed $h$. The test of the backward
  formulation itself is the moving-$h$, time-varying case below.

| Test | Asserts |
| --- | --- |
| `test_forward_mode_is_private_and_off_by_default` | the flag is not a constructor argument and defaults to backward |
| `test_forward_step_static_and_dynamic_paths_agree` | forward, the CUDA-graph path and the CPU path agree (bit-identical but for the last bits of longitude, as backward) |
| `test_forward_mode_flips_the_drift_and_the_displacement_only` | forward coefficients are the backward ones with the two drift pieces negated |
| `test_backward_step_is_the_forward_step_with_the_velocity_negated` (8) | the sign construction, exactly: backward with $\eta$ equals forward with $-\eta$ and negated start velocities, bit for bit (positions after every step, $u', v', w'$ of opposite sign), stable and convective, both step paths, positions in degrees and in the local metric frame (task A4), 30 steps with ground reflection and crossings of $h$; with the backward sign flip removed it breaks (about 5 s each) |
| `test_removing_the_backward_sign_flip_breaks_reciprocity_quick` | quick companion (about 55 s on 8 threads): without the backward sign flip ≤ 30% of the cells agree (measured 5–8%, 3 seeds), with it ≥ 80% (89–95%) |
| `test_backward_footprint_equals_forward_concentration` (slow, 5 cases) | **release check**, the plan's criteria; does not pass at the defaults (below) |
| `test_reciprocity_fails_when_the_physics_is_broken` (slow, 3 companions) | the plan's criteria fail without the sign flip, without the interface rule, and with the drift stencil straddling $h$, on an adequately sampled comparison (verdict "fail"; the coverage verdict of the moving-$h$ section below applies to these cases too). The first two are detected in every run; the straddling-stencil companion is not (at 32 sub-steps, seeds 0–2: "insufficient", "insufficient" and a chance "fail" on 32 cells without the half kick, "pass" three times with it), so its slow test fails: it has no power as coded (task A6TABLE, "The companions" below) |
| `test_steady_result_with_an_empty_selection_is_insufficient` | default suite, deterministic: the steady result class gives "insufficient" for an empty selection and for one agreeing cell, so neither a case nor a companion can succeed on no comparison |

**The slow cases are an explicit release check** (`GLIDE_SLOW_TESTS=1`,
about 15 minutes for all eight on 8 threads), not part of the default suite.
A6 stays open against the plan's criterion: the results below are recorded as
they are, and nothing was tuned to make them pass.

#### Results at current physics, with and without the half kick (task A6TABLE)

Measured on 19 Dec 2026 at the default 32 sub-steps, CPU, through the test's
own procedure (`scripts/validation/reciprocity/run_cases.py`; records in
`outputs/agents/A6TABLE/`, not in git; regenerate the tables with
`run_cases.py --table` and `--paired` on those directories and the review's
`.jsonl` files, `--jsonl-substeps 32`). **Off** is the default,
`turbulence.drift_displacement: full`: seeds 0–3 (and the bisect, the nulls and
the 30 s runs) ran at main **4f1cfc9**; seeds 6–7 of every case and stable above
$h$ seeds 3–5 ran at this branch after its merge of main (e14c6f2, that is
4f1cfc9 plus #105 with the option off), which #105's golden comparison shows to
be bit-identical with the option off, and which the review of this PR found
bit-identical to 4f1cfc9 for the surface cases' seeds 0–1 (not shown for these
seeds themselves). **On** is
`drift_displacement: half` (decision 0042, proposed; merged off by default in
#105 as e14c6f2): measured at `agent/HALFKICK` **910d4ce** while the option
was under review (provisional then), and seed 0 of the two convective cases
reproduces exactly at d64c1aa, whose `src/` is e14c6f2's. Whether to turn it on
is the human's decision.
Seeds 0–5 (stable above $h$ 0–2) of both are the independent review's runs of
PR #105 (`outputs/agents/HALFKICK/review/recip/steady_{full,half}_s*.jsonl`, at
910d4ce with the option forced off or on). This task reran seeds 0–3 of every
case off at 4f1cfc9, and with the option on seeds 0, 1 and 4 of the convective
cases and 1, 2 and 4 of the stable ones: in all 46 duplicated runs every
printed field (selected and tested cells, agreement, sum and its range,
verdict) equals the review's record (`tables_{off,on}.verify`), so the
option-off runs at 910d4ce are 4f1cfc9's. Seeds 6–7, stable
above $h$ 3–5, the companions and the null calibration are this task's.

| Case (receptor row) | Option | Seeds | Selected bwd / fwd | Tested | Agree, mean ± sd (range) | Sum ratio, mean ± sd (range) | Sum range (95%) | Fails: sum / cells / verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| convective, 0–150 m | off | 0–7 | 151–154 / 143–144 | 143–144 | 0.894 ± 0.014 (0.875–0.924) | 1.0070 ± 0.0031 (1.0026–1.0106) | ±0.006 | 5 / 7 / 7 |
| | on | 0–7 | 152–153 / 143–145 | 143–145 | 0.898 ± 0.033 (0.832–0.930) | 0.9998 ± 0.0032 (0.9953–1.0032) | ±0.006 | 0 / 2 / 2 |
| convective, $h$ to $h$ + 150 m | off | 0–7 | 178–180 / 159–163 | 159–163 | 0.950 ± 0.028 (0.894–0.987) | 0.9998 ± 0.0037 (0.9953–1.0061) | ±0.008 | 0 / 1 / 1 |
| | on | 0–7 | 178–180 / 159–163 | 159–163 | 0.929 ± 0.044 (0.837–0.975) | 0.9982 ± 0.0044 (0.9942–1.0071) | ±0.008 | 0 / 1 / 1 |
| stable, 0–40 m | off | 0–7 | 116–117 / 105–108 | 105–108 | 0.897 ± 0.034 (0.849–0.926) | 0.9880 ± 0.0028 (0.9827–0.9921) | ±0.008 | 7 / 3 / 8 |
| | on | 0–7 | 116–117 / 105–109 | 105–109 | 0.914 ± 0.043 (0.826–0.953) | 0.9994 ± 0.0034 (0.9929–1.0036) | ±0.008 | 0 / 2 / 2 |
| stable, $h$ − 40 m to $h$ | off | 0–7 | 159 / 140–143 | 140–143 | 0.915 ± 0.026 (0.886–0.965) | 1.0068 ± 0.0062 (0.9982–1.0150) | ±0.011 | 3 / 3 / 5 |
| | on | 0–7 | 159 / 140–144 | 140–144 | 0.936 ± 0.029 (0.901–0.993) | 1.0017 ± 0.0063 (0.9924–1.0098) | ±0.011 | 0 / 0 / 0 |
| stable, $h$ to $h$ + 40 m | off | 0–7 | 104–109 / 64–69 | 64–69 | 0.924 ± 0.080 (0.750–1.000) | 1.0005 ± 0.0068 (0.9915–1.0103) | ±0.009 | 1 / 2 / 2 |
| | on | 0–7 | 105–108 / 66–69 | 66–69 | 0.947 ± 0.044 (0.882–1.000) | 0.9999 ± 0.0061 (0.9927–1.0096) | ±0.009 | 1 / 2 / 2 |
| **all five** | off | | | | | | | **16 / 16 / 23** of 40 |
| | on | | | | | | | **1 / 7 / 7** of 40 |

Agreement and verdict by seed (0–7; "f" a fail, "·" a pass; seed 0 is the slow test's):

| Case | Option | Agreement, seeds 0–7 | Verdicts |
| --- | --- | --- | --- |
| convective, 0–150 m | off | 0.896 0.889 0.896 0.895 0.875 0.924 0.896 0.882 | f f f f f · f f |
| | on | 0.903 0.832 0.930 0.902 0.868 0.924 0.910 0.917 | · f · · f · · · |
| convective, $h$ to $h$ + 150 m | off | 0.894 0.944 0.951 0.987 0.956 0.932 0.969 0.963 | f · · · · · · · |
| | on | 0.906 0.944 0.951 0.937 0.837 0.963 0.975 0.919 | · · · · f · · · |
| stable, 0–40 m | off | 0.916 0.917 0.860 0.925 0.861 0.926 0.849 0.924 | f f f f f f f f |
| | on | 0.953 0.925 0.880 0.935 0.826 0.944 0.906 0.943 | · · f · f · · · |
| stable, $h$ − 40 m to $h$ | off | 0.922 0.965 0.921 0.929 0.894 0.886 0.915 0.888 | · · f · f f f f |
| | on | 0.937 0.993 0.943 0.901 0.951 0.929 0.924 0.908 | · · · · · · · · |
| stable, $h$ to $h$ + 40 m | off | 0.985 0.884 0.922 0.923 1.000 0.969 0.750 0.955 | · f · · · · f · |
| | on | 0.971 0.897 0.913 0.955 1.000 0.970 0.882 0.985 | · f · · · · f · |

- **The near-surface sum error is the systematic failure at current physics,
  and the half kick removes it.** Off, the sum misses its range in
  16 of 40 runs: the convective surface sum is +0.7% high, the stable
  surface sum 1.2% low and the stable just below $h$ sum +0.7% high, every seed
  on the same side (means over seeds in the table; the per-run 95% range is
  ±0.6–1.1%). On, it misses in 1 of 40 (stable above $h$, seed 6, 1.0096
  against +0.009, the seed whose forward run fails it off too). Paired by seed
  (same random numbers), the change in the sum ratio is −0.0071 ± 0.0001 at the
  convective surface, +0.0114 ± 0.0003 at the stable surface, −0.0051 ± 0.0003
  just below the stable $h$, and −0.0016 ± 0.0005 and −0.0006 ± 0.0004 for the
  two receptors above $h$ (mean ± s.e. of 8 pairs; `tables_paired.md`), as the
  sub-step's first-order error predicts in sign and size (the prediction was written
  before the runs, `dev/agent/progress/A6TABLE.md`: −0.005 to −0.010, +0.008 to
  +0.012, −0.003 to −0.007, and under 0.005 for the two above $h$ receptors).
  At half the outer step (30 s, 16 sub-steps of the same 1.875 s) the surface
  sums are unchanged (convective 1.0069, stable 0.9894, 3 seeds), so this error
  is set by the sub-step, not the outer step.
- **The agreement fraction does not improve where the prediction said it
  would.** Paired by seed, it changes by +0.004 ± 0.010 at the convective
  surface, +0.017 ± 0.009 at the stable surface, +0.021 ± 0.009 just below the
  stable $h$, and −0.021 ± 0.017 and +0.023 ± 0.017 above $h$ (8 pairs): a gain of
  about 0.02 in the two stable boundary-layer cases (2.3 s.e. below $h$, 1.8 at
  the surface) and none at the convective surface, where the prediction
  expected one; every change is under 2.5 s.e. The cells that fail are mostly
  not the ones the sum error moves (below).
- **The agreement fraction scatters by 0.02–0.05 from seed to seed** (sd
  0.014–0.080 per case). A difference of 0.01 is 1.1–1.6 cells of 64–161; one
  run's fraction has a standard deviation of about 0.03, the difference of two
  independent runs about 0.045, and a mean over $n$ seeds about $0.03/\sqrt{n}$.
  So the gate's 0.894 off and 0.906 on at seed 0 is noise: off it fails at
  1 of 8 seeds, on at 1 of 8 (seed 4, 0.837).

**How often a correct model fails the criterion as coded.** Derived, if the
cells were independent and each fell outside its 95% range with probability
0.05: the cell rule (at least 90% inside) fails with probability 0.003 at 160
cells, 0.006 at 144, 0.02 at 107 and 0.05 at 68 (binomial), and with the sum's
5% each run fails 5–10% of the time; the moving $h$ docstring's 10–14% is for
its 33–49 cells and does not carry over to these counts. The cells are not
independent (the cells of one source row share its 10,000 forward particles,
the backward cells share trajectories), so the rate was measured with an
exact null through the same selection, bootstrap and verdict
(`run_cases.py --null fwd bwd`, seeds 0–3 of every case): the same direction
against itself, a second forward map with its own seeds, or a second backward
map. Measured (`outputs/agents/A6TABLE/null/`, `tables_null.md`):

| Case | Null forward, mean ± sd (range) | Null backward, mean ± sd (range) | Production off, mean ± s.e. | Production on, mean ± s.e. | On minus null (nominal Welch $p$) |
| --- | --- | --- | --- | --- | --- |
| convective, 0–150 m | 0.951 ± 0.017 (0.931–0.972) | 0.946 ± 0.045 (0.882–0.986) | 0.894 ± 0.005 | 0.898 ± 0.012 | −0.050 (0.007) |
| convective, $h$ to $h$ + 150 m | 0.957 ± 0.033 (0.914–0.994) | 0.933 ± 0.032 (0.906–0.969) | 0.950 ± 0.010 | 0.929 ± 0.015 | −0.016 (0.42) |
| stable, 0–40 m | 0.958 ± 0.009 (0.953–0.972) | 0.928 ± 0.012 (0.916–0.944) | 0.897 ± 0.012 | 0.914 ± 0.015 | −0.029 (0.11) |
| stable, $h$ − 40 m to $h$ | 0.926 ± 0.017 (0.908–0.943) | 0.927 ± 0.051 (0.864–0.986) | 0.915 ± 0.009 | 0.936 ± 0.010 | +0.009 (0.57) |
| stable, $h$ to $h$ + 40 m | 0.963 ± 0.018 (0.941–0.985) | 0.933 ± 0.019 (0.912–0.953) | 0.924 ± 0.028 | 0.947 ± 0.015 | −0.001 (0.95) |

The nulls ran with the option off (main 4f1cfc9); their noise structure does
not depend on the option to first order (argued). Under an exact null the mean
agreement is 0.93–0.96; 2 of 40 runs fail the cell rule (both
backward-against-backward, 0.882 and 0.864) and 1 of 20 backward nulls fails the
sum rule (convective surface, seed 0; the backward null's sum range is narrow,
±0.0003, because the backward sums are nearly conserved, but the review's
double bootstrap puts that test's chance failure rate at 5.5–6%, so 1 of 20 is
chance-sized, not an artefact). That is a chance rate of about 5% per run by
the cell rule (2 of 40; 95% interval 0.6–17%). With the half kick 7 of 40 runs
fail the cell rule. Against 2 of 40 that is not resolved by the counts alone
(Fisher $p$ = 0.15; off, 16 of 40 is, $p$ = 0.0003). By case, against the null
forward and backward pooled (8 runs each side; `run_cases.py --versus-null`,
`tables_versus_null_{off,on}.md`): the two receptors above $h$ and the one just
below a stable $h$ agree as often as the exact null, so their failures are
chance (the gate's at seed 0 among them). The convective surface receptor
agrees 0.05 less than the null, off and on (nominal Welch $p$ = 0.001 and
0.007), and the stable surface receptor 0.046 and 0.029 less ($p$ = 0.007 and
0.11). These $p$ are nominal: against the backward null alone they are 0.10 and
0.12 (convective) and 0.05 and 0.42 (stable), against the forward null alone
0.002, 0.004, 0.001 and 0.023, and Holm-adjusted over the 10 comparisons
(5 cases, off and on) the convective surface stays at 0.013 off and becomes
about 0.06 on, the stable surface about 0.06 off. The review's double
bootstrap (its `dboot_*.json`; one seed per case, the run's own particles taken
as the truth) gives the agreement a perfect reciprocal model scores in this
test's design: 0.944 (convective surface) and 0.943 (stable surface), within
0.000–0.008 of the two null designs. Against it, with the option on, the
convective surface receptor is 0.046 below (t = 3.9 over 8 seeds) and the stable
one 0.029 below (t = 2.0). So "6 of 27 is about the chance rate" (the review of
#105's reading, from the moving $h$ docstring's 10–14%) holds for the above $h$
and below $h$ cases; for the convective surface receptor it does not, and for
the stable one the agreement alone does not resolve it, but its column pattern
(below) is systematic.

**What the remaining cell failures have in common.** Pooled over seeds, the
outside cells of the two surface receptors are not scattered: they lie
mostly above their range near the receptor and below it far upwind, and
backward over forward summed by along-wind column k (k columns of 3 km
upwind) has the same shape off and on, while both exact nulls are flat within
about 0.5% (`run_cases.py --by-column`; ± is the seed-to-seed standard error):

| Receptor | Run | k = 0 | 1 | 2 | 6 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| convective, 0–150 m | off, 60 s (6 seeds) | 1.021 ± 0.004 | 1.016 ± 0.003 | 1.014 ± 0.004 | 1.006 ± 0.003 | 0.999 ± 0.006 | 0.991 ± 0.004 | 0.986 ± 0.006 | 0.970 ± 0.011 |
| | on, 60 s (5 seeds) | 1.017 ± 0.004 | 1.012 ± 0.003 | 1.006 ± 0.005 | 0.996 ± 0.004 | 0.993 ± 0.008 | 0.983 ± 0.005 | 0.975 ± 0.007 | 0.955 ± 0.013 |
| | off, 30 s (3 seeds) | 1.018 ± 0.003 | 1.014 ± 0.006 | 1.010 ± 0.008 | 1.005 ± 0.004 | 0.996 ± 0.007 | 0.996 ± 0.004 | 0.994 ± 0.010 | 0.979 ± 0.005 |
| | null forward / backward | 0.997 / 1.003 | 0.997 / 1.000 | 1.003 / 1.001 | 0.999 / 0.998 | 1.009 / 1.000 | 1.004 / 1.006 | 0.996 / 1.008 | 0.998 / 1.003 |
| stable, 0–40 m | off, 60 s (6 seeds) | 1.004 ± 0.002 | 1.000 ± 0.002 | 0.996 ± 0.004 | 0.986 ± 0.004 | 0.967 ± 0.006 | 0.948 ± 0.009 | 0.922 ± 0.006 | 0.871 ± 0.012 |
| | on, 60 s (5 seeds) | 1.009 ± 0.003 | 1.004 ± 0.003 | 1.003 ± 0.004 | 0.998 ± 0.005 | 0.982 ± 0.006 | 0.966 ± 0.006 | 0.951 ± 0.006 | 0.901 ± 0.015 |
| | off, 30 s (3 seeds) | 1.003 ± 0.004 | 1.001 ± 0.002 | 0.997 ± 0.005 | 0.983 ± 0.002 | 0.973 ± 0.007 | 0.961 ± 0.019 | 0.941 ± 0.011 | 0.903 ± 0.011 |
| | null forward / backward | 1.000 / 1.002 | 0.994 / 1.000 | 0.993 / 1.000 | 0.998 / 0.999 | 0.987 / 1.004 | 0.997 / 1.006 | 1.015 / 1.003 | 1.053 / 1.024 |

The cell criterion fails when that shape pushes enough cells out; the sum
over the tested cells hides it, because the near and far parts cancel.
(The "6 seeds" off rows pool `null/` seeds 0–3 and `main/` seeds 6–7, the
production runs of two directories, through `--by-column` on one directory of
links to them.)

**Cause: the outer step's operator splitting is not the time reverse of itself
between the two directions** (the review of this PR found it; measured there and
checked here). Each outer step advects with the wind at the particle's height
*before* the turbulence step, then moves it vertically, in both directions: in
the test's `run_particles` and in production, on the dynamic path
(`main._advect_active_particles`, then `HannaScheme.step`) and on the static path
(`HannaScheme._step_core`, RK2 advection first) (read). For a backward path with
heights $z_0'$ (receptor) to $z_n'$ (source) the displacement after $n$ steps is
$-\Delta t \sum_{j=0}^{n-1} u(z_j')$; the forward run of the mirrored path also
advects first, so its displacement is $\Delta t \sum_{j=1}^{n} u(z_j')$. The two
differ by $\Delta t [u(z_S) - u(z_R)]$ (derived): zero for sources at the
receptor's height, largest for elevated sources (up to 2.7 m/s × 60 s ≈ 160 m,
5% of a 3 km column, for a surface receptor and the top boundary-layer rows),
and not growing with time. A forward plume displaced downwind gives backward
over forward above 1 where the column profile rises (near the receptor) and
below 1 on its decaying tail (far upwind), the observed shape (argued). The
test's pathwise identity is checked with no wind, so it does not cover this.

The review's test (its `dump_and_va.py`, `va_compare.out`; measured there,
recomputed here from its `va_compare.json`): the test's forward maps rerun with
each forward outer step reversed (turbulence step, then advection at the new
height, "VA"), which makes the forward chain the exact reverse of the backward
one; the same seeds, the same backward map and tested cells (the rerun in the
test's order equals this task's forward map bit for bit), and scored against
this task's 95% noise ranges (approximate, since those were bootstrapped with
the test-order particles). Forward maps only; the option on at 5 seeds per
case, off at 2:

| Receptor | Option (seeds) | Agreement, test order → VA (paired change) | b/f k = 0–1, k = 10–12 → VA | Sum ratio |
| --- | --- | --- | --- | --- |
| convective, 0–150 m | on (0, 1, 4, 6, 7) | 0.886 → 0.935 (+0.049 ± 0.006, 5 of 5 up) | +1.4%, −2.2% → +0.3%, −0.1% | unchanged (< 3 × 10⁻⁵) |
| | off (0, 1) | 0.892 → 0.927 (+0.035, both up) | +2.3%, −1.9% → +1.2%, +0.2% | unchanged |
| stable, 0–40 m | on (1, 2, 4, 6, 7) | 0.896 → 0.928 (+0.032 ± 0.008, 5 of 5 up) | +0.5%, −4.1% → +0.1%, −0.8% | unchanged |
| | off (0, 1) | 0.916 → 0.926 (+0.009, both up) | +0.1%, −6.0% → −0.4%, −2.8% | unchanged |

This task's own check (`run_cases.py --forward-order va`, measured,
`outputs/agents/A6TABLE/va_{halfkick,main}/`, `tables_va.md`, `va_paired.out`)
runs the whole procedure with the forward order reversed, including its own
forward selection and bootstrap ranges (the backward maps equal the
test-order runs' bit for bit). With the option on, paired by seed with the
test-order runs: convective surface (seeds 0, 1, 4, 6, 7) 0.886 → 0.935 ±
0.012, +0.049 ± 0.005, 5 of 5 up (one verdict goes from fail to pass, one
stays a fail); stable surface (seeds 1, 2, 4, 6, 7) 0.896 → 0.924 ± 0.019,
+0.028 ± 0.009, 5 of 5 up (two stay fails, 0.898 and 0.861); sums change by at
most 1.2 × 10⁻⁴. Option off, seed 0: convective 0.896 → 0.944 (still a sum
fail, 1.009), stable 0.916 → 0.925 (sum fail, 0.989). By row group (option on)
the convective near excess in rows 7–12 falls from +11.2% to +2.1% ± 2.1% and
the stable far deficit in rows 0–2 falls only from −4.7% to −3.2% ± 0.8%. These
agree with the review's rescoring.

With the order mirrored and the option on, the convective column pattern is
flat within noise and the surface agreement reaches the perfect-model level
within its seed error (0.935 ± 0.011 against 0.944; stable 0.928 ± 0.020
against 0.943; this task's runs 0.935 ± 0.012 and 0.924 ± 0.019). So this
splitting asymmetry is the main measured cause of the surface receptors'
excess cell failures with the option on, not the turbulence scheme; the sums do not change (the shift moves material between
columns), so the sub-step finding for the sums stands.

This task's 30 s test agrees once split by row (`run_cases.py --by-column`, its
row groups; measured, seeds 0–2 at 30 s against the 6 seeds at 60 s). The
pre-stated prediction ("the k = 0–1 excess and the far deficit roughly halve")
was read from columns pooled over rows, which the low rows dominate, and the
shift is zero for them: convective rows 0–2 near +0.8% ± 0.3% at 60 s and +1.0%
± 0.2% at 30 s. In the elevated rows 7–12, where the shift acts, the near excess
goes from +11.6% ± 2.3% to +7.3% ± 0.9% and the far deficit from −3.1% ± 0.4% to
−1.9% ± 0.7%, a fall of about 40%. The agreement also rises at 30 s, by seed
number (the paths are not common): convective surface +0.023 ± 0.006 and stable
surface +0.019 ± 0.006 (all 3 seeds up), the receptors above $h$ unchanged
(−0.002 ± 0.006, +0.000 ± 0.009). The earlier reading here, that the pattern is
"not mainly an outer-step error", was wrong.

What remains unexplained: a far-upwind deficit of about −3% in the stable
surface receptor's low rows (rows 0–2 at k = 10–12: −3.2% with VA, −4.7% in the
test's order, option on; it does not shrink at 30 s, −5.1% ± 1.0% and −5.7% ±
1.0% off), and, with the option off, the convective near excess of about +1% in
rows 0–2, which the half kick removes. The receptor just below a stable $h$
shows a small contrast of the opposite sign (near minus far, −0.008 ± 0.003 off,
6 of 6 seeds negative), but the forward null shows the same (−0.008 ± 0.006), so
it is not resolved from chance. Not tested: the reversed order in the backward
direction, the reversed order at 30 s, and receptors other than the two at the
surface. Which order the model should use, or whether a symmetric (Strang)
split is wanted, is an open physics question for the human; nothing here is a
model change (the production run's own along-wind error is about half the
measured difference, at most about 80 m here, small against 0.25° cells;
argued).

**The companions** (planted faults; seeds 0–2 off and on, this task):

| Companion (receptor) | Option | Seeds | Selected bwd / fwd | Tested | Agree | Sum ratio | Verdicts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no backward sign flip (convective, 0–150 m) | off | 0–2 | 152–155 / 144 | 144 | 0.042–0.049 | 0.983–0.988 | fail × 3 |
| | on | 0–2, 4 | 152–154 / 143–145 | 143–145 | 0.028–0.056 | 0.976–0.983 | fail × 4 |
| no interface rule (convective, $h$ to $h$ + 150 m) | off | 0–2 | 170–172 / 185–186 | 170–172 | 0.180–0.188 | 0.245–0.246 | fail × 3 |
| | on | 0–2 | 170–171 / 185–186 | 170–171 | 0.181–0.188 | 0.245–0.246 | fail × 3 |
| stencil straddling $h$ (convective, $h$ to $h$ + 150 m) | off | 0–2 | 180–181 / 32 | 32 | 1.000, 0.969, 0.875 | 0.992, 1.008, 0.991 | insufficient, insufficient, fail |
| | on | 0–2 | 32 / 160–163 | 32 | 1.000, 1.000, 0.969 | 1.000, 1.004, 0.996 | pass × 3 |

- The sign-flip and interface faults are detected in every run, with and without
  the option (agreement 0.03–0.05 and 0.18–0.19).
- **The straddling-stencil companion detects nothing as coded, with or without
  the option, but not because its fault is shared.** It is applied to both
  directions (`reciprocity` uses the backward variant for the forward runs too,
  except for the sign flip). In this steady column that keeps the sign
  construction (backward is the mirrored mutant), but reciprocity also needs the
  shared scheme to keep $\rho$ well mixed, and this one does not: the drift
  stencil straddling $h$ makes $h$ a one-way valve. Off, backward particles from
  the receptor reach the boundary-layer rows 0–9, but forward particles from
  them almost never reach the receptor (backward over forward 600–1,600 in every
  boundary-layer row, seed 0); with the half kick the valve turns the other way
  (backward footprint zero in rows 0–9). On every cell that either selection run
  keeps, 0.18 (off) and 0.20 (on) of the cells agree, with sums 1.12 and 0.86
  (measured, the seed-0 `teeth_straddling_stencil_*` maps). The joint
  ≥ 50-particle selection keeps only rows 10–11 (32 cells, which agree), so the
  evidence is removed before scoring. Off, the forward rule removes it, the
  coverage cap sees 11.5% of the backward sensitivity excluded, and the verdict
  is "insufficient" (seed 2 is a "fail" on 32 cells by chance); on, the
  *backward* rule removes it, which the cap does not measure (it counts only
  backward sensitivity lost to the forward rule), and the verdict is "pass" at
  0.97–1.00. The interface companion is shared too and is detected. So the
  fault is gross, the procedure cannot see it, and the coverage verdict has a
  gap: it does not measure forward sensitivity lost to the backward rule. The
  slow test of this companion fails off and on, for these reasons. Not changed
  here (the coverage rule and the companion are gates): for the human.

**What moved `convective_above_h` from 0.938 to 0.894.** No change is
resolved, to about ±0.03 in mean agreement (main minus dfc4dae at 16
sub-steps, paired by seed 0–5: −0.006 ± 0.013). The 26 Nov value reproduces exactly at dfc4dae, 16 sub-steps, seed 0
(0.9375, sum 0.99772, 179 / 160 cells). At 16 sub-steps 50c97d7 gives 0.925
(sum 0.9964), identical to main 4f1cfc9; at 32 both give 0.8938. Over seeds
0–5 (this task's runs at 16; the review's at 32):

| Code, sub-steps | Seeds | Agree mean ± sd (range) | Sum ratio mean ± sd | Fails |
| --- | --- | --- | --- | --- |
| dfc4dae (26 Nov), 16 | 0–5 | 0.958 ± 0.024 (0.933–1.000) | 1.0004 ± 0.0021 | 0 / 6 |
| main 4f1cfc9, 16 | 0–5 | 0.951 ± 0.030 (0.906–0.982) | 0.9996 ± 0.0047 | 0 / 6 |
| main 4f1cfc9, 32 | 0–7 | 0.950 ± 0.028 (0.894–0.987) | 0.9998 ± 0.0037 | 1 / 8 |

The three means differ by less than about one standard error of a difference
(0.016), and the sums agree to 0.001. The step from 0.938 to 0.894 at seed 0 is
one seed's scatter (one standard deviation of the difference of two runs is
about 0.045): the change from 16 to 32 sub-steps redrew every random path, and
so did the code changes since 26 Nov (seed 0 at 16 sub-steps moved from 0.9375
to 0.925). A physics change smaller than about 0.03 is not excluded. No
intermediate commit was bisected: there is no resolved shift to locate.

**The boundary-layer height read at the end of a step going forward and at its
start going backward** (the 19 Dec asymmetry, of order
$U \Delta t \partial h / \partial x$): it is zero in every case here. Advection
moves a particle before the turbulence step reads $h$ at its new position, the
step's later physical end going forward and its earlier end going backward; but
in the steady column and in the moving $h$ column $h$ is the same at every
horizontal position (both are horizontally uniform) and both directions read it
at the same time weight (the step's midpoint), so the two readings are equal
(derived, from `reciprocity_met` and `moving_h_windows`). Only a case with $h$
varying along the wind (the hx case) exercises it.

**The 26 Nov table, kept as a dated note.** Made at the A6 branch dfc4dae (its
backward steps bit-identical to main d19755d), 16 sub-steps (the default then),
seed 0, before decisions 0030, 0032, 0035, 0036, 0037 and the move to 32
sub-steps (`outputs/agents/A6/revise/main/`): convective 0–150 m 0.882 / sum
1.0162, fail; convective $h$ to $h$ + 150 m 0.938 / 0.9977, pass; stable 0–40 m
0.769 / 0.9778, fail; stable $h$ − 40 m to $h$ 0.852 / 1.0113, fail; stable $h$ to
$h$ + 40 m 0.922 / 1.0038, pass but blind to the boundary layer; companions
0.042, 0.175 (sum 0.242) and 0.844 on 32 cells, all fail. With PR #75 (decision
0030) in a scratch merge, stable just below $h$ became 0.894 / 1.0131 and the
other cases changed only in the fifth digit (`outputs/agents/A6/revise/pr75/`).
Agreement over the cells the backward selection alone keeps (the procedure
before the forward rule), main → PR #75: 0.876 → 0.876, 0.927 → 0.927, 0.776
→ 0.776, 0.861 → 0.899 and 0.673 → 0.897, in the order above. Near the stable
top the fix moved the cells the defect touched towards agreement: for the
receptor above $h$ the boundary-layer rows 7–8 went from backward/forward 1.31
and 1.69 to 1.03 and 1.43, and for the receptor below $h$ the row above $h$
from 0.86 to 0.95; 9 of the 15 failing cells of the receptor below $h$ were in
row 5 (200–240 m; backward/forward 1.10 at both), cause not identified
(measured then, the two `pr75/stable_*_h.npz`; the full tables are in this
file at 4f1cfc9). Single seeds at another sub-step count: the tables above
replace their verdicts.

What the failures were on 26 Nov (16 sub-steps, seed 0; the mechanisms stand,
the numbers are those of that table, and the tables above supersede the
verdicts):

- **Near the ground: the scheme's near-surface well-mixed error.** The
  backward footprint summed over the tested cells is the total residence
  time, which is conserved; the forward sum is the scheme's occupancy of the
  receptor relative to its well-mixed share. A column started well mixed
  holds 0.981 of its share in the lowest 150 m (convective, 16 sub-steps,
  `outputs/agents/A6/explore/wm_dir_convective.json`, measured), and the
  convective surface sum is 1.016–1.018 over three seeds (1.008 at
  64 sub-steps, one seed; measured, `outputs/agents/A6/explore/`, before
  the forward selection rule). We read this (argued) as the first-order
  sub-step error of
  [decision 0027](../dev/decisions/0027-fixed-substep-count.md); the
  occupancy at 32 and 64 sub-steps (0.989, 0.988, one seed each) does not
  resolve its convergence beyond 32.
- **Near a stable boundary-layer top: the drift defect at the $\sigma_w$
  floor.** In this stable column $\sigma_w = 1.3u_*(1 - z/h)$ reaches its
  floor (10⁻³ m s⁻¹) 1.23 m below $h$ (derived), and the production ±1 m
  drift stencil puts a drift inside that floor layer, where the floored
  profile has none, and over-states it 5.5 times at its edge (measured,
  `outputs/agents/A6/review/drift_profile.log`). This is the defect that
  decision 0030 (PR #75, since merged) addresses: a defect of the
  production drift, not a tall-tower question. At row level (cells
  summed along the wind, 40,000 particles per row) the scheme's transfer
  across $h$ is asymmetric: between each of the boundary-layer rows 6–8 and
  the row above $h$, the downward residence exceeds the upward one by a factor
  1.38–1.75 (±0.11–0.18) forward at 16 sub-steps, and 1.47–1.65 backward,
  which is the same process; at 256 sub-steps the factor is 1.15–1.25
  (±0.12–0.17). With PR #75 merged it is 0.99–1.21 forward and 1.00–1.25
  backward at 16 sub-steps (measured; main from
  `outputs/agents/A6/review/rowmat/`, PR #75 from
  `outputs/agents/A6/revise/pr75/rowmat/`; summary in
  `outputs/agents/A6/revise/logs/pr75_rowmat_summary.log`). The density
  changes by under 4% across these rows (derived), and PR #75 expects about
  1.15 at 16 sub-steps from decision 0027's sub-step error in its own column.
  - With both selection rules the stable above-$h$ case passes at main, but
    only because the forward rule removes every boundary-layer cell: rows
    0–6 get too few of the 10,000 forward particles per source row, so only
    rows 7–12 are tested. Of the 5 cells left in rows 7–8, 1 agrees, and
    their backward/forward ratios summed by row are 1.31 and 1.69 (measured,
    `outputs/agents/A6/revise/main/stable_above_h.npz`). At these counts the
    cell test cannot see the defect for this receptor; the row matrices above,
    and PR #75's transfer-symmetry gate, can.
  - The earlier statement that the backward footprint in the boundary-layer
    cells is "1.5–3 times" the forward concentration is not resolved by
    particle noise in rows 0–4: those cells receive a few to a few tens of
    forward particles each, and two independent forward runs differ by up to
    a factor 2.8 there (measured, `outputs/agents/A6/review/null_stable_above_h.json`).
  - At main the stable just-below-$h$ case fails mainly in rows 5 and 10
    (4 of 13 and 9 of 15 tested cells agree; measured,
    `main/stable_below_h.npz`); PR #75 fixes row 10 but not row 5 (above).
- **The forward rule blinds the test where forward transfer is suppressed.**
  A cell is dropped when too few forward particles reach the receptor from
  it, which is exactly what a suppressed upward transfer does. The stable
  above-$h$ case above is one example. The straddling-stencil companion is
  another: the forward rule keeps only rows 10–11 (32 cells), so it fails
  with 0.844 of the cells agreeing; on the 182 backward-selected cells 0.148
  agree (measured, `teeth_straddling_stencil_convective_above_h.npz`;
  0.148 and sum 1.126 before the forward rule, `outputs/agents/A6/cases/`).
  Restoring coverage needs more forward particles from the boundary-layer
  rows; that is a follow-up, not done here. At 32 sub-steps the fault is a
  one-way valve at $h$ and the companion detects nothing as coded, with or
  without the half kick (above, task A6TABLE).
- **The 90% criterion is tight for this procedure.** Comparing two
  independent runs of the *same* direction (an exact null) through the same
  backward selection and bootstrap gave 92.2% and 95.0% (forward) and 92.7% and
  96.6% (backward) of the cells inside their ranges (convective, receptor above
  $h$, two repeats, `outputs/agents/A6/explore/nullcal_conv10.json`): the
  cells of a row share their forward particles, so the fraction varies by
  several points between repeats, and the bootstrap may under-cover a little.
  A correct model therefore fails the 90% criterion now and then at these
  counts. Remeasured at 32 sub-steps on every case with both selection runs
  (task A6TABLE, above): 0.93–0.96 on average, 2 of 40 null runs failing.

#### Row-level reciprocity across a stable $h$

The cell-level stable above-$h$ case is blind to the boundary-layer rows
(above). Summed along the wind, a source row has thousands of particles, so
`row_transfer` (`tests/test_reciprocity.py`) compares, for the receptor row
$h$ … $h$ + 40 m, the backward footprint of each boundary-layer row
$S$ = $h$ − 160 … $h$ with the forward concentration from it,
$b(S)\,\Delta z_R / (f(S \to R)\,\Delta z_S)$ (1 for exact reciprocity),
pooled over the four rows; both directions count $\Delta t/\rho$ for 2 h
through the production step, 20,000 particles backward and per forward row.
In a steady column this is decision 0030's downward/upward transfer ratio,
here with the forward mode for the upward leg.

Measured (`scripts/validation/reciprocity/run_moving_h.py --rows`; outputs
`outputs/agents/A6/v2/rows/*.jsonl`, `rows.calib.log`, `rows.n64.log`):

| Column | Drift gradient | Sub-steps | Seeds | Pooled ratio | Rows 6 / 7 / 8 / 9 (mean over seeds) |
| --- | --- | --- | --- | --- | --- |
| thin floor ($h$ 400 m, $u_*$ 0.45, $H$ −60 W m⁻², floor layer 0.68 m) | production (0030) | 16 | 10 | 1.130 (1.068–1.199), seed sd 0.038 | 1.29 / 1.36 / 1.33 / 1.05 (s.e. 0.04–0.05, 0.01) |
| | production | 64 | 2 | 0.956, 0.979 | 0.98–1.14 / 1.03–1.10 / 0.88–1.01 / 0.90–0.99 |
| | before 0030 (`_fd_drift_gradient_only`) | 16 | 3 | 3.04, 3.78, 3.39 | 8.9 / 7.6 / 5.0 / 2.4 |
| reciprocity column ($h$ 400 m, $u_*$ 0.25, $H$ −20 W m⁻², floor layer 1.23 m) | production | 16 | 5 | 1.021 (0.968–1.063), seed sd 0.035 | 1.11 / 1.26 / 1.07 / 0.99 |
| | production | 64 | 2 | 0.929, 0.931 (s.e. 0.043 each) | 0.76–1.08 / 0.93–1.08 / 0.79–0.97 / 0.90–0.96 |
| | before 0030 | 16 | 5 | 1.229 (1.180–1.269), seed sd 0.033 | 1.64 / 1.76 / 1.41 / 1.15 |

- **The check sees the boundary-layer rows and the pre-0030 defect.** In the
  thin-floor column the old drift gradient gives 3.0–3.8, 50–70 seed sd
  above the production mean; in the reciprocity's own column it gives
  1.18–1.27 against 0.97–1.06, a smaller defect (that column's floor layer
  is thicker than the ±1 m stencil) but separated in every seed.
- **A diagnostic, not a gate.** It measures the same quantity, in the same
  thin-floor column, as decision 0030's default-suite gate
  (`test_sigma_floor_gradient.py::test_exchange_across_a_stable_top_is_symmetric`,
  backward only, 1.149 ± 0.042 at 40,000 per row), and agrees with it; its
  forward-mode leg adds nothing a band could gate on that the existing gate
  does not. A band calibrated as mean ± 4 sd of the code it gates is circular,
  and in the reciprocity column the pre-0030 values (1.18–1.27) would lie
  inside such a band (0.98–1.28). So there is no asserting test; the
  function stays for the per-row breakdown below
  (`run_moving_h.py --rows`, about 1 minute per run on 4 threads).
- **The pooled ratio hides a resolved asymmetry of the deeper rows at 16
  sub-steps.** It is dominated by row 9, the row touching $h$ (1.05); rows
  6–8, 40–160 m below $h$, give 1.29–1.36 in the thin-floor column (10 seeds,
  s.e. ≤ 0.05) and 1.07–1.26 in the reciprocity column. At 64 sub-steps they
  fall to 0.88–1.14 (thin floor, 2 seeds, s.e. about 0.1 each), so we read it
  (argued) as decision 0027's first-order sub-step error, larger for the
  exchange that has to pass through the 0.68 m floor layer. It is the
  row-level counterpart of the cell disagreements in the stable cases above.
  At 64 sub-steps the pooled ratio is 0.93–0.98 in both columns (4 runs, s.e.
  0.04–0.05 each): consistent with 1 seed by seed, though all four lie below
  it; two seeds per column do not resolve whether a few-percent residual
  remains.

### Forward–backward reciprocity with a moving $h$ — `test_reciprocity_moving_h.py`

The steady cases above cannot test the backward formulation itself: in a
steady column backward is the mirrored forward process. Here the meteorology
varies in time, so the backward run from $t_r$ meets it in reverse order and
is no longer the mirror of the forward run from $t_s$ (bit for bit, the two
part within 20 steps; with the met held steady they agree exactly,
`test_backward_is_not_the_mirror_of_forward_when_h_moves`, default suite).
What reciprocity requires then is derived in
[physics.md §4](physics.md#4-running-backward-in-time): it relates one source
time to one receptor time,
$V_R\,\mathrm{E}_b[\mathbf{1}\{X(t_s) \in S\}/\rho] = V_S\,\mathrm{E}_f[\mathbf{1}\{X(t_r) \in R\}/\rho]$,
so the maps are snapshots at the other end time, not residence times.

**Set-up** (`MORNING` in the test). A horizontally uniform column, three
hourly windows read as the runtime reads them (linear in time within an
hour): $h$ = 450, 650, 1050, 1350 m at the hours, $u_*$ 0.2 → 0.4 m s⁻¹,
heat flux 40 → 220 W m⁻², a westerly wind of 2–4 m s⁻¹ at the ground and
4–7 m s⁻¹ at $h$, and a sheared layer at 1,400–1,700 m (above every $h$)
whose shear moves the free-troposphere closure from its floor
($\sigma_w$ = 0.045 m s⁻¹) in the first hour to about 1 m s⁻¹ in the next two.
At 50 m $\sigma_w$ rises from 0.35 to 0.90 m s⁻¹ over the three hours, and
at a height that $h$ passes it jumps from 0.045 to 0.6–1.0 m s⁻¹ (measured,
`eulerian_sigmas`).
Temperature and pressure are held fixed (θ mixed to 300 m, $N$ = 0.01 s⁻¹
above), so $\rho$ is steady and the theorem applies without mean vertical
motion. The step between $t$ and $t + 60$ s uses the met at $t$ + 30 s in
both directions (the production backward convention,
`main._advection_alpha_wind_mean`); velocities start from the Eulerian
Gaussian at the start time and position. Cells are 100 m rows to 1,700 m and
6 km columns; 40,000 backward particles, 10,000 forward particles per source
row (17 rows), 3 h; the plan's procedure with both selection runs, 400
bootstrap resamples. Two receptor rows at $t_r$: 0–100 m (surface) and
700–800 m, which was in the free troposphere at $t_s$ and is in the
boundary layer at $t_r$ (entrained).

**Planted faults** (both on the entrained receptor): `no_carry`, the velocity
carry of decision 0028 removed in both directions; `met_time_reversed`, the
backward run reading the met in forward order.

Results (`scripts/validation/reciprocity/run_moving_h.py`; outputs in
`outputs/agents/A6/v3_n32/` (32 sub-steps and the planted faults at 32) and
`outputs/agents/A6/v3_same/` (16 and 64), all on main at 6d3e1f7; measured).
"Agree" is the fraction of tested cells inside their 95% range (34 cells
unless stated); "sum" is backward over forward summed
over them, with its 95% noise range; the verdict is `MovingResult.verdict`.
The forward rule excludes 2.0–4.0% of the backward sensitivity in every
production run and the steady surface control (4.6–5.5% in the steady
entrained control), so no run is insufficient. The 16 and 64 runs
were first made on the PR #84 branch, before decision 0035 (u′, v′ rescaled
by σ(z_new)/σ(z_old) each sub-step) and PR #82 (window caches) merged; the
planted faults at 16 and the steady entrained control are from those runs
(`outputs/agents/A6/v2/`). Rerun on 6d3e1f7 with the same seeds, the
surface and steady-control results are identical to five digits and the
entrained ones differ by at most 1.1 × 10⁻⁴ in the sum and 0.0013 in a row
ratio, with no verdict changed (measured), so 0035 barely touches this
horizontally uniform column.

| Run | Sub-steps | Seed | Agree | Sum (95% range) | Plan criteria |
| --- | --- | --- | --- | --- | --- |
| surface receptor | 16 | 0 | 0.912 | 1.026 (−0.017, +0.020) | fail (sum) |
| | 16 | 1 | 0.912 | 1.019 (−0.018, +0.017) | fail (sum) |
| | 16 | 2 | 0.882 | 1.011 (±0.018) | fail (cells) |
| | 32 | 0 | 0.941 | 1.034 (−0.020, +0.017) | fail (sum) |
| | 32 | 1 | 0.971 | 1.013 (−0.019, +0.018) | pass |
| | 32 | 2 | 0.853 | 1.014 (−0.016, +0.020) | fail (cells) |
| | 64 | 0 | 0.971 | 0.996 (±0.019) | pass |
| | 64 | 1 | 0.886 (35 cells) | 1.010 (±0.020) | fail (cells) |
| | 64 | 2 | 0.971 | 0.997 (±0.019) | pass |
| entrained receptor | 16 | 0 | 0.912 | 0.996 (±0.020) | pass |
| | 16 | 1 | 0.939 (33 cells) | 0.989 (−0.019, +0.018) | pass |
| | 16 | 2 | 0.882 | 0.987 (±0.018) | fail (cells) |
| | 32 | 0 | 0.971 | 0.967 (−0.018, +0.020) | fail (sum) |
| | 32 | 1 | 1.000 | 0.992 (±0.019) | pass |
| | 32 | 2 | 1.000 (33 cells) | 0.986 (±0.019) | pass |
| | 64 | 0 | 0.971 | 0.996 (±0.019) | pass |
| | 64 | 1 | 0.912 | 0.994 (±0.019) | pass |
| | 64 | 2 | 0.971 | 1.013 (±0.019) | pass |
| fault: no carry (entrained) | 16 | 0 | 0.382 | 0.982 (±0.019) | fail, as it must |
| fault: met time axis reversed (entrained) | 16 | 0 | 0.121 | 0.885 (±0.020) | fail, as it must |
| fault: no carry (entrained) | 32 | 0 | 0.400 (35 cells) | 0.972 (−0.018, +0.020) | fail, as it must |
| fault: met time axis reversed (entrained) | 32 | 0 | 0.121 (33 cells) | 0.866 (±0.018) | fail, as it must |
| control, met held steady: surface | 16 | 0 | 0.957 (47 cells) | 1.028 (±0.018) | fail (sum) |
| | 16 | 1 | 0.958 (48 cells) | 1.014 (−0.018, +0.019) | pass |
| | 16 | 2 | 0.939 (49 cells) | 1.009 (±0.019) | pass |
| | 32 | 0 | 0.900 (50 cells) | 1.016 (−0.020, +0.018) | pass |
| | 32 | 1 | 0.896 (48 cells) | 1.009 (±0.019) | fail (cells) |
| | 32 | 2 | 0.960 (50 cells) | 1.012 (−0.015, +0.018) | pass |
| | 64 | 0 | 0.940 (50 cells) | 1.004 (−0.019, +0.017) | pass |
| | 64 | 1 | 0.918 (49 cells) | 1.014 (−0.018, +0.021) | pass |
| | 64 | 2 | 1.000 (49 cells) | 0.994 (−0.018, +0.019) | pass |
| control, met held steady: entrained | 16 | 0 | 1.000 (42 cells) | 1.016 (−0.022, +0.019) | pass |

- **The backward formulation passes where the sub-step error is small.**
  At 64 sub-steps 5 of 6 runs pass the plan's criteria, with every sum
  within 1.3% of 1 and inside its range; the sixth misses the cell
  criterion by one cell (0.886, 4 of 35 outside). At 16 (the default until 30 Nov 2026) the
  entrained receptor passes in 2 of 3 seeds and the surface receptor in none.
  No row or cell pattern points at the time handling: the cells outside
  their range are scattered, mostly at the upwind and downwind edges of the
  tested columns.
- **32 sub-steps does not pass (task A6-32).** Counting the surface,
  entrained and steady-control surface runs over seeds 0–2 (9 runs per
  count), 5 fail at 16, 4 at 32 and 1 at 64 (measured). At 32 the surface
  receptor fails in 2 of 3 seeds (seed 0 on the sum, 1.034; seed 2 on the
  cells, 0.853), the entrained receptor in 1 of 3 (seed 0 on the sum, 0.967)
  and the steady control in 1 of 3 (cells, 0.896 of 48). These counts and
  failure modes are the evidence.
  **Chance rates, illustrative only.** If cells, the cell and sum checks,
  and runs were independent, each run would fail under an exact null with
  probability 13–14% at 33–49 cells and 8.6% at 50 (the 90% cell rule,
  binomial with each cell outside with probability 0.05, and the sum's 5%),
  about 1.1–1.2 of 9 runs, and at least the observed number would fail with
  probability 0.003 at 16 (5 of 9), 0.017 at 32 (4 of 9) and 0.72 at 64
  (1 of 9). None of those independences holds: cells share trajectories,
  the sum is taken over the same cells, and the two receptors share their
  forward runs. So these are not calibrated significance levels. A
  calibrated failure rate would need whole forward realisations resampled
  jointly across receptors, with the selection and verdicts recomputed, or
  many more independent seed blocks; three seeds give little leverage on a
  tail probability.
  Seed 0's two sum misses at 32 go in opposite directions and come from the
  forward runs the two receptors share: against the three-seed mean its
  forward sum over the tested cells is 1.3% low at the surface receptor and
  1.4% high at the entrained one, its backward sums within 0.3% (measured,
  `v3_n32/maps/*.npz`), so they look like one forward sampling fluctuation
  added to the surface excess (argued).
  **Convergence of the surface sum excess** (mean of 3 seeds, noise of a
  mean ±0.56% from the per-run bootstrap ranges): moving +1.9%, +2.0%,
  +0.1% at 16, 32, 64; steady control +1.7%, +1.3%, +0.4%. Pooled (6 runs
  per count, ±0.40%): +1.8%, +1.7%, +0.2%. A first-order law (excess ∝ 1/N)
  fitted to the pooled means predicts +2.0%, +1.0%, +0.5%, χ² = 3.4 on 2
  degrees of freedom (P = 0.18), with the 32 point 1.7σ above halving; a
  second-order law (∝ 1/N²) fits worse (χ² = 8.7, P = 0.013); a free exponent
  gives 0.76 ± 0.38 (derived, treating seeds as independent and the
  bootstrap range as the noise). So the data are consistent with first
  order but do not show the halving from 16 to 32: the 32 mean is as high as
  the 16 one, and three seeds per count cannot fix the order.
  **Within 1% of 64?** This compares the reciprocity diagnostic, not a
  prediction: the surface receptor's backward/forward sum ratio over each
  run's selected cells. Both the forward estimate and the selected cells
  move with the sub-step count, so a change in this ratio is not the change
  in a backward prediction. At 32 the ratio is 1.4 ± 0.6% above 64 pooled
  (moving alone 1.9 ± 0.8%, steady 0.9 ± 0.8%; derived). The estimate is
  above 1%, but 1% is within 1σ of it, so on this diagnostic these runs
  neither show 32 within 1% of 64 nor exclude it. The like-for-like
  comparison of a prediction, the same prescribed source, receptor and
  support at both counts, is the emission-pulse case below (PR #89): there
  the backward enhancement at 32 is −0.7% against 64. The two can
  legitimately differ in sign, since one is the change in a ratio of two
  estimates that both move with the step and the other the change in one
  backward estimate.
- **The 16-sub-step failures: the near-surface error is the leading
  explanation, not a proven one.** The surface sum is 1–3% high at 16
  sub-steps and 1.00 at 64. Two arguments (argued, from these runs). First,
  the carry and the choice of met time act once per outer step, whatever the
  sub-step count, so the part of the excess that shrinks from 16 to 64
  sub-steps is not a direct error of the time handling. This does not
  exclude a smaller time-handling error: the positions and velocities that
  each outer step's carry acts on depend on the preceding sub-steps, so
  refining them can change what a time-handling error does. Second, the same
  snapshot procedure with the meteorology held at its $t_r$ values (a steady
  column, where backward is the mirrored forward process) gives the same
  excess: surface sums 1.028, 1.014 and 1.009 over seeds 0–2 (mean 1.017),
  against 1.026, 1.019 and 1.011 (mean 1.019) for the moving column; the
  steady surface case passes in 2 of 3 seeds (0.96, 0.96, 0.94 of 47–49
  cells agree), the steady entrained case in 3 of 3 (sums 1.016, 0.995,
  0.991; `steady_n16_s{0,1,2}.log`). At 64 sub-steps the steady
  surface sum falls to 1.004 (0.94 of 50 cells; entrained 0.905 of 42, sum
  1.007; both pass; `steady_n64_s0.log`; seeds 1 and 2 on 6d3e1f7 give
  1.014 and 0.994, mean 1.004), as the moving column's does. So the leading explanation of the
  excess is the scheme's near-surface well-mixed error at 16 sub-steps, seen
  in the steady convective surface case above (sum 1.016), rather than the
  reversal of time-varying meteorology; a time-handling error of the size the
  test cannot resolve (below) is not excluded. These percentages are a
  forward–backward difference in this synthetic column; assigning a bias to
  real footprints would need independent evidence. The other misses at 16
  are the per-cell fraction falling to 0.88 (3 or 4 of 34 cells outside);
  with 34 cells one cell is 3 points, and the null calibration above found
  92–97% for an exact null, so 90% is tight at these counts.
- **The planted faults fail by a wide margin.** Without the carry the
  per-row ratio is 1.31 in the lowest 400 m and 0.67–0.85 at 700–1,300 m;
  0.38 of the cells agree. With the met read in the wrong order 0.12 agree and
  the sum is 0.88. At 32 sub-steps (seed 0) both still fail on adequately
  sampled comparisons: without the carry 0.40 of 35 cells agree (row ratios
  1.23–1.36 in the lowest 400 m, 0.73–0.87 at 700–1,300 m); with the met
  reversed 0.12 of 33 agree, sum 0.87, 15.3% of the backward sensitivity
  excluded (measured, `v3_n32/faults_n32_s0.log`).
- **Coverage, and which cells set the verdict.** The plan selects cells with
  at least 50 particles in an independent backward run; the implementation
  also requires at least 50 particles in an independent forward selection
  run (both selection runs are kept, each with its own seeds), and the
  verdict is set by the jointly selected cells only. Because the forward
  rule makes the tested domain depend on transport, a regression that stops
  forward particles reaching the receptor from part of the domain could
  remove exactly the cells that would reveal it. The result therefore
  records, per source row, the backward-selected cells, the jointly selected
  cells and the fraction of the backward sensitivity the forward rule
  excludes (`MovingResult.coverage_by_row`, `excluded_fraction`), and the
  verdict has three outcomes (`MovingResult.verdict`, coverage checked
  before scoring): **insufficient** if fewer than 20 cells are jointly
  selected; otherwise **fail** if the plan's criteria are not met;
  otherwise **pass** if the forward rule excluded at most 10% of the
  backward-selected sensitivity, and insufficient if it excluded more.
  Insufficient fails both the production test and the planted-fault test.
  The two constants are **provisional**, set from the design, to be agreed
  before release validation ([validation-plan.md](validation-plan.md) §3):
  with N cells the 90% rule allows ⌊0.1N⌋ outside while an exact null puts
  0.05N outside on average, so N ≥ 20 is the smallest count at which the
  rule allows two cells outside, twice the null expectation (below 10 it
  allows none, and one edge cell decides); the 10% cap makes a pass speak
  for at least 90% of the footprint the backward run assigns, mirroring the
  90% rule. The cap gates only a pass: a disagreement on 20 or more
  adequately sampled cells is evidence whatever was excluded, and excluding
  cells cannot create one. Before this rule an empty selection gave an
  undefined agreement fraction, so the planted-fault tests (which asserted
  only "does not pass") would have succeeded on no comparison at all, and a
  single surviving cell could pass (found by the external review of PR #84).
  Re-scored on the saved maps (no particles rerun; `run_moving_h.py
  --recheck`, `outputs/agents/A6/v2/recheck_coverage.jsonl`, measured): no
  verdict changes. The forward rule keeps 33–35 of 44–49 backward-selected
  cells in the moving cases and excludes 2.0–3.8% of their backward
  sensitivity (steady control: 42–50 of 57–63, 2.1–5.5%); at seed 0 and 16
  sub-steps the surface receptor goes from 47 to 34 cells (3.1% excluded;
  sum ratio 1.0273 on the backward-selected set, 1.0261 on the tested set)
  and the entrained one from 45 to 34 (3.6%; 1.0005 → 0.9955), so the
  surface excess survives the change of selection. By source row the
  forward rule excludes at most 11% of a row's sensitivity, except
  that the surface receptor's row at 1,300–1,400 m loses both of its 2
  cells. The reversed-met fault excludes 16.1% (30–45% in rows near the
  ground and at 1,100–1,400 m), a symptom of the fault; on its 33 tested
  cells it is a fail. The no-carry fault excludes 4.2%.
  The same verdict (`CoverageVerdict` in `tests/test_reciprocity.py`) applies
  to the steady cases and their companions. Re-scored on their saved maps
  (`outputs/agents/A6/revise/{main,pr75}/`, physics before decisions 0032 and
  0035; `outputs/agents/A6/v2/recheck_steady_{main,pr75}.jsonl`; measured):
  no verdict changes. The forward rule excludes under 1% of the backward
  sensitivity in every steady case; the straddling-stencil companion
  excludes 11.5% and is a fail on its 32 cells. The cap does not flag the
  stable above-$h$ case (0.5–0.7% excluded), although the forward rule drops
  all its boundary-layer cells: they carry little backward sensitivity. The
  row-level diagnostic is what sees those rows.
- **What it can resolve.** Each tested cell's 95% range has a half-width of
  8–39% of the forward value (median 12%), and the sum's about 2% (measured,
  the 12 runs' `.npz`). So only per-cell shifts of about 10% or more, or
  shifts of the sum of about 2% or more, are visible. The independent review
  of this PR planted three smaller faults on the entrained receptor: the
  carry weakened to $(\sigma_{\rm now}/\sigma_{\rm last})^{0.75}$ scored 0.882 / 1.000,
  indistinguishable from production's seed 2; reading the met 5 minutes late
  scored 0.618, and 15 minutes late 0.12 (reviewer's measurement). Under an
  exact null each case fails the plan's criteria with probability about
  8–10% from the 90% cell rule (binomial, 33–35 cells each outside with
  probability 0.05) and 13–14% with the sum's 5% (derived, assuming
  independent cells; the cells of a row share their forward particles, so
  this is an estimate).
- **What it does not test.** The harness steps its own cursor (not
  `main._run`), but picks each step's window with the production
  `main._step_window_time` and gets the time weight from the production
  `_advect_active_particles`; both are pinned for the runtime in
  `tests/test_main_runtime.py` (`test_step_window_time_is_the_step_midpoint`
  and the time-weight test). Not exercised: the short first step that
  `main._backward_step_seconds` takes when the run length is not a whole
  number of steps, the prefetcher, and the static (CUDA-graph) step path (the
  harness uses the dynamic path; the existing parity tests compare the two).
  The reversed-met fault shows the comparison would catch a backward run that
  reads the meteorology in the wrong order. The column is horizontally
  uniform, so a moving $h$ in
  space (a particle advected into a column with a different $h$) is not
  exercised; nor is mean vertical motion, or a $\rho$ that varies in time.

| Test | Asserts |
| --- | --- |
| `test_backward_is_not_the_mirror_of_forward_when_h_moves` | default suite, about 10 s: with the met held steady the backward run is bit for bit the mirrored forward run; with the moving-$h$ met the two differ (median height difference > 10 m after 20 steps). It checks the harness's design (that the case is not a mirror), not `src/` |
| `test_moving_h_backward_footprint_equals_forward_concentration` (slow, 2 receptors) | **release check**, the plan's criteria at the default sub-step count (32 for v1, decision 0027; 16 before 30 Nov 2026), seed 0, the backward runs started as production starts them (`production_start`, decision 0037; the harness's Eulerian start before Dec 2026). The surface receptor is an expected failure (non-strict `pytest.xfail`, called only after a regression bound passes: ≥ 0.8 of the cells agree and the sum ratio in 0.99–1.05). The entrained receptor has no marker and must pass the plan's criteria (measured over every run at 16–64: 0.882–1.000 of the cells agree, sums 0.967–1.013). On the RERUN code both pass all 3 seeds at 32 (surface 0.939–0.943 agree, sums 0.999–1.013; seed 0: surface 0.943 / 1.007, entrained 0.912 / 1.002, 31 of 34 cells), but the surface sum is +0.68% ± 0.39% high, so its pass is not reliable. A correct model fails one seeded case 10–14% of the time and the entrained seed passes by one cell, so an entrained failure can be chance: look at it against the measured ranges, do not retune. Report a surface xfail explicitly |
| `test_moving_h_reciprocity_fails_when_the_time_handling_is_broken` (slow, 2 faults) | the criteria fail without the carry and with the met's time axis reversed in the backward run, on an adequately sampled comparison (verdict "fail", not "insufficient") |
| `test_empty_selection_is_insufficient_not_a_detected_fault`, `test_one_surviving_cell_is_insufficient_even_if_it_agrees`, `test_verdict_needs_cells_and_sensitivity_coverage` | default suite, deterministic (the result class on synthetic maps, no particles): an empty or one-cell selection is "insufficient", neither a pass nor a detected fault; 20 agreeing cells pass and 19 do not; more than 10% excluded sensitivity turns an agreeing comparison into "insufficient" but leaves a disagreeing one a detected fault |

On 4 threads the two slow cases take about 6 and 2 minutes at 16 sub-steps
(the forward runs are shared), 11 and 3 at 32, 22 and 6 at 64; the no-carry fault about 6
(its own forward runs), the reversed met about 2.

### A written footprint times an emission pulse — `test_reciprocity_pulse.py`

The cases above compare particle-level sensitivities through their own
harness: they never read `footprints.zarr`, never apply its documented units
and never cross an age-bin edge. This case does all three (task PULSE, the
application-level check the validation plan asks of A6): it multiplies the
footprint GLIDE writes by a known emission pulse and compares the predicted
enhancement with an independent forward tracer calculation.

**Set-up** (`PULSE` in the test). The moving-$h$ morning column of the
section above, here five hourly fields from $T_0$ ($h$ = 450, 450, 650, 1050,
1350 m; $\rho$ steady). Receptor: a surface inlet, horizontally the point
(0° E, 45° N), 0–40 m, sampled over $T_0$ + 3 h … 4 h. Source: a 2 × 3 patch
of the footprint's 0.05° cells in the 0–40 m layer, 9.8–17.7 km upwind,
emitting $F$ = 10⁻⁶ mol m⁻² s⁻¹ over $T_0$ + 2 h … 2 h 45 min. With 900 s
age bins counted back from the receptor window's end that is exactly bins
5–7, so the pulse straddles two age-bin edges, and the plume from it crosses
the receptor during the window.

- **Backward: the production run path.** `lpdm.main._run` with a
  `RunConfig` built by the configuration machinery (Hanna with meander as the
  shipped configurations have it, no convection, `dry_air` weighting,
  `trapezoid` counting, 60 s steps); `_run` builds the scheme itself. The
  production reader reads only zarr stores, so the synthetic met enters
  through a `MetReader` that serves the prebuilt windows (`WindowReader`);
  everything after the reader is production, including the release
  generator, the age bins and the writer. Ensemble members are independent
  releases of the same receptor in one run (`kind: samples`, seeds
  seed + index).
- **The prediction reads the store** (`predict_from_store`) with only the
  documented units ([physics.md §7](physics.md#7-footprint-accumulation)
  and the store's own attributes): a `dry_air` footprint $f$ is
  s m³ kg⁻¹; a surface flux $F$ is a source $F/h_{\rm sfc}$ per unit volume
  in the 0–$h_{\rm sfc}$ layer; so the mole-fraction enhancement is
  $\sum f\,F\,M_{\rm air}/h_{\rm sfc}$ over the source cells of that layer
  and the age bins, each bin weighted by the fraction of its absolute
  interval (window end minus its ages) that the pulse covers. No cell area
  enters. The fractional weight assumes the sensitivity is uniform within a
  bin: the store holds bin totals, so no time profile finer than a bin can be
  recovered from it, and a pulse that covers part of a bin is exact only if
  the footprint is constant across that bin. Here the pulse covers whole
  bins, so the weights are 0 or 1 and nothing is assumed. A default-suite test checks the arithmetic by hand on a synthetic
  store, including a pulse that covers half of two bins and a release whose
  window ends a bin later.
- **Forward: an independent tracer calculation** (`forward_run`) through
  the production step in forward mode, as the A6 harness (`_forward_in_time`,
  met at the step's midpoint, the same scheme options). Tracer is emitted on
  the step grid of the pulse with trapezoid weights (the quadrature that
  `trapezoid` counting applies to the same time integral), uniformly over
  0–40 m. The receptor is a point horizontally, as GLIDE's is; the met is
  horizontally uniform, so each forward particle's horizontal start over the
  patch is integrated analytically: it contributes when $x_r - D$ lies in the
  patch, $D$ its displacement, and the release mass
  $M = F\,|S|\,T_e$ enters as $F\,T_e$ (derived). The mixing ratio is
  counted with $1/\rho_d$ at each particle
  ([physics.md §4](physics.md#4-running-backward-in-time)) at the times
  the production backward run sampled the receptor window when this study was
  made (task PULSE, before #91): a release started from the step boundary at
  or below its release time, so the window was sampled at $T_0$ + 3 h + $k$ ·
  60 s, $k$ = 0…59.
  Sampling the window by the trapezoid rule instead (the continuous window)
  lowers the forward value by 0.65–0.67% in every run (measured, same
  particles): rounding release times down to the step grid moved this
  receptor's sampled window half a step early, a 0.7% effect on the predicted
  enhancement. Since decision 0036 (#91) a release starts from the nearest step
  boundary, capped at its window's end, which samples a window whose ends lie
  on the step grid by the trapezoid rule (decision 0036, derived), and the
  test now compares against the forward tracer sampled so (`a_trap`; the left
  rule is kept as `a_left`, and `run_pulse.py` records it only as a labelled
  diagnostic: since FREEZE2 its reaching count and group means come from
  `a_trap`, as its enhancement does, and each record carries the source SHA,
  the physics revision and the conventions, which `--table` requires to agree
  before it pools runs). At the FREEZE head the slow tier passes with
  ratio 1.010, difference +0.97% ± 0.78% (1 s.e.), both reading faults
  "fail"; the quick tier gives 1.054 (*measured*, one run each). The study's
  numbers above predate 0036/0037; they are re-measured on the candidate code
  in [Re-measured on the v0-physics candidate](#re-measured-on-the-v0-physics-candidate-task-rerun) below.
- **Release velocities.** When this study was made the production backward
  release started at $u' = v' = w' = 0$; since decision 0037 (#91) it starts
  from the Eulerian Gaussian at the particle (`HannaScheme.initialize_state`),
  as the forward tracer does at its emission point (the theorem's premise, and
  what an emitted tracer does). Starting the forward tracer at $u' = 0$
  instead changed it by +0.10% (16 sub-steps, same seeds, 500,000 particles;
  within the 0.47% noise of the two runs, so not resolved; measured).
- **Particles reaching the other end.** 25.0–25.4% of the forward particles
  are in the receptor volume at one or more sample times (`forward_n_reaching`,
  every run), and 18.0% of the backward particles are in the source cells'
  0–40 m layer at the end of a step during the pulse (16 sub-steps,
  100,000 particles, `pulse_coverage.py`; measured before the merged trapezoid
  deposit, which the script now hooks: a particle counts when it is in the
  cells at a node with an active half step there overlapping the pulse, and a
  run with no node deposit is an error, not zero). The per-particle relative
  spread of the backward prediction is 2.7–3.2.
- **Counting rule.** With `endpoint` counting instead of `trapezoid` (same
  seed, so the same trajectories) the prediction is 0.264% ± 0.025% lower
  (16 sub-steps, 8 × 10,000 particles; measured): the half-step timing offset
  of `endpoint` at the pulse's two ends (physics.md §7.1).

**Results: sub-step counts 16, 32, 64 (and 128)**, same outer step (60 s),
met, release and gridding (`scripts/validation/reciprocity/run_pulse.py`;
outputs in `outputs/agents/PULSE/{cpu,gpu}/`, table in
`outputs/agents/PULSE/tables.md`; measured; reproduced by `run_pulse.py --table
[--ref 128] --legacy-forward left outputs/agents/PULSE/cpu
outputs/agents/PULSE/gpu`, the left rule matching these runs' release rule). Each run is 20 backward members
(25,000 particles each on CPU, 50,000 on GPU) and 500,000 or 1,000,000
forward particles; runs are pooled by particle count, ± is one standard
error. The forward–backward difference and the change against 64 sub-steps
are relative.

| Sub-steps | Runs | Backward particles | Predicted (backward), ppb | Forward, ppb | (B − F)/F | Backward vs 64 | Forward vs 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 10 | 7.0 M | 27.324 ± 0.029 | 27.179 ± 0.024 | +0.53% ± 0.14% | −2.15% ± 0.14% | −2.51% ± 0.11% |
| 32 | 14 | 10.0 M | 27.722 ± 0.024 | 27.619 ± 0.020 | +0.37% ± 0.11% | −0.72% ± 0.12% | −0.93% ± 0.10% |
| 64 | 13 | 9.5 M | 27.923 ± 0.026 | 27.880 ± 0.021 | +0.16% ± 0.12% | — | — |
| 128 | 8 | 7.5 M | 27.994 ± 0.031 | 27.971 ± 0.024 | +0.08% ± 0.14% | +0.26% ± 0.14% | +0.33% ± 0.11% |

- **The written footprint, read with the documented units, predicts the
  forward enhancement** to within 0.53% at every count, and within 0.16% at
  64 and 128. No units or age-bin error of the size the planted faults
  produce (5–22%, below) is present.
- **Against a 1% tolerance on the predicted enhancement relative to 64
  sub-steps:** 16 sub-steps fails it, 32 meets it. The table's ± treats the
  counts as independent, but each device reuses its seeds across counts
  (same releases, same initial noise stream), so the changes are better
  estimated paired (`paired_change` in `run_pulse.py`, printed by
  `--table`): per device the ratio estimator over matched seeds, with the
  sample variance across seeds of $B_n - R\,B_{64}$; devices weighted by
  matched particles; a Welch $t$ interval. Runs without a partner (same
  device and seed) at the other count are left out, as are the pairs of a
  device with only one pair. Paired, 16 against 64 is −2.12% ± 0.12% (95%
  interval −2.43% to −1.80%; 6 CPU + 4 GPU pairs) and 32 against 64 is
  −0.70% ± 0.09% (−0.91% to −0.49%; 7 CPU + 6 GPU pairs, one unmatched run
  left out); measured. Whether 64 is converged is not resolved: paired
  (GPU, 6 pairs) 128 is +0.10% ± 0.17% above it (unpaired +0.26% ± 0.14%),
  and 32 against 128 is −0.96% ± 0.20% (−1.46% to −0.45%), on the tolerance.
  The changes against 128 (unpaired −2.40%, −0.97%, −0.25% at 16, 32, 64)
  fall by a factor 2.5–4 per halving, roughly first order (argued, from the
  trend).
- **A small forward–backward difference remains at 16 and 32 sub-steps,
  resolved and shrinking with refinement:** +0.53% ± 0.14% and
  +0.37% ± 0.11%, against +0.16% ± 0.12% at 64 and +0.08% ± 0.14% at 128.
  At this precision the plan's sum criterion fails at 16 and 32 and passes
  at 64 and 128, as in the moving-$h$ surface case above. The forward
  enhancement changes slightly more with the sub-step count than the
  backward one (−2.51% against −2.15% at 16), so the two directions' sub-step
  errors differ slightly; we read it as a discretisation difference, not a
  defect of the reading or of the time reversal, because it shrinks with the
  sub-step (argued). It is a fifth of the sub-step change itself.
- **The ensemble needed.** The per-particle relative spread of the backward
  prediction is 2.7–3.0, so a 95% half-width of 0.5% on the change between
  two sub-step counts needs about 2.5 million backward particles per count
  (derived; `run_pulse.py --table` prints it); the study used 7–10 million.
  A single production-size release (20,000 particles) predicts this pulse to
  ±2% (one s.e.), so the sub-step effect is below a single footprint's noise
  but systematic across footprints.
- CPU (dynamic step path) and GPU (static path) runs agree within their
  noise (64 sub-steps: 27.886 ± 0.042 and 27.945 ± 0.033 ppb).

**Planted faults.** In reading the store (`FAULTS` in the test): reading the
footprint one age bin too old moves the prediction by −17.6%, and dividing a
`dry_air` footprint by the surface density again by −17.9% (slow-test counts,
16 sub-steps). In the model's own counting
(`scripts/validation/reciprocity/pulse_planted_faults.py`, patched into
`_deposit_step` for the run only, before the trapezoid deposit was merged per
node): every deposit one age bin older, −4.7%;
residence counted without $1/\rho_d$ while the store says `dry_air`,
+22.3%. (The script now patches `_deposit_trapezoid_node`, which the
`trapezoid` runtime calls, as well as `_deposit_step`, and stops if no call
was intercepted; at quick counts after the merge, one run each, the two
faults move the prediction by −2.1% and +22.0%, *measured*,
`outputs/agents/FREEZE-VERIFY/faults/`.) All four fail the slow test's criterion (the production prediction
passes, ratio 1.002 ± 0.007); the quick test's 8% band catches all but the
writer's age-bin fault, which moves this three-bin pulse by only one bin's
difference at each end.

| Test | Asserts |
| --- | --- |
| `test_prediction_from_a_store_applies_the_documented_units_by_hand` | default suite, no particles: the prediction from a synthetic store by hand, including a pulse half a bin off the edges and a release whose window ends a bin later; the planted reading faults give what they should; a plain-seconds store is refused |
| `test_verdict_with_no_forward_arrivals_is_insufficient` | default suite, no particles: a forward run with no particle at the receptor is "insufficient" (arrivals are tested before anything is divided by the forward mean), and its summary keeps the counts that explain it |
| `test_pulse_prediction_matches_forward_and_planted_faults_fail_quick` | default suite, about 40 s on 8 threads: the end-to-end chain at small counts (4 × 4,000 backward, 16,000 forward); the production prediction within 8% of the forward value and both reading faults outside it |
| `test_pulse_enhancement_from_the_written_footprint_equals_the_forward_tracer` (slow) | **release check**, at the default sub-step count (32; it ran at 16 until 18 Dec 2026), 8 × 25,000 backward and 200,000 forward particles (about 5 minutes on 8 threads; at 32 on `main` ee2e7a1: production −0.50% ± 0.66%, pass; the faults 0.814 and 0.815 of the forward value, fail): the difference within its 95% range (Student's t, Welch–Satterthwaite degrees of freedom), on a comparison with at most 1.5% relative noise and at least 10,000 forward particles reaching the receptor, else "insufficient"; both reading faults are a "fail". Its 95% range is about ±1.4%, so it does not resolve the 0.5% difference of the table: it is the units and age-bin gate; the sub-step question is the study above |

Not exercised: real meteorology, terrain, convection (off), horizontal
inhomogeneity of the met. Meander is configured as shipped but does nothing
here: its σ is proportional to the horizontal variability of the wind, zero
in a horizontally uniform column.

### An elevated receptor downwind of a change in $h$ — `test_reciprocity_hx.py`

Every case above uses horizontally uniform meteorology, so the column a
particle's turbulence is computed from never depends on where the particle
is. This one (task HXREC, the "high priority before freeze" case of the
reciprocity recommendation of 30 Nov 2026) makes $h$ change along the wind
and puts an elevated inlet downwind of the change: it probes advection across
a turbulence-regime change, and the sampling of the column at each particle's
own horizontal position. It reuses the PULSE machinery: the production run
path writing `footprints.zarr` (`WindowReader` into `main._run`), the
documented units, and the production step in forward mode.

**Set-up** (`HX` in the test, the `near` case). Steady meteorology: a uniform
westerly $U$ = 5 m/s at every height, u\* 0.35 m/s, sensible heat flux
150 W m⁻² (unstable throughout, $h/L$ −16 to −39), θ and pressure
horizontally uniform (so $\rho$ is steady and the flow non-divergent), and
$h(x) = 700 + 300\tanh((x - x_c)/w)$ m with $x_c$ = −7 km (upwind of the
receptor) and $w$ = 1.25 km, on a 0.01° (787 m) met grid: $h$ rises from 10%
to 90% of its change over 2.75 km, 3.5 met cells. Receptor: the point
(0° E, 45° N), 650–750 m above ground (inside the 1,000 m layer, above the
400 m one), a one-hour window, 60 s steps, `trapezoid` counting, Hanna with
meander, no convection. Two surface patches (0–40 m layer, whole 0.025°
footprint cells, 0.5° wide in latitude, far wider than the plume):

- **upwind**, 10.8–18.7 km upwind, under the shallow layer ($h$ 400–401 m):
  its tracer reaches the inlet only after it has been carried into the deep
  layer and mixed up through the transition;
- **downwind**, 1.0–4.9 km upwind, under the deep layer ($h$ 984–1,000 m).

The quantity is the steady enhancement from a constant flux $F$ over one
patch. Backward (`predict_steady`): $\sum f\,F\,M_{\rm air}/h_{\rm sfc}$
over the patch's cells and every age bin, read from the store; the run
(1.5 h) is long enough that the oldest bin holds none of it (checked in
every run). Forward (`forward_steady`): particles start uniformly over the
patch in $x$ and over 0–40 m, with Eulerian velocities, and step until all
have passed the receptor; each one's residence time in a receptor box
(650–750 m, ±250 m along $x$), weighted by $1/\rho_d$, gives
$\chi = F\,M_{\rm air}\,L_x/(\Delta x\,\Delta z)\,\mathrm{E}[\sum_k \Delta t\,\mathbf{1}\{\text{in box}\}/\rho_d]$
(derived). The met does not vary in $y$, so the $y$ start is integrated as
PULSE does; $x$ cannot be. The box width changes the forward value by under
0.4% between 250 m and 1 km (same particles; measured). The forward step
samples $h$ at each particle's own position (`_interp_surface_field`,
bilinear, after the step's advection, on both step paths; checked in the
code and in the default-suite test).

A `far` variant (transition 20 km upwind and 11 km wide on a 0.04° grid,
patches 35–46 km and 7–13 km upwind, 1 km box) and a `uniform` control (the
near geometry with $h$ = 1,000 m everywhere) run through the same code.

**Results** (`scripts/validation/reciprocity/run_hx.py`, GPU, 0.5–2 million
backward and 2 million forward particles per run; outputs in
`outputs/agents/HXREC/`, tables in `outputs/agents/HXREC/tables.md`;
measured; ± one standard error; runs made before decision 0037). $B_0$ is
the backward prediction with releases started at $u' = v' = w' = 0$, the
production start until decision 0037 (#91); $B_E$ the same run
with releases started from the Eulerian Gaussian (a diagnostic patch of
`initialize_state`, `eulerian_release`: the start the reciprocity theorem
assumes, and the forward tracer's, which production uses since decision
0037). These columns are for the recorded revision only: after 0037 the old
switch no longer gave a zero start, so since FREEZE2 `run_hx.py --start
production|zero` selects the real initializer or the private zero-start mode
(checked zero at each particle's first active step), records it, labels the
columns with it, and refuses records that do not state it.

Near case, upwind patch (shallow $h$):

| Sub-steps | $B_0$ (ppb) | $B_E$ (ppb) | Forward (ppb) | $(B_0 - F)/F$ | $(B_E - F)/F$ | $B_0$ vs 64 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 32.876 ± 0.054 | 33.102 ± 0.037 | 34.094 ± 0.052 | −3.57% ± 0.22% | −2.91% ± 0.18% | −0.61% ± 0.18% |
| 32 | 33.044 ± 0.026 | 33.403 ± 0.031 | 34.027 ± 0.033 | −2.89% ± 0.12% | −1.83% ± 0.13% | −0.10% ± 0.11% |
| 64 | 33.077 ± 0.025 | 33.422 ± 0.028 | 34.034 ± 0.030 | −2.81% ± 0.11% | −1.80% ± 0.12% | — |
| 128 | 33.087 ± 0.049 | 33.465 ± 0.020 | 33.978 ± 0.052 | −2.62% ± 0.21% | −1.51% ± 0.16% | +0.03% ± 0.17% |

Near case, downwind patch (deep $h$):

| Sub-steps | $B_0$ (ppb) | $B_E$ (ppb) | Forward (ppb) | $(B_0 - F)/F$ | $(B_E - F)/F$ | $B_0$ vs 64 |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 4.364 ± 0.008 | 5.204 ± 0.012 | 5.398 ± 0.015 | −19.15% ± 0.26% | −3.58% ± 0.34% | −1.94% ± 0.22% |
| 32 | 4.421 ± 0.006 | 5.234 ± 0.012 | 5.339 ± 0.009 | −17.19% ± 0.18% | −1.96% ± 0.28% | −0.66% ± 0.19% |
| 64 | 4.450 ± 0.006 | 5.258 ± 0.008 | 5.331 ± 0.009 | −16.52% ± 0.18% | −1.36% ± 0.22% | — |
| 128 | 4.468 ± 0.011 | 5.272 ± 0.016 | 5.339 ± 0.015 | −16.32% ± 0.31% | −1.25% ± 0.40% | +0.39% ± 0.28% |

What the numbers say (measured unless marked):

- **The release start dominates the near field.** With the zero start
  (production until decision 0037) the prediction for the downwind patch, 1–5 km from a 700 m
  inlet, is 16.5% ± 0.2% below the forward tracer at 64 sub-steps; started
  from the Eulerian Gaussian, 1.4% ± 0.2% below. The uniform control gives
  the same (−16.0% ± 0.4%, and −0.3% ± 0.5% with the Eulerian start), so this
  is not a horizontal effect: particles released at rest at 700 m take about
  a Lagrangian time scale to start descending, and a source whose
  sensitivity rises steeply with travel time sees them late (argued). In the far case
  (7–13 km) the same start costs 0.9%; for the upwind patch here, 1.0%.
  docs/physics.md §8 listed the zero start as harmless because "particles
  equilibrate within one $T_L$": for near-field sources of an elevated inlet
  that is not so. Decision 0037 (#91) resolves it: releases now start from
  the local Eulerian Gaussian, the $B_E$ start.
- **Across the transition, forward and backward agree to the outer-step
  splitting plus a residual that the uniform column has too.** With the
  Eulerian start the upwind patch is 1.8% ± 0.1% low at 64 sub-steps, and
  about the same at 32 and 128 (−1.8%, −1.5%), so it is not a sub-step error. Two
  parts are identified. (i) The outer step reads the column at the end of
  its advection: forward in time that is the end of the step, backward it is
  the start, so the forward tracer and the backward run see the transition
  $U\Delta t$ = 300 m apart. Moving the backward run's read of $h$ 300 m
  downwind raises its upwind prediction by 1.09% ± 0.32%, and moving the
  forward read 300 m upwind lowers the forward value by 1.23% ± 0.43%
  (paired runs, same random numbers, `hx_paired.py`). It is an outer-step
  error, which the sub-step count does not touch (measured: the difference
  is −1.8% at 32 and 64 sub-steps and −1.5% at 128). If the continuous answer lies between the two
  reads, each direction is about 0.6% from it, and the offset $U\Delta t$
  makes the error first order in $\Delta t$ (argued; not shown: that needs
  the outer step refined in this transition case, and the 30 s run below is
  the uniform control, which has no horizontal gradient to measure it).
  Against a forward run with the read moved back by $U\Delta t$ (which
  removes only the mean-advection offset: the step's own turbulent
  displacement, about 60 m, and the noise still differ between the
  directions) the Eulerian
  backward is 0.80% ± 0.17% low on the upwind patch and 1.02% ± 0.32% on the
  downwind one (2 × 2 million forward particles). (ii) The remainder is about −1%, and the uniform
  control has it too (−1.1% ± 0.3% on the upwind patch), unchanged with
  $\rho_d$ held constant through the boundary layer (−1.4% ± 0.3%) and with a
  30 s outer step at the same sub-step length (−1.4% ± 0.3%). It is not
  explained here (open issue below). The far case, where the deep layer is
  well mixed long before the inlet, agrees to −0.6% ± 0.2% (upwind) and
  −0.8% ± 0.3% (downwind) with the Eulerian start.
- **The sub-step count barely moves the prediction for this elevated
  inlet.** The runs at different counts share seeds (the same seed gives the
  same releases and initial noise), so the changes are taken paired by seed
  (`run_hx.py --table` / `--summary`, as `run_pulse.py`'s `paired_change`).
  Against 64 sub-steps, the production prediction changes at 32 by
  −0.084% (95% interval −0.478% to +0.311%) for the upwind patch and
  −0.657% (−1.428% to +0.114%) for the downwind one (5 seed pairs, Student's t
  with 4 d.o.f.). Both point estimates are inside a 1% tolerance on the
  predicted enhancement; the upwind one resolves equivalence (the whole
  interval is inside ±1%); the downwind one is inconclusive (its interval
  reaches −1.43%). At 16 the changes are −0.52% and −1.85%, and at 128
  +0.12% and +0.48% (2 seed pairs each, too few for a useful interval; the
  unpaired estimates, −0.61% ± 0.18% and −1.94% ± 0.22% at 16, put the
  downwind change at 16 outside 1%). The
  forward–backward difference with the Eulerian start for the downwind patch
  shrinks from 16 to 64 (−3.6%, −2.0%, −1.4% at 16, 32, 64; −1.3% ± 0.4% at
  128), as the near-surface sub-step error of the sections above does.
- **The far design is a mass budget, not a probe of the transition.** With
  the transition 20 km upwind the deep layer is well mixed before the
  inlet, and the inlet sees $F L_x/(U h_{\rm deep})$ whatever the
  transition does (about 50 ppb, derived; 47.7 ppb measured): reading $h$ one
  0.04° met cell (3.15 km) off moves the upwind prediction by only
  +0.6% ± 0.5% (unresolved). Hence the near case.

**Planted faults** (in the backward run only, patched into the scheme's
gather of $h$; `column_shift`). $h$ frozen at the receptor's column for every
particle (a model that ignored the horizontal variation of $h$ along a
trajectory): +9.0% to +9.3% on the upwind patch (two slow-test runs), fails the slow test (the downwind
patch, under nearly the same $h$, is unchanged). $h$ read one met cell
(787 m) downwind: +2.60% ± 0.27% upwind, −0.04% ± 0.04% downwind (paired).
$h$ read at the particle's start-of-step position (300 m downwind):
+1.09% ± 0.32% (paired). Horizontally uniform meteorology is blind to all
three, so none of the cases above can catch them; the slow test resolves
the first, the paired study the other two.

| Test | Asserts |
| --- | --- |
| `test_hx_met_has_the_transition_on_the_grid_and_is_otherwise_uniform` (near, far) | default suite, no particles: $h$ near 400 m under the upwind patch and near 1,000 m from the downwind patch on, a 10–90% rise over 3–4 met cells, no variation in $y$, the scheme reading $h$ at the particle's position, and the planted shift moving that read by one cell |
| `test_hx_steady_enhancement_backward_equals_forward_on_both_sides` (slow) | **release check**, near case, 64 sub-steps, Eulerian release start, forward with the reversed read, 8 × 40,000 backward and 200,000 (upwind) / 500,000 (downwind) forward particles (15 minutes on 8 CPU threads): for both patches the difference within its 95% range (Student's t, Welch–Satterthwaite) plus `SYSTEMATIC_REL` = 1.5% (the residual above, which the uniform column shares), on a comparison with at most 1.5% relative noise, at least 10,000 forward particles reaching the receptor and no truncated age tail, else "insufficient"; with $h$ frozen at the receptor's column the upwind comparison is a "fail" |

**Open issues.** (1) Resolved: the zero-velocity release under-predicted
near-field sources of an elevated inlet (−16% at 1–5 km, measured); decision
0037 (#91) starts releases from the local Eulerian Gaussian (the $B_E$
column). (2) The column is read once per
outer step after the advection, a splitting that puts forward and backward
300 m apart at 5 m/s and 60 s. Reading it at the step's midpoint is a
candidate to test, not a demonstrated fix (a physics change, not made here);
showing the order of the error, and what the midpoint read gains, needs the
outer step refined in this transition case.
(3) A residual of about −1% for the elevated inlet, present with $h$
uniform and independent of the sub-step, the outer step and the density
profile, is unexplained; it could be in the harness (the forward box or
start) or the model, and is the next thing to isolate (for example with A6's
cell-level comparison in a uniform column with an elevated receptor row).
Not exercised: wind shear across the transition (the wind is uniform), a
change of u\* or heat flux with $h$, a stable or neutral regime, terrain,
convection (off), real meteorology.

### Re-measured on the v0-physics candidate (task RERUN)

The pulse, moving-$h$ (A6) and near-case HXREC studies above were made before
decisions 0036 (release at the nearest step boundary) and 0037 (random starting
velocities). Task RERUN (PR #93) repeated them on the candidate code: `src/`
of agent/FREEZE **910e002** (0036, 0037, 32 sub-steps by default), runs made at
**a73716b**, which has the same model code; CPU only. Outputs in
`outputs/agents/RERUN/{pulse,a6/maps,hx}` (not in git). All numbers here are
measured; ± is one standard error.

**Pulse** (`run_pulse.py --table [--ref 128] --legacy-forward trap
outputs/agents/RERUN/pulse`; the records predate the provenance fields, so the
receptor sampling must be declared). 6 seeds matched across counts, 20 × 25,000 backward and
500,000 forward particles per run, 3 M each way per count. The forward is
sampled by the trapezoid rule, which matches these backward runs' nearest-node
release (decision 0036): the records hold both forwards (`forward` the left
rule, `forward_trap` the trapezoid), and `--legacy-forward trap` takes
`forward_trap` and prints the choice above the table. The PR #89 archive holds
the same two fields but its backward runs released at the boundary at or
before the release time, which matches the left rule: it is reproduced by
`run_pulse.py --table [--ref 128] --legacy-forward left
outputs/agents/PULSE/cpu outputs/agents/PULSE/gpu` (+0.53%, +0.37%, +0.16%,
+0.08% at 16/32/64/128; with `trap` it would wrongly read +1.21% at 16 and
+1.04% at 32).

| Sub-steps | Runs | Backward particles | Predicted (backward), ppb | Forward, ppb | (B − F)/F | Backward vs 64 | Backward vs 128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 6 | 3.0 M | 27.142 ± 0.042 | 27.020 ± 0.037 | +0.45% ± 0.21% | −2.12% ± 0.22% | −2.48% ± 0.21% |
| 32 | 6 | 3.0 M | 27.551 ± 0.045 | 27.403 ± 0.037 | +0.54% ± 0.21% | −0.64% ± 0.22% | −1.00% ± 0.22% |
| 64 | 6 | 3.0 M | 27.729 ± 0.043 | 27.712 ± 0.037 | +0.06% ± 0.21% | — | −0.37% ± 0.22% |
| 128 | 6 | 3.0 M | 27.830 ± 0.043 | 27.743 ± 0.037 | +0.32% ± 0.21% | +0.37% ± 0.22% | — |

Paired by seed (`paired_change`, Student's $t$ with 5 d.o.f.):

| Change of the backward prediction | Paired | 95% interval |
| --- | --- | --- |
| 16 vs 64 | −2.12% ± 0.21% | −2.65% to −1.59% |
| 32 vs 64 | −0.64% ± 0.23% | −1.23% to −0.05% |
| 64 vs 128 | −0.37% ± 0.16% | −0.77% to +0.03% |
| 16 vs 128 | −2.48% ± 0.09% | −2.70% to −2.25% |
| 32 vs 128 | −1.00% ± 0.15% | −1.40% to −0.61% |

- The written footprint predicts the forward tracer within 0.6% at every count:
  (B − F)/F is +0.45% and +0.54% at 16 and 32 (about 2.1 and 2.6 s.e.) and
  +0.06% and +0.32% at 64 and 128 (not resolved), the same sign and size as
  PR #89's +0.53%, +0.37%, +0.16% and +0.08%.
- **We retain 32 sub-steps for v1. On the emission-pulse case, the predicted
  enhancement is about 1% below the 128-sub-step result, the finest count
  tested. The 32-versus-64 interval crosses the 1% tolerance.** 64 against 128
  (−0.77% to +0.03%) is another finite refinement; it bounds nothing beyond
  128. Under a strict rule that the whole 95% interval lie inside ±1%, 32 is
  not shown to meet the tolerance (against 64 the interval reaches −1.23%;
  against 128 it is centred on −1%). 64 is within about 0.4% of 128. These
  supersede the PR #89 table above (32 vs 64 −0.70%, 32 vs 128 −0.96%), which
  they agree with within noise. 32 is kept for v1 as a documented limitation
  (decision 0027, "Revised for v1").

**Moving $h$ (A6)** (`rerun_tables.py a6 outputs/agents/RERUN/a6/maps`;
`run_moving_h.py --production-start`, so the backward runs keep
`initialize_state`'s start). Seeds 0–2 at 16, 32, 64; the plan's criteria as in
the moving-$h$ section.

| Sub-steps | Surface excess, moving | Surface excess, steady | Pooled | Fails / runs (all three cases) |
| --- | --- | --- | --- | --- |
| 16 | +1.36% ± 0.55% | +1.55% ± 0.54% | +1.45% ± 0.39% | 3 / 9 |
| 32 | +0.65% ± 0.53% | +0.70% ± 0.55% | +0.68% ± 0.39% | 0 / 9 |
| 64 | +0.87% ± 0.56% | +0.69% ± 0.55% | +0.78% ± 0.39% | 3 / 9 |

The fails at 16 are the surface receptor at seeds 0 and 1 (cells) and the
steady control at seed 0 (cells, sum); at 64, the surface receptor at seeds 1
and 2 and the steady control at seed 2 (all cells). The entrained receptor
passes every run. On the same tools, the old runs (PR #88) give +1.78%,
+1.65% and +0.24% pooled with 5, 4 and 1 fails of 9: that plateau from 16 to
32 did not reproduce; sampling variability is a plausible explanation. The ±
above are in quadrature and omit the covariance of the moving and steady
cases, which share seeds and random inputs; paired by seed (the two averaged
within each seed), 32 − 16 is −0.78 points, 95% interval −4.73 to +3.18
(2 d.o.f.; PR #93 review), so the slope is unresolved. The 0/9 at 32 comes
from runs with `--production-start`; the slow test now uses the same start
(Dec 2026; before, the harness's Eulerian start), and at seed 0 it reproduces
this table's 32-sub-step runs exactly (surface 0.943 / 1.007, entrained
0.912 / 1.002; measured). With the Eulerian start, which has the same law but
different draws, the same code gives at 32: surface seed 0 fail on its cells
(0.886 agree, sum 1.007 within its range; the old slow test's xfail), seeds 1
and 2 pass (0.970 / 1.012, 0.943 / 0.999). One seed's verdict near the 0.9 line
is chance, so the surface case keeps its expected-failure marker
(`outputs/agents/fx_A6/`; FX-A6 in dev/agent/progress/).

**Moving $h$ at main 4f1cfc9, with and without the half kick (task A6TABLE,
19 Dec 2026)** (`run_moving_h.py --production-start`, 32 sub-steps, seeds 0–2;
the half kick at `agent/HALFKICK` 910d4ce, as in the steady section; `rerun_tables.py a6 outputs/agents/A6TABLE/moving_main
outputs/agents/A6TABLE/moving_halfkick`, `tables_moving.md`; measured). Off
reproduces the RERUN runs above exactly (the same agreement, sums and
verdicts at every seed), so nothing merged since the candidate changed this
case; the review of #105 had run the surface receptor, which these runs
reproduce.

| Run | Option | Agree, seeds 0 / 1 / 2 | Sum, seeds 0 / 1 / 2 (95% range ±0.017–0.022) | Fails |
| --- | --- | --- | --- | --- |
| surface receptor | off | 0.943 / 0.939 / 0.943 | 1.007 / 1.013 / 0.999 | 0 / 3 |
| | on | 0.971 / 0.971 / 0.943 | 0.997 / 1.006 / 0.997 | 0 / 3 |
| entrained receptor | off | 0.912 / 0.941 / 0.909 | 1.002 / 1.000 / 0.990 | 0 / 3 |
| | on | 0.909 / 0.938 / 0.939 | 1.002 / 1.007 / 0.996 | 0 / 3 |
| control, met held steady: surface | off | 0.918 / 0.959 / 0.980 | 1.010 / 1.012 / 0.998 | 0 / 3 |
| | on | 0.860 / 0.939 / 0.958 | 1.000 / 1.007 / 0.990 | 1 / 3 (cells) |
| control, met held steady: entrained | off | 0.929 / 0.954 / 0.881 | 1.012 / 0.993 / 1.015 | 1 / 3 (cells) |
| | on | 0.881 / 0.977 / 0.907 | 0.998 / 1.002 / 1.007 | 1 / 3 (cells) |

- The moving receptors pass in all 12 runs, off and on. The surface sum
  excess, pooled over the moving and steady surface runs, is +0.68% ± 0.39%
  off and −0.04% ± 0.38% on (± the noise-based standard error, each run's 95%
  half-range / 1.96 / √6; the seed-to-seed standard error is 0.27% and 0.26%); paired by seed the change is −0.72% ± 0.13%
  (moving −0.64% ± 0.23%, steady control −0.79% ± 0.15%; mean ± s.e. of 3
  pairs each), the same removal of the near-surface sub-step error as in the
  steady cases. The entrained sum does not move beyond noise.
- The three control failures are on their cells (42–50 cells; 0.860–0.881),
  one off and two on; at those counts a correct model fails one run in
  10–25 by the cell rule alone (derived, independent cells), and the entrained
  control's seed 2 fails off, its seed 0 on. Three seeds cannot separate this
  from chance.

**Tall inlet downwind of a change in $h$ (HXREC near case)**
(`rerun_tables.py hx outputs/agents/RERUN/hx --old outputs/agents/HXREC/gpu
outputs/agents/HXREC/eul`). Seeds 1–2 at 32 and 64, 1 M backward and 1 M
forward per patch per run. The HX records predate the `backward_start`
provenance field; they are labelled as the **production random start**
because the backward run goes through `lpdm.main._run` at a73716b (decision
0037). The old columns are PR #90's runs (64 and 32 sub-steps, before 0037).

| Patch | Sub-steps | (B − F)/F, random start (RERUN) | (B₀ − F)/F, zero start (old) | (B_E − F)/F, Eulerian start (old) |
| --- | --- | --- | --- | --- |
| downwind (1–5 km) | 32 | −2.69% ± 0.50% | −17.19% ± 0.18% | −1.96% ± 0.28% |
| downwind (1–5 km) | 64 | −1.15% ± 0.44% | −16.52% ± 0.18% | −1.36% ± 0.22% |
| upwind | 32 | −1.92% ± 0.35% | −2.89% ± 0.12% | −1.83% ± 0.13% |
| upwind | 64 | −1.64% ± 0.28% | −2.81% ± 0.11% | −1.80% ± 0.12% |

- Decision 0037 removes the 16–17% zero-start deficit on the downwind patch:
  the production start now agrees with the Eulerian-start diagnostic within
  noise.
- Backward 32 against 64, paired over the 2 seeds: downwind −1.07% ± 0.05%,
  upwind −0.42% ± 0.13% (with 1 d.o.f. the 95% intervals are wide: −1.67% to
  −0.47% and −2.12% to +1.27%). So on the tall inlet's downwind patch, too,
  32 sits about 1% below 64; the reference here is 64, not 128, and there are
  only 2 seed pairs.
- The new forward agrees with the old within noise (−0.06% to +0.53%).

### How the meander velocities start — `test_reciprocity_meander.py`

The turbulent velocities of a released particle are drawn from their local
distribution (decision 0037). The meander velocities
([turbulence.md §7](turbulence.md#7-meander-unresolved-mesoscale-motion)) start
at zero and reach $N(0, \sigma_m^2)$ over $\tau_m$ (1,800 s on hourly
meteorology). The reciprocity theorem assumes the backward release is drawn from
the stationary distribution of every velocity the particle carries, so the zero
start is an approximation. This subsection (task MEANDER, 18 Dec 2026) measures
what it costs. The comparison used a test-only class attribute, which task
MEANDERFIX (19 Dec 2026) made the option `turbulence.meander.stationary_start`
(default false, so nothing changes unless it is set; proposed decision 0040):
the meander velocities start from $N(0, \sigma_m^2)$ with $\sigma_m$ at the
particle at its first step, from a random stream of their own, so a zero-start
run and a stationary-start run of the same seed share every other random draw
and are compared pairwise. (MEANDER's own runs drew the start from a torch CPU
generator; MEANDERFIX's from a PCG64 stream: the same distribution, other
draws.)

**The size of $\sigma_m$.** In the January 2024 EUROPE store
(`scripts/validation/meander_start/sigma_m_stats.py`; 248 three-hourly windows,
25° W–20° E, 40–65° N; $\sigma_m = \sqrt{(\sigma_{m,u}^2 + \sigma_{m,v}^2)/2}$,
m s⁻¹):

| height (m) | mean | median | 90th pct. | 99th pct. | 99.9th pct. | maximum |
|---|---|---|---|---|---|---|
| 10 | 0.086 | 0.062 | 0.177 | 0.366 | 0.590 | 1.246 |
| 185 | 0.110 | 0.085 | 0.206 | 0.446 | 0.791 | 1.613 |
| 700 | 0.117 | 0.091 | 0.219 | 0.464 | 0.793 | 1.743 |

At Mace Head (10 m) the month's mean is 0.19 and its maximum 0.40; at
Tacolneston (185 m) 0.09 and 0.68. The synthetic runs below use 0.1 m s⁻¹ as a
representative value and 0.45 m s⁻¹ as a high one.

**What the zero start removes (derived).** For a uniform $\sigma_m$ the
displacement variance of a meander that starts from its stationary distribution
is $2\sigma_m^2\tau_m^2\left[t/\tau_m - (1 - e^{-t/\tau_m})\right]$; from rest
it is that less

$$
(\sigma_m\tau_m)^2\left(1 - e^{-t/\tau_m}\right)^2 .
$$

The plume of a zero start is therefore too narrow, along and across the wind,
by a variance that grows to $(\sigma_m\tau_m)^2$ within a few $\tau_m$ and then
stays. The length $\sigma_m\tau_m$ is 0.18 km at 0.1 m s⁻¹ and 0.81 km at
0.45 m s⁻¹.

**Forward against backward with a prescribed $\sigma_m$ (measured).** The
harness of `test_reciprocity_hx.py` (steady meteorology, a uniform 5 m s⁻¹
westerly, the backward run through `lpdm.main._run` and its `footprints.zarr`,
a steady forward tracer through the production step in forward mode), with
three changes. The synthetic wind is uniform, so the model's own $\sigma_m$
would be zero: `prescribed_meander` replaces the field by a uniform value in
both directions. The forward tracer starts its meander from
$N(0, \sigma_m^2)$, which is exact for a uniform $\sigma_m$. And each band of
longitude is split into rows across the wind, because a source 58 km wide
integrates the cross-wind displacement out: `axis` is the row of cells that
holds the receptor (±1.38 km), `flank` the rows either side (1.38–4.15 km from
the axis, both sides summed), `wide` the full ±29 km. The bands are HXREC's:
"upwind" is 10.8–18.7 km from the receptor (36–62 min of travel) and
"downwind" 1.0–4.9 km (3–16 min); the names refer to HXREC's change in $h$.
Three cases: `near` is HXREC's near case (inlet 650–750 m, unstable, $h$ 400 →
1,000 m along the wind); `low` the same meteorology with the inlet at 5–15 m;
`stable_low` a 5–15 m inlet in a horizontally uniform stable layer ($h$ =
200 m, u\* 0.2 m s⁻¹, $H$ = −20 W m⁻²).

Pooled (`run_synthetic.py --table outputs/agents/MEANDER/synthetic/main`; GPU,
32 sub-steps; each member is 250,000 backward particles per start, each run
2,000,000 forward particles per band; ppb for 1e-6 mol m⁻² s⁻¹; ± one standard
error; sources under 0.02 ppb omitted). The last column is the paired change
between the two starts, member by member:

| case | σ_m (m/s) | members | source | forward F (ppb) | (B_zero − F)/F | (B_stationary − F)/F | (B_s − B_z)/B_z, paired |
|---|---|---|---|---|---|---|---|
| low | 0 | 8 | upwind/wide | 48.108 ± 0.251 | +2.61% ± 0.55% | +2.61% ± 0.55% | 0 (identical) |
| | | | upwind/axis | 44.348 ± 0.242 | +2.96% ± 0.58% | +2.96% ± 0.58% | 0 (identical) |
| | | | upwind/flank | 3.760 ± 0.070 | −1.54% ± 1.93% | −1.54% ± 1.93% | 0 (identical) |
| | | | downwind/wide | 69.000 ± 0.210 | −0.17% ± 0.31% | −0.17% ± 0.31% | 0 (identical) |
| | | | downwind/axis | 68.916 ± 0.210 | −0.17% ± 0.31% | −0.17% ± 0.31% | 0 (identical) |
| | | | downwind/flank | 0.084 ± 0.007 | +0.51% ± 9.20% | +0.51% ± 9.20% | 0 (identical) |
| low | 0.1 | 16 | upwind/wide | 48.146 ± 0.178 | +2.47% ± 0.39% | +2.51% ± 0.39% | +0.04% ± 0.02% |
| | | | upwind/axis | 43.749 ± 0.170 | +3.36% ± 0.41% | +2.89% ± 0.41% | −0.46% ± 0.03% |
| | | | upwind/flank | 4.397 ± 0.054 | −6.44% ± 1.23% | −1.22% ± 1.28% | +5.58% ± 0.17% |
| | | | downwind/wide | 68.898 ± 0.148 | −0.02% ± 0.22% | −0.03% ± 0.22% | −0.01% ± 0.00% |
| | | | downwind/axis | 68.802 ± 0.148 | −0.01% ± 0.22% | −0.03% ± 0.22% | −0.02% ± 0.00% |
| | | | downwind/flank | 0.096 ± 0.006 | −9.91% ± 5.47% | −0.97% ± 6.02% | +9.92% ± 0.70% |
| low | 0.45 | 16 | upwind/wide | 48.526 ± 0.178 | +1.88% ± 0.39% | +1.86% ± 0.39% | −0.02% ± 0.05% |
| | | | upwind/axis | 34.606 ± 0.151 | +11.13% ± 0.50% | +1.95% ± 0.46% | −8.26% ± 0.07% |
| | | | upwind/flank | 13.801 ± 0.096 | −20.66% ± 0.57% | +1.69% ± 0.76% | +28.17% ± 0.24% |
| | | | downwind/wide | 68.776 ± 0.148 | +0.24% ± 0.22% | +0.14% ± 0.22% | −0.10% ± 0.01% |
| | | | downwind/axis | 68.328 ± 0.148 | +0.66% ± 0.23% | +0.14% ± 0.22% | −0.52% ± 0.01% |
| | | | downwind/flank | 0.448 ± 0.012 | −63.88% ± 1.06% | +0.13% ± 2.80% | +177.20% ± 2.30% |
| near | 0 | 8 | upwind/wide | 33.990 ± 0.073 | −1.96% ± 0.25% | −1.96% ± 0.25% | 0 (identical) |
| | | | upwind/axis | 31.297 ± 0.071 | −1.57% ± 0.26% | −1.57% ± 0.26% | 0 (identical) |
| | | | upwind/flank | 2.693 ± 0.021 | −6.43% ± 0.82% | −6.43% ± 0.82% | 0 (identical) |
| | | | downwind/wide | 5.361 ± 0.021 | −2.33% ± 0.60% | −2.33% ± 0.60% | 0 (identical) |
| | | | downwind/axis | 5.339 ± 0.021 | −2.31% ± 0.60% | −2.31% ± 0.60% | 0 (identical) |
| | | | downwind/flank | 0.022 ± 0.001 | −8.82% ± 7.35% | −8.82% ± 7.35% | 0 (identical) |
| near | 0.1 | 8 | upwind/wide | 33.965 ± 0.073 | −1.83% ± 0.24% | −1.93% ± 0.26% | −0.10% ± 0.07% |
| | | | upwind/axis | 30.806 ± 0.070 | −0.83% ± 0.27% | −1.47% ± 0.28% | −0.65% ± 0.08% |
| | | | upwind/flank | 3.159 ± 0.023 | −11.58% ± 0.70% | −6.41% ± 0.76% | +5.86% ± 0.28% |
| | | | downwind/wide | 5.366 ± 0.021 | −2.42% ± 0.59% | −2.37% ± 0.60% | +0.05% ± 0.03% |
| | | | downwind/axis | 5.342 ± 0.021 | −2.38% ± 0.59% | −2.36% ± 0.60% | +0.01% ± 0.03% |
| | | | downwind/flank | 0.024 ± 0.001 | −12.45% ± 6.61% | −4.49% ± 6.88% | +9.09% ± 2.09% |
| near | 0.45 | 16 | upwind/wide | 34.102 ± 0.052 | −1.97% ± 0.19% | −2.03% ± 0.21% | −0.06% ± 0.08% |
| | | | upwind/axis | 24.143 ± 0.044 | +7.39% ± 0.25% | −1.64% ± 0.24% | −8.40% ± 0.11% |
| | | | upwind/flank | 9.878 ± 0.029 | −24.24% ± 0.31% | −2.97% ± 0.43% | +28.08% ± 0.26% |
| | | | downwind/wide | 5.474 ± 0.015 | −3.37% ± 0.36% | −1.87% ± 0.36% | +1.56% ± 0.06% |
| | | | downwind/axis | 5.360 ± 0.015 | −2.09% ± 0.37% | −1.89% ± 0.36% | +0.20% ± 0.06% |
| | | | downwind/flank | 0.114 ± 0.002 | −63.79% ± 1.21% | −0.66% ± 2.58% | +174.37% ± 5.43% |
| stable_low | 0 | 8 | upwind/wide | 327.234 ± 0.662 | −0.53% ± 0.21% | −0.53% ± 0.21% | 0 (identical) |
| | | | upwind/axis | 327.234 ± 0.662 | −0.53% ± 0.21% | −0.53% ± 0.21% | 0 (identical) |
| | | | downwind/wide | 324.571 ± 0.438 | −2.49% ± 0.13% | −2.49% ± 0.13% | 0 (identical) |
| | | | downwind/axis | 324.571 ± 0.438 | −2.49% ± 0.13% | −2.49% ± 0.13% | 0 (identical) |
| stable_low | 0.1 | 16 | upwind/wide | 326.426 ± 0.467 | −0.24% ± 0.16% | −0.24% ± 0.16% | −0.00% ± 0.00% |
| | | | upwind/axis | 326.426 ± 0.467 | −0.24% ± 0.16% | −0.24% ± 0.16% | −0.00% ± 0.00% |
| | | | downwind/wide | 324.770 ± 0.310 | −2.65% ± 0.10% | −2.73% ± 0.10% | −0.08% ± 0.00% |
| | | | downwind/axis | 324.770 ± 0.310 | −2.65% ± 0.10% | −2.73% ± 0.10% | −0.08% ± 0.00% |
| stable_low | 0.45 | 16 | upwind/wide | 326.011 ± 0.467 | −0.04% ± 0.15% | −0.14% ± 0.16% | −0.10% ± 0.01% |
| | | | upwind/axis | 266.285 ± 0.427 | +10.53% ± 0.19% | −0.11% ± 0.17% | −9.63% ± 0.03% |
| | | | upwind/flank | 59.658 ± 0.209 | −47.13% ± 0.23% | −0.26% ± 0.40% | +88.64% ± 0.41% |
| | | | downwind/wide | 324.572 ± 0.310 | −2.46% ± 0.10% | −0.98% ± 0.10% | +1.52% ± 0.00% |
| | | | downwind/axis | 324.542 ± 0.310 | −2.46% ± 0.10% | −0.98% ± 0.10% | +1.51% ± 0.00% |
| | | | downwind/flank | 0.031 ± 0.003 | — | −2.61% ± 11.50% | — |

The stationary start beside each row's residual with no meander (upwind band;
(B − F)/F; the stable case has no footprint in its flank rows without a
meander):

| case | σ_m (m/s) | row | (B_stationary − F)/F | the same row with no meander |
|---|---|---|---|---|
| stable_low | 0.1 | axis | −0.24% ± 0.16% | −0.53% ± 0.21% |
| stable_low | 0.45 | axis | −0.11% ± 0.17% | −0.53% ± 0.21% |
| stable_low | 0.45 | flank | −0.26% ± 0.40% | — |
| low | 0.1 | axis | +2.89% ± 0.41% | +2.96% ± 0.58% |
| low | 0.1 | flank | −1.22% ± 1.28% | −1.54% ± 1.93% |
| low | 0.45 | axis | +1.95% ± 0.46% | +2.96% ± 0.58% |
| low | 0.45 | flank | +1.69% ± 0.76% | −1.54% ± 1.93% |
| near | 0.1 | axis | −1.47% ± 0.28% | −1.57% ± 0.26% |
| near | 0.1 | flank | −6.41% ± 0.76% | −6.43% ± 0.82% |
| near | 0.45 | axis | −1.64% ± 0.24% | −1.57% ± 0.26% |
| near | 0.45 | flank | −2.97% ± 0.43% | −6.43% ± 0.82% |

- **Without the meander the two starts are the same run** (σ_m = 0: identical
  footprints), so the test-only start changes nothing else. Those rows are also
  each case's residual with no meander at all: −2% for `near` (HXREC's own
  residual at 32 sub-steps; −6.4% ± 0.8% in its flank rows), up to +3% for
  `low` upwind, and −2.5% for `stable_low` downwind (see the last point).
- **Across the wind the zero start is resolved, and the stationary start
  brings each row back to the residual the case has with no meander.** At
  0.45 m s⁻¹ the zero start puts 7–11% too much in the axis row 11–19 km upwind
  and 21–47% too little in the rows either side, against the forward; the
  stationary start is within −3 to +2% of the forward. That is as far as this
  harness could test it: with no meander at all the same rows differed from the
  forward by up to 6% (the table above); task MEANDERFIX found where those
  residuals came from and removed them from the harness (below). At 0.1 m s⁻¹ the stationary start
  lowers the axis row by 0.5–0.7% and raises the flank rows by 6% in the two
  unstable cases; in the stable case the plume is narrower than the row at this
  $\sigma_m$ and nothing changes.
- **The size is the derived one.** Stable case at 0.45 m s⁻¹, where the small-scale
  turbulence adds little: the share of the upwind band's footprint in the axis
  row is 0.903 from rest and 0.817 stationary (forward 0.817); a Gaussian with
  the variances above, weighted along the band, gives 0.907 and 0.819.
- **A source 58 km wide, 11–19 km upwind, does not see the start**: the paired
  change is within 0.2% in every case.
- **In the first 5 km the wide source changes at 0.45 m s⁻¹**, by +1.5% in
  `near` and `stable_low` and −0.1% in `low`. In `near` the forward rises with
  $\sigma_m$ as the stationary backward run does (from 0.1 to 0.45 m s⁻¹: +2.0% ±
  0.5% forward, +2.5% backward): velocities that differ between particles spread
  the arrival times along the wind, and from rest they do not yet. In
  `stable_low` the forward does not change with $\sigma_m$ (0.0% ± 0.2% from 0 to
  0.45 m s⁻¹, where the stationary backward run rises by 1.5%), and
  most of the backward change is something else: an aliasing of the cell edges
  against the particles' own spacing. The backward particles leave a point at
  step boundaries into a steady uniform wind, so at every step boundary they
  stand near multiples of $U\Delta t$ = 300 m from the receptor; the trapezoid
  deposit counts half of each step at each of its ends
  ([physics.md](physics.md), known limitations: single crossings), and where
  the horizontal turbulence is weak the edge of the receptor's cell (984 m)
  falls between two of those positions. Per column of cells
  (`scripts/validation/meander_start/cell_profile.py`, CPU, 400,000 particles
  per run, footprint summed across the wind and over ages):

| km upwind of the receptor | σ_m = 0 | σ_m = 0.45 m/s, stationary start | change |
|---|---|---|---|
| −0.98 to 0.98 | 165.71 | 159.65 | −3.66% ± 0.04% |
| 0.98 to 2.95 | 234.08 | 246.59 | +5.35% ± 0.10% |
| 2.95 to 4.92 | 202.20 | 196.43 | −2.85% ± 0.07% |
| 4.92 to 6.89 | 164.91 | 166.96 | +1.24% ± 0.16% |
| 6.89 to 8.86 | 147.74 | 147.52 | −0.15% ± 0.08% |
| 8.86 to 10.82 | 133.61 | 133.43 | −0.13% ± 0.17% |

  With no meander the receptor's column holds 3.8% more than when the particles'
  positions are spread by a stationary 0.45 m s⁻¹ meander, and the next column
  5.1% less; from rest at 0.45 m s⁻¹ the first two columns are still 3.5% high
  and 2.9% low. The downwind band is the second and third rows: 1.5% less with
  no meander than with the stationary one. So up to about 1.5 points of
  `stable_low`'s −2.5% downwind residual are this aliasing, a property of the
  synthetic case (steady uniform wind, weak turbulence, one point receptor), not
  of the meander start.

**Where the no-meander residual came from (task MEANDERFIX, 19 Dec 2026).**
Three parts, each measured with σ_m = 0 at 32 sub-steps (records in
`outputs/agents/MEANDERFIX/residual/`, not in git; `residual_study.py fwd|bwd|table` in
`scripts/validation/meander_start/`).

- **Most of the flank residual, and `low`'s +3%: the forward read the column
  300 m downwind of where the backward reads it.** A step reads $h$ after its
  advection: forward in time that is the step's end, backward its start
  (HXREC's point (i) above). Unshifted, the forward plume meets the change in
  $h$ of `near` and `low` $U\Delta t$ early, so it grows wider across the wind
  (more of it in the deep layer's larger $\sigma_v T_{Lv}$) and, at the 5–15 m
  inlet, is diluted earlier. Moving the forward read back by $U\Delta t$ (the
  same random numbers, so paired particle by particle; 2 million per band)
  changes the forward by, upwind: `near` wide −1.13% ± 0.13%, axis −0.85% ±
  0.14%, flank −4.33% ± 0.48%; `low` wide +2.14% ± 0.41%, axis +2.62% ± 0.43%,
  flank −3.46% ± 1.42%; downwind under 0.05%. Against the same backward runs
  the upwind residuals become `near` −0.84% ± 0.25% (wide), −0.72% ± 0.26%
  (axis), −2.20% ± 0.87% (flank), and `low` +0.45% ± 0.53%, +0.33% ± 0.56%,
  +1.98% ± 2.04%. With $h$ = 1,000 m everywhere (`near_uniform`,
  `low_uniform`) the flank is within noise of the wide source with no shift
  at all: −2.36% ± 0.62% against −1.65% ± 0.23%, and +0.17% ± 1.51% against
  +0.77% ± 0.59%. The shift removes the offset between the two directions, not
  the model's own error: if the continuous answer lies between the two reads,
  the backward model is about half the old residual from it (argued, as in
  HXREC; the column is read once per outer step, an $O(U\Delta t \cdot \partial h/\partial x)$
  splitting error, HXREC open issue (2)).
- **`stable_low` downwind: the point release's lattice.** Spreading each
  backward release uniformly along $x$ over 600 m ($2U\Delta t$; the forward's
  box made the same width) changes the backward prediction by +1.93% ± 0.01%
  downwind and +0.02% ± 0.01% upwind (same seed, paired by member; CPU, 8 ×
  25,000), and the forward by −0.23% ± 0.17% (box 600 m against 500 m, same
  particles). The downwind residual goes from −2.27% ± 0.40% to −0.39% ±
  0.40% at that size.
- **What is left: about −1% to −2% for the 650–750 m inlet,** with $h$ uniform
  too (`near_uniform` −1.65% ± 0.23% upwind, −2.35% ± 0.60% downwind), the
  same in every row. It is HXREC's open issue (3). It is not a sub-step
  error upwind: at 64 sub-steps (seed 2, fixed harness) `near` is −0.98% ±
  0.30% (wide) and the backward prediction changes from 32 by +0.14% ±
  0.40% (same seed, by member); downwind −1.48% ± 0.57%, a change of
  +0.55% ± 0.47%, not resolved (RERUN above found +1.07% ± 0.05% over two
  seeds). It does not grow
  toward $h$, so the boundary-layer top is not implicated at this resolution:
  with the inlet at 300–400 m, −1.6% ± 0.6% upwind and −2.3% ± 0.5% downwind;
  at 900–1,000 m, −0.9% ± 0.8% upwind (CPU, $h$ uniform, 8 × 25,000 backward
  and 200,000–400,000 forward particles per band, one to three seeds). Not
  resolved here.

The harness now does both (`forward_rows` reads $h$ $U\Delta t$ upwind by
default; `backward_run` spreads the releases over the forward's 600 m box,
`SEGMENT_M`; `run_synthetic.py` records both as conventions, so its records do
not pool with the earlier ones). With both, per case:

| case | source | before (the table above) | after, seed 2 | seed 1: forward shift only, point release |
|---|---|---|---|---|
| near | upwind/wide | −1.96% ± 0.25% | −0.89% ± 0.32% | −0.84% ± 0.25% |
| | upwind/axis | −1.57% ± 0.26% | −0.86% ± 0.32% | −0.72% ± 0.26% |
| | upwind/flank | −6.43% ± 0.82% | −1.30% ± 1.07% (seed 3: −2.64% ± 0.99%) | −2.20% ± 0.87% |
| | downwind/wide | −2.33% ± 0.60% | −1.95% ± 0.43% | −2.29% ± 0.60% |
| low | upwind/wide | +2.61% ± 0.55% | +0.26% ± 0.52% | +0.45% ± 0.53% |
| | upwind/axis | +2.96% ± 0.58% | +0.17% ± 0.53% | +0.33% ± 0.56% |
| | upwind/flank | −1.54% ± 1.93% | +1.34% ± 1.91% | +1.98% ± 2.04% |
| | downwind/wide | −0.17% ± 0.31% | +0.39% ± 0.30% | −0.18% ± 0.31% |
| stable_low | upwind/wide | −0.53% ± 0.21% | −0.39% ± 0.22% (seeds 1–2: −0.44% ± 0.15%) | — |
| | downwind/wide | −2.49% ± 0.13% | −0.30% ± 0.13% (seeds 1–2: −0.27% ± 0.09%) | — |

(GPU, 32 sub-steps, 8 × 250,000 backward and 2,000,000 forward particles per
band; the seed-2 runs share no random numbers with the earlier ones. Without the
shift, seed 2 gives `near` flank −6.21% ± 1.01% and `low` upwind wide
+2.38% ± 0.53%, reproducing the earlier seed.) The rows of each case now agree
with one another within their noise, except perhaps the `near` flank: its
share of the wide source, backward over forward, is −1.37% ± 0.85%,
−0.41% ± 0.96% and −1.85% ± 0.92% in three independent runs after the shift
(seeds 1–3; −1.24% ± 0.52% pooled) and −2.44% ± 0.90% at 64 sub-steps, against
about −4.5% before it. So the column read explains about 70% of the flank
residual; a remainder of a point or so in the case with $h$ varying is
probably real and is not explained (the shift reverses only the mean
advection's offset, not the step's own turbulent displacement, about 60 m;
argued, not tested). Otherwise what remains is a common offset, about
−0.9% upwind and −2% downwind for the 650–750 m inlet and −0.3 to −0.4% for
`stable_low`. With the meander on, the same harness gives, for `near` at
σ_m = 0.45 m s⁻¹ (seed 3), stationary start against the forward: −0.84% ±
0.24% (wide), −0.84% ± 0.30% (axis), −0.86% ± 0.48% (flank) upwind; zero
start +8.30% ± 0.32% (axis) and −22.82% ± 0.36% (flank). The earlier table had
−1.64% and −2.97% for the stationary start in those rows, against a
no-meander residual that differed between them by 5 points; here the
stationary start puts each row at the case's common offset within half a per
cent, which is the check the earlier table could not make.

**Real meteorology, paired (measured).**
`scripts/validation/meander_start/run_real_pairs.py`: the smoke configuration
(Hanna with the meander, Emanuel convection, the January 2024 EUROPE store,
GPU, eager), hourly time-ago bins, four one-hour releases per date, Mace Head
at 10 m and Tacolneston at 185 m at 02:00 UTC (night) and 13:00 UTC (day),
100,000 particles per release sample, 24 hourly age bins. A pair is one release
sample run with both starts from one seed; a run with five members holds five
independent samples of every release. The 0–40 m footprint is summed over the
receptor's cell and over rings of cells around it (Chebyshev distance), and
(stationary − zero)/zero is the ratio of the sums over the pairs, with the
standard error of that ratio. The two dates differ in how much the meander
could matter:

| date | release | wind at the lowest model level in the 4 h before (m s⁻¹) | boundary-layer height (m) | σ_m at the inlet height, the two nearest samples (m s⁻¹) |
|---|---|---|---|---|
| 5 Jan | Mace Head, night | 7.3–7.7 | 790–850 | 0.19–0.20 |
| | Tacolneston, night | 1.8–4.9 | 160–540 | 0.45–0.68 (the month's maximum there) |
| | Mace Head, day | 7.2–8.9 | 770–900 | 0.19–0.21 |
| | Tacolneston, day | 4.9–5.2 | 730–800 | 0.23–0.35 |
| 15 Jan | Mace Head, night | 5.0–5.8 | 910–1,080 | 0.19 |
| | Tacolneston, night | 4.7–5.2 | 580–610 | 0.08–0.10 |
| | Mace Head, day | 2.6–3.9 | 690–810 | 0.13–0.18 |
| | Tacolneston, day | 5.5–7.2 | 950–1,120 | 0.13–0.18 |

On the output grid of the shipped configurations (cells of 0.352° × 0.234°,
about 23 × 26 km at the sites):

2024-01-05: 5 pairs (seed 1 × 5 members), 100,000 particles per release sample, europe grid. (stationary − zero)/zero ± one standard error (share of the release's footprint):

| region | MHD_night | TAC_night | MHD_day | TAC_day |
|---|---|---|---|---|
| receptor cell | +0.01% ± 0.02% (13.2%) | +0.49% ± 0.04% (2.9%) | +0.01% ± 0.01% (10.8%) | −0.03% ± 0.01% (4.5%) |
| ring 1 | −0.30% ± 0.03% (8.1%) | −0.07% ± 0.07% (13.5%) | +0.09% ± 0.10% (5.3%) | −0.07% ± 0.04% (3.2%) |
| rings 2–3 | −0.03% ± 0.08% (7.8%) | −0.12% ± 0.03% (20.5%) | −0.00% ± 0.05% (6.0%) | +0.00% ± 0.08% (5.6%) |
| rings 4–10 | −0.01% ± 0.03% (19.6%) | +0.08% ± 0.03% (17.8%) | +0.02% ± 0.03% (17.9%) | +0.04% ± 0.05% (17.2%) |
| beyond 10 | +0.01% ± 0.07% (51.3%) | −0.02% ± 0.09% (45.2%) | −0.05% ± 0.05% (60.0%) | −0.02% ± 0.08% (69.5%) |
| total | −0.02% ± 0.04% (100.0%) | −0.02% ± 0.04% (100.0%) | −0.02% ± 0.02% (100.0%) | −0.01% ± 0.06% (100.0%) |

Hourly cells (receptor cell, ring 1, rings 2–3 and the total, time-ago bins 0–5, cells with at least 0.2% of the footprint): 58 cells, 14 beyond 2 standard errors and 10 beyond 3 (about 7 and 2 expected with no effect, from Student's t with 4 degrees of freedom); largest change TAC_night, rings 2–3, bin 1: +2.70% ± 0.42%.

2024-01-15: 6 pairs (seed 1; seed 11 × 5 members), 100,000 particles per release sample, europe grid. (stationary − zero)/zero ± one standard error (share of the release's footprint):

| region | MHD_night | TAC_night | MHD_day | TAC_day |
|---|---|---|---|---|
| receptor cell | −0.03% ± 0.01% (19.7%) | +0.03% ± 0.02% (4.9%) | +0.01% ± 0.01% (22.1%) | +0.03% ± 0.02% (6.3%) |
| ring 1 | −0.05% ± 0.02% (12.5%) | +0.07% ± 0.03% (6.5%) | −0.04% ± 0.04% (11.1%) | +0.04% ± 0.10% (4.5%) |
| rings 2–3 | +0.05% ± 0.07% (10.8%) | +0.05% ± 0.05% (9.5%) | −0.09% ± 0.13% (14.2%) | −0.05% ± 0.10% (7.3%) |
| rings 4–10 | +0.05% ± 0.07% (15.3%) | +0.05% ± 0.06% (37.7%) | −0.13% ± 0.05% (17.4%) | −0.07% ± 0.05% (22.5%) |
| beyond 10 | +0.01% ± 0.05% (41.7%) | +0.03% ± 0.05% (41.5%) | +0.16% ± 0.07% (35.3%) | −0.12% ± 0.03% (59.3%) |
| total | +0.00% ± 0.03% (100.0%) | +0.04% ± 0.02% (100.0%) | +0.02% ± 0.03% (100.0%) | −0.09% ± 0.02% (100.0%) |

Hourly cells (receptor cell, ring 1, rings 2–3 and the total, time-ago bins 0–5, cells with at least 0.2% of the footprint): 57 cells, 6 beyond 2 standard errors and 2 beyond 3 (about 6 and 2 expected with no effect, from Student's t with 5 degrees of freedom); largest change MHD_day, ring 1, bin 4: +1.10% ± 0.22%.

Tacolneston, night of 5 January, by hourly time-ago bin (bin k: k to k + 1 h before the end of the release hour; the bracket is the cell's share of the release's 0–40 m footprint; — under 0.2%):

| region | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 | bin 5 |
|---|---|---|---|---|---|---|
| receptor cell | +0.03% ± 0.07% (2.3%) | +2.20% ± 0.11% (0.6%) | — | — | — | — |
| ring 1 | −0.05% ± 0.08% (1.9%) | −0.31% ± 0.06% (9.5%) | +0.96% ± 0.23% (2.1%) | — | — | — |
| rings 2–3 | — | +2.70% ± 0.42% (0.2%) | −0.13% ± 0.13% (6.2%) | −0.39% ± 0.08% (9.4%) | +0.17% ± 0.07% (4.2%) | +1.41% ± 0.75% (0.4%) |
| total | −0.01% ± 0.04% (4.2%) | −0.09% ± 0.05% (10.4%) | +0.15% ± 0.08% (8.3%) | −0.15% ± 0.07% (10.0%) | −0.04% ± 0.03% (7.5%) | −0.03% ± 0.11% (4.8%) |

On a fine grid (`--grid fine`: cells of 0.04° × 0.025°, about 2.7 × 2.8 km, over
14° W–6° E, 49–57° N; the rings are then 2.8 km wide, so "beyond 10" starts
about 29 km from the receptor):

2024-01-05: 5 pairs (seed 1 × 5 members), 100,000 particles per release sample, fine grid. (stationary − zero)/zero ± one standard error (share of the release's footprint):

| region | MHD_night | TAC_night | MHD_day | TAC_day |
|---|---|---|---|---|
| receptor cell | +0.15% ± 0.01% (8.7%) | +32.57% ± 0.32% (0.0%) | +0.02% ± 0.01% (7.9%) | −0.35% ± 0.36% (0.0%) |
| ring 1 | −0.19% ± 0.03% (7.0%) | +2.12% ± 0.13% (2.1%) | −0.14% ± 0.01% (7.7%) | +0.06% ± 0.04% (1.2%) |
| rings 2–3 | +0.07% ± 0.08% (5.4%) | −0.98% ± 0.05% (7.7%) | +0.09% ± 0.03% (6.8%) | −0.01% ± 0.02% (3.8%) |
| rings 4–10 | −0.34% ± 0.05% (11.4%) | +0.19% ± 0.07% (17.7%) | +0.15% ± 0.10% (9.7%) | −0.05% ± 0.03% (8.7%) |
| beyond 10 | −0.07% ± 0.04% (67.5%) | −0.03% ± 0.02% (72.5%) | +0.03% ± 0.01% (67.9%) | −0.01% ± 0.05% (86.3%) |
| total | −0.08% ± 0.03% (100.0%) | −0.02% ± 0.03% (100.0%) | +0.03% ± 0.01% (100.0%) | −0.02% ± 0.05% (100.0%) |

Hourly cells (receptor cell, ring 1, rings 2–3 and the total, time-ago bins 0–5, cells with at least 0.2% of the footprint): 43 cells, 18 beyond 2 standard errors and 12 beyond 3 (about 5 and 2 expected with no effect, from Student's t with 4 degrees of freedom); largest change TAC_night, ring 1, bin 1: +3.94% ± 0.23%.

2024-01-15: 5 pairs (seed 11 × 5 members), 100,000 particles per release sample, fine grid. (stationary − zero)/zero ± one standard error (share of the release's footprint):

| region | MHD_night | TAC_night | MHD_day | TAC_day |
|---|---|---|---|---|
| receptor cell | +0.03% ± 0.01% (14.7%) | −0.00% ± 1.11% (0.0%) | −0.13% ± 0.00% (18.7%) | +5.29% ± 0.45% (0.0%) |
| ring 1 | −0.02% ± 0.04% (6.3%) | +0.01% ± 0.07% (0.3%) | +0.40% ± 0.01% (5.6%) | −0.30% ± 0.03% (1.9%) |
| rings 2–3 | −0.11% ± 0.04% (7.6%) | +0.02% ± 0.04% (1.7%) | +0.06% ± 0.03% (5.6%) | +0.13% ± 0.02% (3.6%) |
| rings 4–10 | −0.07% ± 0.02% (15.9%) | +0.03% ± 0.01% (6.8%) | −0.14% ± 0.03% (12.2%) | +0.07% ± 0.06% (7.9%) |
| beyond 10 | +0.02% ± 0.04% (55.5%) | +0.05% ± 0.01% (91.3%) | −0.07% ± 0.04% (57.9%) | −0.04% ± 0.06% (86.5%) |
| total | −0.01% ± 0.02% (100.0%) | +0.05% ± 0.01% (100.0%) | −0.05% ± 0.02% (100.0%) | −0.03% ± 0.05% (100.0%) |

Hourly cells (receptor cell, ring 1, rings 2–3 and the total, time-ago bins 0–5, cells with at least 0.2% of the footprint): 42 cells, 14 beyond 2 standard errors and 8 beyond 3 (about 5 and 2 expected with no effect, from Student's t with 4 degrees of freedom); largest change MHD_day, ring 1, bin 0: +0.58% ± 0.05%.

Tacolneston, night of 5 January, fine grid, by hourly time-ago bin:

| region | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 | bin 5 |
|---|---|---|---|---|---|---|
| receptor cell | — | — | — | — | — | — |
| ring 1 | +1.44% ± 0.11% (1.5%) | +3.94% ± 0.23% (0.6%) | — | — | — | — |
| rings 2–3 | −0.72% ± 0.06% (3.6%) | −1.21% ± 0.08% (4.1%) | — | — | — | — |
| total | −0.01% ± 0.04% (6.8%) | −0.09% ± 0.05% (16.9%) | +0.15% ± 0.08% (13.5%) | −0.15% ± 0.07% (16.3%) | −0.04% ± 0.03% (12.1%) | −0.03% ± 0.11% (7.8%) |

**Single cells.** A ring sums the cells around the receptor, so a plume that is
too narrow shows in it only by its ends: the cells under the axis and the cells
beside it change in opposite senses and cancel. `run_real_pairs.py --cells`
reads the stores kept from the paired runs and compares single output cells
(0–40 m, all ages summed), for the cells that each hold at least 0.5% of the
release's footprint: the root mean square of the paired change
$d$ = (stationary − zero)/zero over those cells, the root mean square of its
standard errors, and the part of the first beyond the second. `jan05` is the
shipped grid; the `fine` directories are the 2.8 km grid, also
summed in blocks of 3 × 3 (8 km) and 9 × 9 cells (25 km, about the shipped
grid's cell; shares are then of the footprint inside the fine grid's domain).

jan05: 5 pairs with kept stores. Cells holding at least 0.5% of the release's 0–40 m footprint (zero start, all ages); d = (stationary − zero)/zero of one cell. With no effect, 12% of cells would lie beyond 2 standard errors and 4% beyond 3 (Student's t, 4 degrees of freedom).

| release | cells summed | cells | their share | rms d | rms s.e. | rms d beyond noise | beyond 2 s.e. | beyond 3 s.e. | largest d ± s.e. (share) |
|---|---|---|---|---|---|---|---|---|---|
| MHD_night | 1 × 1 | 60 | 90% | 0.33% | 0.30% | 0.14% | 10 | 5 | −1.16% ± 0.44% (0.8%) |
| TAC_night | 1 × 1 | 12 | 40% | 2.00% | 0.32% | 1.98% | 9 | 7 | +6.18% ± 0.29% (1.4%) |
| MHD_day | 1 × 1 | 60 | 92% | 0.23% | 0.24% | 0.00% | 4 | 0 | −0.87% ± 0.45% (1.1%) |
| TAC_day | 1 × 1 | 57 | 87% | 0.36% | 0.57% | 0.00% | 5 | 1 | −1.07% ± 0.28% (2.0%) |

jan15_fine: 5 pairs with kept stores. Cells holding at least 0.5% of the release's 0–40 m footprint (zero start, all ages); d = (stationary − zero)/zero of one cell. With no effect, 12% of cells would lie beyond 2 standard errors and 4% beyond 3 (Student's t, 4 degrees of freedom).

| release | cells summed | cells | their share | rms d | rms s.e. | rms d beyond noise | beyond 2 s.e. | beyond 3 s.e. | largest d ± s.e. (share) |
|---|---|---|---|---|---|---|---|---|---|
| MHD_night | 1 × 1 | 30 | 58% | 1.51% | 0.34% | 1.47% | 21 | 19 | +4.60% ± 0.49% (0.7%) |
| MHD_night | 3 × 3 | 30 | 81% | 0.38% | 0.27% | 0.26% | 7 | 4 | +1.28% ± 0.30% (0.9%) |
| MHD_night | 9 × 9 | 16 | 98% | 0.12% | 0.13% | 0.00% | 3 | 0 | +0.26% ± 0.27% (5.0%) |
| TAC_night | 1 × 1 | 7 | 5% | 0.29% | 0.07% | 0.28% | 4 | 4 | −0.49% ± 0.04% (0.8%) |
| TAC_night | 3 × 3 | 26 | 24% | 0.34% | 0.36% | 0.00% | 2 | 1 | −0.92% ± 0.26% (0.5%) |
| TAC_night | 9 × 9 | 60 | 94% | 0.36% | 0.50% | 0.00% | 3 | 0 | +1.03% ± 0.72% (0.8%) |
| MHD_day | 1 × 1 | 34 | 51% | 1.31% | 0.51% | 1.20% | 17 | 14 | +5.01% ± 0.13% (0.5%) |
| MHD_day | 3 × 3 | 32 | 81% | 0.47% | 0.43% | 0.17% | 8 | 4 | −0.89% ± 0.21% (3.2%) |
| MHD_day | 9 × 9 | 20 | 99% | 0.34% | 0.32% | 0.12% | 2 | 1 | −0.82% ± 0.50% (1.2%) |
| TAC_day | 1 × 1 | 11 | 10% | 1.03% | 0.20% | 1.01% | 8 | 8 | −1.99% ± 0.10% (0.5%) |
| TAC_day | 3 × 3 | 17 | 22% | 0.45% | 0.27% | 0.36% | 4 | 2 | −1.24% ± 0.28% (0.5%) |
| TAC_day | 9 × 9 | 62 | 91% | 0.70% | 0.61% | 0.35% | 6 | 4 | +3.02% ± 0.49% (0.8%) |

Tacolneston, night of 5 January, shipped grid: the twelve cells with the largest
share. The backward plume runs east and then south-east. With the stationary
start the cells along it lose about 1% and the cell beside it at (+39, −15)
gains 6%; four more cells on its sides, each with 0.3–0.5% of the footprint and
so below this table, gain 2–5% (± 0.5–0.9%). That is the pattern of a plume
made wider:

| east | north | share | d ± s.e. |
|---|---|---|---|
| +15 | +11 | 13.5% | −0.18% ± 0.07% |
| +39 | +11 | 7.1% | −1.07% ± 0.11% |
| +63 | −15 | 4.5% | −1.41% ± 0.20% |
| +63 | +11 | 3.5% | −0.92% ± 0.24% |
| −9 | +11 | 2.9% | +0.49% ± 0.04% |
| +63 | −41 | 2.0% | −0.31% ± 0.22% |
| +87 | −15 | 1.5% | −0.92% ± 0.23% |
| +39 | −15 | 1.4% | +6.18% ± 0.29% |
| +87 | −41 | 1.2% | −1.22% ± 0.34% |
| +63 | −67 | 1.0% | −0.36% ± 0.48% |
| +87 | −67 | 0.8% | −1.62% ± 0.59% |
| +63 | −93 | 0.6% | −0.73% ± 0.46% |

**Reading.**

- The zero start under-disperses the meander by a known amount (derived, for
  a uniform $\sigma_m$): a displacement variance
  $(\sigma_m\tau_m)^2(1 - e^{-t/\tau_m})^2$ is missing in each horizontal
  direction, reached within a few $\tau_m$ and constant after. That it stays
  for the rest of a run on real meteorology, where $\sigma_m$ varies along the
  path, is argued from that derivation, not measured. In the synthetic rows the
  stationary start removes the zero start's error down to the residual each
  case has with no meander (up to 6%); it is not tested more closely than that.
- Sums over rings of cells hide most of it. On the shipped grid they change by
  less than 0.2% on 15 January; the largest ring change is +0.49% ± 0.04%, in
  Tacolneston's own cell on the night of 5 January.
- Single cells show it. On the shipped grid, on the night of 5 January at
  Tacolneston (the month's largest $\sigma_m$ there, 1.8–4.9 m s⁻¹ of wind, a
  boundary layer of 160–540 m), the twelve cells that hold 40% of the footprint
  change by 2.0% root mean square (standard errors 0.3%): about −1% along the
  plume and up to +6.2% ± 0.3% beside it. The other three releases of that day
  show at most 0.14% beyond their noise. On 15 January, in blocks of
  25 km, at most 0.35% beyond the noise.
- On cells of 2.8 km a day of ordinary $\sigma_m$ (15 January, 0.08–0.19 m s⁻¹)
  shows it: the cells with at least 0.5% of the footprint change by 1.0–1.5%
  root mean square at Mace Head (night and day) and at Tacolneston by day,
  0.3% at Tacolneston by night, and single cells by up to 5%. In blocks of
  8 km that falls to between 0 and 0.4% beyond the noise.
- So the cost is set by $\sigma_m\tau_m$ (0.1–0.2 km usually, 0.7–0.8 km at the
  99th percentile of $\sigma_m$) against the width of the plume and of the
  cells: under the noise of these runs for cells of 25 km on 15 January, one to
  several per cent per cell on a kilometre-scale grid, and on the shipped grid
  when $\sigma_m$ is large and the plume narrow.
- **What the real-meteorology numbers rest on.** Two dates, four releases
  each, and one seed per date and grid: the five pairs of a table are the five
  members of one run (15 January on the shipped grid has one more pair, from a
  separate run). "A day of ordinary $\sigma_m$" is one day. The largest cell of
  a table is the most extreme of 7 to 62, so its own standard error overstates
  how sure it is; for the cells quoted here (21 and 38 standard errors) that
  does not matter.
- **The standard errors.** With five pairs a standard error has 4 degrees of
  freedom, so intervals take Student's t: 95% is ±2.8 standard errors (±2.6
  with six pairs), and the counts beyond 2 and 3 standard errors are given with
  what chance alone would produce. The members of one GPU run are independent
  samples. The independent review of this study measured it: six further GPU
  runs of one release (Mace Head, night of 15 January, static path, seeds 1–6,
  five members of 100,000 particles; the reviewer's records,
  `outputs/agents/MEANDER/review/gpu_static/`) give a ratio of between-run to
  within-run variance of 1.17, 0.96, 0.63, 0.65 and 0.71 for the receptor
  cell, ring 1, rings 2–3, rings 4–10 and the total (5 and 24 degrees of
  freedom; 1 is independence), and a member scatter of 0.42% in ring 1. One
  group in this study's own runs looked otherwise and is a rare low draw: in
  ring 1 of that release the five members of seed 11 agree to 0.055%, while
  the separate runs of seeds 1 and 2 lie +0.48% and −0.52% from them, which is
  what a scatter of 0.42% gives. A five-member spread that small has a
  probability of about 6 × 10⁻⁴ and was found among 40 comparisons; the review
  found the same spread in the separately executed fine-grid run of seed 11,
  so it belongs to that seed's draws. For the paired changes, the one separate
  pair against the five members gives a root mean square of 1.78 member
  standard deviations over 64 cells (20 ring sums and 44 hourly bins), where
  1.55 is expected with the error of the members' mean included; the review,
  with the summary's 57 hourly cells, gets 1.85. The cells are correlated, so
  this is weak evidence, of at most a factor of about 1.2 in the standard
  errors.
- **Limits of MEANDER's tests of the start**, both closed by MEANDERFIX: the
  start was not tested under `torch.compile` (every paired run here was eager),
  and the unit tests had no wind, so they could not tell whether $\sigma_m$ is
  read at the particle before or after the step's advection.
- By default the meander starts at zero. Whether to turn the option on is set
  out in the proposed decision 0040.

**The option, measured (task MEANDERFIX, 19 Dec 2026).**

*The displacement against its analytic value, through the production run path*
(`test_meander_start.paired_meander_displacements`; `run_synthetic.py OUT
--analytic CASE --sigma 0.3 --n-back 200000 --seed 5 --n-substeps 32`, CPU;
records `outputs/agents/MEANDERFIX/synthetic/analytic_*.json`). In horizontally
uniform steady meteorology nothing a particle does depends on x or y, and the
meander noise is drawn whether $\sigma_m$ is 0 or not, so a run with a prescribed
uniform $\sigma_m$ and the same seed's run with $\sigma_m = 0$ differ per
particle by exactly the meander displacement. After the 90 steps that every
particle takes, its variance (pooled over x and y) is compared with the discrete
OU value of each start, $\Delta t^2\sum_{i,j}\mathrm{Cov}(u_i, u_j)$ with
$\mathrm{Cov} = \sigma_m^2 a^{|i-j|}$ from $N(0, \sigma_m^2)$ and
$\sigma_m^2 a^{|i-j|}(1 - a^{2\min(i,j)})$ from rest. Release 0 starts at the
run's first node; release 1 waits 10 steps inactive. 200,000 particles per
release, so one standard error of the pooled variance is 0.22%:

| start (option) | release | variance (km²) | analytic, this start | analytic, the other start | measured / analytic − 1 |
|---|---|---|---|---|---|
| stationary (on) | 0 | 1.1948 | 1.1956 | 0.9410 | −0.07% |
| stationary (on) | 1 | 1.1965 | 1.1956 | 0.9410 | +0.07% |
| zero (off) | 0 | 0.9400 | 0.9410 | 1.1956 | −0.11% |
| zero (off) | 1 | 0.9391 | 0.9410 | 1.1956 | −0.20% |

Each start matches its own formula within one standard error and is 21–27%
(about 100 standard errors) from the other's. The meander displacement is
uncorrelated with the rest of the motion (|r| ≤ 0.003 with the σ_m = 0 run's
cross-wind displacement) and moves nothing vertically (heights equal to 0.4 mm
at the 99th percentile). The stable case (`stable_low`) and a horizontally
uniform unstable one give the same variances to the digits shown: the
displacement is the meander's alone, from the same draws, whatever the
small-scale turbulence does, so the two cases are one check, not two. This
test is not limited by the forward/backward harness's residual. The default
suite runs it at 20,000 particles (`test_run_meander_displacement_is_the_analytic_ou_one`,
tolerance 4 standard errors).

*Real meteorology, four nights (task MEANDERFIX).* The nights were chosen by a
rule fixed before any run, from the meteorology alone: the nights of highest $\sigma_m$
(5 Jan, highest at Tacolneston, and 22 Jan, highest at Mace Head 10 m, from the
earlier $\sigma_m$ record), then at least as many others from the fixed list 15,
27, 9, 21 Jan. The setup is MEANDER's: the smoke configuration, night releases
02:00–03:00 UTC at MHD 10 m and TAC 185 m, 24 h back, the shipped 0.25° grid, and
5 members per release. Each night is a pair with the option off and on, using the
same seed (21) and the new random stream (keyed by batch at the time; the start
is now keyed by release, which leaves its distribution unchanged, so these
records were not rerun). Members have 100,000 particles per
release on the GPU (eager). 27 Jan ran on the CPU with 20,000 particles, because
the GPU budget was spent. Its pair is still paired; it is just noisier.

The cell columns count the 0.25° cells holding at least 0.5% of the release's
0–40 m footprint, and $d$ is (on − off)/off. The inversion-quantity columns cover
five quantities: the domain total, a British Isles box, footprint × a 100 km
Gaussian about London, × a 50 km Gaussian about the receptor, and × a smooth
random field. For each night they give the largest $|d|$ among the five with its
standard error. Standard errors are from the 5 members (4 degrees of freedom:
3 s.e. has p ≈ 0.04, so 1–3 of 50–60 cells beyond 3 s.e. is chance).

| night | release | receptor cell | cells | rms d beyond noise | beyond 3 s.e. | largest cell | largest inversion-quantity d |
|---|---|---|---|---|---|---|---|
| 5 Jan (H) | MHD | −0.01% ± 0.02% | 61 | 0.00% | 3 | +1.24% ± 0.71% | −0.088% ± 0.012% (box) |
| 5 Jan (H) | TAC | +0.42% ± 0.10% | 12 | 1.93% | 9 | +5.93% ± 0.28% | +0.319% ± 0.036% (box) |
| 22 Jan (H) | MHD | +0.01% ± 0.01% | 50 | 0.27% | 3 | −2.51% ± 0.62% | +0.01% |
| 22 Jan (H) | TAC | +0.07% ± 0.05% | 6 | 0.05% | 0 | −0.20% ± 0.13% | −0.07% (total) |
| 15 Jan | MHD | +0.02% ± 0.00% | 54 | 0.19% | 3 | −1.14% ± 0.23% | +0.018% ± 0.022% |
| 15 Jan | TAC | −0.00% ± 0.01% | 56 | 0.00% | 1 | −1.34% ± 0.45% | +0.016% ± 0.017% |
| 27 Jan (CPU) | MHD | −0.04% ± 0.02% | 58 | 0.10% | 2 | −2.12% ± 0.81% | −0.015% ± 0.074% (total) |
| 27 Jan (CPU) | TAC | +0.23% ± 0.77% | 37 | 0.00% | 1 | −1.63% ± 0.56% | +0.098% ± 0.034% (London) |

What was expected beforehand, and how it came out:

- **Ordinary nights: per-cell changes ≤ 0.3% rms beyond noise, ring sums within 0.2%.** Met.
- **Nights of high $\sigma_m$: about 2% rms beyond noise, with single cells up to about 6%.**
  - Met on 5 Jan at TAC: it repeats MEANDER's seed-1 result (+0.49%, 2.00%, +6.18%) with draws that share nothing with it.
  - Not met on 22 Jan at MHD, which gave 0.27%. The zero start's deficit scales as $\sigma_m^2$, and that night's $\sigma_m$ (0.29 m s⁻¹) is half of 5 Jan's at TAC (0.57), so about 0.5% was the better expectation (*derived*); the expectation was mis-calibrated, since the rule's night of highest $\sigma_m$ at MHD is only 1.5 times MHD's median. The rest of the gap (strong winds, a plume wide compared with $\sigma_m\tau_m$) is *argued*, with no wind or plume-width number.
- **Regional sums and smooth-field quantities: change ≤ 0.2%.** Met everywhere except one case: the British Isles box for TAC on 5 Jan, at +0.319% ± 0.036%.
  - The box's east edge (2° E) is 60 km from Tacolneston, so it cuts the plume as a cell edge does.
  - Some of the changes are systematic: on 5 Jan the box at TAC (+0.319% ± 0.036%) and at MHD (−0.088% ± 0.012%), and MHD's 50 km Gaussian (−0.085% ± 0.020%). Their signs differ by site and night, so they are not one bias. They are shifts of the mean, which an inversion's many releases do not average away, so they are stated as such and not compared with one release's particle noise.
  - The pre-stated threshold for "not small for an inversion" was 0.5% beyond noise. No quantity reached it.

Records: `outputs/agents/MEANDERFIX/real/<date>/` (not in git), with
`run_real_pairs.py --nights DIR ...` for the table and `--summary`, `--cells`,
`--inversion` for each night's detail.

Reproduce: `run_synthetic.py OUT --case C --sigma S --seed N --n-back 250000
--members 8 --n-fwd 2000000 --device cuda` and `--table OUT`;
`run_real_pairs.py OUT --date D --seed N --members 5 --start zero|stationary
--n-particles 100000 [--grid fine] [--keep-store]`, then `--summary OUT`,
`--table OUT` or `--cells OUT [--block 1 3 9] [--list 12]`;
`cell_profile.py OUT --case stable_low --sigma S --start zero|stationary` and
`--compare A.json B.json` (all under `scripts/validation/meander_start/`; one
synthetic run is about 2 min and one real-meteorology run about 9 min on a
GH200, under 5 GiB of device memory).

### A note on scope

The OU and Taylor tests are verified at the **engine** level with prescribed
constant $(\sigma_w, T_L)$, not driven through `HannaScheme.step`. That is
deliberate: Hanna has no homogeneous regime — $T_L$ is intrinsically
height-dependent, which is the very inhomogeneity the Thomson drift corrects — so
the OU/Taylor statistics have no closed form through the assembled scheme. The
scheme's own integration is covered instead by the well-mixed tests (which *are*
inhomogeneous and use the full step) and by the static/dynamic equivalence tests.

---

## 4. Well-mixed and conservation gates

The well-mixed condition is the unifying correctness criterion for this class of
model: almost every bug worth finding — a missing drift term, a bad reflection, a
sign error, too large a timestep — shows up as a violation of it. These run in
CI:

| Test | Asserts |
| --- | --- |
| `test_well_mixed_condition_drift_keeps_uniform_distribution` | the drift term alone preserves a uniform distribution |
| `test_well_mixed_uniformity_in_periodic_turbulence` | uniformity in a periodic domain (rel-RMS < 0.12) |
| `test_v1_well_mixed_hanna_backward_path` | a flat distribution stays flat through the **production backward scheme** at constant $\rho$ — parametrised over both the static and dynamic paths |
| `test_near_surface_well_mixed_at_60_s` (`test_near_surface_well_mixed.py`) | at the shipped $\Delta t = 60$ s and the default sub-step count, a closed boundary layer (lid inside every sub-step) keeps its lowest 5% and its 0–40 m layer within ±0.09 of their well-mixed share, stable, neutral and convective (decision 0027; the code before it gave 1.66–1.79 in the lowest 5% and fails it in all three regimes) |
| `test_uniform_column_stays_uniform_across_the_boundary_layer_top` (`test_bl_top_well_mixed.py`) | at the shipped $\Delta t = 60$ s and the default sub-step count, a column started uniform in $[0, 2h]$, open at $h$ to the free-troposphere closure and closed by a lid at $2h$, keeps each 50 m band from $h - 100$ to $h + 100$ m near uniform and the occupancy continuous across $h$, stable, neutral and convective. Default suite (~2.7 min at 8 threads): stable 60,000 particles, 6 h, records every 5 min from 1 h, band and jump tolerance ±0.08; neutral and convective 40,000 particles, 2 h, records from 15 min, ±0.20. Every tolerance is at least 5.2 seed-to-seed standard deviations from the mean (12 seeds stable, 24 neutral and convective), and PR #69's head fails it in all three regimes (stable by the jump, +0.12; neutral −0.59; convective +3.2) (decision 0028) |
| `test_uniform_column_stays_uniform_across_the_boundary_layer_top_full` (`test_bl_top_well_mixed.py`, slow: `GLIDE_SLOW_TESTS=1`) | the same column at full strength (~8.5 min at 8 threads): 150,000 particles, 6 h, records from 1 h, ±0.08 on every band and the jump in all three regimes; each tolerance at least 5.4 standard deviations from the mean over 12 seeds; PR #69's head and main fail it in all three regimes |
| `test_exchange_across_a_stable_top_is_symmetric` (`test_sigma_floor_gradient.py`) | at the shipped $\Delta t = 60$ s and the default sub-step count, in a steady stable column whose σ_w floor layer (0.68 m) is thinner than the drift stencil (h 400 m, u* 0.45 m s⁻¹, H −60 W m⁻²), the ratio of downward to upward exchange between the 40 m above $h$ and the 160 m below it over 2 h is in the band 0.98–1.32 (decision 0030; about 1.15 is expected at 16 sub-steps, first-order sub-step error; this code 1.07–1.21 over 10 seeds; main 3.5–4.4 and a halved stable gradient 0.66–0.69 fail) |
| `test_drift_stencil_stays_on_the_particles_side_of_h`, `test_interface_crossing_rule_backward`, `test_carry_is_one_in_a_steady_column_and_tracks_a_moving_h` (`test_hanna.py`) | the drift never differences the jump at $h$; the transmission probability, velocity and overshoot scaling and reflection at $h$ in backward time; $u'/\sigma$ carried across steps (decision 0028) |
| `test_v1_density_weighted_well_mixed_with_F2` | a $\rho$-weighted distribution stays $\rho$-weighted under varying $\rho$ |
| `test_hanna_well_mixed_no_runaway_lofting` | no systematic upward drift (this caught the frozen $(1+w'^2/\sigma_w^2)$ factor) |
| `test_reflect_surface_w_flip_resolves_one_way_downward_drift` | the joint $(z, w')$ reflection removes the post-reflection downward bias |
| `test_convection_transition_preserves_mass_distribution_both_directions` | $\mathbf{m}^{\mathsf{T}}P = \mathbf{m}^{\mathsf{T}}$ for the convection matrix and the scheme's own layer masses, forward **and** backward — proved deterministically, not sampled. It does not test where movers are placed, nor those masses against the true air mass; both are wrong in the default ([convection.md §6](convection.md#the-default-and-the-option-against-a-reference)) |
| `test_total_mass_conservation_in_bounds`, `test_static_path_footprint_conservation` | total particle weight and footprint mass conserved |

---

## 5. GPU-capture guards that run on CPU

Two classes of regression silently destroy the CUDA-graph capture and cost a 4–6×
slowdown with no error message. Both are caught without a GPU (see
[architecture.md §5](architecture.md#5-making-the-gpu-work-one-step-one-launch)):

- `test_step_core_traces_as_one_graph_no_breaks` — compiles the per-step core with
  `fullgraph=True, backend="eager"` and raises on any **graph break**.
- `test_step_core_does_not_recompile_per_step` — sets
  `torch._dynamo.config.error_on_recompile` and steps through changing $\alpha$,
  meteorology values and level arrays, raising on any **recompile**.

Both run with the meander on, in both horizontal frames, and with and without
`turbulence.meander.stationary_start` (whose marker is one more input of the core).

Plus `test_compiled_hot_paths_match_eager_and_never_hard_fail`, which enforces
that the compiled path agrees with the eager reference and that a compile failure
degrades to eager rather than killing the run.

---

## 6. What is not validated

**Externally, against other models or observations — everything.** Specifically:

- Quantitative endpoint spread, time–height structure, and column-integrated
  footprint magnitude under the Hanna scheme. The unit tests pin local
  $\sigma$ and $T_L$ values against literature forms and the analytic tests pin
  dispersion against closed-form solutions, but a systematic comparison against
  NAME/FLEXPART on identical release setups has not been completed.
- Free-troposphere transport accuracy. The engine-level OU dispersion that the
  Richardson closure feeds is verified; the closure's own $\sigma$ and $T_L$
  magnitudes are not.
- Convective transport magnitude. The matrix is proven to conserve mass and to keep
  the scheme's own layer masses stationary; whether it moves the *right amount* of mass is
  untested against a reference. Separately, the default placement of movers and its
  bottom-layer mass **fail** the well-mixed criterion in the true air mass (10–40 m gains 2.4%
  to 4.3% per event on real columns); `convection.emanuel.mass_consistent_layers`, off by
  default, meets it ([convection.md §6](convection.md#the-default-and-the-option-against-a-reference)).

**Reciprocity at the defaults.** The forward–backward reciprocity test (§3,
task A6) confirms the backward *sign construction* exactly (pathwise, bit for
bit) and through its sign-flip and interface companions (the straddling-stencil
companion has no power as coded). At the default 32 sub-steps (task A6TABLE,
19 Dec 2026, 8 seeds per steady case; §3) 23 of 40 steady-case runs fail the
plan's criteria: the two surface receptors and the receptor just below a stable
$h$ robustly, through sums 0.7–1.2% off with every seed on the same side (16 of 40
runs fail the sum) and, at the surface receptors, too few agreeing cells. With the
half kick (`turbulence.drift_displacement: half`, off by default, decision 0042
proposed) 7 of 40 fail and the sum fails once; the systematic remaining cell
failures are at the two surface receptors (4 of the 7; the 3 above $h$ are
chance-sized) and come mostly from
the order of advection and turbulence within a step (draft PR #114, an option
off by default). A perfect reciprocal model would fail a single-seed run of the
criterion 7.5–14% of the time at those receptors (the A6TABLE review's double
bootstrap), so one seed per gate cannot separate a case from chance. Which
order the model should use, and the gate itself, are open. The rest of this
paragraph is the earlier state. Beyond the signs it tests the transfer
symmetry of the scheme both directions share, and at 16 sub-steps (the
default until 30 Nov 2026; at the default 32 the moving-$h$ cases pass on 3 of 3
seeds, §3 RERUN) that does not pass the validation plan's criteria in every case: near the
ground by the scheme's near-surface well-mixed error (about 2%), and near a
stable boundary-layer top by the drift defect at the $\sigma_w$ floor that
decision 0030 (merged) addresses; at row level a first-order sub-step
error remains there. The moving-$h$ case, which tests the backward
formulation itself (time-varying meteorology read in reverse, the carry
across a moving $h$), passes in 5 of 6 runs at 64 sub-steps (the sixth by
one cell); at 16 it fails for a surface receptor by the same near-surface
error, and its planted faults (no carry,
met time axis reversed) fail clearly. The emission-pulse case (task PULSE)
reads the written footprint with its documented units and agrees with a
forward tracer to 0.5% at 16 sub-steps and 0.2% at 64; the sub-step count
itself moves that predicted enhancement by −2.2% (16) and −0.7% (32)
against 64. The case with $h$ changing along the wind (task HXREC) adds an
elevated inlet: across the transition the two directions agree to the
outer-step splitting (about 1%; an outer-step error, its order not yet
shown) and a residual of
about 1% that a uniform column shares, while the production zero-velocity
release under-predicts a surface patch 1–5 km upwind of the 700 m inlet by
16%. The slow cases are a release check;
A6 is open (§3).

**Release checklist for reciprocity (A6).** Before sign-off: (1) rerun the
steady cases, the moving-$h$ cases and both moving-$h$ planted faults
together on the final physics (the numbers above predate decision 0035) and
record every verdict, including any "insufficient coverage"; (2) report the
moving-$h$ surface receptor at the default sub-step count (32) explicitly, whatever pytest shows
(it is marked as an expected failure, so a summary line alone would hide it):
its verdict, agreement fraction and sum ratio, and whether the excess
persists; (3) confirm both planted faults still fail on an adequately
sampled comparison; (4) agree the provisional coverage constants (20 cells,
10% excluded sensitivity) and record them in the validation plan; (5) rerun
the emission-pulse case (`test_reciprocity_pulse.py`, slow test and the
sub-step study of `run_pulse.py`) at the release's sub-step count and
report the forward–backward difference and the change against the finer
counts; (6) rerun the horizontal-$h$ case (`test_reciprocity_hx.py`, slow test
and `run_hx.py --summary`) and report, separately, the release-start effect,
the splitting term and the residual.

**Sequencing caveat.** Both the terrain-following coordinate and the move to
native model levels change footprint magnitudes *everywhere*, not only over
mountains — so any comparison run before those landed needs re-running before its
magnitudes are trusted. See [../STATUS.md](../STATUS.md).

---

## 7. Comparing against FLEXPART, NAME and STILT

GLIDE accumulates the footprint **directly onto a configurable target grid**
(`output_grid`), so the usual path is to set the output grid equal to the
reference's grid and skip regridding altogether.

### Step 1 — author a config matching the reference

Align these fields:

| Field | Match to |
| --- | --- |
| `output_grid.lon_bounds` / `lat_bounds` | the reference grid's **outer cell edges**. References usually label cell *centres*, so add half a cell at each edge. |
| `output_grid.n_x` / `n_y` | equal cells filling that interval |
| `output_grid.z_edges_m` | make the bottom pair match the reference's surface layer (0–40 m for FLEXPART / NAME). Direct accumulation into that bin makes the unit conversion exact rather than depth-weighted. |
| `release.lon` / `lat` / `alt_agl_m`, `release.duration_seconds` | the reference release |
| `simulation.length_seconds` | the reference backward window |

`configs/example_mhd_january.yaml` (single release) and
`configs/example_mhd_january_periodic.yaml` (hourly releases) are both already
aligned with the FLEXPART reference fixture
`data/FLEXPART/FLEXPART_MHD_test_202401.nc`. The fixture is not redistributed
with the repository; see [data/README.md](../data/README.md) for access. It was
driven by different meteorology from ERA5, so differences against it mix
meteorology and model; the ERA5-driven FLEXPART runs of the validation plan
(Tier 2) are the reference for model comparisons.

### Step 2 — convert to STILT units

```python
import xarray as xr
from lpdm.comparison import to_stilt_surface_footprint

fp = xr.open_zarr("outputs/mhd-202401-hourly/footprints.zarr")["footprint"]
one = fp.isel(release=0)  # or .sel() on the release coords

stilt = to_stilt_surface_footprint(
    one,
    surface_layer_depth_m=40.0,  # must equal the bottom z-bin you ran with
    integrate_time=True,
)
```

By default (`output_grid.density_weighting: dry_air`, decision 0022) raw
footprints are already divided by the dry-air density at each particle, in
s m³ kg⁻¹, and this multiplies by $M_\mathrm{air}/h$ to get
$\mathrm{m^2\ s\ mol^{-1}}$ of dry air. A footprint run with
`density_weighting: none` is in plain seconds and needs
`air_density_kg_m3=` (a scalar, or a 2-D field from
`surface_air_density_from_met`), Lin et al. (2003) Eq. 5; the helper reads the
store's `density_weighting` attribute and refuses a density for a weighted
footprint. Keep the attributes through any reduction (`keep_attrs=True`).
FLEXPART's and NAME's footprints are put into the same dry-air units by
`flexpart_to_dry_air_footprint` and `name_to_dry_air_footprint`.

### Step 3 — compare cell for cell

```python
import numpy as np

ref = xr.open_dataset("data/FLEXPART/FLEXPART_MHD_test_202401.nc", engine="h5netcdf")
ref_field = ref["srr"].sel(time="2024-01-01T00:00:00").sum("time")

diff = stilt - ref_field
print(f"correlation: {float(xr.corr(stilt, ref_field)):.3f}")
print(f"RMSE:        {float(np.sqrt((diff**2).mean())):.3e}")
print(f"total ratio: {float(stilt.sum() / ref_field.sum()):.3f}")
```

If the grids could not be aligned, `lpdm.comparison.regrid_conservative` does
mass-conservative area-weighted regridding for rectangular lat/lon grids.

### Caveats worth stating in any reported tolerance

- **Different meteorology.** GLIDE streams ERA5; FLEXPART runs typically use
  ECMWF operational analyses on native model levels; NAME uses UM analyses.
  Inter-model meteorology differences contribute footprint differences that have
  nothing to do with the turbulence scheme.
- **Mismatched surface-layer depth.** If you cannot make the bins match exactly,
  the converter depth-weights overlapping bins — approximate, and it assumes
  uniform residence-time density within a bin.
- **Density.** A `dry_air` footprint carries the density of each particle as
  it was counted; dividing an unweighted footprint afterwards by one density
  per cell is biased where residence and density co-vary (decision 0022).
- **Release setup.** Keep the release inside the surface layer
  (`alt_agl_m < surface_layer_depth_m`) so "particle not yet mixed" startup
  transients do not dominate.
- **Time resolution.** `integrate_time=False` keeps the `time_ago` axis, which is
  useful for diagnosing *when* the GLIDE plume diverges from the reference.

The validation datasets themselves (NAME, FLEXPART, EDGAR) are not redistributed
with this repository — see [../data/README.md](../data/README.md).

---

## 8. Golden fixtures

> **Regenerated on 30 Nov 2026 (task FIXREGEN)** with the defaults of that day:
> trapezoid counting summed in float64 (decision 0029), 16 turbulence sub-steps
> (0027), the boundary-layer-top interface and its drift gradient (0028, 0030),
> wind-aligned horizontal turbulence (0032), the convection changes 0031, 0033 and
> 0034, the u′/v′ σ-ratio rescale (0035) and positions in the local metric frame
> (A4). Every earlier fixture is superseded. The sub-step count may move to 32 for
> v1; regenerate then with `scripts/agent/regenerate_golden.sh` (below).

A golden fixture freezes the output of a named configuration at one git rev, on
one device, with the configuration's fixed seed. Any later change is compared
with it: a change that should not alter the output must reproduce it, and a
change that should alter it must say by how much (task A0;
[dev/agent/INSTRUCTIONS.md](../dev/agent/INSTRUCTIONS.md) §3). The fixtures
need the ERA5 stores the configurations read, so they are run by hand or by an
agent on the GPU node, not by `pytest`.

### The scripts

All three live in `scripts/agent/` and run the model as a subprocess
(`python -m lpdm.main`) from the checkout they sit in, under `/usr/bin/time -v`.
Source `scripts/gpu_env.sh` first for a CUDA run.

| script | what it does |
| --- | --- |
| `make_golden.py --config <yaml> --device cpu\|cuda [--large]` | runs the config and stores `footprint.npz` (the dense footprint [release, time_ago, z_bin, lat, lon], float32, compressed, with the release times), `endpoint_particles.parquet`, `run_metadata.json` and `manifest.json` in `tests/golden/<config>/<device>/`. With `--large` only the manifest goes there and the data go to `<outputs>/golden/<config>/<device>/` (`$GLIDE_AGENT_OUTPUTS`, or the main checkout's `outputs/`). `--from-output <run>` builds the fixture from a finished run instead. |
| `compare_golden.py <fixture dir> [--output <run>]` | runs the fixture's config on its device at the current checkout (or takes a finished run), checks the fixture's checksums, and prints for every release the maximum absolute and relative footprint differences and the difference of the integrated sensitivity (the release's total), the largest value of each criterion, and PASS or FAIL (exit status 0 or 1). |
| `benchmark.py --config <yaml> --device cuda` | runs with `GLIDE_PHASE_TIMERS=1` and prints, in Markdown, footprints per second (releases ÷ process wall time, start-up, compilation and writing included), the phase table, peak host RSS and peak GPU memory (the allocator's high-water mark from `run_metadata.json`; metadata from before December 2026 holds a step sample and is labelled so). `--from-log <run>.log` re-reports a finished run. |
| `regenerate_golden.sh <out dir> <step>...` | regenerates everything in one go, at HEAD with `src/` committed: `cpu-smoke` and `cpu-smoke-check` (make, then rerun and require bit identity), `cuda-smoke` and `cuda-smoke-check`, `ref` (the benchmark run on `ab_multisite_perf`, phase timers with the GPU synchronised, which is also the reference fixture's run) and `ref-check` (a second benchmark run, compared with the new reference fixture). CUDA steps take the shared GPU lock and a timeout. Before the reference data (outside git) are overwritten, they are copied beside themselves as `<dir>-superseded-<rev>`: to a temporary sibling, verified file by file (names, sizes, SHA-256) and only then renamed into place; an existing archive is accepted only if it verifies, and the step stops on any failure with the data untouched (`scripts/agent/golden_archive.sh`, `tests/test_golden_archive.py`). Replacing a fixture needs `--overwrite`. |

The manifest records the git rev (and whether `src/` was modified), the SHA-256
of the YAML file and of the resolved configuration (paths and device left out),
device, seed, torch version, CUDA version and GPU name, the met stores'
provenance from `run_metadata.json` (producer, version, commit, recipe, format,
processing), `GLIDE_COMPILE`, the run's wall time and peak memory, and the
checksum and size of each data file. `compare_golden.py` notes any difference
in configuration, torch version, met provenance or device before it compares.
When the resolved configuration's hash differs from the fixture's, it compares
the two configurations key by key, from the fixture's own `run_metadata.json`:
a key the fixture predates (a new option at its default) is listed as such, and
a key whose value changed or that was removed is reported as a difference. A
new option therefore needs no change to the fixtures, and a changed default is
still flagged. The manifest's hash is that of the fixture's own configuration.

### Tolerances

| fixture | criterion (defaults) |
| --- | --- |
| CPU (eager) | footprint and endpoint particles bit-identical |
| CUDA (static path) | per footprint cell \|a − b\| ≤ 1e-5 \|b\| + 1e-7 max\|b\| (max over the release), and each release's total within 1e-6 relative; endpoint particles reported, not judged |

The CUDA fixtures are compiled-path fixtures: compare them with `GLIDE_COMPILE=1`
and 8 threads (`OMP_NUM_THREADS=8`), as they were made. An eager CUDA run does not
reproduce them and fails the comparison by design (task ALLON measured an eager run
8.3e-4 off in the release total, with 982 cells differing, at 4 threads; the
comparison's own notes flag both mismatches;
[validation/all-options-on.md](validation/all-options-on.md), "What this study does
not cover").

CUDA's `scatter_add_` adds the dry-air-weighted contributions (decision 0022)
in an order that varies from run to run, so two same-seed GPU runs differ in
the last bits of the footprint. This was accepted rather than made
deterministic (24 Nov 2026; QUEUE.md A0). Particle positions are not affected:
the endpoint particles of repeated CUDA runs were identical. Since the footprint
is summed in float64 (decision 0029, the default from 30 Nov 2026), repeated
CUDA runs have been bit-identical in the footprint too (the smoke and the
reference config, one repeat each, *measured*): the order of the float64 sum
no longer shows after rounding to float32. The tolerance is kept, since a
different order can still move a float32 rounding. `--exact`, or
`--rtol`, `--atol-frac` and `--total-rtol`, override the defaults; a task that
changes the numerics states its own tolerance in its spec.

### The fixtures

**Regenerated again on 30 Nov 2026 (task FREEZE, PR #91)** with decisions 0036
(release at the nearest step boundary), 0037 (random starting velocities), 0027
revised (32 sub-steps) and the merged trapezoid deposit, by
`regenerate_golden.sh --overwrite`, on the same GH200, torch, CUDA and stores as
below. Runs, logs and comparisons: `outputs/agents/FREEZE/regen-a378e73/` and
`regen-383fb57/` of the main checkout. *Measured*:

| fixture | made at | check | against the FIXREGEN fixture (same seed) |
| --- | --- | --- | --- |
| smoke CPU | `src/` of d3e41c0 (= 383fb57), `OMP_NUM_THREADS=8` | bit-identical to the 4-thread runs at 383fb57 and a378e73 (a378e73's rerun check: PASS, bit-identical) | 0–40 m +0.79%, 40–1,000 m −0.37%, 1–5 km +0.40% |
| smoke CUDA | `src/` of a378e73, compiled static path | `cuda-smoke-check` at d3e41c0 (= 383fb57): bit-identical | 0–40 m +0.16%, 40–1,000 m −0.14%, 1–5 km +0.18% |
| reference CUDA | `src/` of 383fb57, the benchmark run (warm compile cache) | `ref-check` on a new node (1 Dec 2026, `src/` of 910e002 = 383fb57's physics, warm cache): PASS, bit-identical, 144/144 releases, endpoints identical (`outputs/agents/FREEZE-VERIFY/regen-910e002/`) | summed over all 144 releases: 0–40 m −0.33%, 40–1,000 m −0.22%, 1–5 km +0.21% |

The reference data are in `outputs/golden/ab_multisite_perf/cuda`, backed up to
`/projects/u6za/glide-data/golden-fixtures/ab_multisite_perf/cuda`; the FIXREGEN
data are kept beside both as `cuda-superseded-cb6223f` (copies verified by
`golden_archive.sh` and `diff -r`). Single seeds: these changes are of the order
of the seed scatter (the parity table below).

**Benchmark at 32 sub-steps** (`ab_multisite_perf`, GH200, synced timers, `src/`
of 383fb57, one run, shared node; `regen-383fb57/ref.bench.md`): 1,331.1 s,
**0.1082 fp/s**; step 423.4 s (24.5 ms/step), met fetch 414.6 s, gridder 160.5 s.
The merged deposit alone at 16 sub-steps gave 1,241.5 s, 0.1160 fp/s, gridder
146.3 s, step 231.6 s (`outputs/agents/FREEZE/merge/bench16/ref.bench.md`),
against FIXREGEN's 1,486.7 s, 0.0969 fp/s, gridder 378.0 s (below). So the merge
saves about 230 s of gridder time and 32 sub-steps add about 190 s of step time.
The `ref-check` rerun on another node (unsynced timers, one run, CPU jobs on the
node for part of it; `outputs/agents/FREEZE-VERIFY/regen-910e002/ref-check.bench.md`)
took 1,387.0 s, 0.1038 fp/s, with met fetch 742.5 s against 414.6 s: not a
like-for-like benchmark, recorded only.

**CPU/GPU parity at 32 sub-steps** (smoke config; CPU eager seeds 42–45, seed 42
the CPU fixture's run at 383fb57, 43–45 at 383fb57; CUDA compiled seeds 42–45,
seed 42 the CUDA fixture's run at a378e73, 43–45 at d3e41c0/192ba00 (the same
`src/` as 383fb57); `outputs/agents/FREEZE/parity/`; *measured*; layer0–2 are
0–40 m, 40–1,000 m, 1–5 km; ring1 the 0–40 m ring around the receptor's cell):

| summary | CPU mean ± s.d. | CUDA mean ± s.d. | CUDA − CPU | SE of difference | z |
| --- | ---: | ---: | ---: | ---: | ---: |
| total | 76472.5 ± 0.01% | 76460.4 ± 0.05% | -0.016% | 0.026% | -0.61 |
| layer0 | 1980.73 ± 0.30% | 1988.11 ± 0.35% | +0.373% | 0.229% | +1.62 |
| layer1 | 39608.5 ± 0.20% | 39735.1 ± 0.62% | +0.320% | 0.328% | +0.97 |
| layer2 | 34883.2 ± 0.26% | 34737.2 ± 0.84% | -0.419% | 0.436% | -0.96 |
| receptor_cell | 228.606 ± 0.47% | 228.317 ± 0.77% | -0.127% | 0.449% | -0.28 |
| ring1 | 118.755 ± 1.57% | 116.435 ± 0.73% | -1.954% | 0.862% | -2.27 |

| lowest-layer cell-wise L1 (sum abs diff / total) | n pairs | mean | min | max |
| --- | ---: | ---: | ---: | ---: |
| CPU vs CUDA (all pairs) | 16 | 0.0413 | 0.0377 | 0.0455 |
| same device, different seeds | 12 | 0.0416 | 0.0364 | 0.0444 |

Five of six summaries are within 1.7 SE of the seed scatter; the 0–40 m ring
around the receptor is at z = −2.27 (CUDA 1.95% ± 0.86% below CPU; FIXREGEN had
+0.28%, z = 0.44). With six summaries one |z| > 2 is expected about a quarter of
the time by chance, and the cell-wise L1 between devices (4.13%) equals that
between seeds on one device (4.16%), so this is not read as a device
difference, but it is not resolved with four seeds. The CUDA smoke check at
d3e41c0 against the fixture: bit-identical. Graph capture: `compiles=2` in
every CUDA run.

Six more seeds per device (46–51, `src/` of 9c6db06, the same as 383fb57;
`outputs/agents/FREEZE-VERIFY/parity/`; *measured*), pooled with the above, 10
seeds per device:

| summary | CPU mean ± s.d. | CUDA mean ± s.d. | CUDA − CPU | SE of difference | z |
| --- | ---: | ---: | ---: | ---: | ---: |
| total | 76453.5 ± 0.04% | 76444.2 ± 0.06% | -0.012% | 0.023% | -0.54 |
| layer0 | 1988.26 ± 0.42% | 1990.22 ± 0.76% | +0.099% | 0.276% | +0.36 |
| layer1 | 39745.6 ± 0.43% | 39820.9 ± 0.71% | +0.189% | 0.261% | +0.73 |
| layer2 | 34719.7 ± 0.59% | 34633.1 ± 0.98% | -0.249% | 0.361% | -0.69 |
| receptor_cell | 228.731 ± 0.47% | 228.369 ± 0.50% | -0.158% | 0.216% | -0.73 |
| ring1 | 118.217 ± 1.23% | 117.612 ± 1.06% | -0.512% | 0.512% | -1.00 |

Cell-wise 0–40 m L1: CPU vs CUDA 4.11% (100 pairs), same device 4.15% (90
pairs). The six new seeds alone give the ring +0.46% ± 0.47% (z +0.97), the
opposite sign, and a third arm, CPU on the static step path
(`GLIDE_STATIC_SUBSTEPS=1`, seeds 42–47), differs from the CPU dynamic path by
−0.36% ± 0.70% on the ring (z −0.52). All six summaries are within 1.0 SE, so
the four-seed ring difference is read as chance; no device-dependent cause was
looked for further. `compiles=2` and no recompilation in every new CUDA run.

The tables below are FIXREGEN's (16 sub-steps, before these changes), kept for
the record.


Regenerated on 30 Nov 2026 (task FIXREGEN) with `scripts/agent/regenerate_golden.sh`,
on a GH200 (Isambard AI), torch 2.14.1+cu126, CUDA 12.6, the same ERA5-ARCO EUROPE
stores as before (met-bazarr, surface geopotential repaired by v0.4.0), at `src/`
of commit cb6223f (branch `agent/FIXREGEN`; `src/` identical at every later commit
of that branch), with the default configuration of that day: trapezoid counting
summed in float64, 16 sub-steps. The runs, logs and comparisons are in
`outputs/agents/FIXREGEN/regen-cb6223f/` of the main checkout. The CPU fixture was
made with `OMP_NUM_THREADS=8` and its bit-identity check ran with the same count.
The reference run is also the benchmark run below (`GLIDE_COMPILE=1`, phase timers
with the GPU synchronised; neither changes the output).

What the code of 30 Nov 2026 does to the previous fixtures (24 Nov 2026, `src/` of
663ac5e; *measured*, new fixture against old, same seeds). This is everything that
changed the output in between, not the counting rule alone (decision 0029 measures
that: +11.7% in the receptor's 0–40 m cell and +1.25% on the 0–40 m total of the
smoke run): the sub-stepping fix and the boundary-layer-top interface (0027, 0028,
0030), wind-aligned horizontal turbulence (0032), the convection changes (0031,
0033, 0034), the u′/v′ rescale (0035), the metric frame (A4) and trapezoid counting
in float64 (0029).

| fixture | release total | 0–40 m | 40–1,000 m | 1–5 km |
| --- | ---: | ---: | ---: | ---: |
| smoke CPU | −6.5% | +98.1% | +226% | −49.5% |
| reference CUDA, median over 144 releases | −4.6% (range −10.7 to +23.7%) | +52.6% (range −17 to +240%) | +124% | −33% |
| reference CUDA, summed over each site's 48 releases | MHD −3.9%, RGL −4.1%, TAC −3.6% | MHD +44.5%, RGL +41.3%, TAC +42.5% | +107% (all) | −32% (all) |

| fixture | config | where | size | repeat run vs fixture |
| --- | --- | --- | --- | --- |
| `smoke_mhd_single_release/cpu` | smoke: MHD, 1 release, 20,000 particles, 1 day back | committed | 0.37 MB | bit-identical (footprint and endpoints) |
| `smoke_mhd_single_release/cuda` | the same, CUDA static path, compiled | committed | 0.37 MB | bit-identical (footprint and endpoints), against the CUDA tolerance; with the float64 accumulator the run-to-run order of `scatter_add_` no longer shows after rounding to float32 (one repeat; *argued*) |
| `ab_multisite_perf/cuda` | MHD, RGL, TAC × 48 hourly releases, 20,000 particles, 5 days back, 2 batches | data under `outputs/golden/ab_multisite_perf/cuda` (59 MB; backup in `/projects/u6za/glide-data/golden-fixtures/ab_multisite_perf/cuda`; the superseded 24 Nov data are kept beside both as `cuda-superseded-392816c` until Matt confirms they can go); manifest committed | — | bit-identical: all 144 releases and the endpoints (a second benchmark run, timers without GPU sync; CUDA tolerance) |

The CPU and CUDA smoke fixtures are not expected to agree with each other bit
for bit: the two devices draw different random numbers. Over four seeds each they
agree within particle noise (*measured*, below); static/dynamic parity is checked
by the runtime tests.

**CPU/GPU parity over seeds** (smoke config, new defaults; CPU eager seeds 42–45,
CUDA compiled seeds 42–45; `scripts/validation/cpu_gpu_parity.py`, outputs in
`outputs/agents/FIXREGEN/parity/`; *measured*). The difference of the device means
is compared with the seed-to-seed scatter (SE of the difference from the two
devices' s.d. over 4 seeds):

| summary | CPU mean ± s.d. | CUDA mean ± s.d. | CUDA − CPU | SE of difference | z |
| --- | ---: | ---: | ---: | ---: | ---: |
| release total | 76454 ± 0.02% | 76449.3 ± 0.03% | -0.006% | 0.020% | -0.31 |
| 0–40 m | 1976.37 ± 0.27% | 1978.39 ± 0.20% | +0.102% | 0.170% | +0.60 |
| 40–1,000 m | 39807.5 ± 0.28% | 39783.6 ± 0.55% | -0.060% | 0.307% | -0.19 |
| 1–5 km | 34670.2 ± 0.37% | 34687.3 ± 0.71% | +0.049% | 0.399% | +0.12 |
| receptor's 0–40 m cell | 236.342 ± 0.39% | 235.579 ± 0.54% | -0.323% | 0.335% | -0.96 |
| 0–40 m ring around it (3 × 3 minus the cell) | 116.674 ± 0.28% | 116.996 ± 1.22% | +0.276% | 0.628% | +0.44 |

| lowest-layer cell-wise L1 (sum abs diff / total) | n pairs | mean | min | max |
| --- | ---: | ---: | ---: | ---: |
| CPU vs CUDA (all pairs) | 16 | 0.0386 | 0.0356 | 0.0414 |
| same device, different seeds | 12 | 0.0396 | 0.0368 | 0.0427 |

Every difference of the means is within 1 SE of the seed scatter (|z| ≤ 0.96),
and a CPU and a CUDA run differ cell by cell (0–40 m, L1 3.9% of the layer
total) as much as two seeds on one device do (4.0%). The two fixtures' totals
(seed 42 each) differ by 2.6e-4.

### Benchmark baseline

`benchmark.py` on `configs/ab_multisite_perf.yaml`, GH200, `GLIDE_COMPILE=1`,
phase timers with the GPU synchronised (`GLIDE_PHASE_TIMERS_SYNC=1`), 192 h met
cache on the host, 30 Nov 2026, at `src/` of cb6223f (the defaults above;
`OMP_NUM_THREADS=8`). The node was shared: other agents' CPU jobs ran throughout
(load average 48–60 of 72 cores), and this task's CPU test suite and parity runs for
its first 13 minutes. This run is also the reference fixture's run.

| quantity | value |
| --- | --- |
| device | cuda |
| releases (footprints) | 144 in 2 batch(es), 20000 particles each |
| model steps | 17280 |
| process wall time | 1486.7 s |
| **footprints per second** | **0.0969** |
| peak host RSS | 52.7 GB |
| GPU allocated / reserved, largest step sample (under-reports the peak) | 0.85 / 4.38 GiB |

Phase timers: total wall 1478.2 s, 168 met fetches (GPU synchronised).

| phase | total (s) | % wall | calls | ms/call |
| --- | ---: | ---: | ---: | ---: |
| met_fetch | 562.33 | 38.0 | 17280 | 32.542 |
| gridder | 378.00 | 25.6 | 17280 | 21.875 |
| step | 258.24 | 17.5 | 17280 | 14.945 |
| gc | 107.46 | 7.3 | 345 | 311.492 |
| mask_liveness | 77.52 | 5.2 | 51840 | 1.495 |
| loop_overhead | 22.41 | 1.5 | 17280 | 1.297 |
| convection.lift | 12.62 | 0.9 | 286 | 44.109 |
| convection.redistribute | 9.70 | 0.7 | 286 | 33.933 |
| wind_mean | 9.61 | 0.7 | 17280 | 0.556 |
| convection.matrices | 9.52 | 0.6 | 286 | 33.301 |
| setup | 8.22 | 0.6 | 1 | 8217.468 |
| diagnostics | 7.37 | 0.5 | 17280 | 0.427 |
| output_write | 3.30 | 0.2 | 4 | 824.729 |
| batch_setup | 2.98 | 0.2 | 2 | 1488.120 |
| exceedance_poll | 2.69 | 0.2 | 17282 | 0.155 |
| convection.columns | 1.76 | 0.1 | 286 | 6.144 |
| log_guard | 1.25 | 0.1 | 17280 | 0.072 |
| convection | 0.93 | 0.1 | 288 | 3.229 |
| batch_end | 0.71 | 0.0 | 2 | 354.506 |
| convection.log | 0.55 | 0.0 | 286 | 1.924 |
| particle_generation | 0.29 | 0.0 | 2 | 144.078 |
| batch_diagnostics | 0.11 | 0.0 | 2 | 53.401 |
| (residual/untimed) | 0.67 | 0.0 |  |  |


**Against the previous baseline** (task CONVMEM, 30 Nov 2026, main + convection
chunking, `endpoint` counting in float32, same settings): 1,238.4 s, 0.1163
footprints/s. The new defaults cost 248 s (*measured*, one run each): the
gridder takes 378.0 s against 194.6 s (21.9 against 11.3 ms per step: two
deposits per step, each with its own density, into a float64 grid), `gc`
107.5 s against 69.2 s, `mask_liveness` 77.5 against 65.2 s; met fetch
(562.3 against 561.2 s) and the step (258.2 against 252.3 s) are unchanged. The
earlier measurements in decision 0029 (wall times 20:51–22:18 for `trapezoid`
against 20:36–25:31 for `endpoint`, float64 no cost) did not resolve a cost
because they did not synchronise the GPU and their spread was ±2–5 min.

The repeat run for the reference fixture's check (same settings but the phase
timers *without* GPU synchronisation, 30 Nov 2026, at the same `src/`) took
1,327.4 s, 0.1085 footprints/s: synchronising the GPU at every phase boundary
costs about 160 s on this config (*measured*, one pair of runs). Compare like
with like: the synchronised numbers above with CONVMEM's synchronised 0.1163.

**Device memory.** `run_metadata.json`'s `peak_device_allocated_bytes` (and so
the table's GPU allocated row) is the largest of the sampled *current*
allocations, not torch's high-water mark, so it under-reports (fixed since:
run metadata now records the high-water mark and `benchmark.py` labels
metadata without `peak_device_memory_source` as a step sample, not a peak;
docs/architecture.md, "What `run_metadata.json` records about memory"). The
same under-report applies to any device "peak" taken from `run_metadata.json`
or `benchmark.py` before the fix (the A1, WM and benchmark tables among them);
figures read from the log's `peak=` are high-water marks. The log's per-batch `peak=` (torch's
`max_memory_allocated`, reset at each batch start) gives the true peaks: 3.38 GiB
(batch 0) and 3.14 GiB (batch 1), against 0.85 GiB in the table.
`compiles=2` throughout (no recompilation; see the stride note in
dev/agent/progress/FIXREGEN.md).

The previous baselines: 0.1163 footprints/s (CONVMEM, 30 Nov, 16 sub-steps,
`endpoint`, float32), 0.1252 (24 Nov, at 663ac5e, before decision 0027's 16
sub-steps), 0.1183 (A0).

### Phase breakdown with sub-phases (task A1)

Since task A1 the phases nest and each row is the phase's own time
(`lpdm/phase_timers.py`; [architecture.md §8](architecture.md#8-diagnostics-and-knobs)),
so the former 8.7% residual is now named. The same config and settings as the
baseline, 25 Nov 2026, at `src/` of 4388a6e, with `GLIDE_PHASE_TIMERS_SYNC=1`
(the GPU synchronised at every phase boundary, so each phase carries its own
GPU work; another agent's small job shared the GPU):

| quantity | value |
| --- | --- |
| process wall time | 1154.1 s |
| **footprints per second** | **0.1248** (baseline 0.1252) |
| peak host RSS | 53.0 GB |

| phase | total (s) | % wall | calls | ms/call |
| --- | ---: | ---: | ---: | ---: |
| met_fetch | 832.76 | 72.7 | 17280 | 48.192 |
| gridder | 90.57 | 7.9 | 17280 | 5.242 |
| step | 73.93 | 6.5 | 17280 | 4.278 |
| gc | 47.67 | 4.2 | 345 | 138.188 |
| mask_liveness | 44.06 | 3.8 | 51840 | 0.850 |
| convection.lift | 11.08 | 1.0 | 286 | 38.727 |
| loop_overhead | 10.44 | 0.9 | 17280 | 0.604 |
| setup | 7.59 | 0.7 | 1 | 7589.972 |
| wind_mean | 7.49 | 0.7 | 17280 | 0.433 |
| diagnostics | 5.01 | 0.4 | 17280 | 0.290 |
| output_write | 2.79 | 0.2 | 4 | 696.400 |
| saturation_poll | 2.26 | 0.2 | 17282 | 0.131 |
| convection.matrices | 2.11 | 0.2 | 286 | 7.362 |
| convection.columns | 1.82 | 0.2 | 286 | 6.372 |
| batch_setup | 1.15 | 0.1 | 2 | 572.830 |
| convection.redistribute | 1.03 | 0.1 | 286 | 3.616 |
| log_guard | 0.99 | 0.1 | 17280 | 0.058 |
| convection.log | 0.54 | 0.0 | 286 | 1.877 |
| batch_end, convection (own), particle_generation, batch_diagnostics | 0.89 | 0.1 | | |
| (residual/untimed) | 0.56 | 0.0 |  |  |

Convection with its parts is 16.9 s (1.5% of wall, 58.6 ms per met window);
the parcel lift is two thirds of it (38.7 ms per window). The same run without
GPU synchronisation (1371.0 s, 0.1050 footprints/s, slower met fetch at 59.3
ms/call on a cold file cache) charged 93.4 s to `gc` (271 ms per
`gc.collect`) and 37.4 s to `mask_liveness`; with or without
synchronisation the untimed residual is below 0.1% of wall. The per-call cost
of `gc` is Python's full collection over the run's object graph, every 50 steps
(`memory.gc_every_steps`); `mask_liveness` is the active mask, the time-ago
bins and the met-domain escape check, three small elementwise passes over the
1.44 million-particle buffer every step.

**Changing the compiled step changes the CUDA random realisation.** Task A1
added two scalar outputs to the captured step (the substep-saturation count).
On the smoke config the footprint still met the CUDA tolerance and the endpoint
particles were identical, but on `ab_multisite_perf` every particle's
trajectory changed, so the comparison with the reference fixture fails (largest
cell |a−b|/bound 9.0e4). The eager static path is unchanged bit for bit (a
12-hour, 12-release cut of the config, main against the branch, on CUDA with
`GLIDE_COMPILE=0`), and even returning `active_mask.sum()` from the core alters
the compiled result: Inductor generates the step's random numbers per kernel,
so a different kernel layout (here, a reduction over 1.44 million particles
that splits differently from one over 20,000) gives a different, equally valid
stream. Two runs of the new code were identical. Against the fixture the
change is the size of a different random seed: release totals differ by a
median 2.9e-5 (largest 4.5e-4) relative, the 0–40 m layer by a median 0.04%
(largest 0.45%) per release, and summed over each site's 48 releases by
−0.005%, +0.023% and +0.006% (MHD, RGL, TAC). Any later edit to the captured
step will do the same; the reference CUDA fixture then has to be regenerated,
and the CUDA tolerance only covers unchanged compiled code.

---

## 9. Adding a physics test

When changing `gpu_engine.py`, the runtime loop, a scheme, or the footprint
accumulator:

1. Add or update the engine-level test in `tests/test_physics.py` (or
   `test_footprint.py`, `test_hanna.py`, `test_convection.py` as appropriate).
2. If the change affects end-to-end behaviour, add a test in
   `tests/test_main_runtime.py` using `AnalyticMetReader`, so it runs without
   remote data.
3. If it touches the vertical structure of turbulence or the drift, **check it
   against a well-mixed test** (§4) — that is the gate that catches this class of
   bug.
4. Run the full suite and update the tolerance/seed entries on this page.
5. On the GPU node, compare with the golden fixtures (§8). A change that should
   not alter the output must pass at the default tolerances; one that should
   must report the differences `compare_golden.py` prints.

Tests must not depend on the restricted validation data; the synthetic fixtures
have to be sufficient.

---

## 10. Validation figures and the gallery

The figures of [validation-plan.md §5](validation-plan.md#5-the-figure-set) are
made by scripts in `scripts/validation/figures/`, which implement the design
rules of §6 once:

- `style.py`: one palette and set of colour scales for every tier (the
  project's validated reference palette). GLIDE is blue, a reference model
  orange, an exact or numerical reference solution black and dashed.
- `core.py`: the title stamp (physics tag and a 10-digit hash of the exact
  configuration), log₁₀ ratios on one diverging scale, footprints on a
  logarithmic scale in STILT units, and particle-noise bands. A band is the
  statistic recomputed on 10 random disjoint particle subsets: the standard
  error of the full-sample value is the subset spread over √10, drawn at ±2
  standard errors. Each figure is saved with a JSON file holding the tag, the
  hash, the configuration itself, the git revision and headline metrics.
- `tier0.py`: the Tier 0 set, recomputed from the analytic tests of §3–4 with
  their parameters, seeds and reference solutions (imported from the tests
  where the tests expose them): Taylor dispersion, the well-mixed test in three
  stability regimes with the drift switched off as a companion, the analytic
  plume, the diffusion limit, a convergence preview (time step, sub-step
  target, particle count; the full study is task A5) and terrain. The
  reciprocity figure draws the slow reciprocity cases of §3 and the
  sign-flip companion (task A6; about 15 minutes on 8 threads, so it is
  best made with `scripts/validation/reciprocity/run_cases.py --figure`).
- `gallery.py`: writes `docs/validation/gallery.md`, keyed by physics tag, with
  an index that has one column per tag so a figure can be compared across
  versions, and lists the figures still pending.
- `explorer.py`: a static footprint explorer, one self-contained HTML page per
  run (no server, network or libraries), with GLIDE beside a reference and
  their log ratio for each release. The exportable form of
  `notebooks/footprint_explorer.ipynb` for supplementary material.

Regenerate every figure and the gallery (CPU, about eight minutes on 8 threads, well under
2 GB):

```bash
.venv/bin/python scripts/validation/figures/make_all.py [--root DIR] [--only ID ...]
.venv/bin/python scripts/validation/figures/explorer.py RUN_DIR --reference REF_DIR --out page.html
```

Figures go to `<root>/figures/<physics tag>/tier<N>/`; the default root is
`docs/validation`. Before the freeze tag exists the tag reads
`pre-freeze-<revision>`. A validation task that adds figures adds a builder
to its tier's module and an entry to its `FIGURES` list, so the gallery shows
the gap until the figure exists.

---

## 11. Convergence studies

Task A5 (18 Dec 2026) measured how GLIDE's answers change as each numerical
setting is refined: the outer time step, the vertical grid the meteorology is
interpolated onto, and the particle count. The sub-step count was decided
earlier (decision 0027) and is cited, not rerun. The tables, the grades of
[validation-plan.md §3](validation-plan.md) and four figures are in
**[validation/convergence.md](validation/convergence.md)**, generated from run
records; what they mean for the v1 defaults is in
[decision 0038](../dev/decisions/0038-v1-numerical-defaults.md) (proposed; no
default was changed). The order of the stepping scheme was written down from
the code before any time-step sweep was run
([docs/validation/convergence-design.md](validation/convergence-design.md)).

Task A5A-GRID (A5a item 5) followed up the vertical-grid sensitivity:
**[validation/grid-sensitivity.md](validation/grid-sensitivity.md)**. The
In the one case measured (17 January 2024, three receptor-times), the
free-troposphere closure does not explain it (measured with the closure held
fixed and replaced by a constant). The convection scheme carries it at Mace
Head (with convection off the sensitivity is −0.02% ± 0.04%) and most of it at
Tacolneston by day (+0.67% falls to +0.24%). At Tacolneston at night it does
not: the sensitivity persists with convection off (+0.38% ± 0.08% against
+0.23% ± 0.12%), and that cause is open. Where convection carries it, it does so mostly
through where it places moved particles, which is inconsistent with its own
layer masses and raises the default Mace Head 0–40 m footprint by about 5%.
Under that sits a second error, a near-zero bottom-layer mass. A fix needs
both corrections, and no particle run with both exists yet (flagged, not
fixed). *Qualified, 21 Dec 2026:* both are now corrected behind
`convection.emanuel.mass_consistent_layers` (off by default; task CONVFIX,
decision 0041 proposed; grid-sensitivity.md §6), and task CONVDAYS (§7 there)
measured the 40-against-240-level difference on six January days. Production's
runs from −0.52% to +4.39%; with the option the difference is larger in 8 of
18 entries, and on 29 January at Mace Head the option creates −1.09% ± 0.08%
where production has +0.02% ± 0.07%. The 40-level cloud diagnosis, with its
assignment to levels, carries most of the option's remainder at three of six
entries and about half at a fourth; of that part the rule that assigns cloud base
and top to levels is the larger share at all four (0.48–0.89 of the diagnosis
swap's change; two days, one seed). Whether the
option's footprints are closer to the truth is not shown, and the 240-level
production run is not a converged reference (argued; all-options-on.md, "Grid").
*Reframed, 22 Dec 2026:* "larger in 8 of 18" and "creates −1.09%" compare each variant with its
own 240-level run, where the part of the placement error common to the default's two grids drops
out, so they cannot rank the two.
The default fails the well-mixed criterion and the option meets it. Against the option's 240-level
run (the best available reference, not a converged or independent one) the 40-level default is
+0.03% to +7.23% and the option −1.23% to +0.70%; on 29 January at Mace Head +1.15% ± 0.07% and
−1.09% ± 0.08% ([convection.md §6](convection.md#the-default-and-the-option-against-a-reference)).

What it found, in short (all measured; the page has the tables and what each
comparison is paired on):

- *Outer time step.* At a fixed sub-step length the 60 s default is within the
  noise of a 30 s step on real meteorology and of a 15 s step on the emission
  pulse, and −0.5% from a 15 s step on the horizontal-h case.
- *The plan's grade of the time-step rate, for the model's backward
  prediction, fails wherever it can be evaluated against the stated order of
  1, except on the horizontal-h downwind patch at 32 sub-steps (0.91 ± 0.12,
  pass).* The fails, with the exponent that allows
  for the finite reference in brackets (not graded): pulse 1.92 ± 0.11 (1.95)
  at a fixed sub-step length and 1.33 ± 0.05 (1.27) at 32 sub-steps;
  horizontal-h upwind 1.30 ± 0.12 (1.17) and 1.253 ± 0.130 (1.14); real
  meteorology at 32 sub-steps, Tacolneston by day 1.30 ± 0.13 and 1.27 ± 0.13
  (1.11, 1.08) and on a stable night 1.31 ± 0.09 and 1.30 ± 0.07 (1.07,
  1.05). Real meteorology at a fixed sub-step length, Mace Head at 32
  sub-steps and the horizontal-h downwind patch at a fixed sub-step length
  cannot be evaluated (too few steps above the noise). The analytic plume as
  designed cannot be evaluated either (its error changes sign); with centred
  nodes, a sweep added afterwards, it passes against a derived order of 2
  (2.09 ± 0.06).
- *Sub-step count* (cited from decision 0027, and then measured on real
  meteorology because the time-step sweeps pointed at it; not in the design):
  32 against 128 sub-steps is +3.4% ± 0.4% in the 0–40 m footprint of a stable
  night-time receptor whose inlet is 17 to 32 m above ERA5's boundary-layer
  height in the release hour, and −0.5% to −0.6% at two daytime receptors.
  One night, one site. The independent review of PR #98
  replicated it at another seed (+2.9% ± 0.3%; its own runs). Task A5a
  (PR #103, reviewed) found it to be mostly the first-order well-mixed error
  of the sub-step in the stable boundary layer's interior, carried by the
  drift kick moving the particle within its own sub-step (leading-order
  mechanism derived; +1.9% at 32 against 128 on a synthetic copy of the
  night, order 1.06 ± 0.04). Moving the particle with half the kick
  (a diagnostic, not in the model) removes 88-89% of it at the 185 m inlet
  and 95-99% at a 10 m inlet on two real nights (paired). The
  boundary-layer-top interface carries about 9% in the synthetic case and is
  not excluded as the source of the +0.3-0.4% left at 185 m. Five further
  stable nights give +1.0% to +2.7% at Tacolneston; pooled, the order is
  1.16 (1.04-1.28). *Qualified, 21 Dec 2026* (task SECHECK,
  [validation/standard-errors.md](validation/standard-errors.md)): these are
  seed-42 runs. The 88-89% is a point estimate from one seed. At the 185 m inlet
  seed 42 sits +0.32% ± 0.12% above six independent seeds per night in the
  32-against-128 ratio, a shared high draw that every seed-42 entry there carries
  (argued there); the interface was refuted as the source of what is left
  (task HALFKICK), and that "185 m residual" is not established as a sub-step
  error. The pooled order has an SE of 0.18 once the nights' shared random
  numbers are allowed for (1.16 ± 0.18).
  *Reframed, 22 Dec 2026:* the 32-against-128 numbers compare the default with its own finer
  run, which still carries about a quarter of the error. Against the half kick at 128
  sub-steps the default at 32 is +1.3% to +5.0% at Tacolneston on the six nights and the half kick
  at 32 within 0.5%, one noisy entry apart ([substep-error.md](validation/substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)). In the same study the steady-column reciprocity check
  (receptor 17 m above a held stable top) is off by 10%: backward/forward
  1.101 ± 0.021 at 128 sub-steps (1.03 with the half kick), not explained
  ([physics.md §8](physics.md#8-known-approximations);
  [dev/agent/progress/A5A-SUB.md](../dev/agent/progress/A5A-SUB.md)).
  Task HALFKICK put the half kick in the model as
  `turbulence.drift_displacement: half` (off by default; proposed decision
  0042) and tested it: closed columns within 0.006 of well mixed from 8 to 64
  sub-steps, the near-surface and σ-floor gate values closer to their limits,
  the existing gates passing with it forced on at their own seeds, the steady
  reciprocity ratio 1.025 ± 0.013 at 128, and (the independent reviewer's runs,
  steady reciprocity cases at seeds 0–5, 27 runs per option) the near-surface
  sum criterion failing in 0 of 27 runs against 11 of 27 off, verdicts 6
  against 16; on the moving-h surface receptor the mean sum 1.0001 against
  1.0065. Its pre-stated interface test failed in 2 of 24 entries; the reviewer
  attributes the change beside $h$ to the bulk correction (diffusion-limit
  prediction, no interface term). The slow gate
  `test_backward_footprint_equals_forward_concentration[convective_above_h]`
  fails on `main` at its own seed (agreement 0.894 against 0.90): a seed
  fluctuation that fails at 1 of 6 seeds with the option off and on, not a
  defect the option fixes; its companion `[straddling_stencil]` has no power
  for its fault as coded: the fault breaks reciprocity grossly (a one-way
  valve at $h$), but the joint selection removes every cell where it shows
  (§3, task A6TABLE; that the fault is applied to the forward runs too is not
  the reason)
  ([validation/substep-error.md](validation/substep-error.md)). *Qualified, 21 Dec 2026:* over 8 seeds per case (task A6TABLE, §3)
  the sum fails in 1 of 40 runs on against 16 of 40 off, the verdict in 7 and
  23; the remaining surface cell failures come mostly from the step order
  (draft PR #114), not the turbulence scheme.
- *Vertical grid.* Not shown to be converged: the 40-level default is +0.2% to
  +1.0% from 240 levels (a grid added afterwards), and at Mace Head the steps
  between grids grow as the grid is refined. Under the plan's rule the default
  fails against this study's noise at all three receptors and against one
  production release's noise at Mace Head. *Qualified, 21 Dec 2026:* that range
  is one day (17 January). Over six January days (task CONVDAYS,
  [grid-sensitivity.md §7](validation/grid-sensitivity.md#7-more-january-days-task-convdays))
  the production difference runs from −0.52% to +4.39% (median +0.45%), and
  convection carries all of it at Mace Head on the four days with
  convection-off runs at both grids. *Reframed, 22 Dec 2026:* these are distances from the
  default's own 240-level run, which carries the same convective placement error, so in 17 of
  18 entries they understate its distance from the reference used here: against the convection option's 240-level run the
  default at 40 levels is +0.03% to +7.23% (median +1.42%; [convection.md §6](convection.md#the-default-and-the-option-against-a-reference)).
- *Particle count.* The RMS error falls as N^−½: plume −0.52 ± 0.03, pass;
  emission pulse −0.52 ± 0.02, pass (a sweep added afterwards, not in the
  design); real meteorology −0.52 to −0.60 (± 0.09), pass, except the
  stable-night concentration at −0.628 ± 0.090, a fail against −0.625.
- *Sub-step count on the emission pulse* (cited): fails against this study's
  noise, passes against one production release's.

Every grade is in the first table of the page.

The scripts are in `scripts/validation/convergence/`:

| script | what it does |
| --- | --- |
| `run_plume.py` | The analytic plume of `test_plume_footprint.py` over time steps and particle counts, against the exact solution (CPU). |
| `run_synthetic.py` | The emission-pulse and horizontal-h reciprocity cases of §3 with only the time step and sub-step count replaced: the backward prediction and the forward tracer at each setting (GPU). |
| `run_realmet.py` | Three receptor-hours on ERA5 (Mace Head 10 m; Tacolneston 185 m by day and on a stable night; 17 January 2024, development data), shipped physics with convection, over vertical grids, time steps and particle counts (GPU). The met windows of each grid are read once and kept on disk. |
| `validate_records.py` | Checks every run record before it is pooled: complete, well formed, consistent with its own samples, with provenance, and equal to what its run printed in the logs. |
| `analyse.py`, `grading.py`, `report.py` | The paired differences, the fitted rates and the grades; write `convergence-summary.json` and `convergence.md`. Refuse records that fail validation or that come from two model sources. |
| `plots.py` | The figures, drawn from the summary with the figure library of §10. |

Regenerate the page and the figures from the records (seconds, CPU):

```bash
PYTHONPATH=src .venv/bin/python scripts/validation/convergence/analyse.py outputs/agents/A5/records \
    --logs outputs/agents/A5/logs --rerun-pulse outputs/agents/RERUN/pulse
PYTHONPATH=src .venv/bin/python scripts/validation/convergence/plots.py
```

The sweeps themselves need the GPU node and the ERA5 store, and are not run by
`pytest`; the grading and the analysis are tested on fabricated records
(`test_convergence_grading.py`, `test_convergence_analysis.py`).

Task SECHECK asked whether the member-based standard errors of the
real-meteorology studies predict the scatter between seeds:
**[validation/standard-errors.md](validation/standard-errors.md)**. Within one
case they do: for run means (inflation 0.94, 95% 0.78–1.05) and for the
32-against-128 ratio (1.04, 95% 0.78–1.30). At Tacolneston 185 m, where they were
once suspected low, the excess came from seed 42, which sits +0.32% ± 0.12% above
six independent seeds per night in that ratio, a high draw shared by every
seed-42 entry there. Pooled over nights that were all run at one seed they are
1.5–2.2 times too small, because those nights share their random numbers member
by member; pooled seed-42 statements (the half kick's "185 m residual", the
64-sub-step offset) fall below 2.3σ once the members are kept as the unit, and
12 within-case entries stated at 2.0–2.6σ are 2σ results as stated but not at the
upper inflation bound, so best estimates. (This paragraph
said "1.5–2.1" and "Tacolneston 185 m undetermined" until 21 Dec 2026; the page
it summarises gives the numbers above.)
