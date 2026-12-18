# Task queues

_Task specifications for coding-agent sessions. Read
[INSTRUCTIONS.md](INSTRUCTIONS.md) first. Roadmap IDs refer to
[dev/roadmap.md](../roadmap.md). Task status is derived from the repository (see INSTRUCTIONS.md §1);
per-task records live in [progress/](progress/). Written 2026-09-16; the human operator
reorders and edits this file weekly._

Two queues. **Queue A** is sequential: numerics-touching work before the
physics freeze, then the freeze, then validation. **Queue B** is infrastructure
and can run in parallel in a second allocation, which the human submits.
Agents never submit jobs; all work runs on the node of the allocation they are
in. Each task states its model
class, size, dependencies, scope, acceptance criteria and verification. Expected
runtimes are for a single GH200 unless stated.

Every spec inherits the verification standard in INSTRUCTIONS.md §3; the
"Verification" lines below are the task-specific additions.

Findings from the 2026-08-22 physics specification review are folded into the
tasks below and tagged **[PR-F1]** to **[PR-F8]**. The review itself is not in
the repository; each spec states the finding it addresses in full.

**Contents**

- [Queue A: numerics and validation](#queue-a-numerics-and-validation)
- [Queue B: infrastructure](#queue-b-infrastructure)
- [Final task: v1 release gate](#final-task-v1-release-gate)
- [Later queues (not yet specified)](#later-queues-not-yet-specified)

---

## Queue A: numerics and validation

Model: Opus 5.5, high effort. Run strictly in order unless a task is BLOCKED.

### A00 — Consistent time-ago bin width [PR-F1]

- **Roadmap:** prerequisite for A0. **Size:** S. **Depends on:** nothing.
  **Decision record:** required (0016).
- **Finding.** Per-particle time-ago bins are indexed hourly
  (`floor(elapsed_s / 3600)` in `src/lpdm/main.py`, both the eager and the
  static paths, and `_footprint_time_bin_index`), but the output metadata
  labels each bin as `simulation.length_seconds / 3600 / n_time_bins` hours
  wide (`time_ago_start_hours` / `time_ago_end_hours`). When
  `1 < n_time_bins < length_hours` the labels are wrong and residence older
  than `n_time_bins` hours is dropped by the gridder. Single-bin runs are
  special-cased (all ages clamped into bin 0) and are correct; the shipped
  multi-bin configs use one bin per hour and are unaffected. The defect is
  latent but will be hit as soon as coarser bins are used (e.g. daily bins on a
  30-day run), which the storage items invite.
- **Already done (PR #41, 23 Nov 2026).** The labels are one hour wide,
  matching the indexing. The axis also adds one bin per started hour of the
  longest release window: ages count from the window's end, and every
  particle is now followed for the full length from its own release, so ages
  reach the length plus the window. What remains is below. Where it says
  `length_seconds`, read the length plus the longest release window.
- **Scope.** Add `output_grid.time_bin_seconds` (default 3600). Index bins as
  `floor(elapsed_s / time_bin_seconds)` on both runtime paths and in
  `_footprint_time_bin_index`, and derive the metadata from the same value.
  Keep the single-bin special case (time-integrated). Validate at config load:
  if `n_time_bins > 1` and `n_time_bins * time_bin_seconds < length_seconds`,
  raise unless a new `output_grid.drop_older_ages: true` is set, so dropping
  old residence is always an explicit choice. The value must reach the
  compiled step as a tensor or a construction-time constant, never a
  per-step Python scalar (decision 0004).
- **Output contract.** The change to `time_ago_*_hours` values and the new
  config fields are authorised by this spec; document them in README "Outputs"
  and in `docs/physics.md` footprint section.
- **Acceptance.** Tests: labels match indexing for (bins, width, length)
  combinations including 1 bin, bins = hours, and daily bins on a multi-day
  run; residence conservation when bins cover the run; the validation error
  when they do not. Existing `test_footprint_time_bin_index_advances_each_hour`
  still passes unchanged. Decision record 0016 states the choice.
- **Verification.** All shipped configs produce bit-identical footprints on CPU
  (they use 1 bin, or bins = hours with the 1 h default); graph capture intact.

### A01 — Model levels as the default meteorology (6d)

- **Size:** S–M. **Depends on:** A00; a model-level cube for the reference
  configuration's domain and period listed in the data inventory (stop if
  none is listed). **Decision record:** 0017 (proposed; set its status to
  adopted in this PR).
- **Why.** The model-level reader exists (decision 0010) but has never been
  run end to end on a GH200, and everything (downloads, shipped configs, the
  built-in vertical grid) still defaults to pressure levels. Decision 0017
  makes model levels the default. This changes footprints everywhere, so it
  must land before the golden fixtures (A0) and the freeze.
- **Scope.**
  - **Validate the path.** Run the reference multi-site config on the
    model-level cube and on the matching pressure-level cube, same releases
    and seed. Report the differences in integrated sensitivity per release,
    the log-ratio map and the near-surface residence, and say whether their
    direction is what denser near-surface levels would predict. Check the
    hydrostatically reconstructed pressure against pressures from ECMWF's
    published L137 a/b table (commit a copy as test data, with its source), as
    a test only (decision 0010 keeps a/b out of production). Report whether the
    difference is small enough for the convection trigger and the omega-to-w
    conversion.
  - **Change the defaults.** (If met-bazarr already writes model-level stores
    in the `glide` format when this task starts, use those for the
    validation runs below and make only the config and ladder changes here;
    the download scripts are retired in B1.) `scripts/download_sample_cube.py` and
    `scripts/download_era5.sh` download model levels by default,
    with an option to fetch only the levels below a given height (default:
    enough to cover `alt_max_m` of the shipped configs). Shipped configs read
    `data/era5-model/`. The built-in ladder used when
    `met_domain.vertical_levels` is unset becomes 40 stretched levels from
    `first_layer_m` (interim; A5 sets the converged value). Update
    `make_multisite_config.py` and the shipped SLURM memory requests for the
    larger cache.
  - **Docs.** `docs/met_schema.md` (default level type, ladder default, cache
    sizes), the README quick start, the ladder description in
    `docs/physics.md`, `dev/agent-operations.md` data inventory, and the
    STATUS.md "Model-level meteorology" row (validated, now the default).
- **Out of scope.** Removing pressure-level support; any physics change.
- **Acceptance.** The comparison above reported in the task's progress file
  with a figure; a test that the default ladder has 40 levels and spans
  `alt_max_m`; existing tests pass (tests that rely on the old 23-level default
  pin it explicitly rather than being loosened); a GH200 run on the
  model-level cube completes with graph capture intact; benchmark of both runs
  (footprints per second, met-fetch time, host memory).
- **Verification.** Pressure-level runs with an explicit 23-level ladder are
  bit-identical to before on CPU.
- **Runtime.** Two reference runs on GH200: about 1 h.

### A02 — Convection for each column, at the meteorology's interval

- **Size:** M–L. **Depends on:** A01. Must merge before A0 (golden
  fixtures) and the freeze: it changes footprints wherever convection is on.
  Write a decision record.
- **Why.** The Tier 2 runs have deep convection on in FLEXPART, NAME and
  GLIDE (`docs/validation-plan.md`, Tier 2, "Settings that all three models
  share"). GLIDE's scheme has two limits that make that comparison
  meaningless over a continental domain (`docs/convection.md` §7 item 1;
  `docs/physics.md`, approximations table):
  - it lifts one parcel in the mean profile of the whole meteorology box,
    so convection is on or off everywhere at once;
  - its interval is fixed at 3,600 s, which is wrong on meteorology that is
    not hourly (the Met Office fields, task B14).
- **Scope.**
  - Work out the redistribution matrix for each (longitude, latitude) column
    of the meteorology, and move each particle with the matrix of the column
    it is in. Keep it vectorised over columns; no Python loop over columns.
  - Apply the scheme once per meteorology interval, read from the store, in
    place of the fixed 3,600 s.
  - Update `docs/convection.md` (§4, §7), `docs/physics.md` and STATUS.md.
- **Out of scope.** The other simplifications in `docs/convection.md` §7
  (detrainment profile, downdraughts, closure). They stay roadmap 6c.
- **Acceptance.**
  - With `convection.scheme: none`, output is bit-identical to before on
    CPU.
  - On a meteorology box that is uniform in the horizontal, the new scheme
    gives the same matrix in every column, equal to the old scheme's.
  - Mass conservation holds in every column (existing tests extended).
  - A test with two columns, one unstable and one stable, shows convection
    in the first only.
  - On hourly ERA5 the interval is 3,600 s; on a store thinned to 3-hourly
    it is 10,800 s.
  - Benchmark with the A0 harness when it exists, or `scripts/` timing
    before it does: report the cost against the old scheme.
- **Stop for the human** if the cost more than doubles the reference
  configuration's wall time, or if the work cannot be finished without one
  of the out-of-scope items. The fallback is theirs to choose: convection
  off in all three models for Tier 2.
- **Runtime.** Reference config twice: about 1 h.

### A03 — Boundary-layer depth limits, and the meander term's loose ends

- **Size:** S–M. **Depends on:** A01. Must merge before A0 and the freeze.
  Write a decision record.
- **Why.** Decisions of 16 November 2026 on the reference runs
  (`docs/reference-runs.md` §7; `docs/validation-plan.md`, Tier 2).
- **Scope.**
  - **Boundary-layer depth limits.** Replace the constant `BLH_MIN_M`
    (`src/lpdm/turbulence/hanna.py`) with two configuration options, a
    minimum and a maximum. The defaults keep today's behaviour (50 m, no
    maximum). The validation configurations set 100 m and 4,500 m, the
    values FLEXPART and NAME use in the reference runs. Apply the limits
    everywhere the depth is used.
  - **Meander timescale.** When `turbulence.meander.timescale_seconds` is
    unset, use half the meteorology interval read from the store, not a
    fixed 1,800 s. On hourly ERA5 nothing changes. Remove the matching item
    from STATUS.md.
  - **Tier 0 meander test, part 1.** Uniform wind, fixed meander velocity
    scale and timescale, all other processes off. Compare the cloud's
    horizontal variance with the exact variance of an Ornstein–Uhlenbeck
    displacement that starts from rest, at several times from well below to
    well above the timescale. State the formula in the test and in
    `docs/turbulence.md` §7.
  - **Tier 0 meander test, part 2.** The term has no drift correction for a
    velocity scale that varies in space (`docs/turbulence.md` §7). Start
    particles evenly over the EUR box on one case-library day, switch off
    everything but the meander term, and report how uneven they are after
    10 days, with the particle noise for comparison. Do not add a drift
    term. Report the number and stop for the human if the unevenness is
    more than the noise.
  - **The top of the model.** State in `docs/physics.md` what GLIDE does
    with a particle that reaches the top of its vertical grid, with the
    code location and a test. Change nothing.
  - **Stopping by age.** State, with the code location and a test, whether
    GLIDE stops each particle 240 hours after its own release or ends the
    run at a fixed time (task A10 needs the first). Change nothing here;
    report it.
- **Acceptance.** Shipped configurations give bit-identical output on CPU;
  tests for both limits, for the timescale on an hourly and a 3-hourly
  store, and for meander part 1; the part 2 number, the top and the
  stopping rule reported in the progress file.
- **Runtime.** Minutes, plus one 10-day run for part 2.

### A04 — Divide each particle by the dry-air density as it is counted (decision 0022)

- **Size:** S–M. **Depends on:** A01 (the model-level met path, which reads
  specific humidity). Must merge before A0 and the freeze, because it changes
  every footprint. **Decision record:** 0022 (adopted); read it first.
- **Why.** The reference footprint (`docs/reference-runs.md` §6) divides each
  particle by the air density at the moment it is counted. GLIDE counts plain
  seconds, and `to_stilt_surface_footprint` (`src/lpdm/comparison.py`) divides
  the sum by one density per cell. Near the surface, residence and density vary
  together (more time in the layer at night, in denser air), so dividing
  afterwards is biased (validation review of 21 Nov 2026, finding 3). Both
  reference models divide while counting; decision 0022 gives the evidence.
- **Scope.**
  - **The weighting.** Add `output_grid.density_weighting: dry_air | none`.
    With `dry_air`, each particle's contribution to the gridder is divided by
    ρ_d = (p − e) / (R_d T), with R_d = 287.05 J kg⁻¹ K⁻¹ and e the vapour
    pressure from specific humidity, e = q p / (0.622 + 0.378 q). Evaluate it
    at the position where the particle is counted, in the step's met window
    and with the step's time weight (`_step_window_time`): T and q
    interpolated from the model levels to the particle's height, and p from
    the surface pressure at that height (the hydrostatic pressure GLIDE
    already reconstructs, decision 0010). Both step paths; on the static path
    as tensor operations inside the captured step, with no host sync and no
    per-step Python scalar (decision 0004).
  - **Default.** `dry_air` for the validation configurations. Decide the
    shipped default in the PR (decision 0022 proposes `dry_air`) and say
    which shipped configurations change.
  - **Output contract.** With `dry_air`, the raw footprint is in s m³ kg⁻¹ of
    dry air; record the weighting, its formula and the units in the footprint
    store attributes and `run_metadata.json`. M_air / h then gives
    m² s mol⁻¹ with no further density. This additive change is authorised by
    this spec; document it in README "Outputs" and `docs/physics.md` §7.
  - **The helper refuses to divide twice.** `to_stilt_surface_footprint`
    reads the weighting from the footprint's attributes: for a weighted
    footprint it applies M_air / h only, and raises if given an air density.
    Mark `surface_air_density_from_met` as for unweighted footprints only.
  - **Reference-model conversions**, in the comparison code, for A8a and A10:
    - FLEXPART: native s m³ kg⁻¹ (moist air, p / (R_d T_v)), summed over
      output times, × M_air / h, × p / ((p − e)(1 + 0.608 q)) per cell;
    - NAME: Mixing Ratio in ppm s (per cell, p / (R_d T)),
      × 10⁻⁶ × cell area ÷ 3,600 s, × p / (p − e) per cell;
    - each correction factor averaged over the footprint's period from that
      model's own meteorology, passed in as a field (the functions take the
      fields; they never read restricted data themselves).
- **Acceptance.** Tests:
  - the review's two cases, one cell, a 40 m layer, densities 1.0 and
    1.2 kg m⁻³, residence 90/10 and 10/90 s: 0.071218 and 0.061561
    m² s mol⁻¹ (`0.02897 / 40 × (s₁/ρ₁ + s₂/ρ₂)`), through the gridder and
    the conversion, on both step paths;
  - uniform met: the weighted footprint equals the unweighted one divided by
    ρ_d, to float32 rounding;
  - humidity: with q > 0, ρ_d is smaller than p / (R_d T) by the factor
    (p − e) / p;
  - `density_weighting: none` is bit-identical to today on CPU; graph capture
    intact on CUDA with `dry_air`;
  - the helper raises when asked to divide a weighted footprint again;
  - the FLEXPART and NAME conversions on synthetic inputs with known answers.
- **Measure the real error.** On standard case 3 (stable night, CBW-20) and
  case 4 (convective afternoon, LEF), compare the new footprint, converted
  with M_air / h, against the old one converted with the helper and a mean
  surface density. Report the change in total sensitivity and its map in the
  progress file. This is the size of the error the review found, for the
  paper.
- **Runtime.** Tests, plus two single-release runs.

### A0 — Golden fixtures, comparison and benchmark harness

- **Roadmap:** enabler for everything. **Size:** S. **Depends on:** A01.
- **Scope.** Create `scripts/agent/make_golden.py`, `scripts/agent/compare_golden.py`
  and `scripts/agent/benchmark.py`.
  - `make_golden.py` runs a named config with a fixed seed and stores the
    footprint tensor, endpoint particles and run metadata under
    `tests/golden/<config-name>/` (small configs) or under the outputs
    directory (large), with a JSON manifest (git rev, config hash, device,
    seed, torch version).
  - `compare_golden.py` compares a fresh run to a stored fixture and prints
    max absolute, max relative and integrated-sensitivity differences per
    release, plus pass/fail at a tolerance given on the command line.
  - `benchmark.py` runs a config with `GLIDE_PHASE_TIMERS=1`, parses the phase
    breakdown, and prints footprints per second and the phase table in
    Markdown.
- **Fixtures to generate:** smoke config on CPU eager (committed, small);
  smoke config on CUDA static path; reference multi-site config on CUDA (kept
  in outputs, manifest committed).
- **GPU tolerance (decided 24 Nov 2026, Matt).** With the dry-air weighting
  (decision 0022, A04) each particle adds a different amount to the footprint,
  and CUDA's `scatter_add_` sums them in an order that varies between runs, so
  two same-seed GPU runs differ in the last bits: up to 1.4 × 10⁻⁶ relative
  per value (A04) and 5.3 × 10⁻⁷ (B12); runs with `density_weighting: none`
  were bit-identical. This is accepted rather than made deterministic. The
  CUDA fixtures are compared with, per footprint cell,
  |a − b| ≤ 1e-5 × |b| + 1e-7 × max|b| (the absolute floor keeps near-empty
  cells from failing on relative noise), and each release's total footprint
  within 1e-6 relative. CPU fixtures stay bit-identical. `compare_golden.py`
  takes these as its defaults for a CUDA fixture and prints the largest
  value of each criterion, so a drift towards the limit is visible.
- **Out of scope.** Any change to `src/lpdm/`.
- **Acceptance.** Fixtures exist and are documented in `docs/VALIDATION.md`
  (new subsection "Golden fixtures"); `compare_golden.py` on the same rev passes
  bit-identically on CPU and within the GPU tolerance below on CUDA;
  `benchmark.py` output for the reference config is recorded as the baseline
  in the new `docs/VALIDATION.md` subsection and in the task's progress file.
- **Runtime.** Reference config on GH200: ~25 min.

### A1 — Sub-time the residual phase (6a)

- **Size:** S. **Depends on:** A0.
- **Scope.** Add named timers inside the per-step residual (wind-mean
  diagnostic, mask and liveness bookkeeping, particle generation, output
  writes, Python loop overhead, convection) so the phase table attributes all
  wall time. Re-profile convection after the vectorised parcel lift. Do not
  optimise anything in this task; measure.
- **Also [PR-F2]: sub-step saturation on the graph path.** The once-per-run
  warning when particles hit `max_substeps` fires only on the dynamic path
  (`HannaScheme`, around the `hit max_substeps` log); the static/graph path
  skips it, yet saturation is exactly where the drift and reflection accuracy
  target is violated. Add a device-side counter of saturated particle-steps,
  accumulated inside the captured step with no host sync, read once per met
  window, logged with the same wording as the dynamic path, and recorded in
  `run_metadata.json` (additive). Update the `docs/physics.md` sub-stepping
  section to say the warning now covers both paths.
- **Acceptance.** Saturation count reported on both paths for a config
  forced to saturate (small `max_substeps`), and zero on the smoke config; phase
  table for the reference config with no "residual"
  bucket above 5% of wall; convection re-profiled; the two largest consumers
  named in STATUS.md "Performance" with numbers. List follow-up optimisation tasks under `proposed follow-ups` in the
  task's progress file.
- **Verification.** Golden bit-identical on CPU (timers must not change
  numerics); graph capture intact.

### A2 — Kernel deposition in the gridder (2b)

- **Size:** S–M. **Depends on:** A0. **Decision record:** 0012.
- **Split (validation review, 23 Nov 2026).** Only the deposition position
  ([PR-F4], below) is needed before the freeze: A3 uses it, and A5 sweeps it.
  The Gaussian kernel is deferred to after v1. All graded runs use delta
  deposition, so the kernel would add code to the frozen physics that no
  graded run uses. Do the deposition position first, as its own PR; the rest
  of this task waits.
- **Scope.** Read decision 0012 first: the kernel is a numerical parameter,
  converged and never tuned, and delta deposition stays the reference. Add
  `output_grid.deposition` with `kind: delta | gaussian` (default `delta`, so
  behaviour is unchanged by default). Gaussian deposition spreads each
  particle's residence weight over a fixed 5×5-cell horizontal stencil computed
  from its sub-cell position; the stencil is a fixed size so shapes stay static.
  Mass is conserved exactly (weights normalised over the in-grid stencil).
  Vertical bins keep delta deposition.
- **Bandwidth.** `bandwidth_fraction` (initial value 0.2; A5 sets the converged
  value) times the local cloud spread: the horizontal standard deviation, in
  metres, of the active particles of each release within each age band,
  computed every step with sync-free scatter reductions (sum, sum of squares,
  count per release and band). Capped at `bandwidth_max_cells` (default 1.0)
  cell widths, so the stencil holds at least ±2 bandwidths. Optional fallback
  `bandwidth_mode: time_since_release` for comparison only. Works with the
  release axis and the nested grid (B6) later.
- **Metadata.** Record the deposition kind, position, fraction, cap and mode in
  `run_metadata.json` and the footprint store attributes. This additive change
  to the output contract is authorised by this spec.
- **Docs.** Add kernel smoothing to the known-approximations table in
  `docs/physics.md` with the bias formula from decision 0012: total smoothing
  variance h² plus Δ²/12, so a plume of width σ appears with width
  √(σ² + h² + Δ²/12).
- **Also [PR-F4]: deposition position.** Residence is currently deposited at
  the particle's position after advection, turbulence and convection, i.e.
  endpoint quadrature: a particle crossing cell or vertical-bin boundaries
  during a step contributes nothing to the cells it traversed. Add
  `output_grid.deposition.position: endpoint | trapezoid` (default `endpoint`,
  bit-identical). `trapezoid` counts half of each step at each end; it was added
  after scoring the rules against fine-time residence, and is proposed as the
  default ([decision 0029](../decisions/0029-trapezoid-residence-counting.md)).
  The RK2-predictor `midpoint` first specified here, and the `step_mean` that
  replaced it ([decision 0026](../decisions/0026-step-mean-deposition-position.md)),
  were both removed as measured-biased.
  List endpoint quadrature under known approximations in `docs/physics.md`
  regardless of the default.
- **Acceptance.** New tests:
  - conservation with the kernel, including at the domain edge;
  - convergence to the delta result as `bandwidth_fraction` → 0;
  - **exact bias**: on the analytic plume, the kernel footprint matches the
    analytic footprint smoothed by the predicted variance h² + Δ²/12, to the
    same tolerance the existing plume test uses;
  - a noise test showing variance reduction at fixed particle count;
  - **split plume**: on synthetic met with strong horizontal shear that splits
    one release into two branches, the kernel footprint stays within particle
    noise of the delta footprint at the initial fraction. A bimodal cloud
    overstates local spread, so this is the case most likely to over-smooth;
  - (dropped with `step_mean`, decision 0029: the analytic plume with u′ = 0
    cannot rank the rules, and its release is above the counted layer.)
  Figure: plume footprint delta vs kernel vs analytic (Tier 0 set). `docs/physics.md` footprint section updated.
- **Verification.** With `kind: delta` golden bit-identical on CPU. Graph
  capture intact with `kind: gaussian` on CUDA.
- **Runtime.** Tests only; GPU smoke run.

### A3 — Multi-rate time stepping (7a)

- **Size:** M. **Depends on:** A1, A2. **Decision record:** 0011.
- **Scope.** Give each particle its own outer step Δt_i ∈ {Δt, 2Δt, 4Δt, …, Δt_max}
  chosen from local criteria (height above the boundary layer, |w|, σ_w, T_L,
  and a CFL-type bound on the met grid), re-evaluated once per met window. The
  loop keeps a fixed trip count: a particle advances only on the iterations
  that are multiples of its rate, gated by multiply, never by index. Residence
  accumulation uses the particle's own Δt_i and the `trapezoid` deposition
  from A2 [PR-F4], because a long far-field step makes endpoint
  quadrature coarser in proportion to the step. Reflection, the OU sub-stepping and
  the drift are integrated over Δt_i. Time interpolation of the met remains
  correct across the window.
- **Out of scope.** Particle aggregation; changes to the turbulence
  parameterisation.
- **Acceptance.** Well-mixed gates pass; analytic plume and Taylor tests pass
  (they run in the boundary layer, so Δt_i = Δt there); a new test on a
  two-layer synthetic met shows far-field particles taking the long step and
  the footprint agreeing with the single-rate run within a declared tolerance;
  reference-config golden difference within the tolerance declared in the PR
  (numerics task); benchmark before/after showing the step count and wall-time
  reduction. Default remains single-rate until A5 sets defaults.
- **Verification.** Parity static/dynamic; capture intact; benchmark.
- **Runtime.** Reference config twice: ~50 min.

### A4 — Local metric coordinates and half-precision met (7f, 7e)

- **Size:** S. **Depends on:** A3.
- **Scope.** (i) Store particle positions in metres relative to the met-domain
  origin (local equal-area or equirectangular with cos(lat) scaling), converting
  to degrees only at the reader and gridder boundaries. Exact to fp32 rounding.
  (ii) Behind a flag, hold the per-window met channel tensor in bf16 for the
  trilinear gather, with fp32 accumulation. Off by default.
- **Acceptance.** (i) Golden differences at fp32 rounding level on CPU and
  documented; all tests pass. (ii) A/B on the reference config: parity
  difference reported; benchmark before/after; recommendation recorded in the task's progress file whether to enable by default (decision record required if yes).
- **Verification.** Capture intact in both modes.
- **Runtime.** ~1 h.

### A4b — Sort particles for memory locality (7i)

- **Size:** S. **Depends on:** A4.
- **Why.** Interpolating the meteorology to particle positions is limited by
  memory access. MPTRAC (Hoffmann et al., 2022, doi:10.5194/gmd-15-2731-2022)
  periodically re-orders particles by position so that neighbouring threads
  read neighbouring meteorology. Whether this pays off for GLIDE depends on
  the share of time in the trilinear gather, which A1 measures.
- **Scope.** Every N steps (configurable, default off), compute a sort key
  from each particle's grid cell (for example a space-filling-curve index of
  its horizontal cell and level), and permute every per-particle state tensor
  by it, including the release index, the time-ago bookkeeping, the RNG state
  and any per-particle parameters, so the per-release accounting is
  unchanged. Use a static-shape `argsort` and `index_select`, so the step
  stays inside the captured CUDA graph (decision 0004), and keep it out of
  the eager CPU reference path unless enabled.
- **Out of scope.** Changing how particles are batched by release (7h).
- **Acceptance.** On the reference config: benchmark before and after at two
  or three sort intervals; footprints agree with the unsorted run within
  floating-point rounding (sums are taken in a different order, so not
  bit-identical) and per-release totals are unchanged; graph capture intact.
  If the best interval saves less than 5% of wall time, record the result in
  the progress file and leave it off by default.
- **Verification.** Golden comparison at rounding tolerance; parity
  static/dynamic with sorting on.

### A5 — Convergence studies and defaults (1b, 7b)

- **Size:** M. **Depends on:** A2, A3, A4, A4b.
- **Scope.** Sweeps on the analytic plume and on one real-met case from the
  case library: Δt and Δt_max (multi-rate), sub-step accuracy target, particle
  count, vertical ladder, kernel bandwidth, and deposition position (endpoint,
  trapezoid) [PR-F4]. Report sub-step saturation counts from A1 [PR-F2] for
  every sweep point. Produce error-against-parameter
  figures with expected slopes (Tier 0 figure set) and a table. Propose the v1
  defaults with the converged values. Grade as `docs/validation-plan.md` §3
  says (Tier 0, convergence): a fitted rate for particle count (−1/2) and
  for Δt; for the sub-step target and the vertical ladder, the error falls
  and the default sits where further refinement changes the result by less
  than the particle noise. **Before running the Δt sweep,** state the order
  of the stepping scheme from the code and record it in the task notes.
- **Kernel bandwidth** (decision 0012). **Deferred to after v1 with the
  kernel (A2).** Before the freeze, A5 depends only on A2's deposition
  position. When the kernel lands: sweep `bandwidth_fraction` over
  0, 0.05, 0.1, 0.2, 0.3 and 0.5 on the analytic plume, the real-met case and
  the A2 split-plume case. Take a delta-deposition run with a large particle
  count as the reference for each case. The **converged fraction** is the
  largest for which the kernel footprint, at the standard particle count, stays
  within the particle noise of that reference, in every case. Report the noise
  reduction at the converged fraction, expressed as the particle count delta
  deposition would need for the same noise. Record the rule from decision 0012
  in the proposed-defaults record: validation and calibration use delta
  deposition, and the kernel is allowed in production only at or below the
  converged fraction.
- **Acceptance.** Figures and table in `docs/validation/`; a decision record
  proposing the new defaults (the human accepts by merging it); no default is
  changed in this task. For the kernel: a figure of footprint difference from
  the reference against bandwidth fraction for each case, with the particle
  noise band, and the converged fraction marked.
- **Runtime.** Sweeps: budget 6 GPU-hours; stop and report if exceeded.

### A5a — Where the stable-night sub-step error and the vertical-grid sensitivity come from

_Added 18 Dec 2026 from task A5 (PR #98) and its independent review. Proposed
by the coordinating session (Claude Fable 5.2) and agreed by Matt in session;
the reasoning marked "argued" below has not been tested._

- **Size:** S–M. **Depends on:** A5 (PR #98). **Before the `v0-physics` tag.**
  **Model:** Opus 5.5, high effort.
- **Why.** Decision 0027 chose 32 turbulence sub-steps for v1 on a −1.0%
  error on the emission-pulse case, against a tolerance of 1% on the
  predicted enhancement. A5 measured, on January 2024 ERA5 at Tacolneston
  185 m on a stable night (17 Jan 2024, 06 UTC), a 0–40 m footprint at 32
  sub-steps +3.41% ± 0.35% above 128 sub-steps (64: +0.94% ± 0.21%); the
  review replicated it with new seeds (pooled +3.33% ± 0.21%) and found that
  only the sub-step count differs between the runs. The two daytime receptors
  are −0.5% and −0.6%. `runtime.substep_exceedance` is zero there (largest
  sub-step 0.13 of $T_{Lw}$), so the error is not an unresolved Lagrangian
  timescale. The inlet was 17–32 m above ERA5's boundary-layer height in the
  release hour. Argued, not measured: the error comes from how a sub-step
  treats the boundary-layer-top interface or the gradients beside it, not
  from the smooth interior. If so, neither a per-particle adaptive count
  keyed on $T_{Lw}$ nor a higher-order interior integrator removes it.
- **Scope.**
  1. A synthetic forward/backward reciprocity case in the A6 harness with an
     exact reference: an elevated receptor just above a shallow stable
     boundary layer (take the profile from the A5 night; state how), steady
     and horizontally uniform, both starts of decision 0037 as the theory
     requires. Show first that it reproduces the sign and rough size of the
     real-meteorology effect under sub-step refinement (16, 32, 64, 128,
     256). If it does not, say so and stop: the case is then not a model of
     the effect.
  2. Attribute the error by switching one thing at a time, each through a
     private test-only switch with the default path bit-identical: the
     interface rule at $h$ (decision 0028), the drift gradient at the σ_w
     floor (0030), the density drift, the ground reflection, the receptor's
     distance above $h$ (sweep it through and away from the interface), and
     the outer step at a fixed sub-step length.
  3. Report which term carries the error, its order in the sub-step length,
     and whether 128 sub-steps is converged against the forward reference.
  4. On real meteorology (January 2024 EUROPE store only): the 32 / 64 / 128
     trio on four or five other stable nights and at a surface inlet, to say
     how common the regime is.
  5. **The vertical grid's sensitivity** (added 18 Dec 2026; separate from
     items 1–4 and can run first). A5 found the 0–40 m footprint at Mace Head
     10 m, 13 UTC, +0.64% ± 0.04% at the 40-level default against 160 levels
     and +1.04% ± 0.05% against 240, with the step between successive grids
     growing (+0.01, +0.10, +0.21, +0.32, +0.40%), although from 80 levels
     the grid is finer than ERA5's own levels below 5 km. Argued by A5, not
     measured: the free-troposphere gradient-Richardson closure is evaluated
     on differences between grid levels, so its diffusivity depends on their
     spacing. FLEXPART has no such closure (constant diffusivities above the
     boundary layer) and takes its height grid from the model levels at one
     reference column. Test it: rerun the Mace Head and Tacolneston grid
     comparison (40, 80, 160, 240 levels; A5's records, seeds and scripts)
     with the free-troposphere turbulence held the same on every grid,
     through a private test-only switch with the default path bit-identical.
     Two variants: the closure's fields computed once on a fixed grid (the
     40-level one, or ERA5's levels at each column) and interpolated to the
     run's grid; and the closure replaced by a constant diffusivity. If the
     growth with refinement disappears in the first, the cause is the
     closure's stencil. Then report, as a comparison only, the same receptors
     on a grid built FLEXPART's way (the model-level heights at a
     low-terrain reference column).
- **Out of scope.** No change to a default, to decision 0027, to the
  vertical grid or to the production step. A fix, if one is identified, is a
  separate task with its own decision record.
- **Acceptance.** A table of the error against sub-step length for each
  switch, with standard errors and the comparison type stated; the
  attribution stated as measured, derived or argued; the frequency table;
  for item 5, the grid table for each variant beside A5's, and a statement
  of whether the closure explains the sensitivity;
  `docs/VALIDATION.md` and `docs/physics.md` §8 updated; an independent
  review before the result is relayed.
- **Runtime.** Synthetic part on CPU. Real-meteorology part: about 35
  GPU-minutes per night (A5's measured 301 / 573 / 1109 s at 32 / 64 / 128,
  eager); budget 4 GPU-hours. Item 5: A5's 48-hour grid runs took host memory
  of 6 GiB at 40 levels, 21 GiB at 160 and 30 GiB at 240; budget 2 further
  GPU-hours, and reuse A5's meteorology cache on scratch if it is still
  there.

### A5b — Turbulence integrator prototypes in a column

_Added 18 Dec 2026 with A5a. The candidates and test programme are those of
the external integrator study of 30 Nov 2026 (Codex; in the paper repository
under `reviews/`), which was proposed for after v1 and is brought forward
because 32 sub-steps is now shown to miss the 1% tolerance in one regime and
64 costs about twice the step time._

- **Size:** M–L. **Depends on:** A5a (its case is one of the tests, and its
  attribution decides which candidate is worth building first).
  **Before the `v0-physics` tag, time-boxed:** stop and report after one
  week of sessions whatever the state. **Model:** Opus 5.5, high effort.
- **Why a different integrator and not an adaptive count.** The present
  sub-step samples the drift at the start and moves the particle with the end
  velocity: first order, so halving the error doubles the cost. The
  per-particle adaptive count that decision 0027 replaced biased the
  well-mixed state by itself (a sub-step length that depends on height), a
  count that only adds sub-steps near the ground still biased the neutral
  column, and neither would have refined in the A5 case, where $T_{Lw}$ is
  resolved. A fixed global count also keeps the CUDA-graph step's static
  shapes (decision 0004).
- **Scope.** In a private single-column harness that reuses the production
  coefficient, density, interface and carry routines (no production change):
  1. the present scheme as the baseline, bit-identical to production in the
     column;
  2. a symmetric splitting (half drift kick, half displacement, exact OU,
     half displacement, half kick), with the ground and the interface handled
     on each displacement leg;
  3. the exact joint velocity–displacement OU update with the drift frozen
     over the sub-step, and its analytic moments as a test oracle;
  4. a stochastic predictor–corrector (Honeycutt) only if 2 and 3 point to
     coefficient sampling as the limit.
  Compare each at 4, 8, 16 and 32 sub-steps with the baseline at 32, 64 and
  128 on: the three well-mixed columns (stable, neutral, convective; ground
  and boundary-layer-top occupancy and directional exchange), the A5a stable
  case, the emission pulse, and the steady and moving-$h$ reciprocity cases.
  Test the smooth interior, the ground and the interface separately, so that
  a gain lost at one of them is attributed to it. Measure step cost
  (coefficient evaluations, random draws, GPU wall time), not only accuracy.
- **Decision rule** (for the human; the task proposes, it does not choose).
  A candidate goes forward if it meets 1% on the named observables (whole
  95% interval inside ±1%, as the integrator study proposes) at a sub-step
  count whose measured step cost is below the baseline's at 64. If the error
  is in the interface rule, that is fixed first and the count re-studied. If
  neither, v1 ships the present scheme at 64 as the documented fallback of
  decision 0027.
- **Acceptance.** Error-against-cost table and figure for every candidate
  and test, with standard errors; a decision record proposing the integrator
  and count for v1 with what is not shown; no production default changed. A
  production implementation (both step paths, compiled CUDA graph, golden
  fixtures regenerated once, reciprocity studies rerun) is a separate task
  after the human accepts.
- **Note on cost of delay.** Before the tag a new integrator costs a fixture
  regeneration and a rerun of the Tier 0 studies. After the tag and the
  pre-registration it is a new physics version and a rerun of Tiers 1–3.

### A6 — Forward–backward reciprocity test (1b)

- **Size:** S–M. **Depends on:** A5.
- **Scope.** A forward integration mode usable only from tests (release a unit
  source, accumulate concentration at the receptor cell), and a test that the
  backward footprint from the receptor equals the forward concentration field
  at every cell, on synthetic met with turbulence and reflection on. Figure:
  forward field beside backward footprint, 1:1 scatter.
- **Acceptance.** Test passes at the tolerance in `docs/validation-plan.md`
  §3 (Tier 0, reciprocity: the tested cells are chosen by a separate
  backward run, at least 50 particles each) with a stated particle
  count; a "teeth" companion shows the test fails when the backward sign flip
  of the drift is removed. `docs/physics.md` backward-construction section
  cites the test.

### A7 — In-batch parameter ensembles (2a, plumbing)

- **Size:** S. **Depends on:** A5.
- **Split (validation review, 23 Nov 2026).** Only the particle-subset
  bootstrap (last sentence of the scope) is needed before the freeze: Tier 3's
  noise intervals and B4 use it. The parameter groups are for calibration (v2,
  validation-plan §7) and are deferred to after v1.
- **Scope.** Allow the turbulence and convection schemes to take per-particle
  parameter tensors (broadcast from a per-group table) instead of scalars, and
  the release generator to assign particles to groups with drawn parameters.
  Also the particle-subset bootstrap: tag particles with a subset index and
  write per-subset footprints when requested. All off by default.
- **Acceptance.** With one group at the default parameters the golden
  comparison is bit-identical on CPU; capture intact with groups on CUDA; a
  test that two groups with different σ floors produce different footprints;
  output contract extended additively (documented).

### A8 — Physics freeze preparation and audit table (1a, 1c)

- **Size:** S. **Depends on:** A00–A7 merged, including A02, A03 and A04, except
  the parts deferred to after v1: A2's Gaussian kernel, A5's bandwidth sweep
  and A7's parameter groups (A01
  validates the model-level met path).
- **Scope.** Write `docs/physics-audit.md`: a table with one row per equation
  in `docs/physics.md`, `turbulence.md`, `convection.md`, giving the literature
  source, the code location and the test that exercises it, with gaps marked.
  Prepare the tag `v0-physics` (the human creates it). Update STATUS.md.
- **Also, specification precision [PR-F5 to PR-F8]**, to be fixed in
  `docs/physics.md` before the external reviewer reads it:
  - **F5.** The OU step is written with forward-time indexing ($u'_{n+1}$, "one
    step later") while backward advection uses $x_n \to x_{n-1}$ and the
    displacement uses $z_{n+1} = z_n - w'\Delta t$. Use neutral old/new
    notation, or define a positive simulation-age coordinate $\tau = t_r - t$
    and use it throughout.
  - **F6.** The Taylor-dispersion curve is given for $\sigma_z^2$ but its
    asymptotes are stated as $\sigma_w t$ and $\sqrt{2Kt}$, which are
    statements about $\sigma_z$. Write $\sigma_z^2 \sim \sigma_w^2 t^2$ and
    $\sigma_z^2 \sim 2Kt$, or switch to standard deviation explicitly.
  - **F7.** Flooring $\lvert\cos\phi\rvert$ at 0.05 (about 87.1°) caps zonal
    angular displacement poleward of that latitude; label it a numerical
    approximation and state the supported latitude range.
  - **F8.** Qualify claims stronger than the scheme supports: "GLIDE
    accumulates exactly that", "conversion exact" (true only for the
    arithmetic conversion when bins align), and "the state … is the position at
    step $n-1$". The accumulator uses endpoint (or step-mean) quadrature, split
    operators, finite cells, interpolated meteorology and coefficients frozen
    over sub-steps.
  The review confirmed these elements of the formulation against code, which
  the audit table should record as evidence: the exact homogeneous OU update
  with Euler inhomogeneous drift (`gpu_engine.py`); the forward well-mixed drift
  and backward sign reversal (`turbulence/hanna.py`); joint reflection of
  position and $w'$ (`gpu_engine.py`); per-particle sub-stepping with fixed
  outer-step coefficients (`turbulence/hanna.py`); spherical displacement
  factors (`gpu_engine.py`); particle weights of $1/N$ (`release_generator.py`).
- **Acceptance.** Every equation has a row; every gap has a proposed test under `proposed follow-ups` in the task's
  progress file. The human and the external reviewer sign the
  table by merging.

### A8a — Tolerances from reference data (1e)

- **Size:** M. **Depends on:** A8 merged and the `v0-physics` tag created; B10
  merged. Also needs, listed in the data inventory or set in the environment:
  the FLEXPART reference outputs including the repeat-seed runs
  (`$GLIDE_FLEXPART_OUTPUTS`), the NAME footprints and NAME repeat-seed runs
  (`$GLIDE_NAME_FOOTPRINTS`),
  the ERA5 ensemble (EDA) columns for the standard cases, and the FLEXPART
  source (`$GLIDE_FLEXPART_SRC`).
  Stop if any is missing. Model: Opus 5.5.
- **Isolation. This task must not see any GLIDE result.** Do not open any
  GLIDE output: no `footprints.zarr`, `run_metadata.json` or endpoint files,
  nothing under `outputs/`, nothing under `$GLIDE_AGENT_OUTPUTS` except this
  task's own files, and no gallery figures. Do not read the comparison results
  in `docs/VALIDATION.md` §7, in STATUS.md, or in other tasks' progress files.
  Read only: `docs/validation-plan.md`, the physics and convection docs (for
  the declared design differences), the reference data above, and the
  published scores in `data/tracer-experiments.md` and the cited papers. List
  every input you used in your progress file. If you open a GLIDE result by
  mistake, say so in the progress file and stop; the human reruns the task in
  a fresh session.
- **Scope.** Apply the rules in `docs/validation-plan.md` §3, "How tolerances
  are set", exactly as written:
  - build the Fortran driver for FLEXPART's `hanna` and convection routines
    under `scripts/validation/tier1/` (A9 reuses it), compiled against
    `$GLIDE_FLEXPART_SRC` into `$GLIDE_SCRATCH`, and run it on every EDA
    member of each standard-case column to get FLEXPART's spread. What
    is already known (validation-plan Tier 1, "What has been checked"):
    `hanna` needs seven modules and no external libraries, and its inputs
    are the module variables `ust`, `wst`, `ol`, `h` and `zeta`; the
    convection routines need ecCodes (`module load` it, or stop if it is
    absent); the cloud-base mass flux is iterated to convergence from zero,
    and the matrix rows are checked against level mass;
  - compute the analytic predictions for the declared Tier 1 differences;
  - compute the Tier 2 noise floors from the spread across FLEXPART's
    repeat-seed runs;
  - compute the NAME noise floor the same way, from NAME's repeat-seed runs;
  - convert NAME's and FLEXPART's footprints to the dry-air footprint of
    reference-runs §6 with A04's functions (decision 0022), before any noise
    floor or ceiling is computed;
  - compute the Tier 2 ceilings from NAME against FLEXPART: for each metric,
    receptor and block, the median and 90th percentile of the differences,
    with the same metric code A10 will use (write it here if A10 has not, under
    `scripts/validation/`);
  - choose the Tier 1 convection columns by the rule in validation-plan
    Tier 1 (an active column moving at least 1% of boundary-layer air above
    5 km in FLEXPART, and an inactive control), from the compiled driver's
    output, and record them for A9;
  - apply the Tier 2 rules for empty maps and zeros, and try the complete
    Tier 2 grading on reference data (validation-plan §3, Tier 2): one
    FLEXPART repeat-seed run against another, and shifted and scaled copies
    of FLEXPART's footprints; report the smallest change graded "outside"
    for each metric;
  - collect the Tier 3 thresholds and the scoring options of each published
    study.

  One script, `scripts/validation/tolerances.py`, computes everything from
  the inputs. It writes `docs/validation/preregistration/tolerances.csv`
  (read by the A9 to A11 grading code) and `tolerances.md` (each tolerance,
  its rule, its inputs and its value).
- **Do not adjust.** If a rule gives a value that looks unreasonable, report
  it with the reason in the progress file and the PR. Do not change the value
  or the rule; the human decides.
- **Acceptance.** Every rule in §3 has a computed value; rerunning the script
  reproduces the files exactly; the list of inputs used shows no GLIDE output.
  The human checks the calculation and merges.

### A8b — Pre-registration record (1e)

- **Size:** S. **Depends on:** A8a and B1 merged (A8a in turn needs A8, the
  tag and B10). Model: Opus 5.5.
- **Scope.** Draft the pre-registration decision record (next free number) with
  every item listed in `docs/validation-plan.md` §3, "What is fixed":
  - the physics tag and its commit hash;
  - the scoring-code commit hash;
  - the met-bazarr version and commit that prepared every validation input
    store, read from the stores' provenance attributes;
  - the case library (`docs/validation-plan.md` §4): the blocks, receptors
    and seven standard cases, with the times chosen by rule, the footprint
    layer, the expected differences from FLEXPART and from NAME with their
    predicted directions, and the full release lists for
    Tiers 1–3;
  - the metrics and the DATEM scoring options;
  - the tolerances from A8a's `tolerances.md`, copied unchanged, with the
    published scores they are judged against and their sources;
  - the deposition setting;
  - the expected differences;
  - the fitting and test sets;
  - the development history, in the three parts §3 describes: every earlier
    comparison of GLIDE with FLEXPART, NAME or observations (date,
    configuration, result; labelled exploratory); every physics change made
    after seeing a result (commit and the result that prompted it), listed
    apart from changes that came from code review; and the data that are
    therefore not independent. Sources: `docs/VALIDATION.md`, STATUS.md, the
    physics docs, the progress files and the full git history, including
    commit messages such as 2808a76;
  - the rules for running and reporting from §3, copied in full, with the run
    log format.

  End the record with a line `**Registration.** pending`, which the human
  replaces with the OSF URL, DOI and date after registering. Also write the
  release lists as files under `docs/validation/preregistration/`, so the
  human can attach them to the OSF submission.
- **Out of scope.** Running GLIDE on any Tier 1–3 case. Registering on OSF,
  which the human does.
- **Acceptance.** Every §3 item is present; the tolerances match A8a's files
  exactly; every entry in the development history cites its source (a commit,
  a doc section or a progress file). The human checks and merges; the
  tolerances are not edited here.

### A9 — Tier 1 component parity (validation)

- **Size:** M. **Depends on:** A8b merged and its Registration line filled in;
  FLEXPART v11 source available.
- **Scope.** Scripts under `scripts/validation/tier1/` that call FLEXPART v11's
  compiled `hanna` routine (`turbulence_mod.f90`) and its convection routines,
  and GLIDE's equivalents, on identical inputs: ERA5 columns from the case
  library and synthetic stable, neutral and convective profiles. For
  convection these include the active and inactive columns A8a chose and
  recorded (validation-plan Tier 1). FLEXPART's
  routines read their inputs from module variables, so the expected route is
  the Fortran driver program A8a built under `scripts/validation/tier1/`,
  which `use`s the FLEXPART modules, sets those variables, calls the routine
  and writes the outputs to a file. Compile
  against `$GLIDE_FLEXPART_SRC` into `$GLIDE_SCRATCH`; never copy FLEXPART
  source into the repository. Figures per the plan; tolerances from the
  pre-registration record.
- **Only compiled FLEXPART counts.** Do not re-type FLEXPART's equations in
  Python or anywhere else as a stand-in. GLIDE's Hanna code was itself
  transcribed from FLEXPART (commit 01610bd), so a second transcription is
  not an independent reference. If the routines cannot be compiled and
  called, stop (BLOCKED) with the compiler errors and what you tried.
- **Classify every difference beyond tolerance** as a GLIDE bug (registered
  failure rule: stop), a declared design difference (cite the
  expected-difference list), or a suspected FLEXPART problem. For the last,
  see INSTRUCTIONS.md §3, "Reference code can be wrong": write it up, never
  change either code to agree.
- **Stop condition specific to this task:** if `$GLIDE_FLEXPART_SRC` is unset
  or does not contain the FLEXPART v11 source, or `gfortran` is not available
  on the node, stop.
- **Running and reporting.** Follow the registered rules
  (`docs/validation-plan.md` §3): log every run in
  `docs/validation/runs/<tier>.csv`, repeat a run only for a documented
  failure, compute pass or fail with the registered scripts only, and record
  the exact model ID of each session. If a test fails, apply the registered
  failure rule; if the cause looks like a bug in GLIDE or in the scoring code,
  stop (BLOCKED) with the evidence, because the fix needs a new tag or commit,
  a decision record and an OSF update.

### A10 — Tier 2 twin analysis tooling (validation)

- **Size:** M. **Depends on:** A8b merged and its Registration line filled in;
  FLEXPART reference outputs available.
- **Scope.** Readers for FLEXPART particle and gridded output; particle
  statistics against time; footprint metrics; systematic-difference maps;
  mole-fraction convolution; the Tier 2 figure set; a report page in `docs/validation/`. All four comparisons in
  validation-plan Tier 2 ("NAME and Met Office meteorology"): GLIDE against
  FLEXPART on ERA5, GLIDE against NAME on Met Office meteorology (needs
  B14's stores), NAME against FLEXPART, and GLIDE on the two meteorologies.
  Every footprint is compared as the dry-air footprint of reference-runs §6:
  GLIDE's with `density_weighting: dry_air`, NAME's and FLEXPART's converted
  with A04's functions (decision 0022).
  A reader for NAME's footprint and particle output. GLIDE's own runs follow
  `docs/reference-runs.md` (§2–§6) exactly: the same particle domain and
  output grid, release points and heights, particle numbers, the 0–40 m
  layer, and each particle stopped 240 hours after its own release. If
  GLIDE ends runs at a fixed time instead, fix that first, before the
  freeze (A03 reports which it does). GLIDE also writes the end record of
  every particle (`docs/reference-runs.md` §8), and the comparison of end
  records is part of the particle statistics. NAME delivers end records
  for every release, FLEXPART for the seven standard cases only.
- **Settings.** GLIDE's Tier 2 runs use `convection.scheme:
  emanuel_reduced` (A02), boundary-layer depth limits of 100 and 4,500 m
  (A03), `met_domain.alt_max_m` of at least 20,000 m (particles may not be
  removed below 20 km, `docs/reference-runs.md` §2; the shipped configs use
  15,000 m), the meander term on, and the number of particles each reference
  run actually released (its `n_particles`). On Met Office fields the
  meander timescale is half the fields' interval.
- **Meander sensitivity runs** (reported, not graded): GLIDE with the
  meander term off, same seeds, for the seven standard cases and block
  EUR-Jan at Mace Head; and the readers and figures for FLEXPART's `meso`
  runs and NAME's `nomeso` and `group` runs (`docs/reference-runs.md` §9).
- **Acceptance.** All Tier 2 figures for the case library, generated by
  scripts, with pre-registered metrics reported pass or fail.
- **Running and reporting.** Follow the registered rules
  (`docs/validation-plan.md` §3): log every run in
  `docs/validation/runs/<tier>.csv`, repeat a run only for a documented
  failure, compute pass or fail with the registered scripts only, and record
  the exact model ID of each session. If a test fails, apply the registered
  failure rule; if the cause looks like a bug in GLIDE or in the scoring code,
  stop (BLOCKED) with the evidence, because the fix needs a new tag or commit,
  a decision record and an OSF update.

### A11 — Tier 3 tracer-experiment runs (validation)

- **Size:** M. **Depends on:** A8b (registered), B10, B12; the ERA5 cubes for ETEX, CAPTEX and
  ANATEX listed in the data inventory.
- **Scope.** Receptor-oriented backward runs, one per measured sample, as set out
  in `data/tracer-experiments.md` §5: ETEX-1, ETEX-2, CAPTEX, and ANATEX tracers
  1 and 2 (one footprint per sample serves both ANATEX tracers). ACURATE is
  v1.x (roadmap 1i) and not part of this task. Run through the B12
  benchmark command with the registered configuration. Not after A10: Tier 3
  needs none of A10's tools, and a delay with the restricted NAME data must
  not hold up the independent tracer evidence (validation review, 23 Nov
  2026). ANATEX is the ten scored releases, 5–16 January 1987, for v1; the
  full experiment, to 29 March, is v1.x (its meteorology is not yet
  prepared). Scored per release as
  in the published studies (the eight graded experiments), and also over
  whole experiments (reported only; for ANATEX, over the January subset); predicted concentrations written in
  DATEM format; scored with the B10 code using the pre-registered options;
  the Tier 3 figure set; the sampler-height and 1° source sensitivity tests.
- **Running and reporting.** Follow the registered rules
  (`docs/validation-plan.md` §3): log every run in
  `docs/validation/runs/<tier>.csv`, repeat a run only for a documented
  failure, compute pass or fail with the registered scripts only, and record
  the exact model ID of each session. If a test fails, apply the registered
  failure rule; if the cause looks like a bug in GLIDE or in the scoring code,
  stop (BLOCKED) with the evidence, because the fix needs a new tag or commit,
  a decision record and an OSF update.
- **Deposition.** All runs use delta deposition (`output_grid.deposition.kind:
  delta`), as decision 0012 and the pre-registration require. Kernel deposition
  would widen plumes and confound the comparison with the published scores and
  with the meander term. Confirm the setting from each run's metadata before
  scoring, and stop if any run used the kernel.
- **Meander off.** Repeat the graded runs with the meander term off, same
  seeds, and report the scores beside the graded ones. These are reported
  only (`docs/validation-plan.md`, Tier 2).
- **Acceptance.** DATEM ranking scores and their four terms for every
  experiment, and ATMES-II statistics for ETEX, reported against the published
  values for NAME, FLEXPART, HYSPLIT and STILT in
  `docs/published-tracer-scores.csv`; the B12 scorecard; pass or fail against
  the pre-registered thresholds; figures in the gallery; `data/tracer-experiments.md`
  §5 updated with what was run.
- **Runtime.** Count the releases from B10's sample list (ANATEX January
  subset only), estimate from the A0 benchmark before launching, and stop if
  a batch exceeds twice the estimate.

---

## Queue B: infrastructure

Model: Sonnet 5.5 unless a task says otherwise. Tasks are independent unless a
dependency is listed; run in the listed order by default.

### B1 — Adopt met-bazarr stores; GLIDE-ready met cache (3a, 7d)

- **Size:** M. **Depends on:** a met-bazarr release that writes the `glide`
  format (v0.3.0), with model-level stores for the reference configuration
  (`era5-arco/EUROPE_2023120…`, `…202401…`) listed in the data inventory (the
  human confirms in PROGRESS.md). Stop if missing. **Decision record:** 0018.
- **Re-scoped 2026-11-20 (Matt):** model levels only (pressure-level support
  is dropped: A01 makes model levels the default, and met-bazarr does not
  write them); equivalence redefined, because u\* now comes from the surface
  stresses rather than `zust` (decision 0020); the lossy-option comparison
  moves after A0, which makes the golden fixtures it needs.
- **Why.** Meteorology preparation now lives in met-bazarr
  ([decision 0018](../decisions/0018-met-bazarr.md)), which wraps the
  download clients GLIDE should not carry. GLIDE keeps its reader, its
  physics transforms and a cache built for its own vertical grid.
- **Scope.**
  - **Read met-bazarr stores.** Confirm GLIDE's reader opens them through the
    existing contract with no special casing; where it cannot, the store or
    `docs/met_schema.md` is wrong, so report which rather than adding a
    workaround. Copy each store's provenance attributes (met-bazarr version
    and commit, source, format and version, compression) into
    `run_metadata.json` (additive; authorised by this spec).
  - **Equivalence (model levels).** On the reference config: (i) every
    variable except `friction_velocity` is bit-identical between the
    met-bazarr store and GLIDE's downloaded model-level cube (met-bazarr's
    `check_era5_equivalence.py`, now `validation/met-inputs/checks/`); (ii)
    footprints are bit-identical on CPU between the met-bazarr store and the
    downloaded cube **with its `friction_velocity` replaced by the met-bazarr
    store's**, which tests the whole path with the intended u\* difference
    taken out. Report the footprint difference that u\* alone makes. If (i) or
    (ii) fails, find the cause before going further.
  - **The GLIDE-ready cache (7d).** `scripts/build_met_cache.py` builds, from
    a met-bazarr store, a cache with only the variables and levels GLIDE
    uses, optionally pre-resampled onto the AGL ladder, in float32 or
    float16; a reader path uses it when present (add a `glide_cache`
    attribute set). This stays in GLIDE because it depends on GLIDE's
    vertical grid.
  - **Lossy options: after A0** (it needs the golden fixtures). Then compare
    bit-rounded met-bazarr stores and the float16 cache against the golden
    fixtures and recommend in the progress file whether either should be
    enabled. Neither is enabled by default; enabling one needs a decision
    record.
  - **Retire GLIDE's download path.** Replace `scripts/download_sample_cube.py`
    and `scripts/download_era5.sh` with pointers to met-bazarr,
    keeping whatever the smoke tests and the README quick start need to make
    the small sample cube (or point them at a met-bazarr command).
  - **Docs.** `docs/met_schema.md` (met-bazarr produces the `glide` format;
    the cache), README "Running on GPU" and quick start, `dev/agent-operations.md`
    data inventory.
- **Out of scope.** Changes to met-bazarr itself (report what it needs in the
  progress file); any physics change.
- **Acceptance.** The two equivalence results on model levels, and the
  footprint difference u\* alone makes; storage and met-fetch time before and
  after; provenance in `run_metadata.json` with a test; docs updated. (The
  lossy-option comparison is accepted separately, after A0.)

### B2 — Sparse and bit-rounded footprint output (7g)

- **Size:** S. **Depends on:** nothing.
- **Scope.** Zarr codec configuration for the footprint store (bit-rounding
  keeping a configurable number of mantissa bits, zstd), and an optional sparse
  (COO per release) writer with a loader helper in `comparison.py`. Additive
  to the output contract, documented.
- **Acceptance.** Storage numbers on the reference output; round-trip test;
  loader test.

### B3 — Release-time batching (7h)

- **Size:** S. **Depends on:** nothing.
- **Scope.** Batch expansion groups releases so that the sweep length per
  batch is minimised (cluster by release time); report the live-particle
  fraction per batch in run metadata.
- **Acceptance.** Golden bit-identical per release on CPU; live fraction
  reported; benchmark on a staggered-release config.

### B4 — Adaptive particle count per release (4e)

- **Size:** S. **Depends on:** A7 (bootstrap subsets) for the convergence
  criterion; can be built first with a fixed rule.
- **Scope.** Config option to set particles per release from a rule (fixed,
  by region class, or by a target relative noise estimated from bootstrap
  subsets in a pilot batch).
- **Acceptance.** Fixed rule bit-identical to today; documented.

### B5 — Column and satellite releases (4, 4a, 7c) — model: Opus 5.5

- **Size:** M. **Depends on:** nothing for column; A2 recommended for satellite.
- **Scope.** Column releases by importance sampling over a pressure-weighted
  vertical PDF; satellite releases as many irregular soundings per overpass,
  each with its own averaging kernel and pressure weighting, with endpoint
  particles written per sounding; a short-integration-plus-endpoints mode
  documented as the satellite recommendation (7c). Flat release axis unchanged.
- **Acceptance.** Tests for weighting and kernel application; a GOSAT-style
  example config; docs in README "Release geometries"; output contract
  extended additively. The column release is uniform in pressure between the
  surface and its top, matching FLEXPART's `ZKIND = 3` release used for case 7
  of the case library (`docs/validation-plan.md` §4;
  `docs/reference-runs.md` §5: surface pressure to 100 hPa, 100,800
  particles). The column runs need a model top of at least 20 km. State
  what GLIDE does with a particle that reaches that top (A03 reports it),
  beside FLEXPART's and NAME's behaviour in `docs/reference-runs.md` §2.

### B6 — Nested footprint output (4b)

- **Size:** S. **Depends on:** A2 recommended.
- **Scope.** `output_grid.nested` with half-width, resolution, and alignment to
  coarse cell edges enforced by validation; per-release inner grid with origin
  tensors; second store `footprints_nested.zarr` with per-release coordinate
  arrays; works with delta and kernel deposition.
- **Also [PR-F3]: spatial meaning of footprint cells.** State in
  `docs/physics.md`, the README "Outputs" section and the `comparison.py`
  STILT-conversion docstring that each cell value is a **cell-integrated**
  horizontal sensitivity: multiplying it by a flux that is uniform over the
  cell gives the concentration enhancement, it is not a density per square
  metre, and conservative regridding must preserve the cell integral. The
  fine-sums-to-coarse property below depends on exactly this, and so does the
  GATES training target.
- **Acceptance.** Test that the coarse value over the covered area equals the
  sum of the fine cells; documented in physics and README.

### B7 — Validation figure infrastructure (Tier 0 set)

- **Size:** M. **Depends on:** nothing.
- **Scope.** `scripts/validation/` with a small figure library implementing the
  design rules in `docs/validation-plan.md` §6, the Tier 0 figures generated
  from the existing test quantities, a gallery page generator writing
  `docs/validation/gallery.md` keyed by physics tag, and an exportable static
  version of the footprint explorer. Follow the project's visualisation
  guidance.
- **Acceptance.** Gallery page renders on GitHub with all Tier 0 figures;
  regeneration is one command.

### B8 — Packaging and reproducibility

- **Size:** M. **Depends on:** A8 (freeze) for the final version, but start
  early.
- **Scope.** CLI polish; `pip install glide-lpdm` (name to be confirmed by the
  human); an Apptainer definition for Isambard and a Dockerfile; a pinned lock
  file; a GPU test job script that runs the parity tests and posts the result
  as a comment on a pinned GitHub issue, for the human to submit (for example
  nightly, if Isambard allows scheduled jobs). Test the script's body by
  running it directly on your node; never submit it (INSTRUCTIONS.md §5); documentation site configuration; DOI metadata
  (`CITATION.cff`, Zenodo).
- **Acceptance.** A clean machine can install and run the smoke test from the
  published instructions; the container runs the smoke test on Isambard.

### B10 — Tracer-experiment readers and scoring (1e)

- **Size:** S–M. **Depends on:** nothing in the queue; `$GLIDE_ETEX` and
  `$GLIDE_DATEM` populated per `data/tracer-experiments.md`. No model runs and no
  physics, so it can run before the freeze. Model: Sonnet 5.5, or Opus 5.5.
- **Scope.** Under `scripts/validation/tracers/`: readers for the ETEX files and
  the DATEM `emit`/`meas` files into common release and sample tables with SI
  units; a writer for DATEM-format predictions; the DATEM statistics and ranking
  score; the ATMES-II statistics for ETEX. All options of DATEM's `statmain`
  that the pre-registration must fix (zero threshold, zero–zero pairs,
  averaging, resampled correlation) exposed as arguments. The resampled
  correlation (`-b`) follows `statmain`'s algorithm (N passes, each dropping a
  random 20% of pairs; root-mean-square of the correlations) but takes a seed.
  A function splits samples into the published experiments: CAPTEX releases
  1, 2, 3, 4, 5 and 7 separately, and ANATEX tracers 1 (Glasgow) and 2 (St
  Cloud) for the first ten releases, 5–16 January 1987
  (`docs/published-tracer-scores.md` §2). Try the plausible assignment rules
  (6-hour samples only or all samples; a sample belongs to the most recent
  release, or to the release whose 60-hour window contains it), report each
  rule's pair counts against Hegarty et al.'s (354, 365, 346, 299, 306, 183,
  562, 556), and adopt the closest. An exact match is not required.
  Export the resulting sample list (sample ID, site, UTC start and end,
  assigned release, and the unique receptor windows to run) for A11 to size
  its runs. This
  uses the measurement files only, never GLIDE output. The ATMES-II
  statistics follow Mosca et al. (1998) as summarised in
  `docs/published-tracer-scores.md` §6, on the JRC ETEX-1 files: the zero
  filter, logarithmic correlation, MG, VG, NMSE, bias with confidence
  intervals, FA2, FA5, FOEX, KS, and the figure of merit in space from
  interpolated contours.
  The ACURATE reader reads both `meas-t0.txt` and `meas-t1.txt` and records
  which background each uses. Data paths come from `$GLIDE_ETEX` and
  `$GLIDE_DATEM`, defaulting to `data/ETEX` and `data/DATEM`.
- **Acceptance.** Running the scoring on DATEM's HYSPLIT predictions
  (`mdl_data/<exp>/ct?_000.txt`), with the options in each
  `mdl_stat/<exp>/run_stat.sh`, reproduces `statA?_000.txt` (all pairs) and
  `statT?_000.txt` (time-averaged) to their printed precision for CAPTEX, both
  ANATEX tracers, ETEX-1 and ACURATE, as a test that skips cleanly when the
  DATEM data are absent. The ATMES-II zero filter applied to the JRC ETEX-1
  measurements gives 1,423 pairs, or the difference is explained; the
  arrival and departure rule chosen is recorded. (A first check gave 1,415,
  with the rule in `docs/published-tracer-scores.md` §6.) The KS definition (the
  published values are not percentages) is stated, with the evidence for
  it. With `-b`, the mean over 20 seeds lies within the
  range of 20 runs of DATEM's own `statmain -b` (built per
  `data/tracer-experiments.md` §2) on the same file. The chosen sample-split
  rule and its pair counts are recorded in `data/tracer-experiments.md` §5. The JRC and DATEM versions of ETEX-1 are matched
  sample by sample, and every difference is explained in
  `data/tracer-experiments.md`. Reader tests on small synthetic files in
  the repository. `data/tracer-experiments.md` §5 updated. No data files
  committed.

### B10b — Tracer scoring follow-ups (before A8b)

- **Size:** S. **Depends on:** B10. Must merge before A8b (the sample rule and
  the reported definitions are pre-registered). Model: Sonnet 5.5, or Opus 5.5.
- **Scope.** From B10's hand-off and the review of PR #46 (24 Nov 2026):
  - **ETEX source coordinates.** The JRC files do not give the release site;
    add Monterfil's coordinates and release height to `ETEX_RELEASES`
    (`scripts/validation/tracers/readers.py`) from the experiment
    documentation (Nodop et al., 1998, or the JRC ETEX pages), citing the
    source, and test that the reader fills them.
  - **ANATEX surplus.** The adopted rule gives 577 and 570 pairs against
    Hegarty et al.'s 562 and 556. Check whether the surplus is sites outside
    Hegarty et al.'s WRF domain (their Fig. 1 or domain description); if so,
    adopt the domain cut as part of the rule, recompute `rule_table`, and
    record it in `data/tracer-experiments.md` §5. If not, record that it is
    not.
  - **Refuse NaN predictions.** `write_datem_predictions` writes NaN as `nan`,
    which pairing then treats as missing, silently dropping the sample. Raise
    on any non-finite prediction; test it.
  - **Record DATEM's KS quirk** under reference issues and in
    `docs/published-tracer-scores.md`: `statmain`'s KSPARM counts a measured
    percentile only if some modelled percentile reaches it, so a model that
    predicts far too low gets a near-perfect KS term. GLIDE copies it (scores
    must match the published protocol); the four terms are reported
    separately (validation-plan §3, Tier 3) so the effect is visible.
  - **ATMES-II definitions: the JRC report (EUR 17756 EN) could not be
    obtained** (Matt, 24 Nov 2026). Keep B10's definitions of KS, FA and the
    zero filter, and state in `docs/published-tracer-scores.md` §6 and in the
    output of the ATMES-II statistics that they follow Mosca et al. (1998) as
    summarised there and are not checked against the full report. They are
    reported, not graded (validation-plan §3, Tier 3), so nothing depends on
    them.
  - Nits: drop `_bootstrap_r2`'s unused arguments; name the "6h" duration rule
    for what it keeps (CAPTEX 6-hour and ANATEX 24-hour samples); check that
    releases are in time order before `searchsorted`.
- **Acceptance.** Tests for the source coordinates, the NaN refusal and any
  rule change; `rule_table` rerun and the counts recorded; docs updated. No
  GLIDE output used.

### B12 — Tracer benchmark runner (1e, 1f, 1h)

- **Size:** M. **Depends on:** B10 merged; the OKC80 ERA5 store in the data
  inventory. Stop if it is missing. Does not change model output, so it can
  run before the freeze. Model: Opus 5.5.
- **Why.** The tracer experiments are rerun whenever parameters, physics or
  meteorology change (validation-plan §2, Tier 3, "Re-running the tracer
  benchmark"), so running and scoring them must be one command, and two runs
  must be easy to compare.
- **Scope.**
  - A release type that takes an arbitrary list of samples, each with its own
    location, start, duration and height range, so that one backward release
    per measured sample can be configured. GLIDE already has a
    `VolumeRelease` class in `src/lpdm/release_generator.py`; expose a height
    range through the config. This adds a config option and does not change
    the output of any existing config; say so in the PR and prove it with
    the A0 comparison.
  - `scripts/validation/tracers/benchmark.py`: given a GLIDE configuration
    (or overrides on the registered one), a meteorology store and a list of
    experiments, it builds the sample releases from the B10 readers (between
    the ground and 100 m by default; sampler height as an option), runs them,
    turns footprints into predicted concentrations at the source cell (with a
    1° source as an option), writes DATEM-format predictions, and scores them
    with B10 using the registered options.
  - A scorecard per run, in Markdown and CSV: rank and its four terms for
    each experiment and the mean over the published set, beside the published
    values from `docs/published-tracer-scores.csv`, grouped by meteorology
    class; with the physics tag, commit, configuration hash, meteorology
    store and its met-bazarr provenance, scoring-code commit and seeds. A
    `compare` subcommand puts two or more scorecards side by side.
  - Instructions in `data/tracer-experiments.md` §5, step 5: how to rerun the
    benchmark with a changed parameter, with another meteorology store, and
    on a parameter ensemble (A7).
- **Independence.** Before the pre-registration, run GLIDE **only on OKC80**
  (and synthetic cases). Do not run it on the CAPTEX, ANATEX or ETEX releases
  or samples, and do not write any configuration that would; the registered
  A11 runs are the first.
  The tests use OKC80 or small synthetic files.
- **Acceptance.** An end-to-end OKC80 run on the node produces a scorecard; a
  rerun with the same seeds reproduces it exactly; a rerun with one parameter
  changed produces a `compare` table showing the difference. Unit tests for
  the sample-to-release conversion and the footprint-to-concentration step
  on synthetic cases with known answers. The OKC80 scores are listed as
  exploratory in the development history (validation-plan §3).

### B13 — ERA5 from ARCO against ERA5 from flex_extract (Tier 2)

- **Size:** S. **Depends on:** the one-day flex_extract extraction and the
  matching ARCO cube in the data inventory (`docs/validation-plan.md` §8).
  Stop if either is missing. Does not change model output. Model: Opus 5.5.
- **Why.** Both models use ERA5 on the same 0.25° grid points and 137
  levels, but ARCO interpolates via the N320 Gaussian grid and flex_extract
  asks MARS for 0.25° directly (validation-plan Tier 2). The difference must
  be measured before the reference runs, so that it is either declared or
  removed.
- **Scope.** `scripts/validation/met_routes.py`: read flex_extract's GRIB
  output for 8 Jan 2019 over EUR and the ARCO cube of the same day; check
  that the grid points and level coefficients match exactly; for u, v, T and
  q, report differences on each level (bias, RMS, 99th-percentile absolute
  difference), and maps on the lowest ten levels, split by terrain height.
  Compare flex_extract's η̇ ∂p/∂η with ARCO's ω converted by the relation in
  validation-plan Tier 2, as a check on both the relation and GLIDE's
  conversion. Report in `docs/validation/met-routes.md`.
- **Acceptance.** The report states, per field, whether the differences are
  well below the expected spread between the models, and recommends either
  declaring the difference (§1) or converting flex_extract's fields for GLIDE
  through met-bazarr. A person decides.

### B14 — Met Office global analyses as a meteorology source (3g)

**Status: done 2026-11-20.** Converter in met-bazarr (decisions 0003–0007;
release `v0.2.0`); GLIDE's reader changes in PR #33 (decisions 0019, 0020).
The four case-library stores, built from `v0.2.0` with `--validation-input`
(recipes in `validation/met-inputs/um/`), are in `$GLIDE_DATA/um-mk10/`:
checksums confirmed after copying; met-bazarr's full-scan validator passes on
all four; GLIDE's reader opens each with the 3-hour step, the full grid, and
the heat flux and u\* held as 3-hour means; and GLIDE completes a one-day GPU
run on EUR-Jan (Mace Head) and NAM-Jan (Park Falls), compiled once, no
particles lost at the edge. Footprints from these runs were not inspected or
compared with NAME: they fall in the validation periods.

- **Size:** M. **Depends on:** B1 merged; the Met Office analyses for one day
  of block EUR-Jan available on the node. Stop if they are missing. **Must
  merge before the physics freeze (A8)** if it changes GLIDE's reader.
  Model: Opus 5.5.
- **Why.** NAME is the second reference (validation-plan Tier 2, "NAME and
  Met Office meteorology"). Running GLIDE on NAME's own meteorology gives a
  same-meteorology comparison with a second model, and separates the effect
  of the meteorology from the effect of the model in Tiers 2 and 4.
- **Scope.**
  - In met-bazarr: a converter from the Met Office global analyses (series
    Mk10PT to Mk12PT, NAME's input files) to GLIDE's format, over a
    latitude–longitude box at the fields' own resolution. It handles what
    `docs/met_schema.md` ("Preparing meteorology from a non-ERA5 source")
    lists: geopotential from the level definition and orography, friction
    velocity from the surface stresses, the sign of the heat flux, variable
    names, staggered wind points, and provenance attributes.
  - In GLIDE, the two reader changes the assessment found (the UM levels
    need none: met-bazarr writes them as model levels, route A of met-bazarr
    decision 0003, and GLIDE already accepts `w` in m s⁻¹). Neither waits for
    B1, and both **merge before A0**. **Done 2026-11-19** (branch
    `b14-reader-periods-edges`); what remains of B14 is the GLIDE reader check
    on the four case-library stores rebuilt from met-bazarr `v0.2.0`:
    - **Means held through their interval** (decision 0020, format 2.0): a
      variable with `cell_methods` and `glide_period_seconds` equal to the
      store's time step is held constant through each window at its value at
      the window's end; refuse a period that differs from the time step;
      stores of format 1.0 take the period of `surface_sensible_heat_flux`
      from the store-level flux attributes. This changes ERA5 results (the
      heat flux moves 30 minutes earlier), which is why it precedes A0.
    - **The edge strip** (decision 0019): keep one source point beyond each
      `met_domain` edge when the store has one, so particles between the
      outermost interior point and the edge interpolate rather than fall
      outside the fetched grid. ERA5 runs on stores that end at the edges
      (EUR, NAM) must be bit-for-bit unchanged; test it.
  - First, a short written assessment in the progress file: the fields'
    grid spacing, levels and interval, read from the Mk10 files themselves
    (do not rely on figures quoted for earlier series); which of the two
    routes each gap takes, the fields' time step and what it means for
    GLIDE's time interpolation, and the size of the four case-library
    windows (validation-plan §4). Stop for the human if a reader change is
    needed, before making it.
  - Checks on one day: the converted pressure, temperature and winds against
    the source at a sample of points; hydrostatic consistency of the
    geopotential; boundary-layer height and friction velocity within
    plausible ranges; a GLIDE smoke run at Mace Head.
- **Restricted data.** The Met Office fields and anything derived from them
  stay under `$GLIDE_DATA`. Tests use small synthetic stores with the same
  structure.
- **Acceptance.** A converted store passes GLIDE's read-time checks; the
  smoke run completes; the assessment and checks are in the PR; ERA5 golden
  outputs are unchanged.

### B11 — Performance comparison (1h)

- **Size:** S. **Depends on:** A8 merged (so the numbers describe the frozen
  model) and B1; the ETEX-1 ERA5 store in the data inventory; the FLEXPART
  reference runs' wall-clock times, thread counts and hardware in
  `$GLIDE_FLEXPART_OUTPUTS`. Stop if any is missing. Model: Sonnet 5.5.
- **Why.** GPU execution is not new in itself, so the paper needs GLIDE's
  speed set against other models in comparable units. **Only GLIDE is run.**
  FLEXPART's numbers come from the human's reference runs, and the other
  models' numbers from their papers; no other model is installed or run.
- **Scope.**
  - **Against FLEXPART v11:** time GLIDE on the same backward releases as a
    subset of the human's Tier 2 FLEXPART runs (same particle count per
    release, same backward duration, same output grid), on one GH200 GPU and
    on the node's Grace CPU cores. Express both models in footprints per hour,
    with FLEXPART's thread count and hardware as recorded.
  - **Against EASLEE's published figures** (Brioude et al., 2026,
    doi:10.5194/egusphere-2026-5993, Sect. 5 and Table 4): their ETEX-1
    reference case is 10⁶ particles for 2 days on ERA5, in 12.2 min on 16
    threads of an AMD Threadripper 3970X and 4.9 min on an NVIDIA RTX 4080.
    Run GLIDE's closest equivalent (10⁶ particles, 2 days, the ETEX-1 period
    and domain on ERA5, backward), and compare in particle-steps per second,
    noting what differs: direction, time step, turbulence scheme, output.
  - **Against MPTRAC's published figures** (Hoffmann et al., 2022,
    doi:10.5194/gmd-15-2731-2022): 10⁸ particles for 24 hours in 409 s on an
    NVIDIA A100, about 16× faster than 12 CPU cores. MPTRAC computes
    trajectories for the free troposphere and stratosphere without
    boundary-layer turbulence, so run GLIDE twice: once as normal, and once
    with turbulence and convection switched off, as the closest like-for-like
    case. Use the largest particle count that fits on one GH200. Compare in
    particle-steps per second.
  - **One table** with, for each comparison: model, version, hardware,
    particle count, duration, time step, wall-clock time, particle-steps per
    second and, where meaningful, footprints per hour. State which
    differences between the setups could not be removed and whether each
    favours GLIDE or the other model.
- **Out of scope.** Installing or running any model other than GLIDE;
  comparing accuracy (that is Tiers 2 and 3).
- **Acceptance.** The table and a short write-up in `docs/validation/`, the
  scripts and GLIDE configs that produced them, and the exact published
  values quoted with their table or section numbers.

### B9 — Documentation upkeep (continuous)

- **Size:** S per pass. Run whenever the human asks, or after every four
  merged tasks.
- **Scope.** Reconcile README, STATUS, docs pages and decision records with
  what is merged; fix drift; keep `docs/README.md` index current.

---

## Final task: v1 release gate

Model: Opus 5.5. Runs when every v1 item is MERGED. Checks each line of the gate
in `dev/roadmap.md` §3 against the repository, writes `docs/validation/v1-report.md`
summarising the evidence for each line with links, and lists anything unmet.
The report cites the OSF registration and every later update to it. It checks
the run logs: every Tier 1–3 run postdates the registration, used the
registered physics tag and scoring commit (or a later one with its OSF
update), and appears in the report; every repeat has a logged reason.
The human decides the release.

---

## Later queues (not yet specified)

To be written when v1 is tagged. Roadmap IDs: v1.x — 3b, 3c, 6b, 6c; v2 — 2c,
2d, 2e, 1f, 4c, 4d, 5a, 5b; research — 2f, 3d, 3e, 3f, 5c, 5d, 5e.
