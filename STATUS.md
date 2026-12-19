# Project status

A snapshot of what works, what is not yet trustworthy, and what comes next. For
what GLIDE is, see [README.md](README.md); for the physics and engineering, see
[docs/](docs/); for why the major choices were made, see
[dev/decisions/](dev/decisions/). Narrative history lives in git.

_Last updated: 2026-12-18._

> **Research code under active development. The physics has not been validated
> against other models or observations. Not for production use.**

---

## What works

| Area | State |
| --- | --- |
| **Core backward LPDM** | RK2 advection, exact-OU Langevin turbulence with the full Thomson well-mixed drift and Stohl–Thomson density correction, ground reflection, turbulence sub-stepping with one fixed count for every particle (32 at the 60 s step for v1, about 1% below the 128-sub-step result, the finest count tested, on the predicted enhancement, a documented limitation, see Known follow-ups; 16 until 30 Nov 2026), every coefficient re-evaluated each sub-step (decision 0027); the boundary-layer top treated as a Thomson–Physick–Maryon interface (decision 0028), with the analytic drift gradient where the stencil is cut at $h$ or meets the σ_w floor (decision 0030; the floor's value, which sets exchange across a stable $h$, is open). Mass-conserving. ([docs/physics.md](docs/physics.md)) |
| **Turbulence** | Hanna (1982) in three regimes, aligned to FLEXPART v11; gradient-Richardson free-troposphere closure; Maryon meander. Behind a swappable `TurbulenceScheme` interface. ([docs/turbulence.md](docs/turbulence.md)) |
| **Convection** | Reduced Emanuel mass-flux scheme, non-divergent matrix, in each meteorology column, once per meteorology interval. Cloud-base mass flux from FLEXPART's steady-state buoyancy closure, applied as the exact exponential of the rate matrix over the met interval, so the transport per firing column no longer depends on the vertical grid or the met cadence (decision 0033). FLEXPART's cloud-base trigger without memory (decision 0034, 28 Nov 2026): fires in 49–60% of column-hours against FLEXPART's 56–61% (GLIDE's earlier trigger: 0.5–1.3%), domain-total cloud-base flux 91–96% of FLEXPART's, grid-independent to ±7% on 23/40/80 levels; Jungfraujoch 0–40 m +3.0%. Open: the cloud top (first, not highest, LNB) and the detrainment profile, which leave the lift above 3 km at 7% (Jan) and 40% (Jul) of FLEXPART's. ([docs/convection.md](docs/convection.md)) |
| **Terrain-following vertical coordinate** | Meteorology resampled onto a fixed AGL grid per window, with slope-corrected vertical velocity. Fixed the zero-surface-footprint problem over high terrain. |
| **Model-level meteorology** | Reader auto-detects hybrid model levels and reconstructs per-level pressure hydrostatically. **Validated and the default** (task A01, [decision 0017](dev/decisions/0017-model-levels-default.md)): runs end to end on a GH200 with graph capture intact; the hydrostatic pressure matches ECMWF's L137 a/b to under 1 Pa near the surface where the surface geopotential is consistent (not in steep terrain on ARCO stores: see A01's progress file); with the same surface fields, 0–40 m sensitivity changes by +0.5 to +3.5% against pressure levels. Built-in grid: 40 stretched levels. |
| **Meteorology input** | Met format 2.0 ([docs/met_schema.md](docs/met_schema.md); decisions [0019](dev/decisions/0019-met-format-versioning.md), [0020](dev/decisions/0020-time-meaning-of-period-fields.md)): provenance attributes, a fill rule for isolated missing source values, and per-variable labels for means and accumulations, which the reader holds through the window they average (as NAME does). Where no grid point lies on a `met_domain` bound, the reader also reads the first point beyond it. u\* comes from the surface stresses. Stores are prepared by [met-bazarr](https://github.com/mrghg/met-bazarr) `v0.2.0` ([decision 0018](dev/decisions/0018-met-bazarr.md)): ERA5 from the ARCO copy (bit-identical to GLIDE's own downloader apart from u\*) and the Met Office UM analyses NAME runs on. ERA5 straight from ECMWF is a separate, later source. |
| **Multi-site releases** | `multi_point_periodic` — sites share meteorology windows, so per-window costs amortise across the whole network. |
| **Streaming output** | `footprints.zarr` (5-D), `endpoint_particles.parquet`, `trajectory_diagnostics.parquet`, `run_metadata.json`, written per batch. Optional, off by default: compressed and sparse footprints (B2); particle-subset footprints (`output_grid.footprint_subsets`, task A7), from which `lpdm.subset_noise` gives the particle-noise standard error of anything linear in a footprint from a single run (README "Outputs"; on seeded CPU runs the subsets are exactly independent only for K = 2, 4 or 8, a pre-existing seed coupling found in review, about 1% on the K = 10 standard error where measured; `simulation.rng_streams: independent`, off by default, removes it: [decision 0039](dev/decisions/0039-independent-release-streams.md), proposed). |
| **GPU execution** | Whole per-step body captured as one CUDA graph, device-gated; the eager CPU path is the numerical reference. ([docs/architecture.md](docs/architecture.md)) Particle positions are held in metres from the met domain's centre (task A4; a float32-rounding-level change, [docs/physics.md](docs/physics.md) §2); an optional bfloat16 wind gather exists and is off (no measurable gain; dev/agent/progress/A4.md). The venv must be built on uv's own Python, which ships `Python.h`; without it `torch.compile` silently falls back to eager, and `scripts/gpu_env.sh` warns and borrows the `cray-python` headers. |
| **Tests** | 971 (939 passed, 32 skipped: the slow tier, and tests that need local data or the DATEM/ETEX archives) on `main` at ee2e7a1, 18 Dec 2026: 42 min on 16 CPU threads, no network. Task A5 adds 27 (998; 959 passed and 39 skipped in its worktree, which lacks some data stores). Task A7 adds 66 (63 at its review, plus 3 added on 19 Dec): 1034 on its branch at 3d015b3, 987 passed and 47 skipped, in a worktree without the local meteorology links. The merged suite has not yet been run as a whole on `main`. Includes analytic dispersion checks, well-mixed gates near the ground (60 s step) and across the boundary-layer top, and fault-injection-checked tests for backward convection, terrain slope and multi-site assignment. ([docs/VALIDATION.md](docs/VALIDATION.md)) |

---

## What is not validated

**This is the gating item for everything else.** The transport physics has not
been compared against external references in a way that can be signed off. The
comparison machinery exists (`src/lpdm/comparison.py`, the notebooks under
`notebooks/`), and earlier NAME and FLEXPART comparisons were exploratory. The
validation that counts is the pre-registered ladder in
[docs/validation-plan.md](docs/validation-plan.md), run once the physics is
frozen.

Three things a reader should know about the comparison history:

- An earlier round over-estimated mean CH₄ enhancements, worst at polluted
  low-inlet sites, and this was traced to weak near-surface mixing on stable
  nights — the vertical diffusivity $K = \sigma_w^2 T_{Lw}$ was collapsing as
  $z \to 0$. FLEXPART's Lagrangian-timescale floors and running the regime
  formulas to the ground are now the defaults, which fixes it. See
  [docs/turbulence.md §5](docs/turbulence.md#5-the-lagrangian-timescale-floors).
- The terrain-following coordinate changes footprint magnitudes **everywhere**,
  not only over mountains. So **all** site comparisons predating it need
  re-running before any magnitude is trusted — not just the elevated sites.
- The stable-regime $T_{Lv}$ was 35% too small until 2026-08-17 (it divided by
  $\sigma_u$ rather than $\sigma_v$). The effect is confined to meridional
  turbulent spread under stable stratification — roughly 20% narrow in the
  crosswind direction on stable nights, with no effect on vertical mixing or on
  footprint magnitude. Found by comparing against an independent implementation
  of the same Hanna equations.

- Two input conventions were corrected in November 2026, both before the
  freeze ([decision 0020](dev/decisions/0020-time-meaning-of-period-fields.md)):
  - ERA5's heat flux, an hourly accumulation, had been used as a snapshot, so
    30 minutes late. It is now held through the hour it averages. On the Mace
    Head smoke test this keeps the total sensitivity and moves cells by about
    2% in sum.
  - GLIDE took u\* from ERA5's `zust`, which leaves out the drag of sub-grid
    hills. FLEXPART derives u\* from the surface stresses, which include it. So
    in earlier comparisons GLIDE's u\* over land was about half FLEXPART's (1.9
    times smaller, median; 3.6 over mountains). u\* now comes from the
    stresses.

The same "changes magnitudes everywhere" argument applies to the switch to native
model levels, which is why it is sequenced before the physics freeze and the
validation (task A01).

The largest such change so far came on 2026-11-25: the sub-stepping fix and the
boundary-layer-top interface (decisions 0027 and 0028, PR #69) raise the 0–40 m
footprint by a median +48% on the reference multi-site run (40–1,000 m +119%,
1–5 km −31%, total −4%), because the old code over-filled the lowest layers in
some regimes and let boundary-layer particles leak into the free troposphere.
**Every GLIDE footprint made before PR #69, including the golden fixtures before
their regeneration on 30 Nov 2026 and the fixtures preview page, predates this and
should not be used for magnitudes.**

---

## Performance

The per-step GPU path is no longer the bottleneck. Whole-step CUDA-graph capture
took the GH200 from ~30 ms to ~5 ms per step (launches ~1,250 → ~106, GPU busy
17% → 37%), and per-hour meteorology caching cut `met_fetch` roughly 8× at
representative scale (−32% wall there; less at full 56-site scale, where
meteorology is a smaller share).

On a representative multi-site run the per-step phase is now only ~18–23% of
wall. What remains:

- **The residual is now named** (task A1; [VALIDATION.md §8](docs/VALIDATION.md#phase-breakdown-with-sub-phases-task-a1)).
  On `ab_multisite_perf` (GH200, GPU synchronised at each phase, 1,154 s,
  0.125 footprints/s) the two largest consumers are **meteorology fetch,
  833 s (72.7%)**, and **the gridder, 91 s (7.9%)**, ahead of the step (74 s,
  6.5%). Of what used to be the residual, the largest are **`gc.collect` every
  50 steps, 48 s (4.2%; 138 ms a call, 271 ms without synchronisation)** and
  **mask and liveness bookkeeping, 44 s (3.8%)**; the wind-mean diagnostic,
  per-step diagnostics, logging, output writes and Python loop overhead are
  each under 1%, and the untimed rest is under 0.1%.
- **Convection is not a top consumer.** Re-profiled in task A1 on the same
  run: 16.9 s (1.5% of wall), 58.6 ms per met window, of which the vectorised
  parcel lift is 38.7 ms. (Task A02 measured 63–78 ms per window on the A01
  comparison config.) Re-measured in task CONVMEM (30 Nov 2026), now that
  the FLEXPART trigger fires in half of all column-hours: 36.3 s (2.9% of
  1,231 s), 126 ms per window; up to 28,300 occupied firing columns per event.
  The transition matrices took up to 3.4 GiB of device memory at 40 levels and
  13.7 GiB at 80, and would take 114 GiB at 137 levels with every firing
  column occupied, so they are now built in fixed-size column chunks
  (bit-identical), which keeps the transient near 2.5 GiB at any size
  ([docs/convection.md](docs/convection.md) §1). Whole run at main + CONVMEM:
  1,238 s, 0.116 footprints/s (WM's 16-sub-step baseline: 1,239 s, 0.116).
- **The current baseline** (task FIXREGEN, 30 Nov 2026, trapezoid counting summed
  in float64, the defaults since then): 1,487 s, **0.097 footprints/s** on the
  same config and settings, GPU synchronised, on a shared node. The gridder,
  now two deposits per step into a float64 grid, takes 378 s (25.6% of wall,
  21.9 ms a step) against 195 s (11.3 ms) under `endpoint` in float32; met fetch
  (562 s) and the step (258 s) are unchanged; single runs
  ([docs/VALIDATION.md](docs/VALIDATION.md) §8).
- **The freeze candidate** (task FREEZE, PR #91, 30 Nov 2026: merged trapezoid
  deposit, release at the nearest step boundary (decision 0036), random starting
  velocities (0037), 32 sub-steps (0027)): 1,331 s, **0.108 footprints/s**,
  synced, one run; the gridder 161 s (the merge alone, at 16 sub-steps: 146 s
  against 378 s, 0.116 footprints/s), the step 423 s (24.5 ms a step at 32
  sub-steps against 13.4 ms at 16). Fixtures regenerated at 32 (VALIDATION §8);
  a repeat of the reference run on another node is bit-identical, and CPU and
  GPU agree within particle noise over 10 seeds each (1 Dec 2026).

---

## Hardware

Primary GPU target is **Isambard AI (NVIDIA GH200)** via SLURM; the local
development box is CPU-only. The codebase stays device-agnostic and the eager CPU
path remains the numerical reference. An earlier container setup was removed;
packaging, including an Apptainer container for Isambard, returns for the v1
release (task B8).

---

## What is next

The plan is [dev/roadmap.md](dev/roadmap.md): every item with an ID, the v1
scope and release gate, and the sequence. The tasks themselves are in
[dev/agent/QUEUE.md](dev/agent/QUEUE.md), and the validation protocol is
[docs/validation-plan.md](docs/validation-plan.md). In outline:

1. **Prepare** (human): environment, data inventory, FLEXPART v11 reference runs
   on ERA5, tracer-experiment data. As of 2026-11-20:
   - **Done:** the NAME reference runs (all of `docs/reference-runs.md` §9);
     release times for standard cases 3–5; EDGAR CH₄ (2019, 2024) on the EUR
     and NAM grids; ETEX and DATEM data; ERA5 model-level cubes for every
     validation window and for A01 (downloaded by GLIDE's own script, for
     development); the GPU environment, with `torch.compile` working.
   - **In progress:** the Met Office UM stores, rebuilt from met-bazarr
     `v0.2.0`; the ERA5 validation stores from met-bazarr `v0.2.0`; the B14
     reader changes (PR #33).
   - **Not started:** the FLEXPART reference runs (waiting for MARS access,
     then flex_extract and task B13); the ERA5 ensemble columns; CH₄ and radon
     observations; CI and branch protection on GitHub; an OSF account.
2. **Before the physics freeze.** Done: the footprint time-bin labels (A00);
   model-level meteorology as the default (A01); golden fixtures and benchmarks
   (A0, regenerated on 30 Nov 2026 with the current defaults, task FIXREGEN);
   sub-timing the residual phase (A1); the sub-stepping and boundary-layer-top
   fixes (decisions 0027, 0028); the residence-counting rule (A2: `trapezoid`
   with a float64 accumulator, the default since 30 Nov 2026, decision 0029);
   local coordinates and half-precision meteorology (A4). Next: sorting particles for memory locality
   (A4b); the reciprocity test
   (A6); the convergence studies (A5,
   [docs/validation/convergence.md](docs/validation/convergence.md),
   [decision 0038](dev/decisions/0038-v1-numerical-defaults.md): no default
   changed; the vertical grid is not shown to be converged); particle-subset
   footprints for noise estimates (A7's bootstrap part, which Tier 3 and B4
   need; A7's per-particle parameter groups are deferred to after v1). Per-particle time steps (A3) are on
   hold: a step length that depends on a particle's position biases the
   well-mixed state (decision 0027), so the spec needs revising first, and the
   step is only ~7–17% of wall time.
   In parallel: meteorology from [met-bazarr](https://github.com/mrghg/met-bazarr)
   (B1, [decision 0018](dev/decisions/0018-met-bazarr.md)), smaller outputs,
   column and satellite releases, the high-resolution near-receptor footprint,
   figure tooling and packaging.
3. **Freeze** the physics (`v0-physics`) with an external audit (A8).
4. **Pre-register** the validation on OSF, with tolerances computed from
   reference data only (A8a, A8b).
5. **Validate**: Tier 1 component comparison with FLEXPART, Tier 2 whole-model
   comparison, Tier 3 tracer experiments (A9 to A11).
6. **Release v1**, then the model paper.

Particle aggregation (roadmap 6b) and convection refinements (6c) are after v1.

---

## Known follow-ups

**Fixed: longitudes on 0..360 NAM stores (found 2026-11-24 by task B12, fixed
by PR #56).** The reader used to keep an ascending 0..360 store that does not
cross Greenwich (every NAM store) in 0..360, and the engine clamped a particle
at a negative longitude to the grid's western edge, so a configuration written
in −180..180 advected every particle with the winds at the domain's western
edge, with no error. The reader now relabels such stores −180..180
(`_ensure_monotonic_longitude`), and the preflight refuses a met domain outside
the grid (`_validate_meteorology_space_coverage`). Give longitudes on NAM
stores in −180..180; the tracer benchmark takes the extent from the reader
(`get_lon_lat_coverage`). Anything run on a NAM store before #56 with negative
longitudes is invalid; B12's branch-local OKC80 numbers (with a 0..360
workaround) are superseded by the rerun on the merged code.

The rest are documented approximations rather than bugs; each is stated in the
relevant docs page with its consequence.

- **Turbulence sub-step count: 32 is about 1% below the finest count tested
  (known limitation for v1).** We retain 32 sub-steps for v1. On the emission-pulse case, the predicted
  enhancement is about 1% below the 128-sub-step result, the finest count
  tested; the 32-versus-64 interval crosses the 1% tolerance. Re-measured on the v0-physics candidate code (task
  RERUN, PR #93; 910e002 with decisions 0036 and 0037; measured): on the
  emission-pulse case the backward-predicted enhancement at 32 sub-steps is
  −1.00% against 128 (paired, 6 seeds, 95% interval −1.40 to −0.61%) and
  −0.64% against 64 (−1.23 to −0.05%); on the tall-inlet downwind patch of the
  HXREC near case it is about −1.1% against 64 (2 seed pairs, 64 the
  reference there). 64 against 128 (−0.37%, −0.77 to +0.03%) is another finite
  refinement and bounds nothing beyond 128. Under a strict rule
  that the whole 95% interval lie inside ±1%, 32 is not shown to meet the
  tolerance. Matt accepted 32 for v1 with this documented
  ([decision 0027](dev/decisions/0027-fixed-substep-count.md), "Revised for
  v1"). Fallback: 64, within about 0.4% of 128. Long-term fix: a better
  turbulence integrator (Codex's study, post-v1 roadmap,
  [dev/roadmap.md](dev/roadmap.md) §5). Tables:
  [docs/VALIDATION.md](docs/VALIDATION.md) §3, "Re-measured on the v0-physics
  candidate".
- **Per-column vertical interpolation.** Uses the bounding-box mean. Convection
  now works column by column (task A02, decision 0023).
- **Near-surface well-mixed error at the 60 s step: fixed (decision 0027).**
  Holding the turbulence coefficients over the sub-steps and choosing a
  sub-step count per particle put 1.66–1.79 times the well-mixed share of
  particles in the lowest 5% of neutral and stable boundary layers, in every
  footprint made so far, the golden fixtures included. One fixed count for
  every particle, with every coefficient re-evaluated each sub-step, brings
  all three regimes within 0.04 of 1 in the lowest 5% and in 0–40 m at 16
  sub-steps and within 0.025 at 32, the default since 30 Nov 2026
  ([docs/physics.md](docs/physics.md) §6). The golden fixtures were
  regenerated on 30 Nov 2026 (tasks FIXREGEN and FREEZE).
- **The boundary-layer top: fixed (decision 0028).** $\sigma_w$ jumps at $h$
  between the boundary-layer profile and the free-troposphere closure. The
  drift's ±1 m finite difference straddled the jump and a crossing particle kept
  its $w'$, so a column started uniform did not stay uniform at any sub-step
  count: in a convective column the 50 m above $h$ held 0.4–11.5 times its
  share depending on the count, and main was worse (found by an independent
  review of PR #69). $h$ is now an interface (Thomson, Physick & Maryon 1997):
  one-sided drift stencil, transmission or reflection with velocity rescaling
  inside every sub-step, and velocities carried as $u'/\sigma$ across steps so
  that a moving $h$ rescales them. The column stays uniform near $h$, and a
  boundary layer loses particles to the free troposphere at the diffusion-limit
  rate, at every count tested ([docs/physics.md](docs/physics.md) §5, §6). On
  the reference multi-site run the 0–40 m footprint is +48% against the
  fixtures (median over releases, 3 seeds, seed spread 0.2%; total −4.2%) and
  now converged in the sub-step count (8 against 16 sub-steps: 0.4%); the
  Mace Head smoke run's 0–40 m footprint nearly doubles (+94%). The golden
  fixtures were regenerated on 30 Nov 2026 (task FIXREGEN).
- **Orientation of horizontal turbulence: fixed, `wind` is the default since
  28 Nov 2026 (decision 0032).** Hanna's
  along-wind ($\sigma_u$, $T_{Lu}$) and cross-wind ($\sigma_v$, $T_{Lv}$)
  statistics were applied east and north whatever the wind, so stable and
  neutral plumes were shaped by the grid (found by an external review);
  FLEXPART rotates them with the wind. `turbulence.horizontal_frame: wind` does
  the same and is now the default; `grid` (bit-identical to before) reproduces
  earlier runs. In three calm or turning-wind winter cases (Heathfield,
  Weybourne, Bilsdale; 4 paired replicates each, production and ~1 km grids)
  every 1-hour age bin from 0 to 12 h was within particle noise and no deficit
  showed near the receptor or in the plume core; the only effect detected was a
  cross-wind narrowing in the first hour (plume minor width −3 to −10% at
  Heathfield and Bilsdale, none at Weybourne). The missing horizontal $\nabla\cdot K$
  drift remains a known approximation, and summer, valley and sea-breeze calms
  are untested. The golden fixtures were regenerated with `wind` on 30 Nov 2026
  (task FIXREGEN). On the Mace Head smoke run (near-westerly flow, so the frames nearly
  coincide) the change was within particle noise (0–40 m +0.36% / −0.11% over two seeds, total ≤ 0.06%), on a stable night at Tacolneston 0–40 m −0.5%, and in a cross-grid (southerly) Tacolneston case, reviewed independently, within noise with the cross-wind spread 0.2–0.9% narrower ([docs/physics.md](docs/physics.md) §3.4).
- **Horizontal turbulent velocities and the vertical gradient of σ_u, σ_v:
  corrected (decision 0035, proposed with PR HTURB).** u′ and v′ had no
  well-mixed correction for the height variation of σ_u and σ_v, so near a
  stable top ⟨u′²/σ_u²⟩ grew to about 2 within an hour (as in FLEXPART). They
  are now rescaled by σ(z_new)/σ(z_old) after every sub-step, the exact
  integral of Thomson's term, with no new profile evaluations; the interface at
  h no longer scales them itself. Footprints: the effect is small (≤ 0.2%) and
  not resolved by 3 paired seeds on the Mace Head smoke and the Tacolneston
  stable night (0–40 m +0.00 ± 0.05% and −0.18 ± 0.15%, mean ± SE; totals
  ≤ 0.01%); in an idealised stable column the 1-h horizontal spread changes by
  2–4%.
- **Forward/backward reciprocity test** (task A6, `tests/test_reciprocity.py`,
  `tests/test_reciprocity_moving_h.py`; **open**). The backward *sign
  construction* is confirmed exactly: in a steady column the backward step is
  the forward step with w′ → −w′, bit for bit. The **moving-h case** (time-varying
  h, u*, heat flux, wind and free-troposphere σ; the backward run reads the met
  in reverse, so it is not the mirror of the forward run) tests the backward
  formulation itself: at 64 sub-steps 5 of 6 runs (2 receptors, 3 seeds)
  pass the plan's criteria, the sixth by one cell short; at 16 the entrained
  receptor passes in 2 of 3 seeds and the surface receptor fails (sum 1–3%
  high, as in a steady control: the near-surface error). (These and the next
  sentence's counts predate decisions 0036 and 0037; rerun on the v0-physics
  candidate, task RERUN, 3, 0 and 3 of 9 fail at 16, 32 and 64, and the
  16-to-32 plateau did not reproduce: [docs/VALIDATION.md](docs/VALIDATION.md)
  §3.) Same code, 9 runs
  per count (surface, entrained, steady-control surface; seeds 0–2; task
  A6-32): 5, 4 and 1 fail at 16, 32 and 64 (measured; the counts and
  failure modes are the evidence; about 1.2 of 9 would fail by chance if
  cells and runs were independent, which they are not, so that figure is
  illustrative). The surface backward/forward sum excess, a reciprocity
  diagnostic on each run's selected cells, is +1.9%, +2.0% and +0.1% at 16,
  32 and 64 (3-seed means, ±0.6%). Pooled with the steady control it is
  consistent with first order (χ² P = 0.18; second order P = 0.013) but
  shows no measurable fall from 16 to 32, and at 32 the ratio is 1.4 ± 0.6%
  above 64 (derived). That is not the change in a prediction: for one
  prescribed pulse the backward enhancement at 32 is −0.7% against 64
  (PR #89). Its planted faults
  (carry removed; met time axis reversed in the backward run) fail clearly,
  at 16 and at 32, but the cell test resolves only shifts of ~10% per cell or ~2% in the sum
  (a carry weakened to ratio^0.75 is not detected). A **row-level diagnostic
  across a stable h** (not a gate: it duplicates decision 0030's gate) sees
  the boundary-layer source rows the cell test drops: pooled 1.13 at 16
  sub-steps, 0.96–0.98 at 64, 3.0–3.8 with the pre-0030 drift gradient.
  Still outstanding against the
  plan's criteria at the default 32 sub-steps (the items below other than the
  surface sums were measured at 16, the default until 30 Nov 2026): the
  near-surface well-mixed error (surface sums +0.7% ± 0.4% high at 32 pooled
  over moving and steady, 1–3% at 16), a first-order sub-step
  asymmetry of 1.3 for boundary-layer rows 40–160 m below a stable h, and
  the tight 90% criterion. **The five steady cases at current main** (task
  A6TABLE, 19 Dec 2026; 8 seeds each at 32 sub-steps, seeds 0–5 the review of
  #105's; measured, docs/VALIDATION.md §3): this replaces a one-seed table at
  16 sub-steps (26 Nov), whose verdicts no longer stand, because the default
  became 32 and one seed cannot separate a case from chance. Agreement varies
  by 0.014–0.080 (sd) from seed to seed, so 0.01 of agreement is within noise.
  Off, 23 of 40 runs fail: the two surface receptors (convective 7 of 8,
  stable 8 of 8) and the receptor just below a stable h (5 of 8) robustly,
  through sums 0.7–1.2% off and too few cells agreeing; the two receptors
  above h fail 1 and 2 of 8, as chance would. For the 0.938 → 0.894 change of
  the convective receptor above h no change is resolved, to about ±0.03 in mean
  agreement (the 26 Nov commit at 16 sub-steps, 6 seeds, 0.958 ± 0.024; main
  at 16, 0.951 ± 0.030; paired −0.006 ± 0.013); the step at seed 0 is within
  one seed's scatter. With the half kick (decision 0042, merged off by
  default) 7 of 40 fail: no sum fails beyond one marginal run, and the below-h
  receptor passes all 8. The two surface receptors still agree less than an
  exact null run through the same procedure (null 0.93–0.96, 2 of 40 runs
  fail; perfect-model level 0.943–0.944 by the review's double bootstrap):
  convective 0.046 below it (t = 3.9; nominal p 0.007, about 0.06 after Holm
  over 10 comparisons), stable 0.029 below (t = 2.0, not resolved by the
  agreement alone). Their remaining cell failures are partly systematic: an
  along-wind gradient of the backward/forward ratio, above 1 near the receptor
  and below 1 far upwind. Its main measured cause is the outer step's operator
  splitting, which is not the time reverse of itself between the directions
  (each step advects at the height before the turbulence step, in both
  directions, so the two displacements differ by Δt·[u(z_source) −
  u(z_receptor)]): the review of this PR reran the forward maps with the step
  order reversed (forward maps only, scored against this task's noise ranges;
  option on 5 seeds, off 2), which flattens the pattern and raises surface
  agreement by +0.049 ± 0.006 (convective) and +0.032 ± 0.008 (stable), to
  within one standard error of the perfect-model level, sums unchanged; this
  task's full-procedure rerun with the order reversed agrees (its own selection and bootstrap, option on, 5 seeds each: +0.049 ± 0.005 and +0.028 ± 0.009).
  At half the outer step the agreement rises +0.02 at both surface receptors
  and the elevated rows' excess falls about 40% (it looked unchanged in
  column totals, which the low rows dominate). Unexplained: a far deficit of
  about −3% in the stable surface receptor's low rows. Not tested: the
  reversed order going backward, and at 30 s. Which order the model should
  use, or whether a symmetric split is wanted, is an open physics question
  for the human; nothing here changes the model. The
  straddling-stencil planted fault detects nothing as coded (the joint cell
  selection removes every cell where its fault shows). A
  comparison with too few tested cells (fewer than 20, or more than 10% of the
  backward sensitivity excluded by the forward-50 rule; provisional, to be
  agreed before release validation) is reported as insufficient coverage and
  fails both the production cases and the planted-fault checks. **Before
  sign-off** the steady and moving cases and both planted faults are rerun
  together on the final physics (these numbers predate decision 0035), and the
  surface receptor's expected failure at the default sub-step count (32) is
  reported explicitly (it passes at 32 on the RERUN code, production start, but
  stays marked: +0.7% ± 0.4% surface excess).
  Slow cases are a release check (`GLIDE_SLOW_TESTS=1`;
  [docs/VALIDATION.md](docs/VALIDATION.md) §3).
- **The source of u\*.** From the surface stresses for v1; ERA5's `zust` is
  the alternative, about half as large over land. To compare against the
  tracer experiments and radon after v1 (roadmap §5).
