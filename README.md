# GLIDE — GPU-accelerated Lagrangian Inversion & Dispersion Engine

A backward-in-time Lagrangian Particle Dispersion Model (LPDM) for trace-gas
footprints, written in pure PyTorch.

> **Research code, under active development, shared for input from the research
> community.** The core model is implemented and tested against analytic
> solutions, but **the physics has not been validated against other models or
> observations**. Do not use it for production inference. Validation against
> FLEXPART, NAME and observations is under way; the
> [validation plan](docs/validation-plan.md) sets out the tests and the order
> they run in.

![GLIDE footprint](docs/img/glide_feature.jpg)

*GLIDE 5-day surface footprints for 56 ICOS network sites, released at 12:00 UTC
on 12 January 2024 and summed on one map. The frame is one hour of a run that
computed hourly footprints for every site through January 2024 (40,320
footprints of 20,000 particles each, ERA5 model levels) at **0.38 s per
footprint** on a single NVIDIA GH200 node. For scale, NAME takes about 10
minutes per footprint; the models and meteorology differ, so this is not a
benchmark. Rendered with [`scripts/plot_feature.py`](scripts/plot_feature.py).*

---

## Why this exists

An atmospheric measurement responds to surface fluxes upwind of it, and the
linear sensitivity connecting the two — the **footprint** — is what flux
inversions are built on. Computing it by running a forward model from every
candidate source is hopeless; running one *backward* simulation from the receptor
gives the whole field at once. That is what an LPDM does, and GLIDE is a backward
LPDM.

The question GLIDE was built to answer is whether such a model can be made
*scalable* and *flexible* by attacking its two traditional bottlenecks.

**Meteorology I/O.** Established LPDMs read monolithic NetCDF/GRIB files, so a
regional, time-bounded run still pages through a large archive. GLIDE reads
ERA5 from a chunked **Zarr store**, fetching only the chunks a run actually
touches — one hour at a time, over the particle cloud's bounding box. The
stores are prepared in advance from the public
[analysis-ready, cloud-optimised](https://www.frontiersin.org/journals/climate/articles/10.3389/fclim.2021.782909/full)
[ERA5](https://cloud.google.com/storage/docs/public-datasets/era5) archive and
held on local disk; GLIDE does not stream from the cloud during a run. The
store becomes something you sip from rather than something you read whole.

**Single-threaded CPU physics.** The hot path — trilinear interpolation of the
wind and turbulence fields, plus the elementwise Ornstein–Uhlenbeck turbulence
step — is exactly the dense, data-parallel work a GPU accelerates. The whole
engine is device-agnostic (CUDA / MPS / CPU), and on CUDA the entire per-step
body is captured as a single CUDA graph.

The aim is a model that can launch a large multi-site network in one run, grow
naturally onto larger accelerators, and adapt to new release geometries — tower
inlets today, column and satellite releases on the roadmap.

## What is in the model

| | |
| --- | --- |
| **Transport** | First-order Lagrangian stochastic model (Thomson 1987). RK2 midpoint advection; exact-OU turbulent velocity update with the full well-mixed drift and the Stohl–Thomson density correction, sign-flipped for backward integration. |
| **Vertical coordinate** | Geometric metres above ground, on a fixed terrain-following grid. Meteorology is resampled onto it once per hour and the vertical velocity is transformed into that frame. |
| **Turbulence** | Hanna (1982) in three stability regimes, aligned to FLEXPART v11; gradient-Richardson closure above the boundary layer; optional Maryon (1998) unresolved-mesoscale meander. |
| **Convection** | Reduced Emanuel & Živković-Rothman mass-flux scheme, in each meteorology column, once per meteorology window, with a non-divergent flux matrix sampled by its transpose in backward mode. Cloud-base mass flux from FLEXPART's steady-state buoyancy closure, applied as the exact exponential of the rate matrix over the window (decision 0033; `convection.emanuel.closure` / `application`, the previous scheme selectable). FLEXPART's cloud-base trigger without memory (decision 0034; `convection.emanuel.trigger: flexpart_cloud_base`, the default; `glide`, the previous trigger, selectable with its `trigger_dtv_k`, `min_cape_j_kg` and `min_cloud_depth_m`, which are warned and ignored under the default). Option `convection.emanuel.mass_consistent_layers` (off by default; task CONVFIX, decision 0041 proposed) makes the layers the particles' host cells with their air masses and places movers in their cell by mass. The default does not keep a well-mixed column well mixed (one event raises the 10–40 m share by 2.4% to 4.3% on real January columns); the option does, within 0.02% per event. Not shown: that its footprints are right, since no tracer or observation comparison exists. A 40-level grid dependence of up to 1.2% remains with it, traced mostly to the grid-level cloud diagnosis at three of six entries tested (two days, one seed); the default uses the same diagnosis ([docs/convection.md](docs/convection.md#the-default-and-the-option-against-a-reference) §6). |
| **Boundaries** | Smooth-wall ground reflection flipping both position and vertical velocity; constant-statistics basal layer; drop-and-count at the domain edge. |
| **Output** | Streaming 5-D Zarr footprint store `(release × time_ago × z × lat × lon)`, plus endpoint particles, diagnostics, and run metadata. |

The equations are all written out in **[docs/physics.md](docs/physics.md)**.

---

## Quick start

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .                  # core (simulation only)

# Fetch the small ERA5 cube the smoke test reads (public ARCO bucket, anonymous)
.venv/bin/python scripts/download_sample_cube.py \
    --out-path data/sample_met.zarr \
    --time-start 2023-12-29T18:00:00 --time-end 2024-01-01T06:00:00 \
    --lon-min -127.0 --lon-max -117.0 --lat-min 33.0 --lat-max 43.0

.venv/bin/python -m lpdm.main --config configs/local_smoke_test.yaml
```

That runs a 3-hour backward integration from a release near San Francisco. The
meteorology cube is not checked in (`*.zarr` is git-ignored), so the download
step is needed once; it needs network access but no credentials, and the bounds
and window match the smoke-test config. See [Meteorology](#meteorology) for
other domains. Output lands in `outputs/demo-run-local/`; with the `[viz]` extra
installed, open
[`notebooks/footprint_explorer.ipynb`](notebooks/footprint_explorer.ipynb) to map
the footprint (it reads that directory by default). `uv` is recommended (and required ≥ 0.4.0 for the
torch wheel pin used on GPU hosts); plain `venv` + `pip install -e .` works for
CPU-only use.

Two optional extras:

- `[viz]` — `hvplot`, `geoviews`, `matplotlib`, `ipykernel`, `nbformat`, plus
  `h5netcdf`/`h5py` for the comparison notebooks. Pulls in `cartopy`, which is
  C-extension heavy; if no binary wheel exists for your cpython/OS/arch you will
  need `python3-dev` and `libgeos-dev`. Skip it on headless compute nodes.
- `[dev]` — `pytest`, `pre-commit`, `ruff`.

Install them on top of (or instead of) the core install; quote the brackets so
the shell doesn't glob them:

```bash
uv pip install -e ".[dev]"           # core + test tooling
uv pip install -e ".[viz,dev]"       # core + notebooks/plotting + test tooling
```

`scripts/setup.sh` wraps all of this:

```bash
./scripts/setup.sh --run-tests              # core + dev
./scripts/setup.sh --with-viz --run-tests   # full notebook workstation
```

---

## Running a model

Runs are driven by YAML; the schema is defined and validated in
[`src/lpdm/config.py`](src/lpdm/config.py). The CLI is intentionally tiny —
`--config <path>` plus `--device`, `--output-uri` and `--start-time` overrides,
which are the knobs that change between runs of the *same* physics config.
Everything else lives in the YAML.

```bash
.venv/bin/python -m lpdm.main --config configs/example_mhd_january.yaml \
    --device cuda --output-uri outputs/run-A --start-time 2024-01-10T00:00:00Z
```

The shipped configs form a ladder from "one small cube" to "full network":

| Config | What it runs |
| --- | --- |
| `local_smoke_test.yaml` | 3 h backward against `data/sample_met.zarr` (download it first — see [Quick start](#quick-start)). |
| `smoke_mhd_single_release.yaml` | One Mace Head release, 1 day backward, full physics — a quick GPU-path check before a big run. |
| `example_mhd_january.yaml` | Single `point` release on the FLEXPART-aligned grid, 24 h backward with 24 hourly time-ago bins. |
| `example_mhd_january_periodic.yaml` | 720 hourly Mace Head releases (January 2024), 5 days backward each, in one process → one 5-D `footprints.zarr`. |
| `example_multisite_january.yaml` | Several sites released together (`multi_point_periodic`). |
| `ab_multisite_perf.yaml` | A short but representative multi-site run for profiling phase shares. |

The full validation-network config (all sites × N hourly releases) is large and
machine-produced, so it is generated on demand rather than checked in:

```bash
python scripts/make_multisite_config.py --n-releases 48 -o configs/multisite_validation_48h.yaml
```

### Release geometries

The `release` block is a discriminated union on `kind`:

- `point` — a single release.
- `periodic_point` — `n_releases` evenly spaced releases from one site.
- `point_schedule` — an explicit list of release times from one site.
- `multi_point_periodic` — `n_releases` evenly spaced releases from **multiple
  sites simultaneously**.
- `samples` — an explicit list of releases, each with its own `name`, `lon`,
  `lat`, `start_time`, `duration_seconds` and height range (`alt_min_agl_m` to
  `alt_max_agl_m`; particles start uniformly between them, or at one height
  when the two are equal). One backward release per measured sample, as the
  tracer benchmark uses (`scripts/validation/tracers/benchmark.py`). The
  footprint store then also carries `release_alt_top_agl_m`, and `site` holds
  each sample's name.

That last one is how you scale across a network. Sites share one release
schedule, so they share meteorology windows: each fetch, each convection matrix,
each support-field build and each step's Python overhead is paid **once for all
sites** rather than once per site.

All variants produce the same output, with a flat `release` axis (one entry per
site × time) carrying `release_time`, `release_lon`, `release_lat`,
`release_alt_agl_m` and `site` coordinates. Recover a per-site cube with:

```python
fp["footprint"].set_index(release=["site", "release_time"]).unstack("release").sel(site="MHD")
```

### Config sections

`io`, `simulation`, `release`, `turbulence`, `convection`, `output_grid`,
`met_domain`, `memory`, `batch`. Validation enforces
`simulation.length_seconds > release.duration_seconds`, strictly ascending
`output_grid.z_edges_m`, and every release point lying inside `met_domain`.

Three settings deserve particular attention:

**`met_domain.vertical_levels`** sets the internal terrain-following AGL grid the
meteorology is resampled onto. **This, not the meteorology source, is the
vertical resolution the physics sees.** Give it a count (levels are geometrically
stretched from `first_layer_m` up to `alt_max_m`) or an explicit ascending list of
heights in metres; omit it for the default, 40 levels stretched from
`first_layer_m` (decision 0017), which roughly matches the near-surface density
of ERA5's model levels, the default meteorology. The meteorology cache scales
linearly with the level count.

**`turbulence.boundary_layer_depth_min_m` / `_max_m`** hold the boundary-layer
depth from the meteorology within limits wherever the turbulence scheme uses it.
The defaults, 50 m and no maximum (`null`), keep GLIDE's long-standing behaviour;
runs compared with FLEXPART and NAME set 100 and 4500, as those models do
([docs/turbulence.md](docs/turbulence.md) §2). An unset
`turbulence.meander.timescale_seconds` is half the store's met interval.

**`turbulence.meander.stationary_start`** (default `false`) starts each released
particle's meander velocities from $N(0, \sigma_m^2)$ at its first step, as its
turbulent velocities start (decision 0037), instead of at zero. It needs
`meander.enabled: true`. With the default every output is unchanged. Whether to
turn it on is set out in the proposed decision 0040
([docs/turbulence.md](docs/turbulence.md) §7).

**`turbulence.horizontal_frame`** (`grid` or `wind`) sets which way the Hanna
scheme's along-wind and cross-wind turbulence statistics point. `wind`, the
default since 28 Nov 2026, applies them along and across the local mean wind, as
FLEXPART does; `grid` applies them east and north whatever the wind, as GLIDE did
before, and reproduces runs made before the switch. It changes stable and neutral
dispersion only ([decision 0032](dev/decisions/0032-wind-aligned-horizontal-turbulence.md),
[docs/physics.md](docs/physics.md) §3.4). The golden fixtures were made with
`grid` and are regenerated in the planned single regeneration PR.

**`turbulence.drift_displacement`** (`full`, the default, or `half`) sets how
much of each turbulence sub-step's own drift kick moves the particle in that
sub-step. `full` is GLIDE's behaviour: the particle moves with the updated
vertical velocity, so the drift displaces it by twice what a constant
acceleration would, a first-order error in the well-mixed state (a surplus of
residence near the ground on stable nights, a deficit by day). `half` moves it
with the updated velocity less half the kick. It removes the leading term of
that error: against the half kick at 128 sub-steps, on six stable January nights at Tacolneston, 32
sub-steps give a 0–40 m footprint +1.3% to +5.0% high with `full` and within 0.5% with `half`,
one noisy entry apart ([docs/validation/substep-error.md](docs/validation/substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)). On real meteorology what is left is below what the one-seed studies
resolve, and they do not show that fewer than 32 sub-steps suffice. It is off by
default; whether to turn it on is proposed in
[decision 0042](dev/decisions/0042-half-kick-drift-displacement.md)
([docs/physics.md](docs/physics.md) §6,
[docs/validation/substep-error.md](docs/validation/substep-error.md)).

**`batch.max_releases_per_batch`** controls how many releases are integrated
together in one engine pass, and it is the main memory lever. Keep it a multiple
of the site count for multi-site runs; `make_multisite_config.py` sizes it
automatically.

`simulation.wind_gather_dtype` (`float32`, the default, or `bfloat16`) is the
precision the per-window wind stacks are held in on the device for the
advection's trilinear gather; the weights and the sum stay in float32 (task A4,
[docs/architecture.md](docs/architecture.md) §5). Particle positions are held in
metres from the met domain's centre and written out in degrees
([docs/physics.md](docs/physics.md) §2).

`simulation.rng_streams` (`legacy`, the default, or `independent`; task
RNGSTREAM, [decision 0039](dev/decisions/0039-independent-release-streams.md),
proposed) chooses where a seeded run's release draws come from. Under `legacy`
release i draws its release times (and, for `kind: samples` with a height range,
its heights) from a CPU torch generator seeded `seed + i`. On the CPU, release
0's generator is then the same stream as torch's default generator, so Hanna's
random starting velocities reuse release 0's uniforms: a particle's starting u'
depends on its own release time and on that of particle j ± 8 (and its v' on the
heights). Releases with nearby seeds also share streams across runs (release i
of seed s is release 0 of seed s + i). Measured, in a synthetic case built so
that the wind turns during the release: the coupling biases cells every run
reaches by about 2% rms (2.5% on 80 seeds; 2.2% on 60 fresh seeds in the PR
#104 review), moves at most about 1% of the footprint's mass between cells,
changes no total or centroid, and has no detectable effect in the receptor's
own cell (within ±0.4%); large relative changes appear only in near-empty cells.
The pre-registered per-cell test did not show it; a global statistic chosen
after seeing the data did, and the review replicated it on fresh seeds. It was
not resolved in a January 2024 smoke ensemble. Who is affected: only seeded CPU
runs, only the first batch, only release 0 (and, for `samples`, the particles
whose starting velocity reuses release 0's height draws); CUDA runs, including
production GPU runs, do not have the coupling (measured). On CUDA the option
changes only which release times are drawn, and removes the sharing between
seeds s and s + i (which would let consecutive-seed ensemble members share
release times; argued, not measured). A production-scale CPU measurement (real
meteorology, production release duration, several receptors) is a follow-up,
not done. Under `independent` each release's times
and heights come from separate numpy PCG64 streams derived from (seed, purpose,
release index) by `SeedSequence` (`lpdm.rng_streams`); torch's default
generators are seeded as before, so the turbulence, meander and convection noise
and the starting velocities are drawn as under `legacy`. Turning it on changes
the release times (and heights) of every seeded run, on CPU and CUDA, so seeded
output moves by sampling noise and the golden fixtures would need regenerating.
It has no effect on a run without a seed. Neither value stops runs made with the
same seed from sharing their turbulence draws member by member (the device
generator is seeded with the run seed either way), so cases meant to be
independent need different seeds
([docs/validation/standard-errors.md](docs/validation/standard-errors.md) §3).

Memory controls live under `memory:` — `met_cache_max_hours` (set it above
`simulation.length_seconds/3600 + batch_advance_hours` or consecutive batches
re-fetch; a startup warning fires if it is too small), `met_cache_on_host`,
`met_prefetch`, the `log_every_steps`/`gc_every_steps` cadences, and optional
`guard_max_*_gib` hard limits that abort with a `MemoryError` and a diagnostic
dump rather than dying in the allocator.

### Outputs

Written under `io.output_uri`:

| File | Contents |
| --- | --- |
| `footprints.zarr` | the 5-D footprint store, streamed one batch at a time. Time-ago bins are `output_grid.time_bin_seconds` wide (default 1 h), counted back from each release window's end; `n_time_bins` of them must cover the simulation length unless `output_grid.drop_older_ages: true`, and the axis adds bins for the release window. Vertical layers are `[lo, hi)`, so the ground is in the first layer. `time_ago_start_hours` / `time_ago_end_hours` give each bin's edges. Values depend on `output_grid.density_weighting` (decision 0022): `dry_air` (default) divides each counted particle-second by the dry-air density at the particle, giving s m³ kg⁻¹, which `M_air / h` (0.02897 kg mol⁻¹ / 40 m) turns into m² s mol⁻¹ of dry air with no further density; `none` gives plain residence seconds. The store's attributes (on the dataset and the `footprint` variable) declare `density_weighting`, `units` and `density_formula`: read them rather than assume, as `lpdm.comparison.to_stilt_surface_footprint` does. `output_grid.deposition.position` sets where in each step residence is counted: `trapezoid` (default: half the step at the start position and half at the end, each half split between time-ago bins by its overlap with them, each with its own density; decision 0029) or `endpoint` (the end of the step, the default before 30 Nov 2026; `step_mean` was removed as measured-biased); the store attribute `deposition_position` and `run_metadata.json` (`footprint_units`) record it; `output_grid.accumulation_dtype` sets the precision the footprint is summed in: `auto` (default) is float64, except on MPS, which has no float64, where it is float32 with a warning; `float32` or `float64` force one (an explicit `float64` is refused on MPS); the run records the dtype it used, and the store stays float32 ([docs/physics.md](docs/physics.md) §7) |
| `footprints_sparse.zarr` | only with `output_grid.footprint_sparse: true`: the same footprint as non-zero cells per release (COO); load with `lpdm.comparison.load_sparse_footprint`. With particle subsets it also holds `value_subset` (each subset's value at the footprint's entries); load with `lpdm.comparison.load_sparse_footprint_subsets` |
| `endpoint_particles.parquet` | final particle states |
| `trajectory_diagnostics.parquet` | per-run diagnostics |
| `run_metadata.json` | provenance, config echo, timings, guard report; `footprint_units` repeats the footprint's weighting and units |

**Footprint storage** (all off by default, so output is unchanged unless set):
`output_grid.footprint_zstd_level` compresses the footprint with zstd (lossless);
`output_grid.footprint_keep_mantissa_bits` first rounds each value to that many
of float32's 23 mantissa bits (lossy: relative error at most 2^-(bits+1); not
for validation output). On a 72-release, 5-day EUROPE run (task B2) the default
store is 7.7 MB; zstd level 9 gives 6.1 MB, 10 bits + zstd 4.8 MB, 7 bits + zstd
3.9 MB. The sparse copy is 6.0 MB there (8.6% of cells non-zero); it pays off
for time-resolved footprints, where far more cells are empty.

**Particle-subset footprints for noise estimates** (task A7; off by default).
`output_grid.footprint_subsets: K` (K >= 2) puts particle j of each release (in
the order the release generator makes them) in subset j mod K, and adds to
`footprints.zarr` the variable `footprint_subset` (`release`, `subset`,
`time_ago`, `z_bin`, `latitude`, `longitude`; float32), each subset's
contribution with the ordinary particle weights 1/n, so that the K subsets sum to
`footprint` up to the rounding of each stored value: per cell within 2^-24 of the
sum of the subsets plus 2^-24 of the footprint, or, with
`footprint_keep_mantissa_bits: b`, within 2^-(b+1) of those (each subset is
bit-rounded on its own). Subset k alone estimates the footprint as
`(n / subset_n_particles[k]) * footprint_subset[k]`; the coordinates `subset`
and `subset_n_particles` (`release`, `subset`) come with it, and
`run_metadata.json` gains a `footprint_subsets` entry. The assignment draws no
random numbers, so `footprint` and every other output are bit-identical to a run
without subsets, and it does not depend on which releases share a batch, the
batch size, the device or the step path. `endpoint_particles.parquet` has no
subset column: a release's rows are contiguous and in generation order, so the
subset of a row is its position among the rows with the same `release_idx`
(counting from 0, in file order) mod K. Every release needs at least K
particles; when n is not a multiple of K the sizes differ by one, and the
helpers allow for it. `lpdm.comparison.linear_functional_noise` turns the
subsets into the estimate, standard error and Student-t interval (K - 1 degrees
of freedom) of anything linear in the footprint (a regional sum, the footprint
times an emission map; the map must be on the footprint grid with no missing values, and a mismatch raises an error), and `lpdm.comparison.jackknife_standard_error` gives a
delete-one-subset jackknife for a smooth non-linear quantity (statistical basis
and assumptions in `lpdm.subset_noise`). Cost: K more accumulator grids of one
batch in memory plus their float32 copy for the write (both counted in the
gridder's size cap), one extra scatter per deposit, and K times the footprint's
storage (dense; sparse: K values per non-zero entry). K = 10 leaves the
standard error itself uncertain by about 24% (one standard deviation,
sqrt(1 / (2 (K - 1)))); K = 20, about 16%.

Limits of the standard error. (1) It assumes independent particles. On a seeded
CPU run with `simulation.rng_streams: legacy` (the default) the first release's
particles j and j + 8 share random numbers: the starting turbulent velocities
reuse the uniforms that set the release times (pre-existing; review S1 of A7;
[decision 0039](dev/decisions/0039-independent-release-streams.md)). With K = 2,
4 or 8 each such pair is in one subset and the subsets stay independent; with
other K they are correlated. Measured (task RNGSTREAM, a synthetic case built to
make release time matter, 80 seeds): the correlation of the pair's contributions
is about -0.014 ± 0.005 for an x-weighted sum and consistent with zero for the
others, which changes the K = 10 standard error by about 1% (at most 1.6% at
three standard errors). That x-weighted value may not come from the coupling at
all: unpaired neighbours (j, j + 1) in the same runs give -0.009. CUDA runs are not
affected (measured). With `rng_streams: independent` the coupling is gone
(measured), so any K is fine; under `legacy` on CPU, K = 8 avoids even the small
effect.
(2) The t interval assumes close-to-normal subset estimates; it undercovers for
quantities that few particles per subset reach or that are dominated by a few
large contributions (a single cell, a short time bin), and a cell no particle
reaches has a standard error of 0 and a zero-width interval. Use it for
quantities that many particles contribute to (regional sums, emission-weighted
totals). (3) The tests (a variance-ratio test over 30 seeded runs each, K = 8
with the placeholder scheme and K = 10 with Hanna;
`tests/test_footprint_subsets.py`) catch an error in the standard error of more
than about 50%, not a small bias such as (1) might cause. The new config field
appears as `output_grid.footprint_subsets: null` in the config echo of every
run, with the option off too, so `resolved_config_sha256` differs from that of
runs made before A7 (the golden harness lists it as a key the fixture predates;
outputs are unchanged).

---

## Meteorology

GLIDE reads from a Zarr store (`io.zarr_store`). Meteorology preparation is moving
to the separate [met-bazarr](https://github.com/mrghg/met-bazarr) repository,
which writes stores in GLIDE's format
([decision 0018](dev/decisions/0018-met-bazarr.md)); until that lands (queue task
B1), use the script below. For local development, download
a cropped subset of just your area and window with
[`scripts/download_sample_cube.py`](scripts/download_sample_cube.py). Public ARCO
buckets open anonymously — no credentials needed.

**Named domain + month** — one store per month, `<DOMAIN>_<YYYYMM>.zarr` under
`--out-dir`. Domains are registered in the script's `DOMAINS` dict (today:
`EUROPE`, matching the validation grid):

```bash
.venv/bin/python scripts/download_sample_cube.py --domain EUROPE --year-month 202401
```

EUROPE at 37 pressure levels is ~80 GB/month uncompressed (~25–30 GB on disk).
Each month is a separate, resumable store.

By default these land in `data/era5/` (pressure levels) or `data/era5-model/`
(`--levels model`, with an `_ml` suffix). The shipped configs instead read the
model-level stores built by [met-bazarr](https://github.com/mrghg/met-bazarr)
(decisions 0017, 0018) through the glob
`data/era5-arco/EUROPE_*_ERA5-ARCO.zarr`; link `data/era5-arco` to where they
are (`ln -s $GLIDE_DATA/era5-arco data/era5-arco`). The two are kept apart so that glob never
mixes vertical coordinates. Paths are relative to the repo root, so run from
there. If the checkout is on a small filesystem, symlink the directories to bulk
storage first:

```bash
ln -s /path/to/bulk/era5 data/era5
ln -s /path/to/bulk/era5-model data/era5-model
```

**Ad-hoc subset** — explicit path, time window and bounds:

```bash
.venv/bin/python scripts/download_sample_cube.py \
    --out-path data/sample_met.zarr \
    --time-start 2023-12-29T18:00:00 --time-end 2024-01-01T06:00:00 \
    --lon-min -127.0 --lon-max -117.0 --lat-min 33.0 --lat-max 43.0
```

Stores are written one hour per chunk on a 128×128 horizontal tile
(`--chunk-tile`, `--chunk-levels`). GLIDE reads a bounding box, so the
domain-spanning chunks dask would otherwise choose make every read decompress the
whole domain — see
[docs/met_schema.md § Chunking](docs/met_schema.md#chunking) for the numbers and
the caveats.

**Other sources.** Any store meeting [docs/met_schema.md](docs/met_schema.md)
runs, on pressure levels or native model levels. That page's
[non-ERA5 checklist](docs/met_schema.md#preparing-meteorology-from-a-non-era5-source)
covers the gaps other NWP archives usually have to close first — absent
geopotential, missing friction velocity, and the heat-flux sign and accumulation
conventions. Cadence is not one of them: GLIDE reads whatever uniform timestep
the store has.

> The validation and comparison datasets (NAME, FLEXPART, EDGAR) are **not**
> redistributed here — see [data/README.md](data/README.md). The model runs
> end-to-end on the ERA5 smoke test without them.

---

## Tests

```bash
uv pip install --python .venv/bin/python -e ".[dev]"   # once per environment
.venv/bin/python -m pytest -q
```

319 tests, about 2.5 minutes, 90% statement coverage, no network access — all end-to-end
tests use synthetic meteorology. The suite includes analytic verification against
the Taylor dispersion curve, the OU autocorrelation function, a cell-integrated
reflected-Gaussian plume footprint, a Crank–Nicolson diffusion reference, and
terrain-following transport over a hill; plus well-mixed gates through the
production scheme and CPU-runnable guards for the CUDA-graph capture. See
[docs/VALIDATION.md](docs/VALIDATION.md).

---

## Running on GPU (Isambard AI, GH200)

The hot path runs unmodified on CUDA. The SLURM scripts in `scripts/` are tuned
for Isambard AI's Grace-Hopper nodes (aarch64, 4 × GH200 per node).

**One-time setup**, on a login node. The login nodes are Grace CPU nodes with no
GPU, so this installs the CUDA build of PyTorch but cannot test it; the GPU check
is in the interactive session below.

```bash
module load cudatoolkit/24.11_12.6   # provides CUDA 12.6 runtime + nvcc/ptxas
                                     # do NOT also load cuda/12.6 — they conflict
uv venv --python 3.11 --managed-python .venv   # uv's own Python ships Python.h;
                                               # the system one does not (Triton needs it)
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/python -c "import torch; print(torch.version.cuda)"
# must print: 12.6  (the CUDA build is installed; no GPU is needed for this check)
```

**Submitting:**

```bash
mkdir -p slurm_logs
# no --account or --partition needed: the scheduler chooses them
sbatch scripts/run_periodic_cuda.slurm configs/example_multisite_january.yaml
```

**Interactive GPU session** — from the repo root, get a GPU shell:

```bash
srun --gres=gpu:1 --cpus-per-task=16 --time=01:00:00 --pty bash
```

Then, in that shell:

```bash
source scripts/gpu_env.sh
source .venv/bin/activate
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), torch.version.cuda)"
python -m lpdm.main --config configs/smoke_mhd_single_release.yaml --device cuda
```

The check must print `CUDA available: True 12.6`. This is the first point at
which the GPU is visible, so run it once after the one-time setup.
[`scripts/gpu_env.sh`](scripts/gpu_env.sh) is the same environment setup the
SLURM script sources, so the two can't drift apart. It is safe to re-source,
and does so if you `module load` anything else later in the session.

Notes:

- `pyproject.toml`'s `[tool.uv.index]` + `[tool.uv.sources]` pin `torch` to the
  cu126 index on aarch64 via a platform marker; on x86 it falls back to PyPI.
  These tables are read only by `uv` — setuptools and pip ignore them. If the
  cluster moves to CUDA 12.8, update the `url`/`name` there and the module name in
  `scripts/gpu_env.sh`.
- What `gpu_env.sh` does, in this order (the order matters):
  1. Loads `cudatoolkit/24.11_12.6`, which must be the **only** CUDA module; it
     supersedes the older `cuda/12.6` and the two conflict.
  2. Sets `GLIDE_COMPILE=1` unless already set. The code itself defaults to
     eager, so without this `torch.compile` is off.
  3. Loads `gcc-native/14.2` and sets `CC`/`CXX`, unless `GLIDE_COMPILE=0`.
     `torch.compile` needs a C++20 host compiler and the system GCC 8 lacks
     `-std=c++20`; without GCC 14, compilation **silently falls back to eager**.
     The run still works, but without CUDA-graph capture, so it is much slower.
     Check the log for `torch.compile(mode='reduce-overhead') enabled` and no
     `WON'T CONVERT` warnings. Triton also compiles a small C helper against
     `Python.h`. The venv recipe above uses uv's own Python, which ships its
     headers. A venv built on the system Python has none on Isambard AI, so in
     that case the script borrows those of the `cray-python` module of the same
     minor version and prints a warning. Without them, compilation
     falls back to eager in the same silent way.
  4. Puts PyTorch's bundled NCCL first on `LD_LIBRARY_PATH`, *after* all module
     loads. Modules prepend their own library paths, so a later `module load`
     puts cudatoolkit's older NCCL (which lacks `ncclCommResume`) back in front.
  5. Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless already set.
- `GLIDE_PHASE_TIMERS=1` prints per-phase wall breakdowns; `GLIDE_COMPILE=0`
  skips `torch.compile` (slower, but no Triton compile cost — handy for
  debugging). See
  [docs/architecture.md § 8](docs/architecture.md#8-diagnostics-and-knobs) for the
  full list.

---

## Documentation

- **[docs/](docs/)** — the physics and engineering reference. Start with
  [docs/physics.md](docs/physics.md) for the model formulation, then
  [turbulence.md](docs/turbulence.md), [convection.md](docs/convection.md) and
  [architecture.md](docs/architecture.md). Index in
  [docs/README.md](docs/README.md).
- **[STATUS.md](STATUS.md)** — what works, what is not yet validated, what is
  next.
- **[dev/decisions/](dev/decisions/)** — the major design and physics decisions,
  each with its rationale and the rejected alternatives.
- **[AGENTS.md](AGENTS.md)** — contributor and coding-agent guide.

## Roadmap

The full plan, with item IDs, the v1 scope and release gate, and the sequence,
is in [dev/roadmap.md](dev/roadmap.md). In brief:

- **v1: a validated, fast footprint model, without uncertainty
  quantification.** Before the physics is frozen: efficiency work that changes
  results (per-particle time steps, optional smoothed deposition, convergence
  studies that set the defaults) and native model-level meteorology as the
  default. Then a physics freeze with an external audit, and a validation
  ladder pre-registered on OSF: component and whole-model comparisons with
  FLEXPART v11 on identical ERA5 meteorology, and the ETEX, CAPTEX and ANATEX
  tracer experiments ([docs/validation-plan.md](docs/validation-plan.md)).
  Alongside: column and satellite releases, a high-resolution footprint near
  the receptor, compressed meteorology prepared by
  [met-bazarr](https://github.com/mrghg/met-bazarr), smaller outputs, and
  packaging (pip install, container, DOI).
- **After v1:** transport uncertainty from in-batch parameter ensembles and
  footprint derivatives, with calibrated parameters; alternative turbulence and
  convection schemes behind the existing interfaces, to estimate structural
  uncertainty; combining meteorological
  sources, including UKV nested in the global Met Office model; training the
  GATES footprint emulator on GLIDE output; and longer research lines such as
  learned meteorology compression.

## Contributing

Bug reports, questions, physics feedback and pull requests are all welcome — see
[CONTRIBUTING.md](CONTRIBUTING.md). For larger changes, please open an issue to
discuss the approach first.

## Acknowledgements

GLIDE's turbulence and convection parameterisations follow those used in
[FLEXPART](https://www.flexpart.eu/) (GPL-3.0) as a reference, so that GLIDE's
dispersion is directly comparable to FLEXPART's. The equations were reimplemented
independently from the primary literature (Hanna 1982; Caughey 1982; Ryall &
Maryon 1998; Thomson 1987; Stohl & Thomson 1999; Emanuel & Živković-Rothman 1999;
Forster et al. 2007); **no FLEXPART source code is included in this repository.**
See [NOTICE](NOTICE).

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
