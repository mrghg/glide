# Validation plan

_This page sets out how GLIDE's transport will be validated. It covers what
remains to be done, in what order, against which references, and how the
results will be shown. What has **already** been verified, and how to run the
existing tests, is in [VALIDATION.md](VALIDATION.md)._

**Contents**

1. [Why a ladder, and why it is pre-registered](#1-why-a-ladder-and-why-it-is-pre-registered)
2. [The tiers](#2-the-tiers)
3. [Pre-registration protocol](#3-pre-registration-protocol)
4. [The case library](#4-the-case-library)
5. [The figure set](#5-the-figure-set)
6. [Figure infrastructure and design rules](#6-figure-infrastructure-and-design-rules)
7. [Parameter calibration (v2)](#7-parameter-calibration-v2)
8. [Data and reference runs required](#8-data-and-reference-runs-required)

**Terms used throughout**

- **Footprint.** The output of a backward run: how sensitive a measurement is to
  a surface emission in each grid cell, in units of concentration per unit
  flux. GLIDE runs backward in time from the measurement point, the
  *receptor*.
- **FLEXPART and NAME.** The established Lagrangian models GLIDE is compared
  with. FLEXPART v11 is the main reference because GLIDE's turbulence scheme
  follows it and both can be run on the same ERA5 meteorology. NAME is the Met
  Office model that the group's UK inversions currently use. It is the second
  reference: GLIDE is also run on NAME's own Met Office meteorology and
  compared with it (Tier 2).
- **The physics freeze.** The point at which the model physics is fixed and
  given a version label in git (a *physics tag*, for example `v0-physics`). All
  validation runs use one tagged version, so every result refers to the same
  model. Any later change to the physics produces a new tag.
- **Decision record.** A short dated note in [dev/decisions/](../dev/decisions/)
  that records a choice and the reason for it.
- **Roadmap items** (for example "roadmap 2a") are listed in
  [dev/roadmap.md](../dev/roadmap.md). Each one is described in words here
  where it is mentioned.

---

## 1. Why a ladder, and why it is pre-registered

Most of GLIDE's code was written by AI coding agents. Other scientists will
assume there are errors. Their question will be where the errors are, and how
anyone would find them. Our answer is a *validation ladder*: a sequence of
tests, from simple to demanding, where:

- each step tests something the previous step could not;
- the metrics and pass/fail tolerances are written down **before** the runs
  are made (this is what "pre-registered" means);
- every figure shows GLIDE and its reference together;
- anyone can reproduce the results from a public benchmark.

Two rules follow.

**GLIDE is never tuned to match another model.** FLEXPART and NAME are used to
check consistency, not as truth. GLIDE's parameters are adjusted only to fit
observations of tracers with known emissions (§2, Tier 3).

**Expected differences are stated in advance.** Some of GLIDE's design choices
differ from FLEXPART's on purpose, and they will produce differences in the
comparisons. Examples include:

- how the vertical grid is built: metres above ground on a fixed set of
  terrain-following levels, interpolated once from ERA5's native model levels
  (the default; ERA5 pressure levels are also supported);
- the vertical velocity: GLIDE converts ERA5's ω (the rate of change of a
  parcel's pressure), while FLEXPART uses η̇ ∂p/∂η (the mass flux across
  ERA5's hybrid levels), which flex_extract prepares. The two differ most near
  the ground over terrain (definitions in Tier 2);
- the horizontal interpolation of ERA5: both models use the same 0.25° grid
  points, but the values reach them by different routes (Tier 2; measured by
  task B13);
- a more accurate time-stepping scheme for the resolved wind;
- an exact, rather than approximate, update for the random turbulent velocity;
- where the minimum turbulence timescales are applied;
- the boundary-layer inputs to the turbulence scheme: GLIDE takes the friction
  velocity and boundary-layer depth directly from ERA5's fields, while
  FLEXPART computes its own, the friction velocity from the surface stress and
  the boundary-layer depth by a critical Richardson-number method
  (Vogelezang and Holtslag, 1996). This is likely to be one of the larger
  sources of near-surface differences in Tier 2. The limits on the depth are
  not a difference: all three models hold it between 100 and 4,500 m in the
  validation runs (§4);
- the meander term, GLIDE's representation of horizontal motions too small
  for the meteorology to resolve. It is on in GLIDE. FLEXPART's equivalent
  is switched off by default, on its developers' recommendation, and the
  reference runs keep that. FLEXPART instead keeps a fixed horizontal
  diffusivity of 50 m² s⁻¹ in the free troposphere. The difference is
  expected to be small (a rough estimate is 10 to 15 km of extra spread
  over 10 days, less than one output cell), and it is measured by the
  sensitivity runs of Tier 2;
- the top of the model: FLEXPART holds a particle just below its top level,
  near 80 km, and NAME removes it at 20 km above the ground. GLIDE removes
  it when it rises above `met_domain.alt_max_m`, after counting the step in
  which it crossed ([physics.md](physics.md) §5; tested in task A03), so the
  validation configurations need a top of at least 20 km.

If a difference was predicted before the comparison was run, it counts as
evidence that the model is understood. If it is explained only after it is
seen, it does not count. The full list is fixed in the pre-registration record
(§3).

---

## 2. The tiers

| Tier | Question it answers | Reference | Status |
| --- | --- | --- | --- |
| 0 | Does the code solve the equations it claims to solve? | Exact mathematical solutions, numerical solutions of the diffusion equation, and conservation checks | Largely done. The reciprocity test and the convergence figures are still missing |
| 1 | Do GLIDE's turbulence and convection schemes give the same numbers as FLEXPART's code? | FLEXPART v11's own routines, run on the same input profile | Not started |
| 2 | Does the full model move particles like the established models when both use the same meteorology? | FLEXPART v11 on ERA5 (primary, public); NAME on Met Office analyses (second) | Comparison tools exist, but have not been run on the frozen physics |
| 3 | Does GLIDE reproduce measured concentrations from tracer releases with known emissions? | ETEX, CAPTEX and ANATEX observations; radon-222 | Data located; not started |
| 4 | Does an inversion the group already trusts give the same answer with GLIDE footprints? | UK CH₄ inversion with NAME footprints | Not started; this is the paper's application |

### Tier 0: mathematical checks

These tests are already in the test suite (see
[VALIDATION.md §3–4](VALIDATION.md)). Three more are needed.

- **Forward–backward reciprocity.** A backward footprint from a receptor
  should equal the concentration at that receptor from a forward run with a
  unit source in each grid cell. No other test checks the backward formulation
  this directly. The test needs a forward-in-time mode, which will be added for
  this test only. GLIDE stays a backward model in normal use.
- **Convergence studies, with published numbers.** The error against a
  reference solution is measured as each numerical setting is refined. The
  settings are:
  - the time step;
  - the accuracy target that sets how many sub-steps a particle takes within
    one time step (particles in strong, fast-changing turbulence take more);
  - the number of particles;
  - the number of vertical levels the meteorology is interpolated onto.

  The studies use the analytic plume test and one real-meteorology case. For
  each setting, the error should fall as the setting is refined, at the rate
  theory predicts where theory gives one (§3). The results
  set the v1 default values (roadmap 7b). They also show that these settings
  were chosen because the answer stopped changing, not to improve agreement
  with observations.
- **The meander term alone.** With a uniform wind, a fixed meander velocity
  scale and timescale, and everything else switched off, the horizontal
  spread of a particle cloud has an exact answer at every time
  (`test_meander_alone_gives_the_exact_ou_displacement_variance`, task A03;
  the formula is in [turbulence.md](turbulence.md) §7). A second part checks an approximation: the term has no
  correction for a velocity scale that varies in space, so particles can
  slowly collect where the scale is small. The test measures how uneven an
  initially even cloud becomes over 10 days in a realistic field (task
  A03).

### Tier 1: component-by-component comparison with FLEXPART

The same vertical profile of meteorological inputs is fed to FLEXPART v11's
own subroutines and to GLIDE's equivalents, and the outputs are compared. No
FLEXPART model run is involved. The agent compiles the two FLEXPART routines
from source, calls them through a small Fortran driver program, and feeds both
codes the same inputs: ERA5 columns from the standard cases (§4) and synthetic
stable, neutral and convective profiles. **The human's role** is to provide
the FLEXPART v11 source on Isambard (`GLIDE_FLEXPART_SRC`) and to set the
tolerances in the pre-registration record.

The FLEXPART outputs must come from FLEXPART's compiled code. A re-typed
("transcribed") version of FLEXPART's equations is not acceptable: GLIDE's own
Hanna code was itself transcribed from FLEXPART, so comparing two
transcriptions would only show that they agree with each other.

- **Boundary-layer turbulence** (the Hanna, 1982, scheme). This gives profiles
  of the velocity standard deviations σ_u, σ_v and σ_w and the Lagrangian
  timescales T_L. They are compared against height divided by boundary-layer
  depth (z/h) in stable, neutral and convective conditions. The comparison
  includes the minimum timescales (10 s horizontal and 30 s vertical) that
  FLEXPART imposes near the ground.
- **Deep convection** (Emanuel's mass-flux scheme). This produces a matrix
  saying what fraction of the air at each level is moved to each other level.
  No mass should be created or lost. FLEXPART's matrix (`calcmatrix` in
  `conv_mod.f90`) is in mass units: it sets each diagonal element so that
  row k sums to the mass of level k, by construction. The check is
  therefore that each row sums to its level's mass, or, normalised by level
  mass, to one. GLIDE's matrix is compared after the same normalisation.
  The scheme also carries the cloud-base mass flux over from the previous
  time step, so a single call depends on its starting value. The driver
  starts from zero and repeats the call on the same column until the flux
  stops changing, and reports that converged state; the number of
  iterations is recorded.

  The comparison only tests the scheme if the scheme acts, and a deep
  afternoon boundary layer does not show that it does. So the columns are
  chosen by a fixed rule from FLEXPART's own output (task A8a), among the
  ERA5 columns at the case-library receptors and release hours:
  - an **active** column: the one in which FLEXPART's matrix moves the
    largest fraction of boundary-layer air above 5 km, which must be at
    least **1%**;
  - an **inactive** control: a column in which FLEXPART's scheme does not
    trigger. GLIDE's must not trigger there either.

**What has been checked (2026-11-05, FLEXPART v11.1, commit 71b7119).**
FLEXPART's `hanna` routine compiles with gfortran together with the seven
modules it depends on (`par_mod`, `com_mod`, `qvsat_mod`, `random_mod`,
`particle_mod`, `pbl_profile_mod`, `cbl_mod`), with no external libraries.
A small driver sets its inputs (`ust`, `wst`, `ol`, `h`, `zeta`), calls it,
and reads σ_u, σ_v, σ_w, dσ_w/dz and the three timescales, with the 10 s
and 30 s floors applied inside the routine. The model calls `hanna`, or
`hanna1` when `turbswitch` is false; the driver calls both. The convection
routines need twenty modules, including the ecCodes Fortran interface
(`grib_api`, through `class_gribfile_mod`), so they compile only where
ecCodes is installed; that is still to be checked.

The tolerances follow the Tier 1 rules in §3: rounding level where the
formulas are the same, and the spread of FLEXPART's own output across the ERA5
ensemble where they are not. Every difference beyond tolerance is classified
as one of three things:

- **a GLIDE bug**, handled by the registered failure rule (§3);
- **a declared design difference**, already on the expected-difference list;
- **a suspected problem in FLEXPART.** FLEXPART is a reference, not truth.
  Where FLEXPART's code appears to disagree with its own documentation or with
  the published scheme (Hanna, 1982; Ryall and Maryon, 1998; Emanuel and
  Živković-Rothman, 1999), the finding is written up with the file and line,
  the published equation, and the size of the effect. GLIDE is not changed to
  match FLEXPART, nor FLEXPART's behaviour adopted, without a decision record.
  Where GLIDE copied the questionable behaviour, that is stated too.
  Confirmed problems are reported to the FLEXPART developers.

### Tier 2: the whole model against FLEXPART and NAME, each on the same meteorology

The main reference is **FLEXPART v11 driven by ERA5**. Both models use ERA5 on
its 137 native model levels and on the same 0.25° grid points, over the
case-library domains (§4). FLEXPART gets it through its preparation tool,
flex_extract, from ECMWF's archive (MARS); GLIDE gets it from the ARCO ERA5
copy on Google Cloud. The grid is the same but the numbers are not quite, so
differences come mostly, but not only, from the transport. The declared
differences in the meteorology are these (and the boundary-layer inputs, §1):

- **The interpolation route.** ARCO converts ERA5's native fields to 0.25°
  with Metview in two steps, from spherical harmonics to the N320 Gaussian
  grid and then to 0.25° (`update_model_level_native_vertical_zarr.py` in the
  arco-era5 repository). flex_extract asks MARS for the 0.25° grid directly.
  The values at a grid point therefore differ slightly, most near steep
  terrain. Task B13 measures this on one day before any reference run. If
  the differences are not well below the spread expected between the models,
  GLIDE reads flex_extract's fields instead, through a converter in
  met-bazarr, and the plan records the change.
- **The vertical velocity.** ERA5's model levels are defined by
  $p_{k+1/2} = A_{k+1/2} + B_{k+1/2}\ p_s$, with fixed coefficients $A$ and
  $B$ and surface pressure $p_s$. The hybrid coordinate η runs from 0 at the
  model top to 1 at the ground. Three vertical velocities appear:
  - η̇ = dη/dt (s⁻¹), the rate at which air crosses η surfaces; ERA5
    parameter 77;
  - η̇ ∂p/∂η (Pa s⁻¹), the same flux in pressure units; flex_extract prepares
    it for FLEXPART;
  - ω = Dp/Dt (Pa s⁻¹), the rate of change of a parcel's pressure; ERA5
    parameter 135, ARCO's `vertical_velocity`, and what GLIDE reads.

  They are related by
  $\omega = \dot\eta\ \partial p/\partial\eta + B\ (\partial p_s/\partial t + \mathbf{v}\cdot\nabla p_s)$.
  The second term is the pressure change of air that rides along a tilting,
  rising or falling η surface. It vanishes at the model top ($B = 0$) and is
  largest near the ground over terrain. FLEXPART treats any field labelled
  parameter 77 or 135 as η̇ ∂p/∂η (`windfields_mod.f90`, near line 438;
  `verttransform_mod.f90`, near line 450), so it must **never be given
  ARCO's ω**. FLEXPART's "eta" build is a different use of the word: it
  moves particles in FLEXPART's own terrain-following coordinate, labelled
  in metres, not in ECMWF's η.

**FLEXPART's output smoothing is switched off for these runs.** By default
FLEXPART v11 spreads each particle older than three hours over the four
nearest output cells (a uniform kernel), and attributes younger particles to
the single cell they are in. The switch is a compile-time constant,
`lusekerneloutput` in `src/par_mod.f90` (line 41 in v11.1). The reference runs use a FLEXPART
build with it set to `.false.`, so that both models attribute each particle
to one cell, as GLIDE does in validation (§3). One standard case is also run
with the default build, to show how much the smoothing changes FLEXPART's own
footprints.

**The FLEXPART build is fixed and recorded.** The reference runs use
FLEXPART's default build, with its model-level ("eta") vertical coordinate
(`make eta=yes`, the default), on ERA5 model levels prepared by flex_extract.
The pre-registration records the FLEXPART commit, the compiler and its
version, the flags, and every edited constant (`lusekerneloutput` and the
random seeds). The makefile's gfortran flags include `-m64` and
`-mcmodel=large`; macOS rejects the second, so check both on each Linux
machine before the reference runs and record any change.

**FLEXPART's runs are not exactly repeatable.** Its random numbers come
from a pool of six million Gaussian values generated at start-up from a
fixed seed (`idummy = -320`, `FLEXPART.f90`), from which each particle step
draws at a position set by a per-thread seed (`iseed1` and `iseed2`,
`random_mod.f90`). The particle loop hands particles to threads dynamically
(`SCHEDULE(dynamic)`), so with more than one thread two runs with the same
seeds still differ. The repeat-seed runs for the noise floor (§3) therefore
change all three seeds explicitly, one rebuild per seed, and record them;
the five runs then sample both the seed and the thread scheduling.

**Settings that all three models share are set to the same value.** In the
Tier 2 runs of FLEXPART, NAME and GLIDE:
- deep convection is on (in GLIDE, `convection.scheme: emanuel_reduced`,
  after task A02);
- the boundary-layer depth is held between 100 and 4,500 m;
- the main time step of FLEXPART and NAME is 300 s;
- every release has the same number of particles (§4).

The exact values are in [reference-runs.md](reference-runs.md), §7. The
schemes behind these settings still differ, and stay on the list of
expected differences.

**The meander term is the exception,** because FLEXPART's developers
recommend against theirs. GLIDE's is on, NAME's equivalent is on and
FLEXPART's is off. So that the term is still tested, these runs are added.
All are reported, and none is graded:
- GLIDE with the meander term off, same seeds, for the seven standard cases
  and block EUR-Jan at Mace Head. This gives the term's effect, set against
  the particle noise;
- FLEXPART with its mesoscale term on, and NAME with its unresolved
  mesoscale motions off, for the seven standard cases (the `meso` and
  `nomeso` runs of reference-runs.md, §9). These show whether the three
  models agree on the size of the effect;
- the tracer experiments with GLIDE's meander term off as well as on
  (Tier 3). Only this shows whether the term improves agreement with
  measurements.

The term by itself is tested against an exact answer in Tier 0.

The comparison works in the order below. Each level is stricter than the one after
it, because each later level averages over more detail.

1. **The particle clouds themselves,** from snapshots of FLEXPART's particle
   positions at 6, 24, 72 and 120 hours for the standard cases. Plotted
   against time:
   - the movement of the cloud's centre;
   - its horizontal spread;
   - the heights below which 10%, 50% and 90% of the particles lie;
   - the fraction of particles inside the boundary layer;
   - the fraction that have left the model domain;
   - where particles end: for each one, the place, height and age at which
     it left the domain, or its position at 240 hours if it stayed inside
     ([reference-runs.md](reference-runs.md), §8). These are compared as
     distributions along each edge of the domain and with height. They
     matter for the concentration of air arriving from outside, and they
     test the record that a later global version of GLIDE would use for
     every particle (roadmap 4f).

   Each is plotted with a band showing how much the statistic varies from
   particle sampling alone.
2. **Gridded footprints** for the standard cases (§4). The comparison metrics
   are:
   - spatial overlap between the two footprints;
   - correlation of the logarithms of the cell values;
   - the total sensitivity summed over all cells;
   - the sensitivity weighted by distance from the receptor, which measures
     how far upwind the influence extends;
   - a map of the average ratio between the two models over each two-week
     block (§4), which shows any systematic geographic difference.
3. **Concentrations at measurement sites,** after each model's footprints are
   multiplied by the same emissions map.

#### NAME and Met Office meteorology

NAME is the second reference. It runs on the Met Office's global Unified
Model (UM) analyses, which the group holds from 9 March 2010. The case
library (§4) uses dates after 11 July 2017, when the archive's current
series (Mk10PT to Mk12PT) begins. GLIDE is run on those same fields as well
as on ERA5, which gives four comparisons:

| Comparison | What it shows | Graded? |
| --- | --- | --- |
| GLIDE on ERA5 against FLEXPART on ERA5 | The difference between the models. The primary comparison, and the only one that outsiders can reproduce | Yes |
| GLIDE on UM against NAME on UM | The difference between the models, against a second, independent model | Yes |
| NAME on UM against FLEXPART on ERA5 | How much two established models differ, each on its own meteorology, when the settings they share are made the same. This is the ceiling in the tolerance rules (§3) | It sets the tolerance |
| GLIDE on UM against GLIDE on ERA5 | The effect of the meteorology alone | No, reported |

The same steps and metrics are used as for FLEXPART, with two exceptions.
Particle snapshots are compared with NAME only if NAME's particle output can
be written at the same times. NAME's own run-to-run noise comes from five
repeat-seed NAME runs (§4).

**The ceiling is stricter than NAME as the group usually runs it.** Making
convection, the boundary-layer limits and the time step the same in NAME
and FLEXPART brings the two closer, which lowers the ceiling GLIDE is
graded against. This is accepted. One extra NAME run with the group's usual
settings (the `group` run of reference-runs.md, §9) shows how much the
shared settings moved NAME. It is reported and sets no tolerance.

**Expected differences from NAME** are larger than from FLEXPART, because
GLIDE's turbulence scheme follows FLEXPART's, not NAME's. They include:
- NAME's own profiles of turbulent velocity and timescale in the boundary
  layer, and its own treatment of the free troposphere;
- NAME's representation of unresolved mesoscale motions, where GLIDE uses
  its meander term;
- NAME's convection scheme (`New`, a mass-flux scheme; Meneguz and Thomson,
  2014), which is not Emanuel's;
- NAME's boundary-layer depth, taken from the UM (and held within the same
  100 to 4,500 m);
- the top: NAME removes particles at 20 km above the ground;
- the interval between UM fields, which is 3 hours where ERA5's is one
  (read from the Mk10 file headers by the NAME runs). Differences from
  interpolating in time, which case 5 tests, are expected to be larger on
  UM fields than on ERA5;
- the column release, if NAME has to build it from stacked sources (§4).

The registered list (§3) gives each with its predicted direction.

**What GLIDE needs to read UM fields** (task B14; roadmap 3g). The conversion
to GLIDE's format is done in met-bazarr, as for ERA5.
[met_schema.md](met_schema.md) already lists what a UM archive lacks against
the format: geopotential, friction velocity, the sign of the heat flux, and
variable names. Two things go beyond conversion and may need a change to
GLIDE's reader:
- the UM's levels are heights above the terrain, not pressures or ECMWF
  hybrid levels;
- its vertical velocity is in metres per second, not ω.

Two settings in GLIDE follow the interval between meteorological fields,
so that they are right on UM fields as well as on hourly ERA5: the meander
timescale is half the interval (task A03), and the convection scheme is
applied once per interval (task A02). Neither changes an ERA5 run.

Any reader change lands before the physics freeze, and must leave ERA5 runs
bit-for-bit unchanged (shown with the A0 comparison). Only the global model
is used; nesting the 1.5 km UK model inside it stays a later item (roadmap
3c). The Met Office fields are restricted, so this comparison is not part of
the public benchmark.

### Tier 3: tracer experiments with known emissions

These are controlled releases of an inert tracer, at a known place, time and
rate, measured at many downwind sites. All three are covered by ERA5. How to
download the data, the file formats and the scoring are described in
[data/tracer-experiments.md](../data/tracer-experiments.md).

- **ETEX** (Europe, 1994). Two 12-hour releases from north-west France,
  measured at about 168 stations in 3-hour samples. In the ATMES-II
  intercomparison, 35 models of the time reran ETEX-1 on ECMWF analyses, the
  same lineage of meteorology as ERA5. Only four of them, identified by
  number and chosen to span the range, are published in the journal paper
  (Mosca et al., 1998, doi:10.1016/S1352-2310(98)00179-4), plus HYSPLIT's
  values quoted in the DATEM description. The full results are in a JRC
  report that is not online
  ([published-tracer-scores.md](published-tracer-scores.md) §6).
- **CAPTEX** (eastern North America, 1983). Seven short releases, measured at 84
  sites 300–800 km away in 3- and 6-hour samples. The data come from NOAA's
  DATEM archive (Data Archive of Tracer Experiments and Meteorology).
- **ANATEX** (North America, 1987). 66 releases from two sites over three
  months, measured at 75 sites in 24-hour samples, at distances of up to
  several thousand kilometres. Also from DATEM.
- **Radon-222** at Cabauw and Mace Head, for the two European blocks of the
  case library (§4), if the measurements for those weeks can be obtained;
  otherwise radon moves to v1.x. Radon is emitted from soils at a
  roughly known rate and decays with a half-life of 3.8 days. It is a
  continuous check on boundary-layer mixing, although the uncertainty in its
  emission map limits what it can show.
- **ACURATE** (south-eastern US, 1982–83; v1.x, reported only). Krypton-85
  emitted continuously by the Savannah River Plant for 19 months, measured at
  five sites 300–1,000 km away in mostly 12-hour samples. It is the experiment
  closest to GLIDE's use in inversions: a continuous source seen for months at
  a few sites. It is not graded, because Kr-85 has a large global background
  and DATEM's preferred background comes from a global model, so the
  observations are not independent of modelling. It is scored on both of
  DATEM's backgrounds, and the difference is reported as an observation
  uncertainty. Not part of the v1 pre-registration.

CAPTEX and ANATEX are especially useful because the same score has already
been published for four established models on them, computed the same way:
- NAME (Selvaratnam, Thomson and Webster, 2023, doi:10.1175/JAMC-D-23-0021.1);
- HYSPLIT, STILT and FLEXPART (Hegarty et al., 2013,
  doi:10.1175/JAMC-D-13-0125.1).

Every published score, with the meteorology behind it, is collected in
[published-tracer-scores.md](published-tracer-scores.md) and, for code, in
[published-tracer-scores.csv](published-tracer-scores.csv). Most of those runs
used WRF on a 10 km grid with hourly output, which is finer than ERA5, and the
best of them also nudged the boundary-layer winds towards a reanalysis. GLIDE
is not expected to beat them. The aim is that GLIDE's metrics are computed
the same way as theirs, so that its scores can be placed among them. The
closest comparisons are the reanalysis-driven runs: NAME on ERA-Interim and
HYSPLIT and STILT on NARR. Across all published runs, the mean rank over the
eight experiments lies between 2.11 and 2.42, and the meteorology moves a
single model's mean by about as much as the choice of model does.

A newer FLEXPART-family model, EASLEE (Brioude et al., 2026,
doi:10.5194/egusphere-2026-5993), has published scores for ETEX-1 and CAPTEX.
They are reported alongside GLIDE's, but are not used to set any threshold:
EASLEE is not yet an established model, its scoring choices differ from
Hegarty et al.'s (it scores the first 72 hours of ETEX-1, and its own ETEX-1
rank falls from 2.76 to 2.41 over the full four days), and its paper and
repository give different CAPTEX ranks (2.43 and 2.51).

GLIDE can then be ranked among four models rather than against a single
study. Selvaratnam et al. also tuned NAME's representation of unresolved
mesoscale motions: horizontal wind variations too small for the meteorological
model to resolve but larger than boundary-layer turbulence. GLIDE represents
the same process with its *meander* term. Their tuned values will be the
starting estimate (the prior) for GLIDE's meander parameters in the v2
calibration (§7).

**Main metric: the DATEM ranking score.** This is the sum of four terms, each
scaled from 0 (worst) to 1 (best), so a perfect score is 4:

- the squared correlation between measured and modelled concentrations;
- a term based on the fractional bias (the overall over- or under-prediction);
- the figure of merit in space: the overlap between the measured and modelled
  areas where the tracer was detected, as a fraction of their combined area;
- a term based on the Kolmogorov–Smirnov parameter: the largest difference
  between the measured and modelled distributions of concentration values.

For ETEX, the statistics used in ATMES-II are reported as well, computed by
the ATMES-II method rather than DATEM's: a filter that keeps measured zeros
only within 6 hours of the cloud's arrival and departure at each station
(1,423 pairs), correlation on the logarithms of the concentrations, zeros
set to 0.01 ng m⁻³ in logarithmic indices, and the figure of merit in space
from interpolated contours. Before any
GLIDE result is scored, GLIDE's scoring code must reproduce the scores that
DATEM's own software gives for the example HYSPLIT output in the DATEM
archive. This checks the scoring code itself. It has been checked that
DATEM's program, compiled here, reproduces the archive's twelve example
statistics files exactly.

**Scoring the same way as the published studies.** The published scores are
only comparable with GLIDE's if they are computed alike. Both studies use the
same protocol ([published-tracer-scores.md](published-tracer-scores.md) §2),
and GLIDE's primary scores follow it:
- **Each release is scored separately.** CAPTEX gives six experiments,
  releases 1, 2, 3, 4, 5 and 7; the 30-minute release 6 is left out. ANATEX
  gives two, one per release site (Glasgow, tracer PTCH; St Cloud, tracer
  PDCH), using only the first ten releases, 5–16 January 1987. That makes
  eight experiments in all.
- **Every measured–modelled pair is scored separately**, without averaging
  in time or space, with a zero threshold of 0 pg m⁻³, negative measurements
  set to zero, and pairs where both are zero included.
- **The correlation is computed by DATEM's resampling method** (`statmain -b`:
  repeated passes that each drop a random 20% of the pairs), as Hegarty et al.
  did. DATEM's program seeds this from the clock; GLIDE's code uses a fixed
  seed, and the plain correlation is reported as well. The difference is
  about 0.01 in the rank.
- **The modelled concentration is the mean over the lowest 100 m above the
  ground and over each sampling period**, as in all the published forward
  runs.
- **The sample selection** follows the published pair counts as closely as
  the data allow. The papers do not state it exactly, and the DATEM files
  give close but not identical counts. Task B10 fixes the rule from the data
  alone, before any GLIDE run, and the pre-registration records it.

GLIDE is also scored on every release and every sample of each experiment
together, with DATEM's default options. Those scores are reported beside
DATEM's HYSPLIT examples but are not graded, because no other model has
published them.

**How GLIDE is run for these experiments.** Each measured sample gets its own
backward run. Particles are released at the sampler's location, spread evenly
between the ground and 100 m and over the sample's collection period, and run
backward in time, to the start of the earliest release scored with that
sample. That is at most five days for ETEX and CAPTEX, and up to twelve days
for ANATEX, where a sample on 16 January can hold tracer released on
5 January. The 100 m layer matches the layer the published forward
runs averaged over. A second set, released at the sampler's height, is
reported as a sensitivity test, as in Hegarty et al.'s backward STILT runs,
where receptors at 10 m scored about 0.04 lower than at 50 m. The resulting
footprint gives the sample's sensitivity to emissions at each location. The
predicted concentration is that sensitivity at the release site multiplied by
the known release rate. The numbers of samples, and so of backward runs,
are:
- about 3,100 for ETEX;
- 2,281 for CAPTEX;
- about 5,500 per tracer for ANATEX.

Two of ANATEX's tracers are scored, one from each release site, and both were
measured at the same sites and times. One footprint per sample therefore
predicts both. The
published scores for the other models come from forward runs, from the source
to the samplers. Our backward runs should give the same answer. This is
declared in advance as a possible source of difference, and agreement is a
test of GLIDE's backward formulation on real cases. Hegarty et al.'s
backward STILT runs agreed with their forward runs to about 0.1 in the mean
rank, which is the size of difference to expect.

**Re-running the tracer benchmark.** The Tier 3 runs are not a one-off. The
same tracer cases are rerun whenever the physics, its parameters or the
meteorology change: in the v2 calibration (§7), when another meteorology is
plugged in (an ERA5 ensemble member, another reanalysis, a regional model
through met-bazarr, or several sources combined, roadmap 3b), and for the
public benchmark (roadmap 1h). Queue task B12 therefore builds the runs as a
single command. Given a GLIDE configuration and a meteorology store, it runs
every backward release, scores the results with the registered options, and
writes a scorecard. The scorecard sets each score beside the published
values for the same experiment, grouped by the class of meteorology, and
records the physics tag, the configuration's hash and the meteorology's
provenance, so that two scorecards can be compared directly. Instructions for
running it go in `data/tracer-experiments.md`.

Before the pre-registration, the benchmark is only run on OKC80, which is not
one of the graded experiments. GLIDE is not run on the CAPTEX, ANATEX or ETEX
releases or samples until task A11, so that they stay an independent test.
The case library (§4) is in a different year. After A11, a rerun is
labelled exploratory unless it is part of a registered update (§3).

**Which experiments are used for fitting and which for testing (v2
calibration only).** GLIDE's parameters are fitted to ETEX-1 and CAPTEX. The
fitted model is then tested, without further adjustment, on ANATEX and radon.
ETEX-2 is scored and reported but is not one of the test cases. Most models
reproduced it poorly, for reasons that are not well understood, so it would be
a weak test of whether the calibration has improved the model.

### Tier 4: an inversion

The group's UK CH₄ inversion uses data from the DECC tall-tower network. It is
run twice, once with NAME footprints and once with GLIDE footprints, and the
resulting emission maps and national totals are compared. This is the
application section of the paper, not a requirement for release.

---

## 3. Pre-registration protocol

Pre-registration means fixing, in public and with an independent timestamp,
what will be run and how it will be judged, before any results are seen. It
happens once, after the physics freeze and after the scoring code has been
verified (task B10), and before any Tier 1, 2 or 3 run with GLIDE.

### What is fixed

A decision record in [dev/decisions/](../dev/decisions/) fixes the following:

- **The model version:** the physics tag that all runs will use, and its
  commit hash.
- **The scoring code:** the commit hash of the verified scoring code in
  `scripts/validation/`.
- **The meteorology:** the met-bazarr version and commit that prepared every
  input store, and each store's compression settings, read from the stores'
  provenance attributes ([decision 0018](../dev/decisions/0018-met-bazarr.md)).
- **The cases:** the standard cases (§4) with their dates, and the full list
  of releases.
- **The metrics**, exactly as coded. This includes the options in the DATEM
  scoring that can change scores a lot, set to match the published studies
  (Tier 3):
  - the concentration below which a measurement is treated as zero;
  - whether pairs where both measurement and model are zero are counted;
  - whether samples are compared one by one, or averaged over time or space
    first;
  - how the correlation is computed (DATEM's resampling method, with its
    random seed);
  - how samples are assigned to releases and which are scored (B10's rule);
  - the layer the receptor particles are released in (0–100 m).
- **The footprint layer:** the lowest 40 m above the ground, in every model
  (§4).
- **The tolerances,** computed by the rules below, and the published scores
  of other models that GLIDE will be judged against, as the commit of
  [published-tracer-scores.csv](published-tracer-scores.csv).
- **How particles are counted onto the grid.** In normal use, each particle's
  contribution goes entirely into the grid cell that contains it ("delta"
  deposition). An optional alternative spreads it over neighbouring cells to
  reduce noise ("kernel" deposition). All Tier 1–3 runs, model comparisons and
  the v2 calibration use delta deposition. The spreading slightly widens
  plumes, which would be hard to tell apart from the effect of the meander term
  (see [decision 0012](../dev/decisions/0012-kernel-deposition.md)). The
  FLEXPART reference runs likewise use a build with its output kernel switched
  off (Tier 2). Brioude et al. (2026) show how much this choice can matter:
  on ETEX-1, changing EASLEE's output kernel moved the near-source correlation
  from 0.66 to 0.33, through a single station.
- **The expected differences** between GLIDE and FLEXPART, and between GLIDE
  and NAME, in the Tier 2 comparisons (§1 and Tier 2). Each is registered
  with the direction it should have and a rough size, so that "predicted"
  can be checked.
- **The fitting and test sets:** fit on ETEX-1 and CAPTEX; test on ANATEX and
  radon; report ETEX-2.
- **The development history.** Listing earlier comparisons is not enough. The
  record must also say where earlier results shaped the model. It has three
  parts:
  - *Comparisons already made.* GLIDE was compared with FLEXPART and NAME
    before the freeze, and more comparisons will be run on the pre-freeze
    physics while the reference runs are being set up. Each is listed with
    its date, the reference it used and what it showed, and labelled
    exploratory.
  - *Changes made because of results.* Some physics changes were made after
    seeing results. For example, GLIDE's modelled CH₄ enhancements at polluted
    low-inlet sites came out about twice those from NAME and FLEXPART (about
    120 ppb against under 60). The cause was near-surface mixing 3–8 times
    weaker than FLEXPART's. FLEXPART's minimum turbulence timescales were then
    switched on, and a GLIDE-only surface-layer scheme switched off (commit
    2808a76; [turbulence.md §5](turbulence.md#5-the-lagrangian-timescale-floors)).
    Each such change is listed with its commit and the result that prompted
    it. Changes that came from code review against the literature or
    FLEXPART's source, such as adopting FLEXPART v11's Hanna coefficients
    (commit 01610bd), are listed separately, because no result prompted them.
  - *Data that are therefore not independent.* The UK sites and periods used
    in those development comparisons (January 2024 at Mace Head, Ridge Hill
    and Tacolneston), which matters for Tier 4 and is why the case library
    uses another year (§4), and the
    FLEXPART and NAME output already compared. The tracer experiments and the
    radon data have not been used, which is why Tier 3 is the independent
    test.

  Without this section, a reviewer could reasonably ask whether the model or
  the tolerances were adjusted after seeing the agreement.
- **The rules for running and reporting** (below), so that they are part of
  what is registered.

### How tolerances are set

The tolerances are not chosen by judgement just before registration. By then,
everyone involved will have seen GLIDE's earlier comparisons with FLEXPART,
and numbers chosen then could be shaped by them, even unintentionally.
Instead:

- **The rules are fixed here, now,** before any run on the frozen physics.
- **The numbers are computed later by a script** (task A8a), following these
  rules, from **reference data only**: FLEXPART's output, NAME's output,
  published scores, the ERA5 ensemble, and analytic calculations. No GLIDE
  output of any kind is used.
- **The human checks the calculation, not the numbers.** If a rule turns out
  to give a number that makes no sense, the rule is changed, the reason is
  recorded, and the change is part of what is registered.

**Three outcomes, not pass or fail.** Each comparison is graded:

| Outcome | Meaning |
| --- | --- |
| **Indistinguishable** | The difference from the reference is within the reference's own noise. |
| **Consistent** | Larger than that, but within the spread among established models or within the meteorological uncertainty. |
| **Outside** | Beyond that spread. |

v1 requires "consistent" for every graded metric. "Indistinguishable" is
reported wherever it holds.

**Many comparisons mean some chance failures.** Tier 2 has thousands of
footprints and several metrics. With a 95% noise band, about 5% would fall
outside it even if GLIDE matched FLEXPART exactly. So the criteria apply to
distributions, not to single cases: a metric is graded by the fraction of
cases that meet it, and it is graded separately for every receptor and every
block (§4), so that a failure confined to one site or season cannot be hidden
in the total.

**The rules, tier by tier.** The constants in **bold** were confirmed by the
human before this plan was merged. They are fixed at the pre-registration.

- **Tier 0.** The existing test tolerances ([VALIDATION.md](VALIDATION.md))
  stand. For the new tests:
  - *Reciprocity:* the test makes the same sensitivity map twice, once
    with a backward run and once with forward runs, and checks that the two
    maps differ by no more than their particle noise. It has four steps.
    1. *Choose the cells to test.* A third run, backward with its own random
       seed, is used only for this. A cell is tested if at least **50**
       different particles pass through it in that run. Cells with fewer
       are left out, because the noise of a value built from a handful of
       particles cannot be estimated. The cells are chosen from a third run
       so that the choice cannot depend on the two maps being compared.
    2. *Estimate the noise in each tested cell.* Each map is recomputed many
       times from random resamples of its own particles (a bootstrap). This
       gives, for each cell, the range that 95% of differences between the
       two maps should fall in if only particle noise separates them.
    3. *Count the cells that agree.* The test passes if the difference is
       inside that range in at least **90%** of the tested cells. A correct
       model scores 95% on average, not 100%, because the range covers 95%
       of chance differences. Requiring 95% would fail a correct model about
       half the time; 90% leaves room for chance.
    4. *Check the total.* The sum over the tested cells must also agree
       within its own 95% noise range. A small error of the same sign in
       every cell would pass step 3 and fail here.

    *How the implementation differs (A6; provisional, to be agreed before
    release validation, not yet a confirmed constant).* The tests
    (`tests/test_reciprocity.py`, `tests/test_reciprocity_moving_h.py`) also
    require at least 50 different *forward* particles to reach the receptor
    from a cell, counted in a separate forward selection run with its own
    seeds, because the forward map's noise cannot be estimated from a handful
    of particles either. The verdict is set by the cells that pass both
    rules (the jointly selected cells). Because the forward rule makes the
    tested domain depend on transport, the moving-$h$ test records, per
    source row, the backward-selected cells, the jointly selected cells and
    the fraction of backward sensitivity the forward rule excludes, and it
    adds a minimum coverage: fewer than 20 jointly selected cells is
    "insufficient coverage" (no verdict, which fails both a production case
    and a planted-fault check); a pass also needs the excluded cells to carry
    at most 10% of the backward sensitivity of the backward-selected set.
    The reasoning is in [VALIDATION.md](VALIDATION.md) §3.

    A companion test removes the sign change that the backward run needs,
    and must fail (task A6). That shows the test can detect a real error.
  - *Convergence:* the *rate* is the power with which the error changes as
    a setting is refined. If the error is proportional to the time step,
    halving the step halves the error and the rate is 1. It is measured as
    the slope of the error against the setting on logarithmic axes. Two
    rules apply, because theory predicts a rate for only two of the four
    settings.
    - *Number of particles and time step:* the measured rate is within
      **25%** of the predicted rate, fitted over the range where the error
      is above the particle noise. For the number of particles the
      predicted rate is −1/2 (four times the particles halves the error),
      so the measured rate must lie between −0.375 and −0.625. For the time
      step the predicted rate is the order of GLIDE's stepping scheme,
      stated from the code before the study is run (task A5); if it is 1,
      the measured rate must lie between 0.75 and 1.25.
    - *Sub-step accuracy target and number of vertical levels:* no rate is
      graded. The sub-step target is a threshold, not a scheme with a known
      order, and the rate for vertical levels depends on how sharp the
      meteorological profiles are. Instead, the error must fall as the
      setting is refined, and the v1 default must sit where refining it
      further changes the result by less than the particle noise.
- **Tier 1.** The routines are deterministic, so the tolerances can be tight.
  - Where GLIDE and FLEXPART use the same formula: agreement to within
    single-precision rounding, a relative difference of at most **10⁻⁵**.
    Single precision carries about seven significant digits, and a formula
    with several operations loses one or two of them. A relative difference
    means nothing where the value itself is close to zero, such as a
    turbulent velocity at the top of the boundary layer. So a point also
    passes if the absolute difference is at most 10⁻⁵ times the largest
    magnitude of that quantity in the profile being compared.
  - Where a declared design difference applies and its effect can be
    calculated: GLIDE must match FLEXPART's output with that calculated
    difference applied, to the same rounding level.
  - Where the effect cannot be calculated exactly (mainly GLIDE's reduced
    convection scheme, whose departures from the full scheme are listed in
    [convection.md §7](convection.md)): the difference must be smaller than
    the spread of FLEXPART's own output when it is run on the members of the
    ERA5 ensemble (the EDA) for the same column. In plain terms, GLIDE may
    differ from FLEXPART by no more than FLEXPART differs from itself under
    realistic uncertainty in the meteorology. The EDA is coarser than the main
    ERA5 product and is known to underestimate the true uncertainty, so this
    tolerance errs on the strict side. For convection, the compared
    quantities are the fraction of boundary-layer air moved above 5 km, the
    level of maximum outflow and the column-sum conservation (rounding
    level).
- **Tier 2.** Two levels, both computed from reference data. In what follows
  a *difference* is one of the footprint metrics (Tier 2, step 2) computed
  between two models' footprints for the same release.
  - *Noise floor* (for "indistinguishable"): the 95% band of each difference
    between pairs of repeat-seed runs of the same reference model, FLEXPART
    or NAME (ten pairs from five runs, for every release in the repeat-seed
    set, §4). GLIDE is run with the same number of particles per release as
    the reference, so that its sampling noise is the same size. The noise,
    expressed against particle count and footprint size, is applied to the
    full set: the point sets' noise to point releases, the column set's to
    column releases.
  - *Ceiling* (for "consistent"): the differences between NAME on Met Office
    meteorology and FLEXPART on ERA5, for the same releases. This is the
    disagreement between two established models with their shared settings
    made the same (Tier 2), each on its own meteorology. What remains is
    the difference between the models and between their meteorology.
  - *Footprints, GLIDE against FLEXPART (both on ERA5):* for each metric,
    receptor and block, the median and the **90th** percentile of the
    GLIDE–FLEXPART differences are no larger than the median and the 90th
    percentile of the NAME–FLEXPART differences.
  - *Footprints, GLIDE against NAME (both on Met Office meteorology):* the
    same rule, with the GLIDE–NAME differences in place of GLIDE–FLEXPART.
  - *Concentrations at sites:* at each receptor, the root-mean-square
    difference between GLIDE and its reference on the same meteorology is no
    larger than the root-mean-square difference between NAME and FLEXPART.
  - *The effect of the meteorology* (GLIDE on Met Office fields against GLIDE
    on ERA5) is reported with the same metrics, but not graded.
  - *Particle statistics* are diagnostic, graded only against the noise
    floor. They show where differences arise, rather than deciding the
    outcome.
  - *Declared expected differences* (§1, Tier 2) may fall outside the noise
    floor, but must stay within the ceiling, and should have the registered
    direction.
  - *Empty maps and zeros.* The log correlation uses only cells where both
    footprints are non-zero. A release with fewer than **10** such cells has
    no log correlation, and the spatial overlap is undefined when both maps
    are empty (it is 0 when only one is). A release with an undefined metric
    is left out of that metric's distribution, for the noise floor and the
    ceiling as for GLIDE, and the number left out is reported for every
    comparison.
  - *The rule is tried before it is registered* (task A8a), on comparisons
    built from reference data alone, with the ceiling and grading exactly as
    above: one FLEXPART repeat-seed run against another, which should be
    graded "indistinguishable"; and FLEXPART's footprints against copies of
    themselves shifted by 1, 2 and 4 cells and scaled by 1.1, 1.25 and 2. For
    each metric, A8a reports the smallest shift and the smallest scaling that
    are graded "outside". If a doubled footprint is still "consistent", the
    ceiling is too loose for that metric, and the human decides, before
    registering, whether the rule changes; the reason is recorded. The
    smallest detectable change is also reported in the paper, as what Tier 2
    can and cannot see.
- **Tier 3.**
  - *CAPTEX and ANATEX:* "consistent" means GLIDE's mean DATEM rank over the
    eight experiments (§2, Tier 3) is at least the lowest mean published
    for NAME, HYSPLIT, STILT or FLEXPART on any meteorology: **2.11**
    (FLEXPART on WRF, Hegarty et al., 2013). The criterion uses the mean
    because single releases vary a lot between models and meteorologies (for
    CAPTEX-2, published ranks run from 2.47 to 3.47). The scores are computed
    with the published protocol, and the lowest published mean is about the
    same whether or not WRF-driven runs are counted (2.12 for reanalysis-driven
    runs alone). Each experiment's rank is also shown against the published
    range for reanalysis-driven and for WRF-driven runs, but these are not
    graded.
  - *Reported beside the graded mean, from the same predictions:* the mean
    rank over the six CAPTEX experiments and over the two ANATEX experiments
    separately (six of the eight terms are CAPTEX), the four terms of every
    score, and the signed correlation, since the rank uses R², which does not
    show a negative correlation. Not graded.
  - *ETEX-1:* "consistent" means GLIDE's DATEM rank on DATEM's copy of
    ETEX-1, scored with DATEM's default options over all 3,105 pairs, is at
    least **1.96**: HYSPLIT's rank on the 1994 ECMWF analyses, the
    meteorology used in ATMES-II (DATEM description, Appendix C and §5.3).
    This is the one ETEX-1 comparison that can be computed exactly as
    published, since DATEM's program reproduces the archive's files. It is a
    single model rather than a range, so it is a weaker test than CAPTEX and
    ANATEX, and the 1994 analyses were much coarser than ERA5. HYSPLIT's
    later archive run (2.34, meteorology not documented) and EASLEE (2.41
    over four days) are reported beside it but set no threshold.
  - *ETEX-1, ATMES-II statistics:* reported, not graded. The four models in
    Mosca et al. (1998) were chosen to span the exercise, from 6th to 35th of
    35, so "within their range" would be met by the worst model and tests
    nothing. GLIDE's ATMES-II statistics are shown beside those four and
    HYSPLIT, with the logarithmic indices (MG, VG, PCC) and FA5 first, as
    Mosca et al. recommend. If the full results (JRC report EUR 17756) are
    obtained before the pre-registration, the registration may add a rule
    from them.
  - The score itself is what is graded. Each score is reported with its
    particle-noise interval, from bootstrap resamples, and with the published
    scores alongside. EASLEE's
    published scores are shown too, with their scoring choices, but play no
    part in the grading.
  - ETEX-2 is reported without a grade, and so is ACURATE (v1.x).
- **Radon and Tier 4: reported, not graded.** The uncertainty in the radon
  emission map is too large to support a threshold, so radon results are
  compared descriptively with published radon evaluations. Tier 4 differences
  are expressed relative to the posterior uncertainty (for example, whether
  national totals agree within one standard deviation), and Tier 4 is not a
  release condition.

### The steps

1. **Compute the tolerances.** Agent task A8a applies the rules above to the
   reference data, in a session that is not allowed to open any GLIDE output.
   The human checks that the rules were applied correctly and merges it.
2. **Draft and review.** Agent task A8b drafts the record from this plan, with
   A8a's tolerances unchanged and the development history. The human checks
   it and merges it.
3. **Register.** The human submits the merged record on
   [OSF Registries](https://osf.io/registries), using the open-ended
   registration template. The submission includes the record itself, the two
   commit hashes, and the release lists. OSF timestamps the registration,
   makes it unchangeable and gives it a DOI. It can be embargoed (kept private
   for up to four years) if the tolerances should not be public before the
   paper.
4. **Record.** The human adds the registration's URL, DOI and date to the
   record's "Registration" line, and to "Current state" in
   `dev/agent/PROGRESS.md`.
5. **Run.** Only then do the Tier 1–3 tasks (A9, A10, A11) start. Each one
   stops if the Registration line is empty.

Git history alone is not enough evidence. Commit dates are set by whoever makes
the commit, and history can be rewritten. The decision record stays in the
repository because the agents read their settings from it. The OSF
registration is the evidence of when those settings were fixed, and the paper
cites its DOI.

### Rules for running and reporting

GPU runs are cheap and the agents have a large allocation. That makes it easy
to try many variants and report only the ones that work, and hard for anyone
to see that it happened. Vaccaro (2026, arXiv:2606.11217) makes this argument
for experiments with AI agents. These rules are registered with the record.

1. **Every run is logged and reported.** Each Tier 1–3 task keeps a run log in
   `docs/validation/runs/<tier>.csv`. Each row gives the date, the
   configuration file and its hash, the physics tag, the output location, the
   outcome, and the agent model that launched it. A run may be repeated only
   for a documented failure: a crash, corrupt or missing input data, or a
   configuration that differs from the registered one. The reason goes in
   the log. Both the failed run and the repeat stay in the log, and the
   report includes every run.
2. **What happens when a test fails** is decided now, not after the failure:
   - If the cause is a bug in GLIDE, the bug is fixed under a new physics tag,
     the fix gets a decision record, and the change is filed as an OSF update.
     **Every** tier that the fix could affect is then rerun, not only the
     case that failed. The report gives the results before and after the fix.
   - If the cause is a bug in the scoring code, the same applies, with the
     scoring-code commit in place of the physics tag.
   - If no bug is found, the failure is reported as a finding. Nothing is
     changed to make the test pass.
3. **Pass or fail is computed, not judged.** The registered scripts compute
   every metric and compare it with its tolerance. The agent running the task
   does not decide whether a result passes. It may add interpretation, which
   is labelled as such and kept separate from the computed results.
4. **The agent is recorded.** Each validation task's progress file gives the
   exact model identifier of every agent session that worked on it, and the
   run log gives the model for each run. The agents write and run the
   validation code, so they are part of the measurement process and are
   reported like any other instrument.

### After registration

Any change is recorded in a new decision record that gives the reason, and is
filed as an update to the OSF registration, linked to the original. Results are
reported against the registered numbers whether or not they pass. Tolerances
are never loosened to make a test pass; a failed tolerance is reported as a
finding.

---

## 4. The case library

The case library is the set of receptors, periods and release times used for
every comparison between models (Tiers 0–2) and in every figure. It is chosen
once. Readers then get to know a few situations well and can follow each one
up the ladder.

It sits in **2019**, for four reasons:

- NAME can be run for it. The group's Met Office analyses start on 9 March
  2010, and the current series (Mk10PT to Mk12PT) starts on 11 July 2017.
- The receptors are working measurement sites, so modelled concentrations can
  be set beside observations.
- It avoids January 2024, the period of the development comparisons (§3,
  "The development history").
- It is separate from the tracer experiments (1980–1994), so no case-library
  run comes near the Tier 3 data.

Both fortnights lie within the Mk10 version of the Met Office series, so
every block uses one version of the fields.

The exact settings of the FLEXPART and NAME runs (coordinates, heights,
grids, times, model options and the files to deliver) are in
[reference-runs.md](reference-runs.md). That file is what the people running
those models work from; this section gives the design and the reasons.

### Domains and output grid

Two domains, both on ERA5's 0.25° grid points. Each is used for the
meteorology and as the edge at which particles are removed, in all three
models.

| Domain | Grid points | Size | Receptors |
| --- | --- | --- | --- |
| **EUR** | 30° W – 40° E, 32 – 72° N | 281 × 161 | Mace Head, Jungfraujoch, Cabauw, Tacolneston. Also the ETEX release site and stations (Tier 3) |
| **NAM** | 120 – 55° W, 22 – 58° N | 261 × 145 | Park Falls, Lamont. Also the CAPTEX, ANATEX, ACURATE and OKC80 releases and stations (Tier 3) |

- **Output cells are centred on the ERA5 grid points, leaving out the
  outermost ring.** The output grid therefore stops 0.125° inside the
  domain:
  - EUR: 279 × 159 cells, edges 29.875° W – 39.875° E and
    32.125 – 71.875° N;
  - NAM: 259 × 143 cells, edges 119.875 – 55.125° W and
    22.125 – 57.875° N.

  FLEXPART refuses an output grid that reaches beyond its meteorology
  (`readoptions_mod.f90`, near line 1575), and a cell centred on an edge
  point would be half outside the domain. GLIDE's `output_grid`, FLEXPART's
  `OUTGRID` and NAME's output grid are all set from these edges, so no
  footprint is regridded.
- **The footprint is the sensitivity to emissions into the lowest 40 m above
  the ground**, in all three models. This is NAME's usual surface layer, the
  bottom bin of GLIDE's shipped configurations and the lowest FLEXPART output
  layer in the earlier comparisons.
- **Particles are removed at the domain edge in all three models.** FLEXPART
  and GLIDE get meteorology only for the domain. NAME reads global fields, so
  its computational domain is set to the same edges. The fraction of
  particles that leaves is reported (Tier 2). A Mace Head footprint in
  westerlies leaves EUR in about two days.
- **Each particle is followed for 10 days (240 hours) from its own release
  time,** in all three models, and then stopped. FLEXPART and NAME check
  the age once per 300 s step, so a particle can run up to 300 s over.
- **Particle numbers are the same in all three models:** 21,600 for each
  point release and 100,800 for each column release (6 and 28 per second;
  NAME takes a rate, and whole rates give it the same total). GLIDE uses
  the number the reference actually released.
- **Shared settings:** deep convection on, and the boundary-layer depth held
  between 100 and 4,500 m, in all three models (Tier 2).
- **GLIDE on Met Office meteorology** uses the fields at their own resolution
  (0.140625° in longitude by 0.09375° in latitude, about 10 km; 59 levels;
  every 3 hours) over the same domain, and writes footprints on the same
  0.25° grid.
- **OKC80** (8–11 July 1980, Tier 3) uses a subdomain of NAM on the same grid
  points.

### Blocks and receptors

Four blocks of two weeks: a winter and a summer fortnight in each domain.
Every receptor is released from every hour of both of its domain's blocks.
Each release lasts one hour and starts on the hour. All times are UTC.

| Block | Hourly releases | Meteorology window (10 days more, before the first release) |
| --- | --- | --- |
| EUR-Jan | 1 Jan 2019 00:00 – 14 Jan 23:00 | 22 Dec 2018 00:00 – 15 Jan 2019 00:00 |
| EUR-Jul | 1 Jul 2019 00:00 – 14 Jul 23:00 | 21 Jun 2019 00:00 – 15 Jul 00:00 |
| NAM-Jan | as EUR-Jan | as EUR-Jan |
| NAM-Jul | as EUR-Jul | as EUR-Jul |

Heights are above the model's own ground, and are the same number in every
model. The positions and heights are definitions for these runs; they need
not match the real inlets.

| Receptor | Location | Release height | Domain | Why it is there |
| --- | --- | --- | --- | --- |
| Mace Head (MHD) | 53.3267° N, 9.9046° W | 10 m | EUR | Coastal site; in the UK inversion |
| Jungfraujoch (JFJ) | 46.5475° N, 7.9851° E | 1,000 m | EUR | Mountain site, in the free troposphere above smoothed terrain. Not given above sea level: ERA5 and the Met Office model smooth the Alps by different amounts |
| Cabauw (CBW), low | 51.9703° N, 4.9264° E | 20 m | EUR | Low inlet over flat land |
| Cabauw (CBW), high | same | 200 m | EUR | The same tower's top inlet, for the contrast with 20 m |
| Tacolneston (TAC) | 52.5176° N, 1.1387° E | 185 m | EUR | Tall tower in the UK inversion |
| Park Falls (LEF) | 45.9451° N, 90.2732° W | 30 m | NAM | Continental tall-tower site |
| Lamont (SGP) | 36.6040° N, 97.4860° W | column, from the surface to 100 hPa, uniform in pressure | NAM | Column-measuring (TCCON) site |

That is 336 releases per receptor in each block, and 4,704 footprints in
all: 3,360 in EUR and 1,344 in NAM.

### The seven standard cases

The standard cases are single releases picked out of the blocks. Each tests
one situation. They are the cases used for the particle snapshots at 6, 24,
72 and 120 hours (Tier 2, step 1), for the Tier 1 columns and for the
single-case figures. Each is also run as its own single-release run, because
FLEXPART's particle files do not record which release a particle came from.

| # | Case | What it tests | Receptor | Block | Release |
| --- | --- | --- | --- | --- | --- |
| 1 | Coastal | The land–sea transition, and features smaller than a grid cell | MHD | EUR-Jan | 8 Jan 2019 12:00 |
| 2 | Mountain | The terrain-following vertical coordinate, and transport from the free troposphere over steep, smoothed terrain | JFJ | EUR-Jul | 8 Jul 2019 12:00 |
| 3 | Stable night, low inlet | Weak night-time mixing near the ground, the minimum turbulence timescales, and boundary layers shallower than the 100 m minimum that all three models apply | CBW, 20 m | EUR-Jan | 7 Jan 2019 02:00 (chosen by rule) |
| 4 | Convective afternoon | Daytime convective turbulence, boundary-layer depth, and deep convection | LEF | NAM-Jul | 13 Jul 2019 20:00 (about 14:00 local solar time; day chosen by rule) |
| 5 | Frontal passage | Transport by the resolved winds, and interpolation in time between meteorological fields | TAC | EUR-Jan | 13 Jan 2019 15:00 (chosen by rule) |
| 6 | Continental winter | Long-range transport over snow-covered land, and a stable continental boundary layer | LEF | NAM-Jan | 8 Jan 2019 18:00 |
| 7 | Satellite column | Releasing particles through a whole column, as for a satellite retrieval, and how runs are ended | SGP | NAM-Jul | 8 Jul 2019 19:00 (about 12:30 local solar time, near a typical overpass) |

**Times chosen by rule.** These rules use ERA5 fields only, never model
output. They are applied before the pre-registration, and the resulting
times are written into the record.
- *Case 3, the stable night:* of the fourteen nights in EUR-Jan, the one with
  the lowest mean ERA5 boundary-layer height between 00:00 and 05:00 at the
  grid point nearest Cabauw. Ties go to the earlier night.
- *Case 4, the convective afternoon:* of the fourteen days in NAM-Jul, the
  one with the highest mean ERA5 boundary-layer height between 18:00 and
  22:00 at the grid point nearest Park Falls. Ties go to the earlier day.
- *Case 5, the frontal passage:* the hour in EUR-Jan at the end of the
  largest 3-hour fall in ERA5's 850 hPa temperature at the grid point nearest
  Tacolneston. The size of the fall is recorded.

**The chosen times** (17 Nov 2026, `scripts/select_case_times.py`, ERA5 from
the ARCO pressure-level and surface store). The hours are hourly ERA5 values,
both ends included: 00:00–05:00 is six values and 18:00–22:00 is five. For
case 5, the hour is the release hour *t* in EUR-Jan (1 Jan 00:00 to 14 Jan
23:00) that maximises $T_{850}(t - 3\ \mathrm{h}) - T_{850}(t)$, so the fall
may start before the block.

| Case | Grid point | Chosen | Value | Runner-up |
| --- | --- | --- | --- | --- |
| 3 | 52.0° N, 5.0° E | night of 7 Jan 2019 | mean boundary-layer height 82 m | 4 Jan, 184 m |
| 4 | 46.0° N, 90.25° W | 13 Jul 2019 | mean boundary-layer height 1,602 m | 3 Jul, 1,509 m |
| 5 | 52.5° N, 1.25° E | 13 Jan 2019 15:00 | fall of 5.31 K (278.18 to 272.86 K) | 13 Jan 14:00, 5.11 K (the same front); next front 7 Jan 19:00, 4.50 K |

**The column release (case 7 and all Lamont releases).**
- *FLEXPART:* the release is an ordinary `RELEASES` entry with `ZKIND = 3`
  (pressure). FLEXPART draws each particle's starting height uniformly
  between the two pressure limits (`initialise_mod.f90`, near line 268), so
  the release is weighted by air mass, as a column-average mole fraction
  needs.
  - `Z1` is ERA5's surface pressure at the receptor at the release time. If
    `Z1` is above the actual surface pressure, FLEXPART puts the extra
    particles in its lowest level.
  - `Z2` is 100 hPa (about 16 km). The column stops there so that all three
    models can release it in the same way. The air above holds about a
    tenth of the column and adds almost nothing to a 10-day surface
    footprint.
  - In backward mode, `IOUTPUTFOREACHRELEASE` must be 1.
  - FLEXPART's `SATELLITES` option is not used. It samples modelled
    concentrations at retrieval layers in forward runs; it does not make
    column footprints.
- *GLIDE:* the column release (task B5) uses the same uniform-in-pressure
  weighting. GLIDE's shipped configurations stop at 15 km, below the top
  of the release. B5 raises the model top to at least 20 km for the column
  runs, the height below which no reference run removes particles.
- *NAME:* the same release if NAME can draw starting heights evenly in
  pressure; otherwise 28 stacked sources of equal air mass
  ([reference-runs.md](reference-runs.md), §5). The method used is
  recorded.
- *Averaging kernels:* a version with one release per retrieval layer,
  weighted afterwards, is added only if B5 needs it.

**Repeat-seed runs** for the noise floors (§3), five times each in FLEXPART
and in NAME, over the first five days of a block (120 releases per receptor):
- EUR-Jan, 1–5 January, at MHD, JFJ and CBW 20 m: winter, point releases;
- NAM-Jul, 1–5 July, at LEF: summer, a point release in the other domain;
- NAM-Jul, 1–5 July, at SGP: the column release.

The July sets were added on 23 Nov 2026, after the validation review of
21 Nov, so that the noise floor applied to summer, North American and column
releases is not extrapolated from European winter point releases. GLIDE is
run five times on the same releases with different seeds, to check that its
noise matches the references' at the same particle count; this is reported,
not graded. NAME cannot be given a numbered seed, so its five runs use its
`Random` setting and cannot be repeated; their output is kept
([reference-runs.md](reference-runs.md), §9).

### Meteorology windows and sizes

All ERA5 windows use all 137 levels, so that GLIDE and FLEXPART see the same
column. A lower model top, to make the files smaller, is an option for the
public benchmark (roadmap 1h) and is decided there.

| Domain | Window (UTC) | Days | Used for |
| --- | --- | --- | --- |
| EUR | 22 Dec 2018 00:00 – 15 Jan 2019 00:00 | 24 | Block EUR-Jan |
| EUR | 21 Jun 2019 00:00 – 15 Jul 00:00 | 24 | Block EUR-Jul |
| NAM | 22 Dec 2018 00:00 – 15 Jan 2019 00:00 | 24 | Block NAM-Jan |
| NAM | 21 Jun 2019 00:00 – 15 Jul 00:00 | 24 | Block NAM-Jul |
| EUR | 23 Oct 1994 00:00 – 28 Oct 00:00 | 5 | ETEX-1 (release 23 Oct 16:00, sampling to 27 Oct 09:00) |
| EUR | 14 Nov 1994 00:00 – 19 Nov 00:00 | 5 | ETEX-2 (release 14 Nov 15:00, sampling to 18 Nov 09:00) |
| NAM | 18 Sep 1983 00:00 – 22 Sep 00:00 | 4 | CAPTEX-1 |
| NAM | 25 Sep 1983 00:00 – 29 Sep 00:00 | 4 | CAPTEX-2 |
| NAM | 2 Oct 1983 00:00 – 6 Oct 00:00 | 4 | CAPTEX-3 |
| NAM | 14 Oct 1983 00:00 – 17 Oct 00:00 | 3 | CAPTEX-4 |
| NAM | 26 Oct 1983 00:00 – 1 Nov 00:00 | 6 | CAPTEX-5 to 7 |
| NAM | 5 Jan 1987 00:00 – 18 Jan 00:00 | 13 | ANATEX's scored samples (5–16 January) |
| NAM subdomain | 8 Jul 1980 00:00 – 12 Jul 00:00 | 4 | OKC80 (task B12) |

The tracer windows start on the day of the first release: a backward run
from a sample only needs to reach the release.

**Sizes**, raw float32, for six 3-D fields every hour on 137 levels (EUR
about 3.6 GB a day, NAM about 3.0 GB a day):

| | Case library | Tracer experiments |
| --- | --- | --- |
| EUR | 48 days, about 173 GB | 10 days, about 36 GB |
| NAM | 48 days, about 144 GB | 34 days, about 102 GB |

- FLEXPART's GRIB copy of the ERA5 windows is about the same again. It is
  needed for the case-library windows only, unless FLEXPART is also run on
  the tracer experiments.
- The Met Office fields are finer in the horizontal, coarser in time and
  have fewer levels. Their size is estimated in task B14 before conversion.
- The public benchmark (roadmap 1h) uses a subset: one week of one block.


---

## 5. The figure set

Three rules apply to every figure:
- the reference is shown with GLIDE;
- every comparison shows the difference as a log ratio (the logarithm of
  GLIDE's value divided by the reference value);
- every comparison shows the particle-sampling noise, as a band estimated by
  repeating the calculation on random subsets of the particles.

The standard cases (§4) are used throughout.

**Tier 0**
- **Taylor dispersion.** Particle spread (variance σ²) against time, with
  Taylor's (1921) analytic curve. The spread grows as t² at short times and as
  t at long times, and both limits are shown.
- **Well-mixed test.** Particles that start evenly mixed in the vertical should
  stay evenly mixed, even where turbulence varies with height. Vertical
  profiles are shown at several times against a uniform line, one panel per
  stability regime. A companion panel switches off the drift correction that
  makes this work, and shows particles wrongly piling up in the weakly
  turbulent layers.
- **Analytic plume.** GLIDE's 2-D footprint and the exact solution for a plume
  in uniform wind and turbulence, side by side, with their log ratio. A further
  panel shows the crosswind-integrated profile against distance.
- **Diffusion limit.** Particle density at three times against a numerical
  solution of the diffusion equation with the same height-varying
  diffusivity.
- **Reciprocity.** The forward-run concentration beside the backward
  footprint, and a scatter plot of one against the other around the 1:1 line.
- **Convergence.** Error against time step, sub-step accuracy target and
  particle count, on log axes, with the slope theory predicts.
- **Terrain.** A particle trajectory crossing a hill, with the terrain shaded,
  showing that the height above ground stays constant.

**Tier 1**
- Turbulence profiles for the three stability regimes, GLIDE and FLEXPART
  overlaid, with the percentage difference underneath.
- Heat maps of the convection redistribution matrix from both codes, with each
  column's sum plotted as a line to show mass conservation.

**Tier 2**
- Snapshots of the particle cloud at 6, 24, 72 and 120 hours, as a map and a
  vertical cross-section, GLIDE beside FLEXPART.
- The cloud statistics from §2 against time, with one line per model and a
  noise band in each panel.
- For each case, three panels: GLIDE's footprint, FLEXPART's footprint and the
  log ratio. Both footprints use the same logarithmic colour scale, in
  physical units.
- A map of the log ratio averaged over each two-week block, to show
  systematic differences.
- The same footprint figures for GLIDE on Met Office meteorology beside
  NAME, and for GLIDE on the two meteorologies.
- Statistics over thousands of footprints:
  - a scatter plot of total sensitivity;
  - distributions of each comparison metric;
  - box plots by site.
- Concentration time series at sites from GLIDE (on both meteorologies),
  FLEXPART and NAME, with the measurements where the site has them, scatter
  plots and average daily cycles.

**Tier 3**
- **ETEX:**
  - maps of modelled concentration at each sampling time, with the station
    measurements as coloured points on the same scale;
  - a map of tracer arrival times;
  - time series at individual stations;
  - GLIDE's figure of merit in space as a bar beside the published values for
    FLEXPART and NAME.
- **CAPTEX and ANATEX:**
  - maps of measured and modelled concentration for each release;
  - scatter plots of measured against modelled values for each sample;
  - the DATEM ranking score and its four terms as bars, beside the published
    values for NAME, HYSPLIT, STILT and FLEXPART, with EASLEE's shown
    separately.
- **Radon:** time series and average daily cycles at each site.

**Tier 4**
- Maps of the inferred emissions from the GLIDE-based and NAME-based
  inversions.
- National totals with uncertainty bars.
- The fit of each inversion's modelled concentrations to the observations.

**Calibration (v2)**
- Bar charts ranking parameters by how much they affect the results.
- For each parameter, the starting distribution (prior) against the fitted
  distribution (posterior).
- Maps of how much footprints vary across the range of fitted parameters.
- A check that the calibrated model predicts the held-out test experiments.

---

## 6. Figure infrastructure and design rules

The infrastructure below is implemented in `scripts/validation/figures/`
([VALIDATION.md §10](VALIDATION.md#10-validation-figures-and-the-gallery)).

- Figures are produced by **scripts, not notebooks**, under
  `scripts/validation/`, directly from the run outputs. Scripts can be rerun
  automatically, so every figure is regenerated whenever the physics tag
  changes.
- All figures are collected on a **gallery page** in `docs/validation/`,
  organised by physics tag, so a reader can compare the same figure across
  versions.
- Each validation task in the agent work queue lists the figures it must
  produce as part of being complete, so the gallery fills up as the work
  proceeds.
- An **interactive viewer** for browsing the cases (choose a site and time,
  see GLIDE beside the reference) is built from the existing footprint-explorer
  notebook. It is exported as a standalone web page for the paper's
  supplementary material.
- **Design rules:**
  - the same layouts, colour scales and units in every tier;
  - footprints on logarithmic colour scales, in the physical units used by
    STILT (concentration per unit surface flux);
  - difference panels always show the log ratio;
  - particle-noise bands wherever particles are involved;
  - every figure title gives the physics tag and a short identifier of the
    exact run configuration (a hash of the configuration file).

  Follow the project's visualisation guidance so that the figures read as one
  consistent set.

---

## 7. Parameter calibration (v2)

This is not part of v1. v1 uses published default values matching FLEXPART
v11, apart from the declared design differences (§1), so that the community's
first comparisons are like for like. The plan is
recorded here because Tier 3 is designed around it.

1. **Separate numerical settings from physical parameters.**
   - Numerical settings are fixed in Tier 0 by refining them until the answer
     stops changing, never by fitting to data. They are the time step,
     sub-step accuracy target, particle count, vertical levels and kernel
     width.
   - Physical parameters have published starting values with uncertainties,
     and these are what is calibrated. They are:
     - the Hanna coefficients;
     - the minimum turbulence timescales;
     - the timescale and strength of the meander term;
     - the constants in the scheme for turbulence above the boundary layer,
       which depends on the gradient Richardson number;
     - the depth of a thin layer next to the ground in which turbulence
       statistics are held constant;
     - the convection scheme's constants.
2. **Screen the parameters.** GLIDE can run many copies of a release, each
   with different parameter values, in a single GPU run (roadmap 2a). This is
   used for a standard sensitivity analysis (the Morris or Sobol method) over
   the physical parameters. The outputs are the footprint and concentration
   metrics. The aim is to find the few parameters that matter.
3. **Calibrate those few parameters.** They are fitted against ETEX-1 and
   CAPTEX using Bayesian inference, so that each parameter gets a probability
   distribution rather than a single best value. The fit needs the derivative
   of the outputs with respect to each parameter. Where possible, this comes
   directly from GLIDE by automatic differentiation (roadmap 2c). Particle
   trajectories are chaotic, so these derivatives may not be meaningful over
   long runs; roadmap 2c includes a test of this on a 24-hour case. Where they
   are not meaningful, a fast statistical approximation fitted to a set of
   GLIDE runs (an emulator) is used instead. The calibrated model is tested on
   ANATEX and radon. Selvaratnam et al. (2023) provide the starting values for
   the meander parameters.
4. **Release the result.**
   - The posterior mean values become the v2 defaults.
   - A table in the documentation gives each parameter's prior, posterior and
     sensitivity.
   - The posterior covariance of the parameters is used to estimate how
     uncertain each footprint is, as an input for inversions (roadmap 2e).
5. **Keep structural uncertainty separate.** The uncertainty from choosing one
   scheme over another (for example, a different turbulence scheme) is
   estimated by running each alternative. It is reported separately from the
   uncertainty in parameter values.

Tower measurements of greenhouse gases are a weak basis for calibrating
transport on their own, because the emissions are also uncertain: errors in
transport and in emissions can compensate for each other. In the tracer
experiments the emissions are known, which is why they anchor the
calibration.

---

## 8. Data and reference runs required

| Need | Tier | Who provides it | Notes |
| --- | --- | --- | --- |
| ERA5 stores for the meteorology windows of §4, from ARCO, on all 137 model levels (the default); pressure levels only for comparison | 0–3 | Human, with met-bazarr (GLIDE's existing download scripts until task B1) | EUR and NAM domains on ERA5's 0.25° grid points (§4). About 209 GB for EUR and 246 GB for NAM, case library and tracer windows together; listed in `dev/agent/PROGRESS.md` |
| One day of ERA5 through flex_extract (8 Jan 2019, 00:00–23:00, EUR domain, `GRID=0.25`, all 137 levels), and the same day from ARCO | 2 | Human, with direct MARS access | For task B13, which measures the difference between the two routes (Tier 2). Do this before the reference runs |
| FLEXPART v11 on ERA5 via flex_extract (from MARS, over the §4 domains and the four case-library windows), set up exactly as in [reference-runs.md](reference-runs.md) and built with `lusekerneloutput = .false.` (Tier 2), plus one standard case with the default build: gridded output for each release; particle-position snapshots at 6, 24, 72 and 120 h for the seven standard cases; five repeat-seed runs of the repeat-seed set (§4); the `meso` sensitivity runs for the seven standard cases | 2 | Human | FLEXPART's output does not depend on GLIDE, so these runs can be done once, early. The repeat-seed runs give the Tier 2 noise floor (§3). Run each standard case as its own FLEXPART run with a single release: FLEXPART's particle-position files do not record which release a particle came from. Record each run's wall-clock time, thread count and hardware, for the performance comparison |
| ERA5 ensemble (EDA) members for the columns of the standard cases | 1 | Human, from the Copernicus Climate Data Store ("ensemble members" product type; not in the Google Cloud ERA5 copy) | Small: single columns, pressure levels. For the Tier 1 tolerance rule (§3) |
| FLEXPART v11 source code on Isambard, for the Tier 1 component comparison (no FLEXPART run is needed for Tier 1) | 1 | Human; set `GLIDE_FLEXPART_SRC` | GPL: use locally, never copy into the repository; `gfortran` on the compute node |
| NAME on the Met Office global analyses (Mk10 series), for every case-library release, set up exactly as in [reference-runs.md](reference-runs.md): footprints on the §4 grids, with NAME's domain set to the same edges, the 0–40 m layer and 10 days back; five repeat-seed runs of the repeat-seed set; particle positions for the seven standard cases; end records for every release; the `nomeso` and `group` sensitivity runs | 2 | Human | The second reference and the ceiling in the Tier 2 tolerance rules (§3). Record NAME's version, the meteorology series (Mk number), the particle count and the maximum height used for the column. Restricted: never in the repository |
| Met Office global analyses for the four case-library windows, converted to GLIDE's format | 2 | Human, with met-bazarr (task B14) | For GLIDE on NAME's meteorology. Restricted: never in the repository or the public benchmark |
| ETEX observations (JRC) | 3 | Human, using a download script | Instructions in [data/tracer-experiments.md](../data/tracer-experiments.md) |
| CAPTEX, ANATEX, ACURATE and DATEM's copy of ETEX-1, DATEM's scoring software and its HYSPLIT example output (NOAA DATEM) | 3 | Human, downloaded through a web browser | Same page |
| ERA5 for OKC80 (8–11 July 1980, Oklahoma to Missouri; a subdomain of NAM, §4; in the first row's total) | 3 | Human, with met-bazarr | Small. Needed early: it is the only experiment the tracer benchmark (task B12) is tested on before the pre-registration |
| Radon-222 concentrations at Cabauw and Mace Head for the two European blocks, and an emission map | 3 | Human | Reported only. If the data cannot be obtained, radon moves to v1.x |
| EDGAR or a similar emissions map for 2019, and CH₄ measurements at the receptors for the four blocks, for the concentration comparison | 2 | Group archive (restricted) | The measurements are shown beside the models, not graded |
| UK DECC network data and the group's inversion setup | 4 | Group | Needed at the paper stage |

Restricted data never goes into the repository or the tests (see
[data/README.md](../data/README.md)). The public benchmark (roadmap 1h) uses
only the ERA5 subsets, the FLEXPART reference outputs and the tracer
experiment data. These are downloaded from their original archives, not
redistributed.
