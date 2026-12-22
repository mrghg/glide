# Where the vertical-grid sensitivity comes from (task A5A-GRID)

Hand-written; task A5a item 5, stacked on task A5
([convergence.md](convergence.md) §2, which this page extends). Every number
is labelled **measured** (with the record), **derived** (with how) or
**argued**. Records are under `$GLIDE_AGENT_OUTPUTS/A5A-GRID/` (`records/`,
`offline/`, `logs/`); the commands that regenerate them are at the end. A
summary is in [dev/agent/progress/A5A-GRID.md](../../dev/agent/progress/A5A-GRID.md);
the working details are in the appendix below, and the chronological record in
git history. Task CONVFIX (§6) corrected both convection defects behind an option
and re-measured. Task CONVDAYS (§7) measured the 40-vs-240-level error on two more
January days (of four chosen), with and without the option. Task CLOUDHT (§8) tested
a second option, cloud base and top by interpolated height, on 17, 19, 29 and 25 January.

## The question

A5 measured, on January 2024 ERA5 (17 Jan 2024; 16 releases × 20,000
particles; 48 h back; seed 42), that the 0–40 m footprint at Mace Head (10 m,
13 UTC) on the 40-level default grid is +1.04% ± 0.05% above the 240-level
grid, with steps between successive grids that do not shrink, although from
80 levels the grid is finer than ERA5's own levels below 5 km. A5 argued that
the free-troposphere gradient-Richardson closure, evaluated on differences
between grid levels, makes its diffusivity depend on level spacing. This page
tests that.

**Scope.** Everything here is one case: 17 January 2024, one release hour per
receptor (16 releases each), three receptor-times (Mace Head 13 UTC,
Tacolneston 185 m at 13 UTC and at 06 UTC, the last two on the same day), in
winter, with shallow convection (median cloud top 1.4–1.6 km). The standard
errors measure particle noise in this case, not variability between cases.
Summer deep convection could give different sizes, or signs at elevated
inlets. An independent review of this page (`$GLIDE_AGENT_OUTPUTS/A5A-GRID/review/REVIEW.md`)
reproduced the tables and found the corrections applied below.

Many comparisons are made (several dozen, each flagged in bold at |t| > 2.131),
so a few false flags are expected. Marginal entries (t of about 2.2–2.6, for
example Tacolneston at night under variant (a), +0.31%, and its concentration
rows) carry no conclusion here.

## The answer, in short (this case)

- **The free-troposphere closure does not explain it** (measured, particle
  runs). With the closure's fields taken from the 40-level grid on every grid,
  or replaced by a constant diffusivity, the Mace Head 40-vs-240 difference
  is +1.04% ± 0.05% and +1.13% ± 0.07%, as in production (+1.04% ± 0.05%).
  The closure's fields themselves still depend on the grid at 160–240 levels
  (§1); the conclusion rests on the particle runs, not on that.
- **In this case the convection scheme carries it at Mace Head and most of
  it at Tacolneston by day; at Tacolneston at night it does not** (measured).
  With convection off, the Mace Head difference is −0.02% ± 0.04% and the
  daytime Tacolneston one falls from +0.67% ± 0.05% to +0.24% ± 0.04%. At
  Tacolneston at 06 UTC the sensitivity persists with convection off, and its
  point estimate is larger (+0.38% ± 0.08% against +0.23% ± 0.12% in
  production). The cause of the night-time sensitivity, and of the daytime
  residual, is open; these runs give no reason to expect a convection fix to
  remove it.
- **Inside the scheme, the placement of convective movers is a defect, and
  the largest grid-dependent part** (measured). Movers are placed between
  levels `dest − 1` and `dest` rather than in the cell their layer mass
  describes. With the placement corrected, the Mace Head 0–40 m footprint
  falls by 4.8% on the default grid and 2.6% on 240 levels, and the grid
  sensitivity reverses sign (−1.27% ± 0.08%).
- **A second defect sits under the first** (measured offline, review finding
  B1). The bottom layer's mass is near zero because the pressure is
  constant-extrapolated below ERA5's lowest model level. Production's 0–10 m
  share survives only because the two errors cancel there. Correcting the
  placement alone drains 0–10 m by about 3.5% per event. A fix needs both
  corrections. **No particle run with both corrected exists yet.**
- **Offline, the reversed residual comes from the cloud diagnosis on grid
  levels** (measured offline by the review and rerun here). The cloud base,
  cloud top and cloud-base flux all shift with the grid. The attribution in
  the particle runs is still argued.
- A FLEXPART-style transport grid (74 levels) sits between the 40- and
  80-level stretched grids (measured). It is not a test of FLEXPART's
  convection, which runs on native model levels.

## 1. The closure's fields offline

The closure (`HannaScheme._free_trop_fields`) takes θ, u and v on the grid
(ERA5 model levels interpolated linearly in height), differences them over
levels k−1 and k+1, forms N², the shear and Ri, and sets
K = l²|∂U/∂z|f(Ri), clamped to [0.1, 50] m² s⁻¹ (l → 100 m aloft;
f = 0 for Ri ≥ 0.25). On a grid finer than ERA5 the centred difference
returns the native segment's gradient except within one grid spacing of an
ERA5 level, so the prediction (argued, written before any run) was that the
fields converge with refinement rather than diverge.

Measured on A5's saved windows (9 windows, every 6 h, all 65,341 columns of
the met box, points above the column's `blh`; `offline/ft_closure_grids.json`).
Mean K in m² s⁻¹ as a particle sees it, with the share of points more than 5%
above the floor in brackets:

| grid | 0–1 km | 1–2 km | 2–5 km | 5–9 km | h to h+300 m | ∫K dz above h (m³ s⁻¹) |
|---|---|---|---|---|---|---|
| 40 | 0.224 (1.7%) | 0.120 (1.0%) | 0.102 (0.4%) | 0.101 (1.2%) | 0.145 (1.5%) | 1396 |
| 80 | 0.278 (1.4%) | 0.145 (0.6%) | 0.121 (0.3%) | 0.126 (0.5%) | 0.173 (0.9%) | 1627 |
| 160 | 0.306 (1.3%) | 0.165 (0.4%) | 0.140 (0.2%) | 0.150 (0.3%) | 0.195 (0.7%) | 1960 |
| 240 | 0.315 (1.2%) | 0.172 (0.4%) | 0.148 (0.2%) | 0.159 (0.3%) | 0.202 (0.7%) | 2089 |

K is at its floor at 98–99.8% of free-troposphere points on every grid, so
these means are tail statistics. Mean and standard error over windows, paired
(derived from the record):

| quantity | 40→80 | 80→160 | 160→240 |
|---|---|---|---|
| mean K, h to h+300 m (m² s⁻¹) | +0.028 ± 0.002 | +0.022 ± 0.002 | +0.007 ± 0.001 |
| ∫K dz above h (m³ s⁻¹) | +230 ± 47 (+16.5%) | +333 ± 56 (+20.0%) | +129 ± 16 (+6.5%) |
| mean K, 5–9 km (m² s⁻¹) | +0.025 | +0.024 | +0.009 |

The steps shrink just above h and in 0–1 km. They do not shrink in the column
integral, which rises 50% from 40 to 240 levels (+49.6% ± 8.0%). Aloft, the
step per doubling of resolution stays roughly constant. The closure is
**argued** to converge eventually: its inputs are ERA5 model levels
interpolated linearly in height, so a centred difference returns the native
segment's gradient once the grid is much finer than ERA5. At 160–240 levels
it has not yet converged in the column integral (measured). The conclusion
about the closure therefore rests on the particle runs (a) and (b) in §2, not
on this table.

## 2. The particle runs with the free-troposphere turbulence held fixed

Two private test-only switches (no configuration key; production
bit-identical: `tests/test_ft_fields_override.py`, and the CPU smoke golden
comparison, see "Checks" below)
replace the closure's stack: **(a)** the closure computed on the saved 40-level
window of the same hour and interpolated linearly in height to the run's grid;
**(b)** constant K = 0.1 m² s⁻¹ (the closure's floor) with T_L = 100 s above the
boundary layer. Harness: A5's 40-level record reproduced with this build, every
per-member observable identical (measured). Records `realmet_L{40,240}_…_ftconst.json`,
`realmet_L240_…_ftref40.json` (variant (a) at 40 levels is production by construction).

40 levels against 240, paired by member (16 members; ratio-estimator standard
error; bold where above 2.13 standard errors, Student's t with 15 degrees of
freedom):

| receptor / observable | production (A5) | (a) closure on 40 levels | (b) constant K |
|---|---|---|---|
| MHD / 0–40 m | **+1.04% ± 0.05%** | **+1.04% ± 0.05%** | **+1.13% ± 0.07%** |
| MHD / 1–5 km | **−1.90% ± 0.10%** | **−1.88% ± 0.09%** | **−2.03% ± 0.08%** |
| TACd / 0–40 m | **+0.67% ± 0.05%** | **+0.72% ± 0.05%** | **+0.71% ± 0.05%** |
| TACd / concentration | **+0.63% ± 0.05%** | **+0.68% ± 0.05%** | **+0.68% ± 0.05%** |
| TACn / 0–40 m | +0.23% ± 0.12% | **+0.31% ± 0.12%** | **+0.38% ± 0.09%** |
| TACn / concentration | **−0.24% ± 0.10%** | −0.02% ± 0.10% | +0.05% ± 0.08% |

With the free-troposphere turbulence identical on every grid, the Mace Head
and daytime Tacolneston sensitivity is unchanged (measured). The closure's
whole effect on the Mace Head 0–40 m footprint is +0.11% ± 0.04% at 40 levels
and +0.02% ± 0.03% at 240 (variant (b) against production, paired). At the
stable night the closure accounts for the small concentration difference.

## 3. What else works on grid levels: the convection scheme

The convection scheme works on grid levels. In the CPU smoke run it moves
15–18% of the particles per hour (1 January 2024, Mace Head; the smoke log,
not this case). With `convection.scheme: none`
(the configuration's own switch; records `realmet_L{40,240}_…_noconv.json`),
40 against 240 levels, paired (16 members):

| receptor / observable | production (A5) | no convection |
|---|---|---|
| MHD / 0–40 m | **+1.04% ± 0.05%** | −0.02% ± 0.04% |
| MHD / 1–5 km | **−1.90% ± 0.10%** | **+0.19% ± 0.08%** |
| TACd / 0–40 m | **+0.67% ± 0.05%** | **+0.24% ± 0.04%** |
| TACd / concentration | **+0.63% ± 0.05%** | **+0.21% ± 0.04%** |
| TACn / 0–40 m | +0.23% ± 0.12% | **+0.38% ± 0.08%** |
| TACn / concentration | **−0.24% ± 0.10%** | **+0.18% ± 0.08%** |

The no-convection run is +1.55% ± 0.11% above production on the 40-level
grid and +2.62% ± 0.08% above it on the 240-level grid (Mace Head 0–40 m, same
grid, paired; measured). Taken the other way round, production is 1.53% ±
0.11% and 2.56% ± 0.08% below no convection. The difference between the two
grids is the grid sensitivity (derived).

At Mace Head, the concentration-like number moves exactly like the 0–40 m
footprint in every comparison: by A5's definition of the observable, the two
are not independent there. The scheme uses the levels in three ways that are not
grid-independent (read from `src/lpdm/convection/emanuel.py`):

1. **Placement.** The layer masses and a particle's host layer are centred on
   the levels. A mover, however, is placed uniformly between levels
   `dest − 1` and `dest`, the interval *below* its destination level.
   FLEXPART's `redist` places it between the half levels around the
   destination. A mover whose destination is level 0 lands at exactly z = 0,
   because the interval is degenerate: 6–73 of 4×10⁶ probe particles per
   event (measured, `offline/conv_wellmixed_true.json`). This is a defect:
   the redistribution does not keep a well-mixed ensemble well mixed.
   Flagged, not fixed.

   Offline measurement: one hourly event in up to 200 firing columns of the
   receptor box, 9 windows, mean and standard error over windows, through the
   production `_redistribute_particles`. The reference is the true air mass,
   with pressure below 20 m extrapolated in ln p (see item 2). Change of the
   0–40 m share:

   | grid | production | mass-cell placement |
   |---|---|---|
   | 40 | +3.39% ± 0.19% | −0.06% ± 0.04% |
   | 80 | +2.96% ± 0.14% | −0.10% ± 0.07% |
   | 160 | +2.64% ± 0.13% | −0.01% ± 0.04% |
   | 240 | +2.57% ± 0.13% | −0.03% ± 0.05% |

   Measured, `offline/conv_wellmixed_true.json`. This agrees with the
   review's deterministic test on one hour: +3.24% at 40 levels and +2.57% at
   240.

   *Superseded:* the first version of this page quoted +4.84% ± 0.27%,
   +4.35% ± 0.21%, +3.90% ± 0.21% and +3.87% ± 0.15% (`offline/conv_grids.json`,
   `conv_offline.py`). Those took "well mixed" as uniform in the production
   pressure profile, which has 96–97% too little air in 0–10 m (item 2). The
   superseded numbers are 1.4–1.5 times the corrected ones (derived).
2. **Bottom-layer mass** (review finding B1). The per-column pressure is
   regridded onto the height grid, and below ERA5's lowest model level (about
   10 m) it is constant-extrapolated (`vertical_grid.py`,
   `compute_agl_regrid_weights`). So p(0 m) ≈ p(10 m).
   - Measured, all columns, 9 windows: p₀ − p₁ has a median of 0.050 hPa, a
     maximum of 0.21 hPa, and is exactly 0 in 23% of columns. Extrapolating
     ln p gives 1.23 hPa.
   - The bottom layer's mass is therefore near zero and the next is about half
     its true value. Particles leave the 0–5 m host cell at the normal rate,
     but almost none are sent back.
   - Offline, same probe, against the true air mass, change of the 0–10 m share
     per event (measured, `offline/conv_wellmixed_true.json`):

     | arm | 40 levels | 240 levels |
     |---|---|---|
     | production matrix, production placement | +0.22% ± 0.09% | −0.28% ± 0.06% |
     | production matrix, mass-cell placement | −3.65% ± 0.22% | −3.54% ± 0.22% |
     | matrix from corrected pressure, production placement | +5.55% ± 0.33% | +4.74% ± 0.24% |
     | matrix from corrected pressure, mass-cell placement | −0.03% ± 0.14% | −0.24% ± 0.08% |

     The 0–40 m share with the corrected matrix and mass-cell placement is
     −0.01% ± 0.05% and −0.08% ± 0.05%.
   - Production's 0–10 m share is conserved only because the two errors
     cancel. Correcting the placement alone exposes the mass error. Both
     corrections together keep the ensemble well mixed to within about 0.25%
     in 0–10 m. The review's deterministic version keeps it within 0.01%. The
     small residual here (−0.24% ± 0.08% at 240 levels) is argued to come from
     this probe sampling linearly in p between levels, against an ln p
     reference.
   - In 0–40 m, the study's observable, the mass error is small (−0.06% to
     −0.10% per event with mass-cell placement). So the particle-run sizes
     below are not materially contaminated by it (derived). They are,
     however, for the placement alone; **no particle run with both corrections
     exists yet**.
   - FLEXPART's bottom layer runs from the surface pressure to the first half
     level (`conv_mod.f90`, `phconv(1) = psconv`), so FLEXPART does not have
     this problem.
3. **Cloud diagnosis.** The cloud base (LCL) and cloud top (LNB) are taken on
   grid levels. The cloud top is the first level at which the lifted parcel
   is no longer buoyant, and finer grids find it lower. The cloud-base flux
   follows them. Measured over the firing columns of the box in 9 windows
   (`offline/conv_columns.json`, from `conv_columns.py`), 40 levels against
   240, paired by window:
   - median LNB 1,606 m against 1,404 m: +15.5% ± 3.2% (paired ratio);
   - median LCL 657 m against 617 m: +6.7% ± 1.8%;
   - mean cloud depth 1,271 m against 1,116 m;
   - cloud-base flux 0.01103 against 0.01076 kg m⁻² s⁻¹, +2.5% ± 0.1%.
     Small, but not unchanged as the first version said (the review measured
     +1.9% to +2.6% on its 40 columns);
   - firing share 73.1% against 73.3% (−0.3% ± 0.1%).
4. **Detrainment** is linear in level index between the LCL and LNB, so its
   profile in height follows the grid's stretching.

With movers placed in their layer-mass cell (private switch
`EmanuelReducedConvection._place_in_mass_cell`; records
`realmet_L{40,240}_…_cellconv.json`), 40 against 240 levels, paired:

| receptor / observable | production (A5) | no convection | movers in their mass cell |
|---|---|---|---|
| MHD / 0–40 m | **+1.04% ± 0.05%** | −0.02% ± 0.04% | **−1.27% ± 0.08%** |
| MHD / 1–5 km | **−1.90% ± 0.10%** | **+0.19% ± 0.08%** | **+4.24% ± 0.11%** |
| TACd / 0–40 m | **+0.67% ± 0.05%** | **+0.24% ± 0.04%** | **−0.88% ± 0.05%** |
| TACd / concentration | **+0.63% ± 0.05%** | **+0.21% ± 0.04%** | **−0.86% ± 0.04%** |
| TACn / 0–40 m | +0.23% ± 0.12% | **+0.38% ± 0.08%** | **−0.42% ± 0.10%** |
| TACn / concentration | **−0.24% ± 0.10%** | **+0.18% ± 0.08%** | **−0.44% ± 0.10%** |

The corrected placement against production at the same grid: Mace Head 0–40 m
−4.81% ± 0.04% (40 levels) and −2.58% ± 0.06% (240); Tacolneston by day
−3.05% ± 0.07% and −1.53% ± 0.04%; at night −1.61% ± 0.03% and −0.97% ± 0.05%
(measured, paired). The production placement therefore raises the default 0–40 m footprint at
Mace Head by about 5% in this case, and it is the most grid-dependent part of
the scheme. With it corrected, the rest of the scheme depends on the grid in
the opposite direction (−1.27% ± 0.08% at Mace Head). The production
sensitivity is the partly cancelling sum of the two (derived).

**Offline, the cloud diagnosis explains the reversed remainder** (review
finding S5; measured offline by the review on two hours and rerun here on
17 Jan 12 UTC with an identical result, `offline/bl_retention_rerun_*.out`).
- Setup: 40 firing columns. Air starts well mixed below the 240-level cloud
  base, and one backward event is applied with mass-cell placement.
- Result: the 0–40 m mass falls 5.91% on 40 levels against 4.71% on 240
  (16 Jan 12 UTC: 6.48% against 5.72%). The coarse grid ventilates the
  surface layer more, which is the sign of the particle-run remainder.
- Fixing the cloud on every grid to the 240-level cloud (base and top heights
  snapped to grid levels, the same cloud-base flux, the same firing set)
  removes most of the difference: −4.79% against −4.71%, and −5.26% against
  −5.72%.
- Index-linear detrainment was left active in this test, so its share is not
  separated.
- In the particle runs this attribution is still **argued**: no particle run
  with a fixed cloud was made.

At 160 levels (records `realmet_L160_…_{noconv,cellconv}.json`), each grid
against 240 levels of the same variant, paired:

| receptor / observable | production 40 / 160 | no convection 40 / 160 | movers in their cell 40 / 160 |
|---|---|---|---|
| MHD / 0–40 m | **+1.04%** / **+0.40%** | −0.02% / −0.01% ± 0.02% | **−1.27%** / **+0.20% ± 0.07%** |
| TACd / 0–40 m | **+0.67%** / **+0.17%** | **+0.24%** / −0.03% ± 0.02% | **−0.88%** / +0.10% ± 0.05% |
| TACn / 0–40 m | +0.23% / −0.01% | **+0.38%** / +0.00% ± 0.10% | **−0.42%** / **−0.20% ± 0.07%** |

**Without convection** (measured, this case):
- 160 and 240 levels agree within 0.05% at all three receptor-times, so the
  rest of the model is converged at 160 levels.
- Its 40-level error at 0–40 m is +0.24% (Tacolneston by day) and +0.38%
  (night).

**With the placement corrected:**
- The 160→240 step at Mace Head halves (+0.40% → +0.20% ± 0.07%).
- At the night receptor the step grows (−0.01% → −0.20% ± 0.07%, t = −3.0).
- So the rest of the convection scheme is not converged at 240 levels
  either.

## 4. A FLEXPART-style grid (comparison only)

FLEXPART (`verttransform_mod.f90`, `verttransform_init`) uses one height grid
everywhere and at all times: the heights of the model levels above the
surface at the first point of its domain (scanning rows from the south and
points from the west) with surface pressure above 1000 hPa. Built that way
from the store (`scripts/validation/grid_sensitivity/flexpart_grid.py`; lon
−60.0, lat 30.0, 1024.2 hPa, 2024-01-17 13 UTC): 74 levels, lowest 10.3, 32.0,
55.8, 81.7 m; 62 m spacing at 500 m, 136 m at 1.5 km, 295 m at 5 km. GLIDE
with production physics on that grid, against each stretched grid, paired
(16 members; record `realmet_Lflexpart_…json`):

| receptor / observable | vs 40 | vs 80 | vs 160 | vs 240 |
|---|---|---|---|---|
| MHD / 0–40 m | **−0.24% ± 0.04%** | **−0.13% ± 0.04%** | **+0.40% ± 0.05%** | **+0.80% ± 0.05%** |
| TACd / 0–40 m | **−0.16% ± 0.06%** | **+0.16% ± 0.04%** | **+0.34% ± 0.05%** | **+0.51% ± 0.05%** |
| TACn / 0–40 m | **+0.16% ± 0.07%** | +0.06% ± 0.11% | **+0.39% ± 0.09%** | **+0.39% ± 0.12%** |

It sits between the 40- and 80-level grids at Mace Head and near 80 at
Tacolneston: no closer to the 240-level answer.

This changes only GLIDE's *transport* grid; GLIDE's convection still runs on
that grid. FLEXPART runs its convection on each column's native model levels,
with half-level layers whose bottom reaches the surface pressure
(`conv_mod.f90`), not on its transport `height()` grid. This comparison is
therefore not a test of FLEXPART's convection design. Cost: 787 s wall (40 levels:
792 s), 10.4 GiB peak host memory (40: 6.4; 240: 28.5–29.5), 2.4 GiB on the
device, and one read of its met windows from the store (281 s on the CPU for
the 57 windows of this case).

## 5. Options for the operator, with their measured cost

None is chosen here; no default, production behaviour or grid was changed.
Costs are measured on this case (48 h, 960,000 particles, GH200, eager):
wall time hardly depends on the grid (40 levels 792 s, 240 levels 710–760 s
in this study's runs), peak host memory does (6.4 GiB at 40 levels, 10.4 at
the 74-level FLEXPART-style grid, 11.6 at 80, 21.1 at 160, 28.5–29.5 at 240;
device 1.8 to 5.4 GiB).

All sizes are for this case.

1. **Keep 40 levels and document the sensitivity** (+1.04% at Mace Head,
   +0.67% at Tacolneston by day, against 240 levels). No cost. The convection
   defects stand apart from this choice: the placement alone moves the
   default answer by about 5% at Mace Head, and they need their own decision
   either way.
2. **Correct the convection placement alone** (movers in their layer-mass
   cell). *Not recommended on its own.*
   - Runtime cost: none (derived: the same operations).
   - It leaves the bottom-layer mass error (B1) exposed: 0–10 m drains by
     about 3.5% per event (offline).
   - It increases the magnitude of the 40-vs-240 sensitivity at all three
     receptor-times: Mace Head 1.04% → 1.27%, Tacolneston by day 0.67% →
     0.88%, at night 0.23% → 0.42% (measured).
   - The default Mace Head 0–40 m footprint falls 4.8% (Tacolneston 3.0% by
     day, 1.6% at night).
3. **Correct the placement and the bottom-layer masses together, then
   re-measure** (recommended next step).
   - The layer masses would come from a pressure that is right between 0 m
     and the lowest model level: hydrostatic or ln p extrapolation, or the
     surface pressure at level 0, as FLEXPART does.
   - Offline, this keeps a well-mixed ensemble well mixed to within about
     0.25% in 0–10 m and 0.1% in 0–40 m per event, on every grid (measured
     here and by the review).
   - No particle run exists yet. The 0–40 m effect is expected to be close to
     the placement-only run (argued from the small 0–40 m size of the mass
     error).
   - Runtime cost: none expected (argued).
   - It changes the golden fixtures and needs a decision record. It also
     needs a test that a well-mixed ensemble stays well mixed, in 0–10 m as
     well as above, through `_redistribute_particles`.
4. **Make the convection scheme independent of the transport grid.** Diagnose
   the cloud (base, top, flux) and spread the detrainment on a fixed column
   grid (ERA5's own levels, as FLEXPART does) or by height or mass rather than
   by level index. Not measured; a development task. The offline fixed-cloud
   test suggests it would remove most of the remaining convective grid
   dependence.
5. **A finer default grid** (160 or 240 levels): 3.3× to 4.6× the host
   memory, the same wall time; not converged (160 → 240 still moves Mace Head
   by +0.40%).
6. **A meteorology-defined transport grid** (FLEXPART-style, 74 levels): 1.6× the
   host memory of 40 levels, the same wall time; its answer sits between the
   40- and 80-level grids, so it does not by itself remove the sensitivity.
7. **The closure on native levels** is not indicated by this case: holding
   the closure fixed did not change the sensitivity.

## 6. Both convection defects corrected (task CONVFIX)

Task CONVFIX corrected both defects of §3 behind one option,
`convection.emanuel.mass_consistent_layers` (off by default; design in
[convection.md §6](../convection.md), decision
[0041](../../dev/decisions/0041-convection-mass-consistent-layers.md),
proposed). With it on, the layers are the particles' host cells with their true
air masses (pressure below the lowest model level rebuilt from the surface
pressure), and movers are placed uniformly in air mass within their cell. The
cloud diagnosis is unchanged. Records: `$GLIDE_AGENT_OUTPUTS/CONVFIX/`
(`records/`, `offline/`, `tables.md`); expectations were written before any run
in [dev/agent/progress/CONVFIX.md](../../dev/agent/progress/CONVFIX.md).

**Offline, the exact well-mixed test** (measured; `analysis.py wellmixed`,
50 firing columns in each of 9 windows, 15–17 Jan, change in each bin's share of
a reference air mass after one event, mean over windows; the reference is not the
true air mass, see below):

| grid | option | 0–10 m | 10–40 m | 40–100 m | worst bin, worst column |
|---|---|---|---|---|---|
| 40, backward | off | +0.38% | +4.27% | +2.83% | |
| 40, backward | on | −0.007% | +0.002% | +0.001% | 0.044% |
| 40, forward | off | −2.54% | +3.18% | +2.88% | |
| 40, forward | on | −0.003% | −0.003% | 0.000% | 0.044% |
| 240, backward | off | −0.04% | +3.48% | +2.02% | |
| 240, backward | on | −0.008% | +0.002% | 0.000% | 0.054% |
| 240, forward | off | −2.86% | +2.39% | +2.06% | |
| 240, forward | on | −0.004% | −0.004% | 0.000% | 0.042% |

80 and 160 levels lie between (record `offline/wellmixed_real.json`). After five
events, the worst column and bin with the option on is 0.092%. The same test runs
in the suite on synthetic columns and on 8 real columns
(`tests/test_convection_mass_layers.py`; it asserts the option on only and
prints the option-off numbers). The reference pressure in 0–20 m is an ln-p
extrapolation of the two lowest levels above 20 m, independent of the surface
pressure (the rebuilt surface pressure differs from it by −0.3 Pa, median); above
20 m it is the column's own pressure on the height grid, ln-p interpolated, which
is the model the option uses, so above 20 m this check is not independent of the
option. The evidence against the true air mass is the independent review's
(review of PR #107, measured by the reviewer, `review/wm_true.py`): a truth built
from the raw 137 model levels and the surface pressure, never the height grid,
for 3 windows × 4 grids × 30 columns (firing, Alpine and random, the last two
with a forced cloud) × 2 directions. With the option on, the worst column and
bin is 0.018% after one event, 0.031% after five, and 0.05% in the long-run
limit; with it off, 7–18% and 22–44%. On the synthetic columns of the suite the
reference is the hydrostatic truth on a fine grid, and the long-run limit is
within 0.055% in every bin (test `test_synthetic_column_is_well_mixed_in_the_long_run`).

**The default footprint changes** (measured, 17 Jan 2024, 40 levels, option on
against production, paired over 16 members): Mace Head 0–40 m **−4.79% ±
0.04%**, Tacolneston by day **−3.09% ± 0.06%**, at night **−1.61% ± 0.03%**
(concentration −4.79%, −3.01%, −0.48%; 1–5 km +13.5%, +6.4%, +6.8%). On 240
levels: −2.60%, −1.54%, −0.99%. Against task A5A-GRID's placement-only run (same
seeds) the 0–40 m footprints agree within 0.05% at all three receptor-times: the
footprint change is the placement's, and the bottom-layer mass matters for
well-mixedness in 0–10 m, not for these totals. As expected before the run (E2).

**What stays grid-dependent** (measured, each grid against 240 levels, same
variant, paired):

| receptor, 0–40 m | production 40 | option on 40 | option on 160 | placement only 40 | no convection 40 |
|---|---|---|---|---|---|
| Mace Head 13 UTC | +1.04% ± 0.05% | **−1.23% ± 0.07%** | +0.24% ± 0.06% | −1.27% ± 0.08% | −0.02% ± 0.04% |
| Tacolneston 13 UTC | +0.67% ± 0.05% | **−0.92% ± 0.04%** | +0.13% ± 0.05% | −0.88% ± 0.05% | +0.24% ± 0.04% |
| Tacolneston 06 UTC | +0.23% ± 0.12% | **−0.39% ± 0.11%** | −0.15% ± 0.07% | −0.42% ± 0.10% | +0.38% ± 0.08% |

The option leaves the grid sensitivity of placement only: reversed, and larger
in magnitude than production's at all three receptor-times on 40 levels; 160
levels are within 0.25% of 240 (placement only: +0.20%, +0.10%, −0.20%). The
option's own effect shrinks with refinement but does not vanish: on 160 and 240
levels it still lowers the Mace Head 0–40 m footprint by 2.74% and 2.60%. This was expected
(E3). The cause is argued, not shown: the cloud base, top and flux are still
diagnosed on grid levels, and task A5A-GRID's offline fixed-cloud test (with
index-linear detrainment still active) puts most of the reversed residual there;
no particle run with a fixed cloud exists. The 17 January production arm comes
from task A5's records (builds dfdc2e1 and 3f33ddc), the option arm from
b8ef5f8; main's src changed in between only by private switches, subset outputs
and a test hook, and A5A-GRID reproduced A5's 40-level record exactly, so the
pairing is argued valid, not re-shown at the CONVFIX base. Without convection the sensitivity
is −0.02% at Mace Head, +0.24% at Tacolneston by day and +0.38% at night. A
grid-independent cloud diagnosis (option 4 of §5) is the remaining step.

**The extra convective case, 19 January 2024** (chosen by a rule: the day of
19–30 January with the largest box-mean cloud-base mass flux in its 12–13 UTC
window; `analysis.py pick-case`. The rule was recorded with the scan, 12:41 UTC,
as the docstring of the code that ran, and committed at 12:49; the particle runs
came after. Same receptors, hours and members; one build and seed for both arms;
measured, paired):

| receptor, 0–40 m | option vs production, 40 levels | 240 levels | 40 vs 240, production | 40 vs 240, option on |
|---|---|---|---|---|
| Mace Head 13 UTC | **−6.09% ± 0.18%** | −2.64% ± 0.15% | **+4.39% ± 0.21%** | **+0.70% ± 0.19%** |
| Tacolneston 13 UTC | **−2.33% ± 0.04%** | −1.04% ± 0.07% | +0.79% ± 0.15% | −0.53% ± 0.14% |
| Tacolneston 06 UTC | **−1.75% ± 0.03%** | −0.96% ± 0.02% | +0.44% ± 0.04% | −0.36% ± 0.04% |

On this day the production grid sensitivity at Mace Head is four times that of
17 January, and the option shrinks it to +0.70%; at Tacolneston it reverses
sign at a smaller magnitude. So the remaining sensitivity's sign and size depend
on the case: on 17 January the option made it larger in magnitude, on 19
January smaller, at all three receptor-times. Two cases, one seed each; every ±
is a paired standard error over the 16 releases of one day, within-case
precision, not case uncertainty. With convection off on 19 January (run after the
review; expectation written beforehand), 40 vs 240 levels is +0.18% ± 0.17% at
Mace Head, +0.18% ± 0.18% at Tacolneston by day and −0.01% ± 0.03% at night: the
grid sensitivity without convection is small, so most of production's +4.39% and
of the option's +0.70% at Mace Head is convective (measured for this day; which
part of the convection scheme carries the option's remainder is argued, as
above).

**Limits of the rebuild** (from the independent review of PR #107).
- *Time interpolation* (measured by the reviewer on a synthetic column): the
  rebuild is applied to the window's time-interpolated fields, so where the lowest
  model level crosses a grid level within the hour (z_ml1 from 9.8 to 10.2 m, a
  6 K/h change, a grid level at exactly 10 m, which every stretched grid with a
  10 m first layer has) the rebuilt pressure there is off by 1.2 Pa at t_alpha
  0.5, about 1% of that cell's mass at 240 levels, for that window. Real z_ml1
  spans 9.07–10.03 m (reviewer's measurement); argued rare in winter, more
  frequent on summer days, and negligible in height bins.
- *Pressure-level stores*: "exactly the reader's own first segment" holds for
  model-level stores only. On pressure-level stores the rebuild is an isothermal
  approximation below the lowest above-ground pressure level. Not tested.
- *Exactly z = 0*: a mover to level 0 lands at exactly the ground only if its
  uniform number is exactly 0 (probability 2⁻²⁴ with float32; derived, harmless).

**The general pressure field is not changed.** Hanna's density and θ
(decision 0025) still use the constant-extrapolated pressure below the lowest
model level. Measured (`analysis.py hanna-density`, every column, 9 windows):
ρ is 0.119% low at the ground level in every column and window (the same to
four digits; argued: ERA5's lowest model level sits at a fixed fraction of the
surface pressure, about 0.99881 from its hybrid coefficients) and right from
about 10 m; ∂ln ρ/∂z misses its hydrostatic
part (−1.2 × 10⁻⁴ m⁻¹) at the ground level and about half of it at 10 m. Argued:
the density drift term keeps particles in proportion to ρ, so losing it over
the lowest 10 m changes the well-mixed share there by at most the density change
across that layer, about 0.12%. The footprint's dry-air density comes from the
surface pressure (`lpdm.air_density`) and is not affected.

**The cloud diagnosis on the rebuilt pressure** (the alternative the option does
not take; measured offline, `analysis.py diagnosis`, 9 windows, receptor box):
the box-mean cloud-base mass flux falls 11–15% (mean 13%) on 40 and 240 levels,
the firing share by about one point, and 98% of firing columns agree. The
diagnosis' level-0 parcel is the lowest model level's air, as FLEXPART's is; the
rebuilt pressure would pair 10 m temperature with surface pressure.

## 7. More January days (task CONVDAYS)

Before this task the 40-vs-240-level error had been measured on two days, 17 and
19 January 2024. Two days cannot show what is typical. Task CONVDAYS chose four more
January 2024 days by a rule fixed in advance, and ran two of them (15 and 18 January) with the same three receptor-times and the same configuration
(16 releases × 20,000 particles, 48 h back, 32 sub-steps, January store), and three
variants: production, the option on (§6), and convection off. Records:
`$GLIDE_AGENT_OUTPUTS/CONVDAYS/` (`records/`, `offline/`, `logs/`, `tables.md`). The
rule, the expectations and the offline prediction were written in
[dev/agent/progress/CONVDAYS.md](../../dev/agent/progress/CONVDAYS.md) before any
new-day run (the seed expectation X5 during the 17 January seed run, before its result).
R below is the 0–40 m footprint on 40 levels against 240, same variant, paired over
the 16 releases. **Every ± is a member-based standard error from one seed.** Task
SECHECK found those errors sound within a case, except at Tacolneston 185 m, where they
may understate the seed-to-seed spread by a factor of about 2 (λ̂ 2.0, range 1.1–5.7).
So a Tacolneston entry at 3–6 member SE may be only 1.5–3 true SE. No conclusion here
rests on one entry under 3 SE. Tacolneston entries are read with that factor in mind.

**How the days were chosen** (meteorology only; `analysis.py pick-days`; rule
committed at 19:47 UTC, scan 19:49–19:54, first new-day run 20:17).
- *Upwind sector.* Every column 50–1,000 km from the receptor whose bearing lies
  within ±45° of the direction the mean 0–1,500 m wind comes from, at the release
  hour.
- *Index I.* The sector mean of the production cloud-base mass flux on 40 levels
  (non-firing columns count as 0), averaged over the four 6-hourly windows of the
  24 h before release.
- *Picks*, in order, from release days 3–31 January except 17 and 19:
  - the largest I at Mace Head (S_M);
  - the largest mean I at Tacolneston (S_T);
  - the smallest larger-of-the-two (N);
  - the larger-of-the-two closest to the median (W).

| pick | day | I, Mace Head (kg m⁻² s⁻¹) | I, Tacolneston | flow |
|---|---|---|---|---|
| S_M | 15 Jan | 0.0130 | 0.0108 | northerly |
| S_T | 18 Jan | 0.0126 | 0.0090 | northerly |
| N | 25 Jan | 0.0024 | 0.0018 | south-westerly |
| W | 29 Jan | 0.0076 | 0.0019 | northerly at Mace Head, south-westerly at Tacolneston |
| earlier | 17 Jan | 0.0129 | 0.0079 | northerly |
| earlier | 19 Jan | 0.0092 | 0.0064 | southerly to westerly |

**What ran** (measured; holds in `logs/holds.log`, queue in `logs/driver*.sh`). The
GPU lock was shared by four agents tonight, with waits of 15–45 minutes per hold. Eight holds, 111 GPU-minutes.
- 15 and 18 January: production and option on at 40 and 240 levels; convection off at
  40 levels only.
- 25 and 29 January: no particle run in the first phase. On 20 December 25 January ran in
  full; 29 January got only its 40-level production run (addition below).
  This was not only the lock. The pre-stated order put 25 and 29 January (step 3) ahead
  of convection off (step 4). At 00:34, after the 15 and 18 January results were known, I
  moved the 240-level second seed, the 15 January seed and convection off at 240 levels
  ahead of 25 January. At 01:35 I dropped 25 January from the last hold to shorten it.
  The reasons were long lock waits and holds that each give a usable result alone, but
  it was a departure from the stated order after results (`logs/driver.log`).
- 17 January: second seed (1042) at 40 levels for production and option on, and at
  240 levels for option on, so R with the option on has a second seed. Release streams
  1042 + i do not overlap seed 42's.
- Not run: convection off at 240 levels on any new day, and a second seed on a second
  case (the 15 January hold did not get the lock in time). So the convective share is
  known only for 17 and 19 January.

Two or three 40-level runs shared a hold, which cost little extra time: 824–830 s per run
two at a time and 1,075–1,080 s three at a time, against 742–790 s alone. 240-level runs
ran alone: 702–737 s, with a peak RSS of 28.6–29.9 GiB.

**R, 0–40 m footprint, 40 levels against 240, %** (measured; `tables.md`; bold where
|R| > 3 SE; 17 and 19 January from tasks A5, A5A-GRID and CONVFIX):

| day | receptor | production | option on | convection off | option vs production, 40 | option vs production, 240 |
|---|---|---|---|---|---|---|
| 17 Jan | MHD | **+1.04 ± 0.05** | **-1.23 ± 0.07** | -0.02 ± 0.04 | **-4.79 ± 0.04** | **-2.60 ± 0.06** |
| 17 Jan | TACd | **+0.67 ± 0.05** | **-0.92 ± 0.04** | **+0.24 ± 0.04** | **-3.09 ± 0.06** | **-1.54 ± 0.04** |
| 17 Jan | TACn | +0.23 ± 0.12 | **-0.39 ± 0.11** | **+0.38 ± 0.08** | **-1.61 ± 0.03** | **-0.99 ± 0.06** |
| 19 Jan | MHD | **+4.39 ± 0.21** | **+0.70 ± 0.19** | +0.18 ± 0.17 | **-6.09 ± 0.18** | **-2.64 ± 0.15** |
| 19 Jan | TACd | **+0.79 ± 0.15** | **-0.53 ± 0.14** | +0.18 ± 0.18 | **-2.33 ± 0.04** | **-1.04 ± 0.07** |
| 19 Jan | TACn | **+0.44 ± 0.04** | **-0.36 ± 0.04** | -0.01 ± 0.03 | **-1.75 ± 0.03** | **-0.96 ± 0.02** |
| 15 Jan | MHD | **+0.43 ± 0.06** | **-0.42 ± 0.08** | — | **-1.96 ± 0.06** | **-1.12 ± 0.07** |
| 15 Jan | TACd | **+0.52 ± 0.08** | -0.07 ± 0.09 | — | **-1.47 ± 0.04** | **-0.88 ± 0.05** |
| 15 Jan | TACn | +0.06 ± 0.05 | **-0.26 ± 0.04** | — | **-0.67 ± 0.03** | **-0.35 ± 0.04** |
| 18 Jan | MHD | **+1.48 ± 0.05** | +0.05 ± 0.04 | — | **-3.64 ± 0.04** | **-2.27 ± 0.05** |
| 18 Jan | TACd | **+0.75 ± 0.15** | **-0.78 ± 0.16** | — | **-3.35 ± 0.14** | **-1.87 ± 0.17** |
| 18 Jan | TACn | **-0.52 ± 0.12** | **-0.70 ± 0.11** | — | **-0.73 ± 0.02** | **-0.55 ± 0.02** |

**The option's effect on R** (derived, jackknife over members): the shift R_on − R_prod,
and |R_on| − |R_prod|, which is positive where the option makes the grid error larger
in magnitude.

| day | receptor | production minus off | option on minus off | R on minus R prod | abs(R on) minus abs(R prod) |
|---|---|---|---|---|---|
| 17 Jan | MHD | **+1.06 ± 0.06** | **-1.21 ± 0.08** | **-2.27 ± 0.08** | +0.19 ± 0.09 |
| 17 Jan | TACd | **+0.43 ± 0.07** | **-1.15 ± 0.06** | **-1.58 ± 0.07** | **+0.25 ± 0.07** |
| 17 Jan | TACn | -0.15 ± 0.15 | **-0.78 ± 0.14** | **-0.63 ± 0.08** | +0.16 ± 0.21 |
| 19 Jan | MHD | **+4.21 ± 0.29** | +0.51 ± 0.32 | **-3.70 ± 0.25** | **-3.70 ± 0.25** |
| 19 Jan | TACd | **+0.61 ± 0.19** | **-0.71 ± 0.17** | **-1.32 ± 0.07** | -0.26 ± 0.28 |
| 19 Jan | TACn | **+0.45 ± 0.05** | **-0.35 ± 0.05** | **-0.80 ± 0.04** | -0.09 ± 0.07 |
| 15 Jan | MHD | — | — | **-0.85 ± 0.09** | -0.00 ± 0.11 |
| 15 Jan | TACd | — | — | **-0.60 ± 0.06** | -0.45 ± 0.15 |
| 15 Jan | TACn | — | — | **-0.32 ± 0.05** | +0.21 ± 0.08 |
| 18 Jan | MHD | — | — | **-1.43 ± 0.05** | **-1.43 ± 0.05** |
| 18 Jan | TACd | — | — | **-1.52 ± 0.22** | +0.03 ± 0.21 |
| 18 Jan | TACn | — | — | **-0.18 ± 0.03** | **+0.18 ± 0.03** |

**Distribution over the receptor-times and days** (seed 42). The entries are the unit
here, so the spread between them is the uncertainty that matters. The member-jackknife
error of a mean over entries (member k deleted in every entry at once) is also given.

Task SECHECK found that members sharing a seed correlate across cases. These records show
the same (measured, corrected after review):
- *Footprints, same receptor across days.* The 40-level footprints correlate at
  r = 0.13–0.53, and at 0.39–0.80 for ages 0–3 h. That is SECHECK's 0.3–0.6. A receptor
  uses the same random-number slots on every day. Different receptors use different
  slots, so pooling across receptors gave an r of 0.04–0.14, as first reported here. That
  value was misleading.
- *R is not affected.* The 40- and 240-level runs of a case share their draws, so the
  shared part cancels in R. The residuals of R correlate across days at r = −0.08 to
  +0.17 for the same receptor (production and option on; 4 days, so ±0.3 is noise). The
  member-jackknife error of the mean over entries equals the naive one.
- *The distribution is unaffected either way.* The spread between entries is about 10
  times the member error.

| variant | n | min | 25% | median | 75% | max | mean | mean abs | entries > 3 SE |
|---|---|---|---|---|---|---|---|---|---|
| production | 12 | -0.52 | +0.38 | +0.59 | +0.85 | +4.39 | +0.86 | 0.94 | 10 |
| option on | 12 | -1.23 | -0.72 | -0.41 | -0.22 | +0.70 | -0.41 | 0.53 | 10 |
| convection off | 6 | -0.02 | +0.04 | +0.18 | +0.22 | +0.38 | +0.16 | 0.17 | 2 |

| variant | n | mean R % | naive SE | member-jackknife SE | SD between entries / √n | r of R residuals, different days | same day | r of 40-level footprint, different days |
|---|---|---|---|---|---|---|---|---|
| production | 12 | +0.86 | 0.03 | 0.03 | 0.35 | -0.03 | +0.09 | +0.14 |
| option on | 12 | -0.41 | 0.03 | 0.03 | 0.14 | +0.02 | -0.05 | +0.11 |
| convection off | 6 | +0.16 | 0.04 | 0.05 | 0.06 | -0.01 | +0.02 | +0.04 |

**Second seed, 17 January** (measured; seed 1042 against 42).
- *40-level footprint levels* (unpaired, both variants, three receptor-times): they
  differ by +0.07% to +0.18%, against combined member errors of 0.11–0.21%. The largest
  difference is 1.6 SE. This is consistent with the member errors.
- *R with the option on*, s42 against s1042:
  - Mace Head −1.23% ± 0.07% against −1.10% ± 0.05% (difference 1.5 combined SE);
  - Tacolneston by day −0.92% ± 0.04% against −0.86% ± 0.06% (0.7 SE);
  - Tacolneston at night −0.39% ± 0.11% against −0.07% ± 0.10% (2.2 SE).
- The night-time entry is the kind SECHECK warned about. Seed 42 gives 3.5 SE; seed
  1042 gives a value not distinct from 0. A difference of 2.2 member SE is what
  SECHECK's factor of about 2 at Tacolneston 185 m would lead one to expect. So
  17 January's night-time option-on R is a best estimate, not an established negative.
- One difference above 2 SE in three is what independent errors give about one time in
  seven. It does not show that the member errors are too small, but it does not support
  them either.
- No second case has a second seed.

**Offline: does ventilation of the lowest 40 m predict the option-on remainder?**
(`analysis.py ventilation`; prediction written before any new-day run.)
- *The measure.* V is the fraction of the 0–40 m air that one backward event with the
  option on lifts above 40 m. It is computed with the exact operator in the upwind sector
  of each receptor-time, over the 24 h before release, using up to 40 columns per window,
  the same columns on both grids.
- *V is larger on 40 levels than on 240 in every one of the 18 entries* (six days, 25
  and 29 January included, though those have no particle runs): by 0.7% to 5.0%
  of V240, with D = V40 − V240 from +0.4 × 10⁻³ to +1.6 × 10⁻³ per event.
- *Cloud diagnosis.* The coarse grid's cloud top is higher in every entry (median LNB 4%
  to 41% higher), and its cloud base is 4% to 10% higher. That base difference is the
  first-level-above rule on coarser layers: the LCL pressure is the same on both grids (see
  the 20 December addition). Its sector-mean m_b is 1.8% to 5.9% larger.
- *The sign test passes but says nothing:* 8 of 9 of the entries where both R_on
  and D are clear agree with sign(R_on) = −sign(D). Because D > 0 everywhere, this only
  restates that R_on is mostly negative.
- *The size test fails.* The Spearman correlation of R_on with −D/V240 is −0.39 over 12
  entries (with R_prod: −0.13), against the ≥ 0.5 predicted, and its sign is the opposite of the mechanism's.
- *The largest relative excess* (19 January, Mace Head, +4.8%) goes with the one clearly
  positive R_on (+0.70%). The smallest (17 January, Mace Head, +0.7%, not distinct from 0)
  goes with the most negative (−1.23%).

**So this offline measure does not predict the remainder** (measured). The coarse grid
diagnoses deeper clouds, with more flux, that ventilate the surface layer more per event,
on every day. But how much more does not track the sign or size of the particle-run
remainder. What decides the remainder is therefore not captured by one event's
ventilation in the upwind sector. Candidates, all argued and none tested:
- where the coarse grid's deeper clouds detrain (index-linear detrainment);
- the return of lofted particles to the surface layer;
- columns along the 48 h path outside the 24 h, 1,000 km sector.

**The test was not a fair test of the hypothesis** (measured, after review; `tables.md`,
"Part of R from older ages"):
- *Age.* The option-on remainder builds up mostly at ages over 12 h: 57% to 100% of
  every clear entry. On 17 January at Mace Head, −0.92 of the −1.23 points come from ages
  over 24 h. Ages 0–3 h contribute at most 0.08 points. The measure looks only at the
  24 h before release, in a sector 50–1,000 km upwind.
- *Height.* With the option on, the remainder is a deficit over the whole 0–1,000 m
  layer with an excess at 1–5 km. The 0–40 m and 40–1,000 m R move together, and both
  move opposite to the 1–5 km R (the reviewer's `layers.txt`). It is not a 0–40 m effect.

So the failure neither supports nor refutes the attribution to the cloud diagnosis.
That attribution stays **argued**. The reviewer's variant, with a 1 km top, also fails
(ρ = −0.40). The cheapest decisive test is the diagnosis swap in the addition below.

**Conclusions over the four days run** (seed 42; one month, winter, two sites). By the
selection index these four days are the convective top of the month: ranks 1 (15 Jan),
3 (17), 4 (18) and 11 (19) of 29. The non-convective and median picks were not run in
this phase. So the summary describes convective January days, not January. Per-receptor
summaries over the 4 days (SE = SD over days / √4, 3 dof):

| receptor-time | production, mean (SE) | range | option on, mean (SE) | range |
|---|---|---|---|---|
| Mace Head 13 UTC | +1.83 (0.88) | +0.43 to +4.39 | −0.23 (0.41) | −1.23 to +0.70 |
| Tacolneston 13 UTC | +0.68 (0.06) | +0.52 to +0.79 | −0.57 (0.19) | −0.92 to −0.07 |
| Tacolneston 06 UTC | +0.05 (0.21) | −0.52 to +0.44 | −0.43 (0.10) | −0.70 to −0.26 |

The pooled figures below are dominated by one entry. 19 January at Mace Head is
production's +4.39%. Without it, the mean |R| is 0.63% for production against 0.52%
with the option on, and the RMS is 0.73% against 0.62%. With it, those figures are
0.94% against 0.53% and 1.45% against 0.63%.
- **Production, 40 levels** (12 receptor-times on 4 days):
  - R runs from −0.52% to +4.39%, median +0.59%, interquartile range +0.38% to +0.85%;
  - the mean is +0.86%, with ±0.35% the spread between entries over √12;
  - 10 of 12 entries exceed 3 SE;
  - it is positive by day at both sites on every day (+0.43% to +4.39% at Mace Head,
    +0.52% to +0.79% at Tacolneston);
  - at Tacolneston at 06 UTC it is +0.44% (19 Jan), +0.23% and +0.06% (best estimates
    under 3 SE), and −0.52% ± 0.12% (18 Jan). Whether the night-time sign changes from day
    to day rests on that one entry. With SECHECK's factor of about 2 at Tacolneston it is
    about 2 SE, so it is a best estimate (second seed: addition below).
- **Option on, 40 levels:**
  - R runs from −1.23% to +0.70%, median −0.41%, interquartile range −0.72% to −0.22%;
  - the mean is −0.41% ± 0.14% (between entries), and the mean |R| is 0.53% against
    production's 0.94%;
  - it is negative in 10 of 12 entries. The exceptions are 19 January at Mace Head
    (+0.70% ± 0.19%, a best estimate near 3.7 SE that no second seed has checked) and
    18 January at Mace Head (+0.05% ± 0.04%).
- **The option's own change to the default 40-level footprint** (option on against
  production, 0–40 m):
  - Mace Head −1.96% to −6.09%;
  - Tacolneston by day −1.47% to −3.35%;
  - Tacolneston at night −0.67% to −1.75%.

  Every entry is beyond 10 SE, and each is larger than the 40-vs-240 error of either
  variant on that day.
- **The convective share** (production R minus convection-off R; 17 and 19 January
  only):
  - Mace Head +1.06% of +1.04% and +4.21% of +4.39%: all of it;
  - Tacolneston by day +0.43% of +0.67% and +0.61% of +0.79%: about two-thirds to
    three-quarters;
  - Tacolneston at night −0.15% ± 0.15% of +0.23% (none) and +0.45% of +0.44% (all).

  With convection off, R is −0.02% to +0.38% (6 entries). *(20 Dec: now measured on 15 and
  18 January too; see the addition.)*
- **By day, receptor and time of day.** The production error varies most at Mace Head
  (+0.43% to +4.39%), less at Tacolneston by day (+0.52% to +0.79%), and at night it
  may change sign. With the option on the spread is narrower at Mace Head (−1.23% to
  +0.70%, 1.9 points wide against 4.0) and similar at night (−0.70% to −0.26%). It is
  wider at Tacolneston by day (−0.92% to −0.07%, 0.84 points against 0.27).
- **Does the option make the grid error materially worse anywhere?** The answer
  depends on which 240-level run is taken as the truth, and the grid comparison alone
  cannot decide that. The option's own shift at 240 levels (−0.35% to −2.64%) is larger
  than most R values, and §6 found that it does not shrink from 160 to 240 levels. So
  the two variants do not converge to one 240-level answer.
  - *Against each variant's own 240-level run* (R_on against R_prod, the grid error if
    the option is the physics adopted):
    - |R| rises in 6 of 12 entries, by up to +0.25 ± 0.07 points (17 January,
      Tacolneston by day);
    - it falls in the other 6, by up to 3.70 points (19 January, Mace Head).
  - *Against the 240-level production run*, the option-on 40-level footprint is further
    away than production's own 40-level footprint in 11 of 12 entries. Its distance runs
    from −0.61% to −3.80%; the exception is 19 January at Mace Head. This is the
    column "40 on vs 240 production" in `tables.md`.
  - Details of the first comparison, |R_on| − |R_prod| (jackknife):
  - the largest increases are 17 January at Tacolneston by day, +0.25 ± 0.07 points,
    and at night on 18 January, +0.18 ± 0.03, and on 15 January, +0.21 ± 0.08 (a
    best estimate at 2.6 SE);
  - 17 January at Mace Head is +0.19 ± 0.09 and at night +0.16 ± 0.21, both under 3 SE;
  - no increase exceeds 0.25 points;
  - the largest decreases are 3.70 ± 0.25 points (19 January, Mace Head) and
    1.43 ± 0.05 (18 January, Mace Head).

  So, against its own 240-level run, the option makes the grid error larger in half the
  entries, by at most about a quarter of a point, and shrinks the large Mace Head errors.
  Against the production 240-level run it is further away almost everywhere. It shifts R
  downward in every entry, by 0.18 to 3.70 points. Whether it is an improvement depends
  on whether the option's physics is right, not on R.

**Against the expectations written beforehand.**
- X1 (15 and 18 January, convective):
  - R_prod between +0.5% and +5% by day: met on 18 January (+1.48%, +0.75%); 15 January
    Mace Head is +0.43%, just below;
  - |R_on| < |R_prod| at Mace Head: met on 18 January, not on 15 January (equal);
  - Δ_on at Mace Head −3% to −7%: met on 18 January (−3.64%), missed on 15 January
    (−1.96%);
  - R_off: see the addition below.
- The tighter per-case expectations for 15 and 18 January, committed with the picks
  (1e2bb42, before any new-day run):
  - R_prod at Mace Head +0.5% to +3%: met on 18 January (+1.48%), missed on 15 January
    (+0.43%);
  - R_on at Mace Head −1.5% to +0.5%: met on both (−0.42%, +0.05%);
  - Δ_on at Mace Head −4% to −6%: missed on both (−1.96%, −3.64%). The option's shift at
    Mace Head was smaller than 17 January's −4.79% had suggested.
- X2 (25 January, non-convective): not tested (no run).
- X3 (29 January, weakly convective): not tested (no run).
- X4 (night smaller than by day): production met on both new days. With the option on
  it failed on 15 January (−0.26% against −0.07%), and on 18 January the two are about
  equal (−0.70% against −0.78%).
- X5 (second seed within 2 SE in at least 5 of 6 entries): footprint levels at 40
  levels 6 of 6; R with the option on 2 of 3 (the night-time entry at 2.2 SE). Only
  one case has a second seed, so X5 is only partly tested.
- Against the current reading:
  - (a), whether convection carries most of the error: not testable on the new days
    (no 240-level convection-off run). *(20 Dec: tested; met in part, see the addition.)*
  - (b), whether the option removes the error: not met. |R_on| < 0.2% at all three
    receptor-times happened on no day;
  - (c), whether the production error is larger on convective days than on a
    non-convective one: not testable (no run on 25 January).

  The reading stands where it was tested. The option does not remove the error, and it
  reverses its sign in most entries.

**What this does not cover.**
- One month (January 2024), winter only.
- Two sites (Mace Head 10 m, Tacolneston 185 m) and three receptor-times.
- One release hour per receptor-time per day, and one seed per entry, except the
  40-level second seeds.
- No summer or deep convection. No elevated inlet other than Tacolneston's 185 m. No
  other observable than the 0–40 m footprint (concentration rows are in `tables.md`).
- The convective share is measured on two days only. *(20 Dec: four days; see the
  addition.)*
- The days were chosen by a convective index in the upwind sector. The index did not
  order the production errors: 19 January has a lower index than 17 or 15 January and the
  largest error.

### Addition, 20 December 2026 (task CONVDAYS, second and third phases)

New runs are in `$GLIDE_AGENT_OUTPUTS/CONVDAYS/records2/` and their holds in `logs2/`. New
rows are marked *(20 Dec)*. Tables: `tables4.md` (all six days, with runs C and D on 17 and
19 January), `tables3.md` (third phase, before the 19 January C and D), `tables2.md` (second phase) and `tables2_first4.md`
(the first four days, with the new analyses). Each new case has its own seed, at least 48
from every other, so members do not share random numbers across cases:
- 25 January 2042, 29 January 3042;
- second seeds 4042 (15 January, option on) and 5042 (18 January, production).

Convection off at 240 levels on 15 and 18 January uses seed 42, to pair with the existing
40-level arms. The prediction for each test was committed before its run
(`dev/agent/progress/CONVDAYS.md`).

**Diagnosis swap: does the 40-level cloud diagnosis carry the option-on remainder?**
(measured; reviewer's proposal, run first; corrected after a second review.)
- *The run.* `run_grid.py --variant diag240` runs the option at 40 levels with the
  per-column cloud diagnosis of the matching 240-level window: whether a column fires and
  its m_b. CAPE and cloud depth are swapped too, but nothing downstream uses them. Cloud
  base (LCL) and top (LNB) are mapped to the **nearest** 40-level index by height.
- *What stays on 40 levels:* the profiles, layer masses, detrainment and placement.
- *Two changes at once* (second review, reproduced: `review2/REVIEW.md`, 17 Jan 12 UTC).
  The scheme puts the base at the first level above the LCL, and the top at the first
  level above that with B ≤ 0 (`emanuel.py:885–907`). The LCL pressure is identical on
  the two grids, because the parcel is level 0 at 0 m. So the nearest-level mapping
  changed the rule as well as the values:
  - it lowered 42.6% of cloud bases by one level, purely by rounding;
  - it lowered 40.5% of tops by one level;
  - only 7–11% of tops genuinely differ: two or more levels lower on 240 levels.

  Where the mapped top fell at or below the base, it went one level above the base: 31%
  of firing column-events. The first-phase observation above, "cloud base 4% to 10%
  higher on the coarse grid", is the first-level-above rule on coarser layers, not a
  different LCL.
- *Pairing.* 17 and 19 January, seed 42, against the existing 240-level option-on runs.
  R_on − R_swap is paired within the 40-level pair, with a jackknife error.

| day | receptor | R_on | R_swap *(20 Dec)* | R_on − R_swap | R_swap − R_off | share of R_on − R_off removed |
|---|---|---|---|---|---|---|
| 17 Jan | MHD | −1.23 ± 0.07 | −0.16 ± 0.08 | −1.07 ± 0.02 | −0.14 ± 0.08 | 0.88 ± 0.06 |
| 17 Jan | TACd | −0.92 ± 0.04 | −0.29 ± 0.06 | −0.62 ± 0.04 | −0.53 ± 0.06 | 0.54 ± 0.04 |
| 17 Jan | TACn | −0.39 ± 0.11 | −0.47 ± 0.11 | +0.08 ± 0.02 | −0.86 ± 0.14 | −0.10 ± 0.03 |
| 19 Jan | MHD | +0.70 ± 0.19 | +0.75 ± 0.18 | −0.05 ± 0.09 | +0.56 ± 0.31 | (R_on − R_off only +0.51 ± 0.32) |
| 19 Jan | TACd | −0.53 ± 0.14 | +0.20 ± 0.14 | −0.73 ± 0.04 | +0.02 ± 0.17 | 1.03 ± 0.26 |
| 19 Jan | TACn | −0.36 ± 0.04 | +0.02 ± 0.04 | −0.37 ± 0.02 | +0.02 ± 0.05 | 1.07 ± 0.15 |

**What the swap shows** (measured; seed 42; two days, two sites, winter).
- *Within noise of R_off:* the swap brought R there at three entries: 17 January Mace
  Head, and 19 January Tacolneston by day and at night.
- *About half-way:* at 17 January Tacolneston by day. Of the remainder, 0.54 ± 0.04 is
  removed and −0.53 ± 0.06 is left.
- *No effect at 19 January Mace Head* (−0.05 ± 0.09). The pre-registration expected
  "about 0 rather than +0.70%" there, and the swap did nothing. That entry's R_on − R_off
  is only 1.6 SE, a fair caveat, but in substance the prediction failed there.
- *Not counted: 17 January Tacolneston at night.* The swap did nothing there either
  (+0.08 ± 0.02). It is unresolved, because its R_on did not reproduce with seed 1042
  (−0.07% ± 0.10%).
- *Other layers.* Where it acted, the swap also removed most of the option's 40–1,000 m
  deficit and its 1–5 km excess. At 17 January Mace Head the 1–5 km R falls from +4.12%
  to +1.02% (`tables2_first4.md`).
- *m_b amplitude is ruled out as the cause* (the second review's derivation, §b of
  `review2/REVIEW.md`):
  - m_b is 2.4–2.9% smaller on 240 levels;
  - a linear response to that is at most 0.12% of the footprint, 3–10 times less than
    the swap's 0.37–1.09%;
  - the effect does not scale with the entry's m_b difference.
- *Values against assignment rule.* So the 40-level cloud diagnosis **together with its
  assignment to levels** carries most of the remainder at three entries and about half at
  a fourth. Whether the 240-level *values* or the level-assignment *rule* is responsible
  is what runs C and D decide (below). Until then the cause is not established.

**Runs C and D: values or assignment rule?** (measured; 17 January, seed 42, option on,
40 levels, one hold 05:30–05:44 on 20 December; prediction committed before the run, b7b97be;
identity of every wrapper mode tested in `tests/test_convdays_diagnosis_swap.py`.)
- *C* (`--variant diag240rule`): the 240-level fires and m_b, with the scheme's own rule
  for base and top. The base is the run's own LCL index; the top is the first 40-level at
  or above the 240-level buoyancy crossing. Offline, the tops agree with the run's own in
  90% of columns and are two or more levels lower in 7%.
- *D* (`--variant diag240mb`): the run's own fires, base and top, with the 240-level m_b
  (0.976 of the run's own, on average).

| receptor | R_on | R_swap (nearest rule) | R_C (own rule) *(20 Dec)* | R_D (m_b only) *(20 Dec)* | share of the swap's change: C | D |
|---|---|---|---|---|---|---|
| MHD | −1.23 ± 0.07 | −0.16 ± 0.08 | −1.11 ± 0.07 | −1.13 ± 0.07 | 0.11 ± 0.01 | 0.10 ± 0.01 |
| TACd | −0.92 ± 0.04 | −0.29 ± 0.06 | −0.77 ± 0.04 | −0.85 ± 0.04 | 0.23 ± 0.02 | 0.10 ± 0.02 |
| TACn | −0.39 ± 0.11 | −0.47 ± 0.11 | −0.61 ± 0.10 | −0.43 ± 0.11 | (swap change only +0.08) | |

(Paired differences, jackknife: R_C − R_on is +0.12 ± 0.01 at Mace Head and +0.14 ± 0.02 by
day; R_C − R_swap is −0.95 ± 0.03 and −0.48 ± 0.04.)

**Outcome.**
- *Mace Head.* C is close to R_on: it moves 0.12 points of the swap's 1.07. So the
  240-level values under the scheme's own rule remove about a tenth of the remainder. The
  nearest-level assignment rule does the rest, about 89% of the swap's change.
- *Tacolneston by day.* The values account for 23% and the rule for 77%.
- *Mace Head, amplitude.* D moves Mace Head by +0.10 ± 0.01 points, within the predicted
  0.15. The whole effect of the values at Mace Head is the 2.4% smaller m_b: C and D agree
  there.
- *Pre-stated criteria.* C is not within 2 paired SE of R_on, since the paired SE is only
  0.01. It is far from R_swap, so the outcome is the "between" case, with the rule
  dominant.
- *Scope.* One day and one seed. 19 January was rerun afterwards (below), and there the
  values carry more.
- *What it means* (argued):
  - On 17 January the option-on remainder is mostly a matter of assigning the cloud base
    and top to 40-level host cells. The scheme takes the first level above; the remainder
    falls when they go to the nearest cell by height.
  - The LCL pressure is the same on both grids. So the swap's cloud base equals what the
    cheap candidate below would give, which assigns the run's own LCL height to the
    nearest cell.
  - The swap therefore estimates that candidate's effect on 17 January better than a
    reference-grid diagnosis's. This is argued, not tested: the top in the swap still came
    from the 240-level crossing.

**Runs C and D on 19 January** (measured; seed 42, option on, 40 levels, against the
existing 19 January 240-level option-on run; one hold 07:46–08:00 on 20 December;
prediction committed before the run, 20cce13; reproduced from the raw records).

| receptor | R_on | R_swap | R_C (own rule) *(20 Dec)* | R_D (m_b only) *(20 Dec)* | share of the swap's change: C | D |
|---|---|---|---|---|---|---|
| MHD | +0.70 ± 0.19 | +0.75 ± 0.18 | +0.84 ± 0.17 | +0.80 ± 0.17 | (swap change only −0.05 ± 0.09) | |
| TACd | −0.53 ± 0.14 | +0.20 ± 0.14 | −0.15 ± 0.13 | −0.48 ± 0.14 | 0.52 ± 0.03 | 0.07 ± 0.02 |
| TACn | −0.36 ± 0.04 | +0.02 ± 0.04 | −0.22 ± 0.04 | −0.32 ± 0.04 | 0.35 ± 0.03 | 0.10 ± 0.02 |

- *Against the prediction:* the split case. C is neither within 2 paired SE of R_on nor of
  R_swap at either Tacolneston entry. The expected share for C (0.1–0.3, from 17 January)
  was **missed**: 0.52 by day and 0.35 at night. D is within the predicted 0.15 points
  (+0.05 and +0.04).
- *On 19 January the values carry more:* about half the swap's effect by day and a third at
  night. The assignment rule carries the rest, 48% and 65%.
- *Mace Head* stays uninformative: the swap did not move it.

**Two days, four informative entries** (measured; seed 42; 17 January Mace Head and
Tacolneston by day, 19 January Tacolneston by day and at night):

| part of the swap's change | 17 Jan MHD | 17 Jan TACd | 19 Jan TACd | 19 Jan TACn | range | mean |
|---|---|---|---|---|---|---|
| carried by the 240-level values (C) | 0.11 | 0.23 | 0.52 | 0.35 | 0.11–0.52 | 0.30 |
| of which m_b amplitude (D) | 0.10 | 0.10 | 0.07 | 0.10 | 0.07–0.10 | 0.09 |
| carried by the assignment rule (1 − C) | 0.89 | 0.77 | 0.48 | 0.65 | 0.48–0.89 | 0.70 |

(Each share has a jackknife SE of 0.01–0.03, so the scatter is between entries, not noise.)

- *The rule carries about two-thirds on average.* That is the nearest-level assignment of
  base and top in place of the first level above (measured).
- *The scatter is large and runs by day:* 0.77–0.89 on 17 January, 0.48–0.65 on 19 January.
- *The values' part is not amplitude.* m_b alone gives a steady 0.07–0.10. The rest of the
  values' part (0.01–0.45) comes from which columns fire and how far up the cloud goes on
  240 levels.
- *So "most of the remainder lies in the assignment rule" holds on 17 January only.* Over
  both days the rule is the larger part in all four entries, and about half at 19 January
  Tacolneston by day. Two days, one seed, winter.

**For a fix, two candidates** (argued). Either one changes the 240-level reference
too, so both grids would be rerun with the option on, and the remainder re-measured.
- *A reference-grid diagnosis:* diagnose the cloud on a fixed fine grid or ERA5's own
  levels, and map base, top and detrainment onto the transport grid's cells.
  - It needs a second regrid of four fields (t, q, p, height) per hour. The 240-level
    window is 1.3 GB against 0.22 GB.
  - The swap estimates only one design of this kind: a 240-level reference with
    nearest-level assignment.
- *Assigning base and top by interpolated height:* the LCL from p_lcl, the top from the
  buoyancy crossing, each to the nearest host cell.
  - It needs no second met read.
  - It is untested as such. In the swap the whole cloud-base change was this assignment,
    and runs C put 48–89% of the swap's effect on the assignment rule over four entries
    on two days (mean 70%). It is the cheaper candidate, and on this evidence it would
    remove the larger part of the remainder, though not all of it.

**The non-convective day, 25 January** (measured; seed 2042; south-westerly flow; index
0.0024 and 0.0018, ranked 29th of 29 at Mace Head).

| receptor | production R *(20 Dec)* | option on R *(20 Dec)* | option vs production, 40 levels | 40 on vs 240 production |
|---|---|---|---|---|
| MHD | **+0.17 ± 0.03** | **−0.21 ± 0.03** | **−0.88 ± 0.02** | **−0.71 ± 0.03** |
| TACd | **+0.46 ± 0.05** | **+0.17 ± 0.05** | **−0.75 ± 0.04** | **−0.29 ± 0.06** |
| TACn | **+0.44 ± 0.04** | **−0.29 ± 0.04** | **−1.98 ± 0.04** | **−1.55 ± 0.04** |

- *Production.*
  - At Mace Head R is the smallest of the five days: +0.17%, against +0.43% to +4.39%
    on the convective days.
  - At Tacolneston by day it is +0.46%, against +0.52% to +0.79%: a little smaller,
    but not by much.
  - At Tacolneston at night it is +0.44%, as large as the largest convective-day value.
  - So the expectation that the error is larger on convective days (check (c)) holds
    at Mace Head, holds weakly at Tacolneston by day, and fails at night.
  - With R_off of up to +0.38% on 17 and 19 January, 25 January's Tacolneston errors
    are of the size that non-convective causes give.
- *The option's own shift on 40 levels* is smaller than on the convective days at Mace
  Head and by day (−0.88% and −0.75%). At night it is −1.98%, larger than on any
  convective day. At 240 levels it is −0.50%, −0.46% and −1.27%. The
  day with the month's lowest index is not free of convection. Columns fire in 40–51% of
  the upwind sector on 25 January (70–90% on 17 January), with a mean m_b about a sixth
  of 17 January's (`ventilation.json`). Even so, the option moves the night-time
  footprint by 2%.
- *Against X2* (committed beforehand: |Δ_on| < 1.5% and |R_prod|, |R_on| < 0.5% at
  all three receptor-times):
  - |R_prod| < 0.5%: met at all three (+0.17%, +0.46%, +0.44%).
  - |Δ_on| < 1.5%: met at Mace Head and Tacolneston by day, **missed at night**
    (−1.98%).
  - |R_on| < 0.5%: met at all three (−0.21%, +0.17%, −0.29%).
  - |R_on| − |R_prod| (jackknife): +0.03 ± 0.05 at Mace Head, −0.29 ± 0.04 by day,
    −0.16 ± 0.07 at night. The option does not make the grid error larger on this day.

**29 January and the five-day distribution, as of the second phase.** Only the 40-level
29 January production run had been made. The rest followed in the third phase (below).
Over 15 entries (with 25 January), production median +0.46%, mean |R| 0.83%. Option on:
median −0.36%, mean |R| 0.47%; |R_on| > |R_prod| in 7 of 15. Per receptor over the five days, production: Mace Head +1.50% (SE over days 0.76),
Tacolneston by day +0.64% (0.06), at night +0.13% (0.18). One non-convective day
cannot stand for January. The selection still leans convective: index ranks 1, 3, 4,
11 and 29 of 29.

**Third phase, 20 December 04:41–07:00 UTC** (holds in `logs2/holds.log`, queue
`logs2/driver12.sh` and `driver13.sh`; the lock had one other user).

**Item 4: does the negative night-time production entry reproduce?** (measured; 18 January,
seed 5042, 40 and 240 levels; expectation committed in 5840d08 before the run.)

| receptor | R, seed 42 | R, seed 5042 *(20 Dec)* | difference / combined SE |
|---|---|---|---|
| MHD | +1.48 ± 0.05 | +1.50 ± 0.05 | +0.3 |
| TACd | +0.75 ± 0.15 | +1.12 ± 0.12 | +1.9 |
| TACn | −0.52 ± 0.12 | −0.73 ± 0.12 | −1.2 |

- *The expectation is met:* the second seed is within 2 combined SE.
- *The two seeds together* give −0.63% ± 0.08% at night. That is 7 member SE below 0,
  and 3.7 SE with SECHECK's factor of 2 at Tacolneston. By the pre-stated criterion the
  night-time sign change is **established**: production R at Tacolneston 06 UTC is
  negative on 18 January and positive on 19 January (+0.44% ± 0.04%).
- *The cause is not convection.* Convection off at 240 levels on 18 January (below) gives
  R_off = −0.93% ± 0.10% at night.

**Item 2: the convective share on four days** (measured; convection off at 240 levels on 15
and 18 January, seed 42, paired with the existing 40-level convection-off runs).

| day | receptor | R_prod | R_off *(15, 18 Jan: 20 Dec)* | R_prod − R_off (jackknife) |
|---|---|---|---|---|
| 17 Jan | MHD | +1.04 ± 0.05 | −0.02 ± 0.04 | +1.06 ± 0.06 |
| 19 Jan | MHD | +4.39 ± 0.21 | +0.18 ± 0.17 | +4.21 ± 0.29 |
| 15 Jan | MHD | +0.43 ± 0.06 | +0.05 ± 0.06 | +0.38 ± 0.07 |
| 18 Jan | MHD | +1.48 ± 0.05 | −0.01 ± 0.03 | +1.49 ± 0.07 |
| 17 Jan | TACd | +0.67 ± 0.05 | +0.24 ± 0.04 | +0.43 ± 0.07 |
| 19 Jan | TACd | +0.79 ± 0.15 | +0.18 ± 0.18 | +0.61 ± 0.19 |
| 15 Jan | TACd | +0.52 ± 0.08 | +0.28 ± 0.08 | +0.24 ± 0.13 |
| 18 Jan | TACd | +0.75 ± 0.15 | −0.17 ± 0.15 | +0.91 ± 0.20 |
| 17 Jan | TACn | +0.23 ± 0.12 | +0.38 ± 0.08 | −0.15 ± 0.15 |
| 19 Jan | TACn | +0.44 ± 0.04 | −0.01 ± 0.03 | +0.45 ± 0.05 |
| 15 Jan | TACn | +0.06 ± 0.05 | −0.10 ± 0.06 | +0.15 ± 0.08 |
| 18 Jan | TACn | −0.52 ± 0.12 | −0.93 ± 0.10 | +0.41 ± 0.16 |

- *Mace Head.* Convection carries all of the production error on all four days: R_off
  runs from −0.02% to +0.18%.
- *Tacolneston by day.* It carries half to all: +0.24% to +0.91%, with R_off from −0.17%
  to +0.28%.
- *Tacolneston at night.* Mixed:
  - all of it on 19 January;
  - none on 17 January;
  - nothing distinct on 15 January;
  - on 18 January a convective +0.41% sits on a non-convective −0.93%.
- *The reading "convection carries most of the grid error"* holds at Mace Head and
  Tacolneston by day on four days. It does not hold at night.
- *Against check (a)* (|R_off| at least half of |R_prod| at Mace Head or Tacolneston by day
  on a convective day would count against). On 15 January at Tacolneston by day, R_off
  (+0.28%) is about half of R_prod (+0.52%). Elsewhere it is not met.

**15 January, second seed** (measured; option on, seed 4042, 40 and 240 levels).

| receptor | R_on, seed 42 | R_on, seed 4042 *(20 Dec)* | difference / combined SE |
|---|---|---|---|
| MHD | −0.42 ± 0.08 | −0.38 ± 0.05 | +0.4 |
| TACd | −0.07 ± 0.09 | +0.04 ± 0.06 | +1.1 |
| TACn | −0.26 ± 0.04 | −0.26 ± 0.04 | +0.1 |

- *X5* (second seed within 2 combined SE in at least 5 of 6 entries): 8 of the 9 R
  entries with a second seed meet it. These are 17 January option on, 15 January option
  on and 18 January production; the exception is 17 January at night (2.2 SE).
- *So the member SE is realistic* for R on these three cases, with one marginal
  exception. This does not change SECHECK's factor for pooling across receptor-times.

**29 January** (measured; weakly convective; seed 3042; 40 and 240 levels, production and
option on).

| receptor | R_prod *(20 Dec)* | R_on *(20 Dec)* | Δ_on, 40 levels | Δ_on, 240 levels | abs(R_on) − abs(R_prod) |
|---|---|---|---|---|---|
| MHD | +0.02 ± 0.07 | −1.09 ± 0.08 | −2.22 ± 0.06 | −1.12 ± 0.05 | +1.07 ± 0.12 |
| TACd | +0.56 ± 0.11 | +0.25 ± 0.10 | −0.89 ± 0.08 | −0.58 ± 0.08 | −0.31 ± 0.12 |
| TACn | +0.08 ± 0.11 | +0.01 ± 0.10 | −0.22 ± 0.03 | −0.16 ± 0.03 | −0.07 ± 0.10 |

*Against the per-case expectation* (Mace Head between X1 and X2, Tacolneston as X2):
- R_prod at Mace Head +0.2% to +1.5%: **missed** (+0.02%: no production grid error).
- Δ_on at Mace Head −2% to −4%: met (−2.22%).
- Tacolneston |R_prod| < 0.5%: met at night; by day +0.56% ± 0.11%, missed by less than
  1 SE.
- Tacolneston |Δ_on| < 1.5%: met.

*New:* at Mace Head the option **creates** a grid error where production has none.
R_on is −1.09%, so |R_on| − |R_prod| = +1.07 ± 0.12 points.
- Option on, the 40-level grid moves the footprint by twice as much as the 240-level grid
  (Δ_on −2.22% against −1.12%).
- This is the same signature as 17 January Mace Head (Δ_on −4.79% against −2.60%), on a
  day with a lower convective index (rank 11 at Mace Head).
- It is by far the largest entry where the option worsens the error. The next is
  +0.25 ± 0.07 at 17 January Tacolneston by day.

**The distribution over six days** (first seeds, 0–40 m R, %; `tables3.md`):

| variant | n | min | median | max | mean | mean abs |
|---|---|---|---|---|---|---|
| production, four convective days | 12 | −0.52 | +0.59 | +4.39 | +0.86 | 0.94 |
| production, six days *(20 Dec)* | 18 | −0.52 | +0.45 | +4.39 | +0.67 | 0.73 |
| option on, four convective days | 12 | −1.23 | −0.41 | +0.70 | −0.41 | 0.53 |
| option on, six days *(20 Dec)* | 18 | −1.23 | −0.32 | +0.70 | −0.34 | 0.47 |
| convection off, four convective days | 12 | −0.93 | +0.02 | +0.38 | +0.01 | 0.21 |

- *How often the option is worse:* |R_on| > |R_prod| in 8 of 18 entries.
- *Mean |R|:* 0.73% (production) against 0.47% (option on).
- *Without 19 January Mace Head:* 0.51% against 0.46%, and RMS 0.62% against 0.58%.
- *So over six January days the option's typical grid error is about the size of
  production's* once the single large production entry is set aside (measured). It has
  the opposite sign in most entries.

| receptor (six days) | production mean (SE over days) | range | option on mean (SE over days) | range |
|---|---|---|---|---|
| MHD | +1.25 (0.67) | +0.02 to +4.39 | −0.37 (0.29) | −1.23 to +0.70 |
| TACd | +0.62 (0.05) | +0.46 to +0.79 | −0.31 (0.20) | −0.92 to +0.25 |
| TACn | +0.12 (0.15) | −0.52 to +0.44 | −0.33 (0.09) | −0.70 to +0.01 |

**What this does and does not change** (argued unless marked).
- *The convective share* is now measured on four days (measured, table above):
  - all of the production error at Mace Head;
  - half to all by day at Tacolneston;
  - mixed at night.
  This replaces "measured on two days only" in §7.
- *The night-time production sign change* is established on 18 January (two seeds).
  There, the non-convective part of R is negative.
- *Where the remainder comes from.* Over two days (four entries), the assignment of base
  and top to 40-level cells carries 48–89% of the swap's effect (mean 70%). The 240-level
  values carry 11–52%, of which m_b amplitude is 7–10% (runs C and D).
- *The option is not a fix for the grid error.* It changes the error's sign in most
  entries. On 29 January at Mace Head it creates a −1.1% error where production had none.
  The candidate fix to test is the cheap one above: assign base and top by interpolated
  height, rerun both grids. It needs a `src/` change.

**Third phase, GPU and memory.**
- 8 holds, 105.8 min, the longest 18.2 min. All runs returned 0.
- With phase 2: 163.1 of 172 min.
- 240-level runs peaked at 28.5–29.8 GiB RSS; the host's peak was 30.3 GiB, under 36 GiB.
- driver12 was stopped by PID at 04:58, during its first hold (that sweep kept running);
  driver13 replaced it to put C and D next. No hold was cut.
- Every queued command ran, so there are none not run.

## 8. Cloud base and top by interpolated height (task CLOUDHT)

**The human has not decided to adopt this option, nor `mass_consistent_layers` (§6).**
Both stay off by default.

**The question.** Task CONVDAYS (§7) found that, with `mass_consistent_layers` on, most
of the remaining 40-vs-240-level error moved when base and top were assigned to the
40-level cells differently. The question here is whether an unbiased, continuous
assignment removes the larger part of that remainder.

The option is `convection.emanuel.cloud_level_assignment: interpolated`
([convection.md §5](../convection.md), decision 0045, proposed):
- the base sits at the interpolated LCL;
- the top sits at the first zero of the interpolated buoyancy, searched from the base;
- fractional cells entrain and detrain.

An independent review (22 Dec) showed that this is two changes: the partial cells, and
the search from the base. After it a third value, `interpolated_skip`, was added: the
partial cells with the default's search. The two changes are compared below ("the two
changes separated").

The derivation, the expectations (E1–E6) and what would count against them were
committed before any particle run, in
[dev/agent/progress/CLOUDHT.md](../../dev/agent/progress/CLOUDHT.md) (16:43 UTC,
21 Dec). Records are in `$GLIDE_AGENT_OUTPUTS/CLOUDHT/` (`records/`, `logs/`, `tests/`,
`offline_17_19.*`, `tables.*`). Every ± is a member-based standard error over 16
paired releases from one seed. The Tacolneston 185 m errors may be about 2× too small
(§7). No conclusion rests on one entry under 3 SE.

**What the derivation said** (derived; progress file §1):
- Today's rule puts the effective base and top within ±½ cell of the true ones, and they
  are unbiased; the mean detrainment height is ⅙ cell high.
- The CONVDAYS swap used the nearest level. Its base and top are ½ cell low on average,
  so the swap moved the cloud three times as far as today's bias.
- Expectation E1, from the brief's hypothesis and that bias: R moves toward 0 by 20–50% of
  the convective remainder R_mcl − R_off, not by the swap's 54–107%.

**Design checks** (measured; `tests/test_convection_cloud_level_assignment.py`; 29
tests in the first version, 55 now (4 of them CUDA-only), with both fractional values in each operator test):
- conservation and row sums on 400 random columns, for every application, in both
  directions, with `mass_consistent_layers` on and off;
- the exact well-mixed test: real January columns, worst bin 0.011–0.023% after one
  event; tolerance 0.2% per event, as in §6;
- continuity as the LCL sweeps several levels. The largest step change is 1.7× (40
  levels) and 1.9× (240) the median; today's rule jumps by max |ΔP| 0.49 and 0.95,
  with a median step of 0;
- convergence to today's rule, 40 → 960 levels;
- the updraft's source and destination cells;
- added after the review:
  - B at the LCL swept through zero, 40 levels: `interpolated_skip` is continuous
    (ratio 1.7); `interpolated` jumps by max |ΔP| 0.31 and fails the same check
    (asserted);
  - a deep cloud (about 270 m to 9.1 km) that each fractional value diagnoses itself,
    well mixed on 40 and 240 levels;
  - CPU/CUDA agreement with the option on, both fractional values (passes;
    `logs/cuda_tests2.log`):
    - float64: ξ to 1e-9 of a level, matrices to 1e-6 relative;
    - float32: matrices with mcl's tolerances, ξ to 1e-3 of a level.

    The first version asked 1e-4 of a level in float32 and failed on ξ_t by 1.2e-4
    (relative 4.6e-6; `logs/cuda_tests_first.log`). I then derived the float32 bound
    (float32 buoyancy, slope 1e-4 to 1e-3 per level near its zero) and added the
    float64 case. The bound was set after the failure, so it is disclosed here.

With the option off, outputs are bit-identical:
- the CPU smoke golden;
- 234 seeded digests of the whole convection path against main (mcl on and off,
  3 applications, 40 and 80 levels);
- the CUDA smoke golden with `GLIDE_COMPILE=1` and `OMP_NUM_THREADS=8`: 0 cells differ,
  endpoints identical (`logs/golden_cuda_compiled.log`).

**A behaviour change beyond the rounding** (measured; `logs/depth_probe.py`, receptor
box, 17 and 19 Jan 12 UTC):
- Emanuel's code, and today's rule, start the top search one level above the base, so a
  negatively buoyant first level is skipped. `interpolated` tests B from the base;
  `interpolated_skip` does not.
- The parcel is negatively buoyant at the LCL in 32% (17 Jan) and 51–58% (19 Jan) of
  firing columns. Under the option these become one-cell clouds. Today's clouds there are
  shallow too: median 89 m on 40 levels, 17 m on 240.
- On 40 levels, today's top lies more than 200 m above the option's in 14–17% of firing
  columns; on 240 levels in 0.7–6.6%.
- Skipping one level skips a deeper layer on the coarser grid, so the skip is a grid
  dependence of the cloud top, and `interpolated` removes it. But one-level clouds are
  not new (the review's `geom.json`):
  - the default already makes them in 30–79% of firing columns on these days;
  - `interpolated` raises the one-cell fraction on 40 levels by 3 (17 Jan) to 19
    (29 Jan) points;
  - on 240 levels the rules agree within 6 points.

  How much of the footprint shift this carries is measured below ("the two changes
  separated").

**Offline (step 4, before the particle results)** (measured; `analysis.py
cloudht-offline`; 60 columns per window, 4 windows per receptor-day, the same columns
for every rule):
- The option puts the base at the same height on both grids: medians agree within 3 m.
  Today's rule agrees within 10 m. The nearest rule is 30–70 m low on 40 levels.
- It changes the 40-level per-event lift V of 0–40 m air by at most 0.5% of V; the
  nearest rule raises V by 7–9%.
- The grid difference V40 − V240 (+0.3 to +1.1 × 10⁻³) shrinks in 3 of 6 receptor-days
  and grows in 2.
- With the ⅙-cell bias gone, the 40-level mean detrainment height falls (17 Jan Mace Head:
  1,223 → 1,177 m). It moves away from the 240-level value (1,301 m) on 17 Jan and toward
  it on 19 Jan.

I first read this as "small effect" and revised E1 downward (committed before any
particle result). That was wrong:
- V is the backward transfer *out of* 0–40 m, which is the reverse subsidence. It barely
  depends on the cloud.
- The footprint depends on where lofted air goes, and no one-event layer summary
  predicted the sign of the particle-run shift.

**What ran** (measured; holds in `logs/holds.log`, queue in `logs/driver1.sh` and `driver3.sh`):
- 16 members × 20,000 particles, 48 h back, 60 s step, 32 sub-steps, January store.
- The option and `mass_consistent_layers` both on, on 40 and 240 levels.
- Seeds: 17 Jan 1042, 19 Jan 42, 29 Jan 3042, 25 Jan 2042. Each arm pairs by member with
  the existing mcl-only arm of the same day and seed. 19 Jan reuses the seed-42 records,
  and for 17 Jan the production 240-level arm, convection off and the swap exist only at
  seed 42; they are marked † and are not paired with the other arms.
- GPU: eight holds through the shared wrapper, 102 min in all: six particle-run holds of
  12–19 min, the compiled CUDA golden (21 min), and one failed in 0 s (`logs/holds.log`).
- After the review: `interpolated_skip` on 40 levels (17/19/29 Jan, one hold, 18.2 min)
  and on 240 levels (29, 19, 17 Jan, 11.9, 12.5 and 12.5 min), plus the CPU/CUDA tests
  (two holds of 15 and 14 s). 55.6 GPU-minutes in this round, 158 in all.

**R, 0–40 m footprint, 40 against 240 levels** (measured; `$GLIDE_AGENT_OUTPUTS/CLOUDHT/tables.md`,
which also has the layers, concentration and age bands):

| day (seed) | receptor | interpolated | interpolated_skip | mcl only | production | convection off | diagnosis swap | ΔR = interp − mcl (jackknife) | share of R_off − R_mcl removed |
|---|---|---|---|---|---|---|---|---|---|
| 17 Jan (1042) | MHD | **-0.59 ± 0.05** | **-0.63 ± 0.05** | **-1.10 ± 0.05** | **+1.21 ± 0.11**† | -0.02 ± 0.04† | -0.16 ± 0.08† | **+0.51 ± 0.03** | **+47 ± 4**† |
| 17 Jan (1042) | TACd | **-0.49 ± 0.07** | **-0.50 ± 0.07** | **-0.86 ± 0.06** | **+0.73 ± 0.09**† | **+0.24 ± 0.04**† | **-0.29 ± 0.06**† | **+0.37 ± 0.03** | **+34 ± 3**† |
| 17 Jan (1042) | TACn | -0.11 ± 0.10 | -0.12 ± 0.10 | -0.07 ± 0.10 | +0.31 ± 0.23† | **+0.38 ± 0.08**† | **-0.47 ± 0.11**† | -0.04 ± 0.02 | -9 ± 6† |
| 19 Jan (42) | MHD | +0.35 ± 0.21 | +0.36 ± 0.21 | **+0.70 ± 0.19** | **+4.39 ± 0.21** | +0.18 ± 0.17 | **+0.75 ± 0.18** | -0.34 ± 0.12 | +67 ± 41 |
| 19 Jan (42) | TACd | -0.10 ± 0.12 | **-0.41 ± 0.13** | **-0.53 ± 0.14** | **+0.79 ± 0.15** | +0.18 ± 0.18 | +0.20 ± 0.14 | **+0.43 ± 0.04** | **+61 ± 20** |
| 19 Jan (42) | TACn | **-0.17 ± 0.04** | **-0.23 ± 0.04** | **-0.36 ± 0.04** | **+0.44 ± 0.04** | -0.01 ± 0.03 | +0.02 ± 0.04 | **+0.19 ± 0.02** | **+54 ± 10** |
| 29 Jan (3042) | MHD | **-0.74 ± 0.07** | **-0.80 ± 0.07** | **-1.09 ± 0.08** | +0.02 ± 0.07 | — | — | **+0.35 ± 0.03** | — |
| 29 Jan (3042) | TACd | +0.30 ± 0.12 | +0.33 ± 0.12 | +0.25 ± 0.10 | **+0.56 ± 0.11** | — | — | +0.05 ± 0.05 | — |
| 29 Jan (3042) | TACn | -0.02 ± 0.10 | -0.01 ± 0.10 | +0.01 ± 0.10 | +0.08 ± 0.11 | — | — | -0.03 ± 0.02 | — |
| 25 Jan (2042) | MHD | +0.03 ± 0.03 | — | **-0.21 ± 0.03** | **+0.17 ± 0.03** | — | — | **+0.23 ± 0.03** | — |
| 25 Jan (2042) | TACd | **+0.26 ± 0.06** | — | **+0.17 ± 0.05** | **+0.46 ± 0.05** | — | — | **+0.09 ± 0.02** | — |
| 25 Jan (2042) | TACn | +0.02 ± 0.05 | — | **-0.29 ± 0.04** | **+0.44 ± 0.04** | — | — | **+0.31 ± 0.04** | — |

ΔR is R with the option minus R with mcl only. Its SE is the jackknife over the 16
members, with the four arms paired. The share removed is ΔR / (R_off − R_mcl).
- *17 Jan:* R_off comes from the unpaired seed-42 arms (†).
- *The share's SE* now includes the denominator's error, its two R taken as independent:
  47 ± 4 and 34 ± 3 on 17 Jan; 67 ± 41, 61 ± 20 and 54 ± 10 on 19 Jan.
- *19 Jan:* the two R are paired at one seed, so this overstates the SE.
- The first version of this page gave the SE from ΔR alone (47 ± 3, 34 ± 2, 61 ± 5,
  54 ± 6).

**The mcl-only arms were run on older main commits** (CONVDAYS at b8c6da8, src tree
4f323cb4b9; CONVFIX's 19 Jan arms at 6a43143, src tree 0a892ed8ae). Main has gained
options since then, all off by default, and `emanuel.py` is unchanged between those
commits and 369e676.

Check (measured; `logs/defaultpath_oldmain_check.txt`): the mcl-only variant was rerun
small on CPU from each old src and from this branch. Each run had 2 members × 2,000
particles, 6 h, 40 levels, the 19 Jan seed-42 and 17 Jan seed-1042 cases. The records
are identical in every observable, every setting and the sub-step exceedances; only the
peak RSS differs. So ΔR across those commits compares the same default-path code. This
was not checked on the GPU, at 48 h or on 240 levels.

**The option's own shift** (option against mcl only, the same grid, paired; 0–40 m):

| entry | 40 levels | 240 levels |
|---|---|---|
| 17 Jan Mace Head | **+0.57 ± 0.03** | **+0.06 ± 0.02** |
| 17 Jan Tacolneston day | **+0.44 ± 0.03** | **+0.06 ± 0.02** |
| 19 Jan Tacolneston day | **+0.45 ± 0.03** | +0.02 ± 0.02 |
| 19 Jan Tacolneston night | **+0.20 ± 0.02** | +0.01 ± 0.01 |
| 19 Jan Mace Head | −0.16 ± 0.09 | +0.18 ± 0.08 |
| 29 Jan Mace Head | **+0.42 ± 0.03** | +0.06 ± 0.02 |
| 25 Jan Mace Head | **+0.20 ± 0.02** | −0.03 ± 0.02 |
| 25 Jan Tacolneston day | **+0.09 ± 0.02** | −0.00 ± 0.02 |
| 25 Jan Tacolneston night | **+0.33 ± 0.03** | +0.01 ± 0.02 |
| the other three | within ±0.05 | within ±0.11 |

Where the 0–40 m footprint rises, the 1–5 km footprint falls. On 40 levels that is
−1.67 ± 0.04 (17 Jan Mace Head), −1.41 ± 0.06 (19 Jan Tacolneston day) and −0.47 ± 0.04
(29 Jan Mace Head). The 40–1,000 m layer moves with 0–40 m.

**The two changes separated** (review of PR #119; measured; variant
`interpolated_skip`, the partial cells with the default's top search, 40 levels, the same
seeds, `logs/driver5.sh`). The 17 Jan record is identical in every observable to the
review's own variant run, which used an independent two-line patch. Expectations X1–X3
were committed before the code and the runs (progress file §2b).

| entry | 40-level shift, `interpolated` vs mcl | partial cells (`interpolated_skip` vs mcl) | starting the search at the base (`interpolated` vs `interpolated_skip`) | share of the shift from the search |
|---|---|---|---|---|
| 17 Jan Mace Head | **+0.57 ± 0.03** | **+0.54 ± 0.03** | **+0.04 ± 0.00** | 7% |
| 17 Jan Tacolneston day | **+0.44 ± 0.03** | **+0.40 ± 0.03** | **+0.04 ± 0.01** | 9% |
| 19 Jan Tacolneston day | **+0.45 ± 0.03** | **+0.13 ± 0.02** | **+0.32 ± 0.02** | 71% |
| 19 Jan Tacolneston night | **+0.20 ± 0.02** | **+0.14 ± 0.02** | **+0.06 ± 0.01** | 30% |
| 29 Jan Mace Head | **+0.42 ± 0.03** | **+0.32 ± 0.03** | **+0.09 ± 0.01** | 21% |
| 19 Jan Mace Head | −0.16 ± 0.09 | −0.16 ± 0.09 | −0.00 ± 0.00 | — |
| 17, 29 Jan Tacolneston (3) | within ±0.05 | within ±0.03 | within ±0.02 | — |

So neither change alone carries the shift in general:
- *Partial cells* carry most of it on 17 Jan (91–93%) and on 29 Jan Mace Head (79%).
- *Starting the search at the base* carries most of it on 19 Jan at Tacolneston by day
  (71%), and 30% at night.

This withdraws the first version's argued claim that the skip's removal was "the larger
candidate". It was wrong on 17 and 29 Jan and right only for 19 Jan Tacolneston by day.

R for the three settings (measured; mcl on in all three; every arm at the day's seed,
paired by member):

| entry | mcl only | `interpolated` | `interpolated_skip` | variant vs `interpolated` on 240 levels |
|---|---|---|---|---|
| 17 Jan Mace Head | **−1.10 ± 0.05** | **−0.59 ± 0.05** | **−0.63 ± 0.05** | −0.00 ± 0.00 |
| 17 Jan Tacolneston day | **−0.86 ± 0.06** | **−0.49 ± 0.07** | **−0.50 ± 0.07** | +0.04 ± 0.02 |
| 17 Jan Tacolneston night | −0.07 ± 0.10 | −0.11 ± 0.10 | −0.12 ± 0.10 | −0.02 ± 0.01 |
| 19 Jan Mace Head | **+0.70 ± 0.19** | +0.35 ± 0.21 | +0.36 ± 0.21 | +0.00 ± 0.00 |
| 19 Jan Tacolneston day | **−0.53 ± 0.14** | −0.10 ± 0.12 | **−0.41 ± 0.13** | +0.00 ± 0.00 |
| 19 Jan Tacolneston night | **−0.36 ± 0.04** | **−0.17 ± 0.04** | **−0.23 ± 0.04** | −0.00 ± 0.00 |
| 29 Jan Mace Head | **−1.09 ± 0.08** | **−0.74 ± 0.07** | **−0.80 ± 0.07** | **+0.03 ± 0.01** |
| 29 Jan Tacolneston day | +0.25 ± 0.10 | +0.30 ± 0.12 | +0.33 ± 0.12 | +0.00 ± 0.01 |
| 29 Jan Tacolneston night | +0.01 ± 0.10 | −0.02 ± 0.10 | −0.01 ± 0.10 | +0.00 ± 0.00 |

Against X1–X3 (committed before the variant's code):
- X1 (17 Jan): met.
- X2: met at 29 Jan Mace Head (−0.80; 79% of the shift kept), 19 Jan Tacolneston at
  night (−0.23), 19 Jan Mace Head (+0.36) and 29 Jan Tacolneston. **Not met at 19 Jan
  Tacolneston by day**: −0.41, outside −0.35 to −0.05. The variant keeps 29% of the
  shift there, so most of it is the search from the base.
- X3: met. On 240 levels the two values differ by at most 0.04 (17 Jan Tacolneston by
  day, 2 SE).

**Which value the evidence favours, criterion by criterion** (not a recommendation;
the choice, and whether to adopt either, is the human's):
- *Continuity:* `interpolated_skip`. It has no jump as B at the base crosses zero on 40
  levels; `interpolated` jumps by 0.31 there (both tested). Both keep the partial cells'
  continuity in the LCL and the buoyancy crossing. The variant keeps the default's
  switches at B(i_b + 1) and as the LCL crosses a level, which `interpolated` removes.
  On 240 levels all three rules jump in the review's sweep.
- *FLEXPART fidelity:* `interpolated_skip`. It keeps the search from ICB + 1 (decisions
  0031, 0034). `interpolated` lets B at the LCL, which FLEXPART's trigger tolerates up to
  0.9 K cold, decide a zero-depth cloud.
- *Grid error R:* `interpolated`. Its |R| is smaller by:
  - 0.04 at 17 Jan Mace Head;
  - 0.06 at 19 Jan Tacolneston at night and at 29 Jan Mace Head;
  - 0.31 at 19 Jan Tacolneston by day.

  Elsewhere the two are within 0.03. It is not known
  whether this is a better cloud or a compensation: on 240 levels the two give the same
  R, and on 40 levels `interpolated`'s zero-depth clouds imitate what the fine grid's
  thin skipped layer does.

**By particle age** (measured): ΔR is zero below 3 h. It builds over 12–24 h and beyond
24 h, for example on 17 Jan at Mace Head +0.65 ± 0.06 and +0.94 ± 0.05, and on 29 Jan at
Mace Head +0.71 ± 0.05 and +0.72 ± 0.10. That fits a change in how far up convection
carries air, which surface-released particles meet only after hours.

**Against the expectations** (committed at 16:43, before any run):
- E1: the R ranges are met in 3 of the 4 informative entries. 19 Jan Tacolneston by day
  is outside its range (−0.10 against −0.4 to −0.15). E1's own share criterion (20–50% of
  the remainder) is met in 2 of 4: 47% and 34% on 17 Jan, but 61% and 54% on 19 Jan.
- E2: met for 17 Jan Tacolneston at night. For 19 Jan Mace Head, ΔR is −0.34 ± 0.12,
  above 0.2 but under 3 SE.
- E3 (29 Jan): met. Mace Head moves from −1.09 to −0.74, reduced but not removed;
  production there is +0.02.
- E4 (committed as "in every entry"): **not met.** At 19 Jan Mace Head the 240-level
  shift, +0.18 ± 0.08, exceeds the 40-level −0.16 ± 0.09. At 29 Jan Tacolneston by day
  and at night it fails formally, within noise. In the 6 entries with a resolved 40-level
  shift, the 240-level shift is about a tenth of it.
- E5: met (+0.57 and +0.42 at Mace Head).
- Neither stated test settles the hypothesis. The brief's says the option removes the
  larger part of the remainder: it removes less than half in 2 of the 4 informative
  entries (47%, 34%), against the "3 of 4" that would have counted against it. Mine
  against the derivation (R within 2 SE of the swap's R on 17 Jan) is not met either: the
  swap's −0.16 and −0.29 at seed 42 lie more than 2 SE from −0.59 and −0.49.
- The offline revision of E1, made before any particle result, was wrong (above).

**25 January** (weak convection; measured):
- The option moves R from −0.21 to **+0.03 ± 0.03** at Mace Head and from −0.29 to
  +0.02 ± 0.05 at Tacolneston at night.
- At Tacolneston by day it moves R from +0.17 to **+0.26 ± 0.06**: ΔR is +0.09 ± 0.02,
  so |R| grows.
- E6 (every shift under 0.3) is narrowly missed at Tacolneston at night: shift
  +0.33 ± 0.03, ΔR +0.31 ± 0.04.

**What it would change in default footprints**, adopted together with
`mass_consistent_layers` (measured; against production at the same seed, 40 levels,
0–40 m):

| entry | both options | mcl only |
|---|---|---|
| 17 Jan Mace Head | **−4.28 ± 0.04** | **−4.83 ± 0.04** |
| 17 Jan Tacolneston day | **−2.58 ± 0.04** | **−3.00 ± 0.04** |
| 17 Jan Tacolneston night | **−1.54 ± 0.04** | **−1.51 ± 0.03** |
| 19 Jan Mace Head | **−6.24 ± 0.22** | **−6.09 ± 0.18** |
| 19 Jan Tacolneston day | **−1.89 ± 0.05** | **−2.33 ± 0.04** |
| 19 Jan Tacolneston night | **−1.55 ± 0.03** | **−1.75 ± 0.03** |
| 29 Jan Mace Head | **−1.81 ± 0.06** | **−2.22 ± 0.06** |
| 29 Jan Tacolneston day | **−0.95 ± 0.11** | **−0.89 ± 0.08** |
| 29 Jan Tacolneston night | **−0.23 ± 0.03** | **−0.22 ± 0.03** |
| 25 Jan Mace Head | **−0.68 ± 0.03** | **−0.88 ± 0.02** |
| 25 Jan Tacolneston day | **−0.66 ± 0.03** | **−0.75 ± 0.04** |
| 25 Jan Tacolneston night | **−1.66 ± 0.05** | **−1.98 ± 0.04** |

So on 40 levels the option gives back up to 0.55 points of mcl's fall in the 0–40 m
footprint. Most of mcl's effect, the placement correction, remains.

**Conclusions** (each labelled). This is not a recommendation to adopt either option or
either fractional value. They are about `interpolated` unless named; the variant's are
above.
- *Does it reduce the 40-level grid error?* Mostly (measured). Whether it removes the cause is
  not shown.
  - *Direction.* On 40 levels it raises the 0–40 m footprint by 0.09–0.57% in 8 of 12
    entries and lowers it in none by a resolved amount. The 240-level arms move by at
    most 0.18.
  - The shift tracks the mcl-only error: Pearson −0.93 over the 12 entries; OLS shift ≈
    −0.40 · R_mcl + 0.09% (the review's `shift_vs_R.txt`). So it is mostly an
    error-proportional correction with a small upward offset, not a constant upward
    shift. The entries are not independent (three per day), so this is suggestive.
  - *Where mcl-only R is negative and resolved* (7 entries): |R| falls in all 7, by
    0.19–0.51 points, or 34–61% of the convective remainder where that is known
    (17 and 19 Jan).
  - *Where it is positive* (4 entries): the largest, 19 Jan Mace Head, falls from +0.70
    to +0.35 (shift −0.16 ± 0.09; ΔR 2.8 SE). Two do not move. One moves the wrong way:
    25 Jan Tacolneston by day, +0.17 → +0.26 (shift +0.09 ± 0.02).
  - *Where mcl-only R is within noise* (17 and 29 Jan Tacolneston at night, 29 Jan
    Tacolneston by day): R changes by at most 0.05.
  - Twelve entries on four days is not a typical-case statement.
- *29 January, Mace Head:* the error that mcl creates (−1.09%, where production has
  +0.02%) falls to −0.74% ± 0.07%. It is not removed.
- *Where the change comes from* (measured):
  - Almost all of it is on the 40-level grid; the 240-level arms move by at most 0.18.
  - It appears only at particle ages over 3 h, and it lowers the 40-level 1–5 km
    footprint.
  - The split between the option's two changes (table above) varies by entry. Partial
    cells carry 79–93% of the shift on 17 Jan and on 29 Jan Mace Head. Starting the top
    search at the base carries 71% on 19 Jan at Tacolneston by day.
- *Footprints, if adopted with mcl* (measured, table above): on 40 levels the 0–40 m
  footprint is 0.4–0.6 points less low than with mcl alone at Mace Head (17 and 29 Jan)
  and Tacolneston by day, and 0.1–0.3 on 25 Jan. Elsewhere it is within ±0.2. The 1–5 km
  footprint is up to 1.9 points less high.
- *Cost* (measured): none resolved (below).
- *What remains unexplained:*
  - R with both options is still −0.6% (17 Jan Mace Head), −0.5% (17 Jan Tacolneston by
    day) and −0.7% (29 Jan Mace Head), all resolved. That is outside the convection-off R
    (−0.02%, +0.24%, none run on 29 Jan).
  - The index-linear detrainment profile is a different function of height on the two
    grids. Offline it moves the mean detrainment height by about 120 m between the grids
    on 17 Jan at Mace Head (derived and measured, `offline_17_19.md`). It is the next
    candidate and was not tested.
  - The swap's R on 17 Jan (−0.16, −0.29, seed 42) is closer to zero than the option's.
    So the 240-level diagnosis carries something the option does not: m_b amplitude, by
    §7, or the detrainment shape.

**Gates with the option on** (measured; the option and `mass_consistent_layers` forced on
as defaults by `scripts/validation/allon/allon_plugin.py`, `ALLON_OPTIONS=conv,cloudht`,
which also counts that the option's code ran):
- *Convection well-mixed tests.* 28 passed, 0 failed, and the option ran in all 28. Exact
  operator, so there is no noise:
  - synthetic columns: at most 0.009% per event in any bin, 0.014% after five events;
  - real January columns: 0.009% per event and 0.077% after five (in 0–10 m);
  - long-run limit: 1.5 × 10⁻⁴;
  - tolerance: 0.2% per event.
  - *Caveat (review):* 8 of these 28 are the synthetic tests of
    `test_convection_mass_layers.py`. They prescribe i_lcl and i_lnb, which the option
    does not read, so forced on they test the column's own one-cell cloud, not their deep
    cloud. Added since: a deep cloud (about 270 m to 9.1 km) that each fractional value
    diagnoses itself (`test_diagnosed_deep_cloud_stays_well_mixed`; passes, 8 cases).
- *The rest of `tests/test_convection*.py`.* 18 fail with both options forced on, against
  10 with `mass_consistent_layers` alone. The 8 extra are:
  - 2 that pin the default;
  - 4 that write i_lcl and i_lnb into the column state, which the option does not read;
  - 2 on a 12-level synthetic column, where the parcel is at −0.01 K at the first level
    above the LCL. Today's skip of that level lets the cloud reach 11 km; the option
    gives a one-cell cloud (above).
- *Slow tier* (`GLIDE_SLOW_TESTS=1`, the HALFKICK/ALLON selection, `tests/slow_tier.sh`,
  1 h 46 min): 13 passed, 4 failed. The option's code, and mcl's, ran in 0 of the 17
  tests, because convection is off in all of them. Three steady reciprocity cases fail:
  - [convective_surface]: sum ratio 1.0089;
  - [convective_above_h]: agreement 0.894 against 0.90;
  - [stable_surface].

  [substep-error.md](substep-error.md) records the same 0.894 failure, and sum failures
  at these cases, on code bit-identical to main with the default `drift_displacement:
  full`; ALLON passed them with `half` on. `straddling_stencil` failed in ALLON too.
  None of the four is attributable to this option.
- *Gaps (review):*
  - No gate exercises the option with particles: the slow tier builds no convection
    scheme, and the particle runs above are evidence, not gates.
  - No particle-ensemble well-mixed test exists with convection and the option on.
  - Both gaps are listed in decision 0045 as required before adoption.

**Cost** (measured; `logs/cost_probe.txt`):
- CPU, one window: `column_state` +2%; the transition matrices within noise.
- The 40-level particle runs took 1,086–1,096 s with three per hold, against
  1,060–1,076 s for the comparable mcl-only holds (shared node; not resolved).
- 240-level runs: 707–759 s against 710–780 s for the mcl-only runs; peak host RSS
  29.0–29.2 GiB against 29.2–29.8 GiB (one run each; not resolved).
- No host synchronisation added; convection runs eagerly outside the compiled step.

## Appendix: working details of task A5A-GRID

Moved here from `dev/agent/progress/A5A-GRID.md` when that file was cut to a
summary (task CONVFIX); nothing below is new.

**The prediction for the closure, written before any particle run (argued;** written
about 20:15 UTC on 18 Dec, after a 3-window test of the offline script at 40 levels had
shown mean K in every band above 2 km within 3% of the floor). With
l ≈ 100 m, l²S is about 10–50 m² s⁻¹ for any realistic shear, so K sits at the
0.1 m² s⁻¹ floor wherever Ri ≥ 0.25 and jumps to O(1–50) m² s⁻¹ in thin layers
where Ri < 0.25. A coarser grid takes the gradients over a wider span, which
smooths the shear and N² maxima that set Ri < 0.25, so it should have fewer
sub-critical points and less mean K. On a grid finer than ERA5 the centred
difference returns the native segment's gradient except within one grid spacing
of an ERA5 level, so the fields should converge. ERA5's spacing below 5 km is
reached at about 80 levels; above 5 km (278 m at 5 km) 80 levels are still
coarser, so some change was expected up to about 160 levels aloft. A particle
above h takes σ_w and T_Lw interpolated separately, so the K it sees between
levels is (lerp σ_w)² · lerp T_Lw.

**Two more columns of the closure table of §1** (mean K in m² s⁻¹, share of
points more than 5% above the floor in brackets; `offline/ft_closure_grids.json`):

| grid | 9–14 km | h+300 m to h+1 km |
|---|---|---|
| 40 | 0.101 (4.3%) | 0.155 (1.3%) |
| 80 | 0.108 (1.4%) | 0.189 (0.9%) |
| 160 | 0.138 (0.5%) | 0.212 (0.7%) |
| 240 | 0.150 (0.4%) | 0.220 (0.7%) |

**The harness check (measured).** `run_grid.py --variant closure --levels 40`
reproduced A5's record `realmet_L40_dt060_n032_p20000x16_h48_cuda_s42` member by
member: every per-member observable (layers, rings, age bands, concentration;
3 receptors × 16 members) identical, largest relative difference 0.0 (tolerance
stated before the run: 10⁻⁶). It used the January 2024 store only, where A5's
script globbed both EUROPE stores, and 57 of 57 met windows from A5's cache.

**GPU holds of A5A-GRID** (one run per hold of the shared lock, `timeout -k 30
1500` inside; `logs/holds.log`; no run stopped, no hold above 25 min, host memory
below 35 GB):

| run | hold (s) | wall (s) | peak host RSS (GiB) |
|---|---|---|---|
| closure 40 (reproduction) | 800 | 792 | 6.4 |
| const 40 / 240 | 727 / 748 | 717 / 739 | 6.5 / 28.8 |
| ref40 240 | 718 | 710 | 28.5 |
| noconv 40 / 160 / 240 | 807 / 741 / 756 | 797 / 732 / 747 | 6.2 / 20.6 / 28.2 |
| FLEXPART-style (74) | 796 | 787 | 10.4 |
| cellconv 40 / 160 / 240 | 734 / 742 / 758 | 724 / 734 / 749 | 6.5 / 20.3 / 30.0 |
| total | 8,327 (2.31 h) | | |

*Provenance note.* The convection switch (commit f9777f1, default off) landed
while the `const` 40-level run was in flight, so that record names f9777f1's
tree although its process imported 625e5e4's code; the two differ only by the
default-off switch.

**More measured pairs (16 members, paired).**
- Variant (b) minus production, of the two 40-vs-240 ratios (jackknife over
  members): MHD 0–40 m +0.09% ± 0.05%, 1–5 km −0.13% ± 0.11%; TACd 0–40 m
  +0.04% ± 0.06%; TACn 0–40 m +0.15% ± 0.13%, concentration +0.29% ± 0.09%.
- Variant (b) against production at the same grid, TACn 0–40 m: −0.52% ± 0.10%
  (40 levels) and −0.67% ± 0.10% (240).
- TACn 1–5 km, 40 vs 240: production −2.30% ± 0.14%, (a) −1.84% ± 0.16%, (b)
  −2.12% ± 0.16%, no convection −1.03% ± 0.11%.
- No convection against production at the same grid, 0–40 m: TACd −0.12% ±
  0.09% (40) and +0.30% ± 0.09% (240); TACn −0.59% ± 0.18% and −0.74% ± 0.24%.
- Placement only against production at the same grid, MHD 1–5 km: +13.6% ±
  0.1% (40) and +6.9% ± 0.1% (240).
- Placement only, 40 vs 160 levels: MHD 0–40 m −1.47% ± 0.08% (production
  +0.64% ± 0.04%); TACd −0.98% ± 0.06% (production +0.50% ± 0.05%); TACn
  −0.22% ± 0.10%.
- FLEXPART-style grid against 40 / 80 / 160 / 240 levels, concentration: TACd
  −0.16% / +0.14% / +0.30% / +0.47%; TACn +0.22% / +0.01% / +0.10% / −0.03%.
- The first offline probe (`conv-offline`, superseded) also counted 40–200 m
  (+2.48%, +1.82%, +1.55%, +1.44% per event on 40, 80, 160, 240 levels) and the
  share of particles moved per event (3.2%, 5.1%, 7.4%, 8.7%).

**The default-path check of A5A-GRID (measured).** CPU smoke golden comparison
at b545c84 (both private switches present and off): bit-identical, 0 footprint
cells differ, endpoints identical (log
`golden-compare/smoke_mhd_single_release-cpu-2026-12-18T232249Z.log`; 10:27 wall,
8.4 GB). Full CPU suite at f9777f1: 971 passed, 35 skipped.

## Regenerating

From the worktree root, with `PYTHONPATH=src` and the project venv;
`$O = $GLIDE_AGENT_OUTPUTS/A5A-GRID`, `$C = $GLIDE_AGENT_OUTPUTS/CONVFIX`. Task
CONVFIX consolidated the scripts into one runner, `run_grid.py`, and one
analysis module, `analysis.py` (each with `--help`). Every old command maps to a
new one with the same arguments and output (checked: `tables` byte-identical;
`conv-columns`, `conv-offline`, `conv-wellmixed-true`, `conv-profile` and
`flexpart-grid` identical on the windows rerun; `ft-closure` identical to the old
script at the same code and within 10⁻¹² of the 18 December record):

| A5A-GRID command | now |
|---|---|
| `ft_offline.py OUT …` | `analysis.py ft-closure OUT …` |
| `conv_offline.py OUT …` (superseded probe) | `analysis.py conv-offline OUT …` |
| `conv_wellmixed_true.py OUT …` | `analysis.py conv-wellmixed-true OUT …` |
| `conv_columns.py [OUT]` | `analysis.py conv-columns [OUT]` |
| `conv_profile.py OUT …` | `analysis.py conv-profile OUT …` |
| `flexpart_grid.py OUT` | `analysis.py flexpart-grid OUT` |
| `tables.py RECORDS A5_RECORDS …` | `analysis.py tables RECORDS A5_RECORDS [--extra $C/records] …` |
| `run_grid.py OUT --variant V …` | unchanged (`ft_variants.py` folded in) |
| `sweep.sh OUT LOG V:L …` | `run_grid.py sweep OUT LOG V:L …` |

```
G=scripts/validation/grid_sensitivity
python $G/analysis.py ft-closure $O/offline/ft_closure_grids.json --every-hours 6
python $G/analysis.py conv-offline $O/offline/conv_grids.json --every-hours 6   # superseded reference
python $G/analysis.py conv-wellmixed-true $O/offline/conv_wellmixed_true.json
python $G/analysis.py conv-columns $O/offline/conv_columns.json
PYTHONPATH=src:$O/review python $O/review/bl_retention.py 20240117T1200 [fix]   # the review's script
python $G/analysis.py flexpart-grid $O/grids/flexpart.json
# GPU, one run per hold of the shared lock (each 12-14 min):
python $G/run_grid.py sweep $O/records $O/logs closure:40 const:40 const:240 \
    ref40:240 noconv:40 noconv:240 closure:file=$O/grids/flexpart.json noconv:160
python $G/analysis.py tables $O/records $GLIDE_AGENT_OUTPUTS/A5/records/realmet \
    --out-json $O/tables.json --out-md $O/tables.md
# Task CONVFIX (§6):
python $G/analysis.py wellmixed $C/offline/wellmixed_real.json --max-columns 50
python $G/analysis.py diagnosis $C/offline/diagnosis_on_rebuilt_pressure.json
python $G/analysis.py pick-case $C/offline/pick_case.json
python $G/run_grid.py sweep $C/records $C/logs convfix:40 convfix:240 convfix:160
python $G/run_grid.py OUT --variant closure --case jan19 --levels 40 --prefetch --own-cache DIR  # met, CPU
python $G/run_grid.py sweep $C/records $C/logs --case jan19 --own-cache DIR closure:40 convfix:40 closure:240 convfix:240
python $G/analysis.py convfix-tables --records $C/records --out-json $C/tables.json --out-md $C/tables.md
# Task CONVDAYS (§7); $D = $GLIDE_AGENT_OUTPUTS/CONVDAYS, DIR = a met cache of your own:
python $G/analysis.py pick-days $D/offline/pick_days.json
python $G/run_grid.py OUT --variant closure --case jan15 --levels 40 --prefetch --own-cache DIR  # met, CPU; also
#   --levels 240, and --case jan18, jan25, jan29 (a 240-level prefetch needs up to 33 GB of host memory)
# GPU; jobs joined by + share one hold (40 levels only); @case and %seed per job:
python $G/run_grid.py sweep $D/records $D/logs --own-cache DIR --seed 1042 --threads 3 closure:40+convfix:40
python $G/run_grid.py sweep $D/records $D/logs --own-cache DIR --seed 1042 convfix:240
python $G/run_grid.py sweep $D/records $D/logs --own-cache DIR --threads 2 \
    closure:40@jan15+convfix:40@jan15+noconv:40@jan15 closure:40@jan18+convfix:40@jan18+noconv:40@jan18 \
    convfix:40@jan15%1042+closure:40@jan15%1042+closure:40@jan25 convfix:40@jan25+closure:40@jan29+convfix:40@jan29
python $G/run_grid.py sweep $D/records $D/logs --own-cache DIR closure:240@jan15 convfix:240@jan15 \
    closure:240@jan18 convfix:240@jan18 closure:240@jan25 convfix:240@jan25 noconv:240@jan15 noconv:240@jan18 \
    closure:240@jan29 convfix:240@jan29
python $G/analysis.py ventilation $D/offline/ventilation.json --days 17,19,15,18,25,29 --max-columns 40 \
    --cache-dirs /scratch/u6za/chxmr.u6za/glide-A5-metcache,DIR,/scratch/u6za/chxmr.u6za/CONVFIX/metcache
# the queue above was cut by the deadline: §7 "What ran" lists the runs made
python $G/analysis.py convdays-tables --days 17,19,15,18 --ventilation $D/offline/ventilation.json \
    --out-json $D/tables.json --out-md $D/tables.md   # record paths need no particular working directory
# Second phase (20 Dec), records2 and logs2; the runs made (queue in logs2/driver*.sh):
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 4 diag240:40+diag240:40@jan19
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 3 \
    closure:40@jan25%2042+convfix:40@jan25%2042+closure:40@jan29%3042
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 8 closure:240@jan25%2042 convfix:240@jan25%2042
python $G/analysis.py convdays-tables --extra-records $D/records2 --days 17,19,15,18 \
    --ventilation $D/offline/ventilation.json --out-json $D/tables2_first4.json --out-md $D/tables2_first4.md
python $G/analysis.py convdays-tables --extra-records $D/records2 --seeds 25:2042,29:3042 --days 17,19,15,18,25 \
    --ventilation $D/offline/ventilation.json --out-json $D/tables2.json --out-md $D/tables2.md
# Third phase (20 Dec), the runs made (queue in logs2/driver12.sh and driver13.sh):
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 3 \
    closure:40@jan18%5042+convfix:40@jan29%3042+convfix:40@jan15%4042
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 4 diag240rule:40+diag240mb:40
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 8 closure:240@jan18%5042 \
    noconv:240@jan18 noconv:240@jan15 closure:240@jan29%3042 convfix:240@jan29%3042 convfix:240@jan15%4042
python $G/analysis.py convdays-tables --extra-records $D/records2 --seeds 25:2042,29:3042 \
    --second-seeds 17:1042,15:4042,18:5042 --days 17,19,15,18,25,29 \
    --ventilation $D/offline/ventilation.json --out-json $D/tables3.json --out-md $D/tables3.md
# 19 January C and D (queue logs2/driver14.sh), then the same table as tables4:
python $G/run_grid.py sweep $D/records2 $D/logs2 --own-cache DIR --threads 4 diag240rule:40@jan19+diag240mb:40@jan19
python $G/analysis.py convdays-tables --extra-records $D/records2 --seeds 25:2042,29:3042 \
    --second-seeds 17:1042,15:4042,18:5042 --days 17,19,15,18,25,29 \
    --ventilation $D/offline/ventilation.json --out-json $D/tables4.json --out-md $D/tables4.md
# Task CLOUDHT (§8); $H = $GLIDE_AGENT_OUTPUTS/CLOUDHT; read-only caches: A5's, CONVFIX's, CONVDAYS's:
RO="--ro-cache /scratch/u6za/chxmr.u6za/CONVFIX/metcache --ro-cache /scratch/u6za/chxmr.u6za/CONVDAYS/metcache"
python $G/analysis.py cloudht-offline $H/offline_17_19.json --days 17,19 --max-columns 60 \
    --cache-dirs /scratch/u6za/chxmr.u6za/glide-A5-metcache,/scratch/u6za/chxmr.u6za/CONVFIX/metcache \
    --out-md $H/offline_17_19.md
# GPU through the shared wrapper (--gpu-hold), one hold per job; the queue as run is $H/logs/driver1.sh:
python $G/run_grid.py sweep $H/records $H/logs --own-cache DIR $RO --gpu-hold $GLIDE_AGENT_OUTPUTS/gpu_hold.sh \
    --threads 4 cloudht:40@jan17%1042+cloudht:40@jan19%42+cloudht:40@jan29%3042
python $G/run_grid.py sweep $H/records $H/logs --own-cache DIR $RO --gpu-hold $GLIDE_AGENT_OUTPUTS/gpu_hold.sh \
    --threads 8 cloudht:240@jan17%1042 cloudht:240@jan19%42 cloudht:240@jan29%3042
python $G/run_grid.py sweep $H/records $H/logs --own-cache DIR $RO --gpu-hold $GLIDE_AGENT_OUTPUTS/gpu_hold.sh \
    --threads 8 cloudht:40@jan25%2042 cloudht:240@jan25%2042
# the variant interpolated_skip (review of PR #119; queue as run: $H/logs/driver5.sh, which
# wrote the same commands into its own holds):
python $G/run_grid.py sweep $H/records $H/logs --own-cache DIR $RO --gpu-hold $GLIDE_AGENT_OUTPUTS/gpu_hold.sh \
    --threads 4 cloudhtskip:40@jan17%1042+cloudhtskip:40@jan19%42+cloudhtskip:40@jan29%3042
python $G/run_grid.py sweep $H/records $H/logs --own-cache DIR $RO --gpu-hold $GLIDE_AGENT_OUTPUTS/gpu_hold.sh \
    --threads 8 cloudhtskip:240@jan29%3042 cloudhtskip:240@jan19%42 cloudhtskip:240@jan17%1042
# the default path on the mcl-only arms' commits (CPU, small): run_grid.py OUT --variant convfix
#   --levels 40 --case jan19 --seed 42 --n-particles 2000 --members 2 --hours 6 --device cpu,
#   from each old commit's src and from this branch; compare the records' observables
A=$GLIDE_AGENT_OUTPUTS
python $G/analysis.py cloudht-tables --records $H/records \
    --extra-records $A/CONVDAYS/records,$A/CONVDAYS/records2,$A/CONVFIX/records,$A/A5/records/realmet,$A/A5A-GRID/records \
    --skip-missing-dirs --days 17,19,29,25 --out-json $H/tables.json --out-md $H/tables.md
# gates with the option on (CPU): $H/tests/slow_tier.sh, and
ALLON_OPTIONS=conv,cloudht PYTHONPATH=src:scripts/validation/allon python -m pytest -p allon_plugin \
    -s tests/test_convection_mass_layers.py tests/test_convection_cloud_level_assignment.py -k well_mixed
```

The `cellconv` runs (placement only) need task A5A-GRID's private switch, which
task CONVFIX removed: rerun them from main at 0d98143. Their records stay and
enter every table. The met windows come from A5's cache (read only); the
FLEXPART-style grid's and the 19 January case's windows are read from the January
2024 store once.
