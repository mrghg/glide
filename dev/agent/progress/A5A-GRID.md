# A5A-GRID — A5a item 5: does the free-troposphere closure explain the vertical-grid sensitivity?

- status: PR OPEN #102 (draft; runs in progress)
- queue: A   model: claude-opus-5-5   branch: agent/A5A-grid (stacked on agent/A5-convergence, draft PR #98)
- started: 2026-12-18   updated: 2026-12-18
- scope: A5a item 5 only (items 1–4, the sub-step error, are another agent's). No default,
  no production behaviour and not the vertical grid are changed. January 2024 EUROPE store only.
- plan:
  1. Write down how the closure computes its fields and predict its grid dependence (below),
     then check offline on A5's saved met windows (no particle run):
     `scripts/validation/grid_sensitivity/ft_offline.py`.
  2. Private test-only hook in `HannaScheme._free_trop_fields` (class attribute
     `_ft_fields_override`, default `None`; no configuration key), used by the study's run
     script for two variants: (a) the closure's stack computed on the 40-level grid and
     interpolated linearly in height to the run's grid; (b) a constant free-troposphere
     diffusivity (K = 0.1 m² s⁻¹, the closure's floor; T_Lw = 100 s, the closure's fallback;
     σ_w = σ_uv = 0.0316 m s⁻¹). Bit-identity test and CPU smoke golden comparison for the
     default path.
  3. Reproduce A5's 40-level record (`realmet_L40_dt060_n032_p20000x16_h48_cuda_s42`) with this
     build, then rerun the grid comparison (40, 80, 160, 240 levels; A5's seeds, counts and
     scripts; one run holds all three receptors) for each variant. Variant (a) at 40 levels is
     the default path by construction (reference grid = run grid), so its 40-level point is the
     reproduction run.
  4. If the closure does not explain it: one switch at a time (only as time allows).
  5. FLEXPART-style grid (model-level heights at one reference column): only as time allows.
  - GPU runs: A5 measured ~1,100 s wall per 48 h grid run (16 × 20,000 particles × 3
    receptors) and peak host RSS 6.1 / 11.6 / 21.1 / 29.5 GiB at 40 / 80 / 160 / 240 levels,
    device 1.8–5.3 GiB. Estimate per run: 20 min, same memory (variant (a) adds one 40-level
    window on the host, < 1 GiB). Stop at 40 min or twice the memory. 1 + 3 + 4 = 8 runs,
    ~2.5 GPU-hours, one run per GPU hold (≤ 25 min).
- done:
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none so far
- incidents:
  - (GLIDE, convection) `EmanuelReducedConvection._redistribute_particles` places a mover uniformly in [z(dest−1), z(dest)], the interval below its destination level, while the layer masses and the host-layer assignment are centred on the levels (FLEXPART `redist` places it between the half levels). Effect: a well-mixed ensemble is not kept well mixed; one hourly event raises the 0–40 m share in a firing column by +3.9% to +4.8% depending on the grid (measured offline, `offline/conv_grids.json`); `docs/convection.md` says "within the destination layer". The tests check stationarity of the layer masses under the matrix, not of particle positions after placement, so nothing caught it. Caught by reading the code while looking for grid-level dependence (this task). Not fixed here. Measured size in the particle runs (switch `_place_in_mass_cell`, paired, 16 members): the production placement raises the Mace Head 0–40 m footprint by 4.8% on the 40-level default grid (Tacolneston 185 m: 3.0% by day, 1.6% at night) and the Mace Head 1–5 km footprint is 13.6% lower; every production footprint with `convection.scheme: emanuel_reduced` is affected. Needs its own task and decision record; the CPU golden fixtures would change.
- question:
- handled:
  - in-session: 2026-12-18 the operator (via the coordinating session) assigned A5a item 5
    only, to run unattended overnight, stacked on PR #98; report due 00:30 UTC 19 Dec.

## Step 1: how the closure builds its fields, and the prediction (written before any run)

Written 2026-12-18 ~20:15 UTC from `src/lpdm/turbulence/hanna.py` (`_free_trop_fields`,
`free_trop_diffusivity`, `free_trop_sigma_TL`, `_vertical_gradient`, `_column_turbulence`,
`_vertical_coefficients`) and `src/lpdm/vertical_grid.py` / `met_reader.py`
(`compute_agl_regrid_weights`, `apply_agl_regrid`, `_resample_hour_to_agl`). Before writing it I
had seen only a 3-window test of the offline script at 40 levels (mean K in every band above
2 km within 3% of the 0.1 m² s⁻¹ floor).

**The meteorology on the grid.** ERA5 model levels (137 in the store; ~75 below 15 km) are
interpolated per column, linearly in height above ground, onto the run's AGL grid (sub-surface
levels excluded, constant extrapolation below the lowest and above the top model level). On a
grid finer than ERA5 the gridded profile is therefore ERA5's own piecewise-linear profile,
sampled; refinement adds no information, only more samples of the same line segments.

**The closure** (per window, at the window midpoint, on the grid, cached per window):

- θ = T (p₀/p)^κ with each column's own pressure on the grid (decision 0025);
- ∂θ/∂z, ∂u/∂z, ∂v/∂z by `_vertical_gradient`: centred differences over levels k−1 and k+1
  (a span of two grid spacings) using the grid heights; one-sided at the bottom and top levels;
- N² = (g/θ) ∂θ/∂z; S² = (∂u/∂z)² + (∂v/∂z)²; Ri = N² / max(S², 10⁻⁸ s⁻²);
- l = κz / (1 + κz/λ), λ = 100 m (so l ≈ 100 m above a few hundred metres);
- f(Ri) = (1 − Ri/0.25)² for 0 ≤ Ri < 0.25, √(1 − 16 Ri) for Ri < 0, 0 for Ri ≥ 0.25;
- K = l² √max(S², 10⁻⁸) f(Ri), clamped to [0.1, 50] m² s⁻¹;
- T_Lw = 0.5/N clamped to [1, 1000] s where N² > 10⁻⁶ s⁻², else 100 s; σ_w = √(K/T_Lw)
  (≥ 10⁻³); σ_uv = σ_w; T_Luv = T_Lw.

A particle above the boundary-layer height (ERA5 `blh` at its column, not a grid quantity)
takes σ_w and T_Lw trilinearly interpolated from this stack, separately, so the K it sees
between levels is (lerp σ_w)² · lerp T_Lw, and the drift is a ±1 m finite difference of σ_w² on
the free-troposphere side. The density drift's ∂ρ/∂z uses the same centred stencil.

**Prediction (argued).** With l ≈ 100 m, l²S is ~10–50 m² s⁻¹ for any realistic shear, so K
sits at the 0.1 floor wherever Ri ≥ 0.25 and jumps to O(1–50) in thin layers where Ri < 0.25:
the field is close to two-valued, and what matters is the volume fraction of sub-critical
layers. A coarser grid takes the gradients over a wider span, which smooths the shear maxima
(and inversion N² maxima) that set Ri < 0.25, so a coarse grid should have *fewer* sub-critical
points and less mean K. On a grid finer than ERA5, the centred difference returns the native
segment's gradient everywhere except within one grid spacing of an ERA5 level, so the fields
should *converge*, with differences between successive grids shrinking roughly as the grid
spacing (∝ 1/N) — not growing. ERA5's spacing below 5 km is reached at ~80 levels, but above
5 km (278 m at 5 km, coarser above) the 80-level grid is still coarser than ERA5, so some change
is expected up to ~160 levels aloft. Hence the prediction: the closure's fields change from 40
to 80 to 160 levels, mostly above 5 km and in a small volume fraction, and change little from
160 to 240. If that holds, the closure could explain part of the 40 → 160 difference but not
steps that *grow* from 120 → 160 → 240; the particle runs (variants (a) and (b)) are the test.

## Step 1 result: the closure's fields offline (no particle run)

*Measured* with `scripts/validation/grid_sensitivity/ft_offline.py` on A5's saved windows (9
windows, every 6 h from 2024-01-15 13 UTC to 2024-01-17 13 UTC, all 65,341 columns of the met
box, points above the column's ERA5 `blh` only), record
`outputs/agents/A5A-GRID/offline/ft_closure_grids.json`. K is what a particle sees,
(lerp σ_w)² · lerp T_Lw, on a common 10 m height axis. Cells: mean K (m² s⁻¹) averaged over the
windows, with the share of points more than 5% above the 0.1 floor in brackets.

| grid | 0–1 km | 1–2 km | 2–5 km | 5–9 km | 9–14 km | h to h+300 m | h+300 m to h+1 km | ∫K dz above h (m³ s⁻¹) |
|---|---|---|---|---|---|---|---|---|
| 40 | 0.224 (1.7%) | 0.120 (1.0%) | 0.102 (0.4%) | 0.101 (1.2%) | 0.101 (4.3%) | 0.145 (1.5%) | 0.155 (1.3%) | 1396 |
| 80 | 0.278 (1.4%) | 0.145 (0.6%) | 0.121 (0.3%) | 0.126 (0.5%) | 0.108 (1.4%) | 0.173 (0.9%) | 0.189 (0.9%) | 1627 |
| 160 | 0.306 (1.3%) | 0.165 (0.4%) | 0.140 (0.2%) | 0.150 (0.3%) | 0.138 (0.5%) | 0.195 (0.7%) | 0.212 (0.7%) | 1960 |
| 240 | 0.315 (1.2%) | 0.172 (0.4%) | 0.148 (0.2%) | 0.159 (0.3%) | 0.150 (0.4%) | 0.202 (0.7%) | 0.220 (0.7%) | 2089 |

Reading (*derived* from the table): the prediction holds in form. K sits at the 0.1 floor at
98–99.8% of free-troposphere points on every grid; the mean is carried by thin sub-critical
layers. Mean K rises with refinement and the increments shrink: just above h (h to h+300 m),
+0.028 ± 0.002 (40→80), +0.022 ± 0.002 (80→160), +0.007 ± 0.001 (160→240) m² s⁻¹ (mean ±
standard error over the 9 windows, paired by window). Aloft (above 5 km, where 80 levels is
still coarser than ERA5) the change continues to 240 but also slows. Nothing in the closure's
fields grows from 160 to 240; its change there is a third of the 80→160 change, while A5's
footprint step at Mace Head is +0.40% (160→240) against +0.53% (80→160, A5's two steps
combined). *Argued:* the closure's grid dependence is real but converging, and on its own is not
expected to explain a step that does not shrink. The particle runs (variants (a), (b)) are the
test.

## Step 4 (started early, offline): the convection scheme's use of levels

The CPU smoke log shows Emanuel convection displacing 15–18% of particles per hour in a
January case, so the convection scheme is the next candidate that works on grid levels. Read
from `src/lpdm/convection/emanuel.py`: (i) the layer masses are centred on the levels
(`_layer_masses_per_area`: half-way to each neighbour), and a particle's host layer is its
nearest level, but (ii) `_redistribute_particles` places a mover uniformly between level
`dest−1` and level `dest`, i.e. in the interval *below* its destination level, not in the cell
the layer mass describes (and at exactly z = 0 when `dest = 0`); FLEXPART's `redist`
(`conv_mod.f90`) places it between the half levels around the destination level. (iii) The
detrainment weights are linear in level *index* between LCL and LNB (`_detrainment_weights`),
so the detrainment profile in height changes with the grid's stretching; the stretched grids'
near-uniform region grows from ~67 m (40 levels) to ~800 m (240 levels).

*Measured* with `scripts/validation/grid_sensitivity/conv_offline.py`
(`outputs/agents/A5A-GRID/offline/conv_grids.json`): in up to 400 firing columns per window in a
box around the receptors (lon −20..10, lat 45..62; 9 windows), 8,000 particles per column placed
in proportion to air mass, moved once (one hour) with the production backward matrices and
`_redistribute_particles`. The 0–40 m count after / before − 1, mean ± standard error over the 9
windows:

| grid | production placement | placed in the layer-mass cell (computed in the script) | 40–200 m, production | particles moved |
|---|---|---|---|---|
| 40 | +4.84% ± 0.27% | +0.35% ± 0.09% | +2.48% | 3.2% |
| 80 | +4.35% ± 0.21% | +0.34% ± 0.07% | +1.82% | 5.1% |
| 160 | +3.90% ± 0.21% | +0.20% ± 0.07% | +1.55% | 7.4% |
| 240 | +3.87% ± 0.15% | +0.21% ± 0.09% | +1.44% | 8.7% |

The share of firing columns (73%) and the cloud-base flux (0.0110 → 0.0108 kg m⁻² s⁻¹) hardly
change with the grid. So the redistribution is not well mixed at the particle level: one hourly
event raises a well-mixed ensemble's 0–40 m share by ~4–5% in a firing column, and by less on
finer grids (*measured*, offline). This is a defect candidate (incidents), flagged, not fixed.
Whether it, or the index-linear detrainment, carries the footprint's grid dependence is for the
particle runs (`noconv` variant: production with `convection.scheme: none`).

## Harness check: A5's 40-level record reproduced

*Measured.* `run_grid.py --variant closure --levels 40` (this build: the hook present and off;
January 2024 store only, `data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr`, where A5's
script globbed both EUROPE stores; A5's met cache read only, 57 of 57 windows from it) gives
`outputs/agents/A5A-GRID/records/realmet_L40_dt060_n032_p20000x16_h48_cuda_s42.json`. Against
A5's record of the same name: every per-member observable (layers, rings, age bands,
concentration; 3 receptors × 16 members) is identical, largest relative difference 0.0
(tolerance stated before the run: 1e-6 relative per member, CUDA scatter order). Wall 792 s
(A5: 1,100 s), peak host RSS 6.4 GiB, device 1.8 GiB. So the variants below differ from
production only by their switch, and A5's records at 80, 120, 160 and 240 levels serve as
production at those grids.

## GPU holds (one run per hold, `flock` on the shared lock, `timeout -k 30 1500` inside)

Log: `outputs/agents/A5A-GRID/logs/holds.log`. Estimates before each run: 13–19 min, host RSS
6 / 12 / 21 / 30 GiB at 40 / 80 / 160 / 240 levels (A5's peaks; variant (a) adds < 1 GiB), 11 GiB
for the 74-level FLEXPART-style grid; a watchdog stops a run above 34 GiB. Order after the first
run was changed (in-session decision, recorded here): the endpoints (40 and 240) of variants (b)
and (a) first, then the convection runs of step 4 (`noconv`, after the offline convection probe
above), then 160, then the FLEXPART-style grid and the placement switch (`cellconv`) at 40 and
240. The 80-level points of the variants come last and may not fit the 2.5 GPU-hour budget.

Provenance note: `run_realmet.py` writes `provenance` (source SHA, `src_tree`) when a run ends.
Commit f9777f1 (the convection switch, default off) landed while the `const` 40-level run was
in flight, so that record names f9777f1's tree although its process imported 625e5e4's code;
the two differ only by the default-off switch.

## Variant (b): constant free-troposphere K on every grid — the sensitivity stays

*Measured.* Records `outputs/agents/A5A-GRID/records/realmet_L{40,240}_dt060_n032_p20000x16_h48_cuda_s42_ftconst.json`
(K = 0.1 m² s⁻¹, T_L = 100 s, σ_w = σ_uv = 0.0316 m s⁻¹ above the boundary layer, identical on
every grid; everything else production; A5's seeds, counts, members). 40 levels against 240,
paired by member (16 members), beside A5's production pair; "difference" is variant minus
production of the two ratios, standard error by jackknife over members (*derived*):

| receptor / observable | production (A5) 40 vs 240 | (b) constant K 40 vs 240 | difference |
|---|---|---|---|
| MHD / 0–40 m | +1.04% ± 0.05% | +1.13% ± 0.07% | +0.09% ± 0.05% |
| MHD / 1–5 km | −1.90% ± 0.10% | −2.03% ± 0.08% | −0.13% ± 0.11% |
| TACd / 0–40 m | +0.67% ± 0.05% | +0.71% ± 0.05% | +0.04% ± 0.06% |
| TACn / 0–40 m | +0.23% ± 0.12% | +0.38% ± 0.09% | +0.15% ± 0.13% |
| TACn / concentration | −0.24% ± 0.10% | +0.05% ± 0.08% | +0.29% ± 0.09% |

The variant against production at the same grid (paired): MHD 0–40 m +0.11% ± 0.04% at 40
levels, +0.02% ± 0.03% at 240; TACn 0–40 m −0.52% ± 0.10% and −0.67% ± 0.10%.

Reading: with the free-troposphere turbulence made identical on every grid, the 40-vs-240
difference at Mace Head and Tacolneston by day is unchanged within its standard error (Student's
t, 15 degrees of freedom: no difference exceeds 2.13 standard errors except TACn concentration).
The closure's whole effect on the Mace Head 0–40 m footprint is ~0.1%, a tenth of the grid
sensitivity. **The free-troposphere closure does not explain the vertical-grid sensitivity at
Mace Head or Tacolneston by day** (measured at the 40/240 endpoints; 80 and 160 not run for
this variant yet). At the stable night (TACn) the closure matters more (−0.5% to −0.7% on
0–40 m) and its grid dependence carries part of the concentration difference (+0.29% ± 0.09%).

## Variant (a): the closure's fields from the 40-level grid on every grid — the sensitivity stays

*Measured.* Record `outputs/agents/A5A-GRID/records/realmet_L240_dt060_n032_p20000x16_h48_cuda_s42_ftref40.json`
(the closure's stack built by the production method on the saved 40-level window of the same
hour, 56 distinct reference windows used, interpolated linearly in height to the 240 levels;
at 40 levels the variant is production by construction, so its 40-level point is the
reproduction run). Wall 710 s, peak RSS 28.5 GiB. 40 against 240 levels, paired by member (16):

| receptor / observable | production (A5) | (a) closure on 40 levels | (b) constant K |
|---|---|---|---|
| MHD / 0–40 m | +1.04% ± 0.05% | +1.04% ± 0.05% | +1.13% ± 0.07% |
| MHD / 1–5 km | −1.90% ± 0.10% | −1.88% ± 0.09% | −2.03% ± 0.08% |
| TACd / 0–40 m | +0.67% ± 0.05% | +0.72% ± 0.05% | +0.71% ± 0.05% |
| TACd / concentration | +0.63% ± 0.05% | +0.68% ± 0.05% | +0.68% ± 0.05% |
| TACn / 0–40 m | +0.23% ± 0.12% | +0.31% ± 0.12% | +0.38% ± 0.09% |
| TACn / concentration | −0.24% ± 0.10% | −0.02% ± 0.10% | +0.05% ± 0.08% |
| TACn / 1–5 km | −2.30% ± 0.14% | −1.84% ± 0.16% | −2.12% ± 0.16% |

Both variants agree: at Mace Head and Tacolneston by day the grid sensitivity of the 0–40 m
footprint and the concentration is unchanged when the free-troposphere turbulence is the same
on every grid (*measured*). At the stable night the closure's grid dependence accounts for the
(small) concentration difference, −0.24% → ~0 in both variants, and part of the 1–5 km layer.

## Step 4: convection off on both grids — the Mace Head sensitivity disappears

*Measured.* Records `outputs/agents/A5A-GRID/records/realmet_L{40,240}_dt060_n032_p20000x16_h48_cuda_s42_noconv.json`
(production with `convection.scheme: none`, the configuration's own switch; everything else as
A5). 40 against 240 levels, paired by member (16):

| receptor / observable | production (A5) | no convection |
|---|---|---|
| MHD / 0–40 m | +1.04% ± 0.05% | −0.02% ± 0.04% |
| MHD / 1–5 km | −1.90% ± 0.10% | +0.19% ± 0.08% |
| TACd / 0–40 m | +0.67% ± 0.05% | +0.24% ± 0.04% |
| TACd / concentration | +0.63% ± 0.05% | +0.21% ± 0.04% |
| TACn / 0–40 m | +0.23% ± 0.12% | +0.38% ± 0.08% |
| TACn / concentration | −0.24% ± 0.10% | +0.18% ± 0.08% |
| TACn / 1–5 km | −2.30% ± 0.14% | −1.03% ± 0.11% |

Convection's effect on the 0–40 m footprint (no convection against production, same grid,
paired): MHD +1.55% ± 0.11% at 40 levels, +2.62% ± 0.08% at 240; TACd −0.12% ± 0.09% and
+0.30% ± 0.09%; TACn −0.59% ± 0.18% and −0.74% ± 0.24%. So convection lowers the Mace Head
0–40 m footprint by about 1.5% on the 40-level grid and by about 2.6% on the 240-level grid,
and that difference *is* the grid sensitivity (*derived*: 2.62 − 1.55 ≈ 1.07 percentage points,
against A5's +1.04%).

Reading: with convection off, the Mace Head grid sensitivity is gone (−0.02% ± 0.04%) and
Tacolneston's by day falls by two thirds (+0.67% → +0.24%); the residual at Tacolneston (and at
the night receptor) is outside convection and outside the free-troposphere closure (variants (a),
(b)). **The convection scheme's use of the grid levels carries the vertical-grid sensitivity at
Mace Head and most of it at Tacolneston by day** (measured at the 40/240 endpoints). Which part of
the scheme is the next test: the placement switch (`cellconv`, movers in their layer-mass
cell) at 40 and 240 levels. Offline the cloud top also moves with the grid (median LNB in the
receptor box 1,606 → 1,404 m and mean cloud depth 1,271 → 1,116 m from 40 to 240 levels, with the
firing share and the cloud-base flux unchanged; `scripts/validation/grid_sensitivity/conv_columns.py`,
measured), which is a second candidate that this study does not separate unless the placement
switch leaves a residual.

## Step 5 (comparison only): a FLEXPART-style grid

Built by `scripts/validation/grid_sensitivity/flexpart_grid.py` as FLEXPART's
`verttransform_init` does (the first point, scanning rows from the south and points from the
west, of the met box with surface pressure above 1000 hPa — here lon −60.0, lat 30.0, 1024.2 hPa,
terrain 0.2 m — and the heights of ERA5's model levels above the surface there, at 2024-01-17 13
UTC), from the store's geopotential rather than FLEXPART's hypsometric integration: 0 m, 72
model levels, 15 km; 74 levels, lowest 10.3, 32.0, 55.8, 81.7 m; spacing 62 m at 500 m, 136 m at
1.5 km, 295 m at 5 km, 303 m at 10 km (`outputs/agents/A5A-GRID/grids/flexpart.json`). Record
`outputs/agents/A5A-GRID/records/realmet_Lflexpart_dt060_n032_p20000x16_h48_cuda_s42.json`
(production physics; its met windows read from the store once into
`/scratch/u6za/chxmr.u6za/glide-A5A-GRID-cache`, 281 s on the CPU for 57 windows).

*Measured*, the FLEXPART-style grid against each stretched grid (production), paired (16):

| receptor / observable | vs 40 | vs 80 | vs 160 | vs 240 |
|---|---|---|---|---|
| MHD / 0–40 m | −0.24% ± 0.04% | −0.13% ± 0.04% | +0.40% ± 0.05% | +0.80% ± 0.05% |
| TACd / 0–40 m | −0.16% ± 0.06% | +0.16% ± 0.04% | +0.34% ± 0.05% | +0.51% ± 0.05% |
| TACd / concentration | −0.16% ± 0.05% | +0.14% ± 0.04% | +0.30% ± 0.04% | +0.47% ± 0.05% |
| TACn / 0–40 m | +0.16% ± 0.07% | +0.06% ± 0.11% | +0.39% ± 0.09% | +0.39% ± 0.12% |
| TACn / concentration | +0.22% ± 0.07% | +0.01% ± 0.11% | +0.10% ± 0.10% | −0.03% ± 0.10% |

It sits between the 40- and 80-level stretched grids at Mace Head, near 80 at Tacolneston, and
+0.8% / +0.5% above 240 levels: it is not closer to the fine-grid answer. Cost: wall 787 s
(40 levels: 792 s), peak host RSS 10.4 GiB (40: 6.4; 240: 28.5–29.5), device 2.4 GiB.

## Step 4: convection movers placed in their layer-mass cell — the placement is most of it, and a defect

*Measured.* Records `outputs/agents/A5A-GRID/records/realmet_L{40,240}_dt060_n032_p20000x16_h48_cuda_s42_cellconv.json`
(`EmanuelReducedConvection._place_in_mass_cell = True`: a mover is placed uniformly between the
half levels around its destination level, as FLEXPART's `redist` does; same uniform numbers;
everything else production). 40 against 240 levels, paired (16 members):

| receptor / observable | production (A5) | no convection | movers in their mass cell |
|---|---|---|---|
| MHD / 0–40 m | +1.04% ± 0.05% | −0.02% ± 0.04% | −1.27% ± 0.08% |
| MHD / 1–5 km | −1.90% ± 0.10% | +0.19% ± 0.08% | +4.24% ± 0.11% |
| TACd / 0–40 m | +0.67% ± 0.05% | +0.24% ± 0.04% | −0.88% ± 0.05% |
| TACd / concentration | +0.63% ± 0.05% | +0.21% ± 0.04% | −0.86% ± 0.04% |
| TACn / 0–40 m | +0.23% ± 0.12% | +0.38% ± 0.08% | −0.42% ± 0.10% |
| TACn / concentration | −0.24% ± 0.10% | +0.18% ± 0.08% | −0.44% ± 0.10% |

The placement against production at the same grid (paired): MHD 0–40 m −4.81% ± 0.04% at 40
levels and −2.58% ± 0.06% at 240; TACd −3.05% ± 0.07% and −1.53% ± 0.04%; TACn −1.61% ± 0.03% and
−0.97% ± 0.05%; MHD 1–5 km +13.6% ± 0.1% and +6.9% ± 0.1%.

Reading (*derived* from the measured pairs):
- The production placement raises the Mace Head 0–40 m footprint by ~5% on the default grid
  (~2.6% on 240 levels). It is the part of the convection scheme that depends most on the grid,
  and it alone would make the 40-level grid read ~2.3 points high against 240.
- With the placement corrected, the rest of the convection scheme still depends on the grid, in
  the *opposite* direction: −1.27% ± 0.08% at Mace Head (40 against 240). The production
  sensitivity (+1.04%) is the sum of the two, partly cancelling. The remainder is consistent with
  the cloud top (LNB) and the index-linear detrainment moving with the grid (offline, above), but
  this study did not isolate those two (*argued*).
- So the answer to the task's question is no: the free-troposphere closure does not explain the
  grid sensitivity; the convection scheme does, through how it uses grid levels: the placement
  of movers (a defect against its own layer masses and FLEXPART's `redist`) and, with that fixed,
  the cloud-top/detrainment construction.

## 160 levels with the placement corrected

*Measured.* Record `outputs/agents/A5A-GRID/records/realmet_L160_dt060_n032_p20000x16_h48_cuda_s42_cellconv.json`.
Paired by member (16), movers in their mass cell: MHD 0–40 m 40 vs 160 −1.47% ± 0.08%,
160 vs 240 +0.20% ± 0.07% (production: +0.64% ± 0.04% and +0.40% ± 0.05%); TACd 0–40 m −0.98% ±
0.06% and +0.10% ± 0.05% (production +0.50% ± 0.05%, +0.17% ± 0.03%); TACn 0–40 m −0.22% ± 0.10%
and −0.20% ± 0.07%. With the placement corrected the remaining grid dependence is mostly between
40 and 160 levels and the 160→240 step halves at Mace Head (+0.40% → +0.20%), but it is still
above its noise at Mace Head and at night.
