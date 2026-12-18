# Where the vertical-grid sensitivity comes from (task A5A-GRID)

Hand-written; task A5a item 5, stacked on task A5
([convergence.md](convergence.md) §2, which this page extends). Every number
is labelled **measured** (with the record), **derived** (with how) or
**argued**. Records are under `$GLIDE_AGENT_OUTPUTS/A5A-GRID/` (`records/`,
`offline/`, `logs/`); the commands that regenerate them are at the end. The
full working, in the order it was done, is in
[dev/agent/progress/A5A-GRID.md](../../dev/agent/progress/A5A-GRID.md).

## The question

A5 measured, on January 2024 ERA5 (17 Jan 2024; 16 releases × 20,000
particles; 48 h back; seed 42), that the 0–40 m footprint at Mace Head (10 m,
13 UTC) on the 40-level default grid is +1.04% ± 0.05% above the 240-level
grid, with steps between successive grids that do not shrink, although from
80 levels the grid is finer than ERA5's own levels below 5 km. A5 argued that
the free-troposphere gradient-Richardson closure, evaluated on differences
between grid levels, makes its diffusivity depend on level spacing. This page
tests that.

## The answer, in short

- **The free-troposphere closure does not explain it** (measured). With the
  closure's fields taken from the 40-level grid on every grid, or replaced by
  a constant diffusivity, the Mace Head 40-vs-240 difference is +1.04% ±
  0.05% and +1.13% ± 0.07%, as in production (+1.04% ± 0.05%). Offline, the
  closure's fields converge with refinement.
- **The convection scheme carries it** (measured). With convection off, the
  Mace Head difference is −0.02% ± 0.04%, and Tacolneston's by day falls
  from +0.67% to +0.24%.
- **Inside the scheme, the placement of convective movers is the largest
  grid-dependent part, and it is a defect** (measured). Movers are placed
  between levels `dest − 1` and `dest` rather than in the cell their layer
  mass describes; corrected, the Mace Head 0–40 m footprint falls by 4.8% on
  the default grid and 2.6% on 240 levels. With the placement corrected the
  grid sensitivity reverses sign (−1.27% ± 0.08%): the rest of the scheme
  (cloud top, detrainment by level index) also depends on the grid (argued
  attribution).
- A FLEXPART-style grid (74 levels) sits between the 40- and 80-level
  stretched grids (measured).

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

K is at its floor at 98–99.8% of free-troposphere points on every grid. Its
mean rises with refinement and the increments shrink (just above h: +0.028 ±
0.002, +0.022 ± 0.002, +0.007 ± 0.001 m² s⁻¹ for 40→80→160→240, mean and
standard error over windows, paired; derived). The closure depends on the
grid, but converges.

## 2. The particle runs with the free-troposphere turbulence held fixed

Two private test-only switches (no configuration key; production
bit-identical: CPU smoke golden comparison and `tests/test_ft_fields_override.py`)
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

The convection scheme moves 15–18% of the particles per hour in January
(the CPU smoke log) and works on grid levels. With `convection.scheme: none`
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

Convection lowers the Mace Head 0–40 m footprint by 1.55% ± 0.11% on the
40-level grid and by 2.62% ± 0.08% on the 240-level grid (no convection
against production, same grid, paired); the difference is the grid
sensitivity. The scheme uses the levels in three ways that are not
grid-independent (read from `src/lpdm/convection/emanuel.py`):

1. **Placement.** The layer masses and a particle's host layer are centred on
   the levels, but a mover is placed uniformly between levels `dest − 1` and
   `dest`, the interval *below* its destination level (FLEXPART's `redist`
   places it between the half levels around it). Offline, one hourly event in
   the firing columns of the receptor box raises a well-mixed ensemble's
   0–40 m share by +4.84% ± 0.27% (40 levels), +4.35% ± 0.21% (80),
   +3.90% ± 0.21% (160) and +3.87% ± 0.15% (240); placed in the layer-mass
   cell, +0.2% to +0.35% (measured, `offline/conv_grids.json`; mean and
   standard error over 9 windows). This is a defect candidate: the
   redistribution is not well mixed at the particle level. Flagged, not fixed.
2. **Cloud top.** The level of neutral buoyancy is the first level where the
   lifted parcel is no longer buoyant; finer grids find it lower. Median LNB
   in the box 1,606 → 1,404 m and mean cloud depth 1,271 → 1,116 m from 40 to
   240 levels, with the firing share (73%) and the cloud-base flux unchanged
   (measured, `conv_columns.py`).
3. **Detrainment** is linear in level index between LCL and LNB, so its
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
(measured, paired). The production placement therefore raises the default
0–40 m footprint at Mace Head by about 5% and is the most grid-dependent part
of the scheme; with it corrected, the rest of the scheme depends on the grid in
the opposite direction (−1.27% ± 0.08% at Mace Head), and the production
sensitivity is the partly cancelling sum (derived). The remainder is
consistent with the cloud top and the index-linear detrainment moving with the
grid, which this study did not separate (argued).

At 160 levels (records `realmet_L160_…_{noconv,cellconv}.json`), each grid
against 240 levels of the same variant, paired:

| receptor / observable | production 40 / 160 | no convection 40 / 160 | movers in their cell 40 / 160 |
|---|---|---|---|
| MHD / 0–40 m | **+1.04%** / **+0.40%** | −0.02% / −0.01% ± 0.02% | **−1.27%** / **+0.20% ± 0.07%** |
| TACd / 0–40 m | **+0.67%** / **+0.17%** | **+0.24%** / −0.03% ± 0.02% | **−0.88%** / +0.10% ± 0.05% |
| TACn / 0–40 m | +0.23% / −0.01% | **+0.38%** / +0.00% ± 0.10% | **−0.42%** / **−0.20% ± 0.07%** |

Without convection, 160 and 240 levels agree within 0.05% at every receptor
(measured): the rest of the model is converged at 160 levels, and its 40-level
error is +0.24% (Tacolneston by day) and +0.38% (night) at 0–40 m. With the
placement corrected, the 160→240 step at Mace Head halves (+0.40% → +0.20%)
but does not vanish: the rest of the convection scheme is not converged at
240 levels either.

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
Tacolneston: no closer to the 240-level answer. Cost: 787 s wall (40 levels:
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

1. **Keep 40 levels and document the sensitivity** (±1% at Mace Head,
   +0.7% at Tacolneston by day, against 240 levels). No cost. The convection
   placement defect stands apart from this choice: it moves the default
   answer by about 5% at Mace Head and needs its own decision either way.
2. **Correct the convection placement** (movers in their layer-mass cell, as
   FLEXPART does). No runtime cost; the default Mace Head 0–40 m footprint
   falls 4.8% (Tacolneston 3.0% by day, 1.6% at night); the grid sensitivity
   that remains is −1.3% (Mace Head) and −0.9% (Tacolneston by day) between
   40 and 240 levels. Changes the golden fixtures; a decision record.
3. **Make the convection scheme independent of the transport grid**: find
   the cloud top and spread the detrainment in height or mass rather than by
   level index, or run the scheme on a fixed column grid (ERA5's own levels,
   or one fixed grid as FLEXPART does). Not measured; a development task.
4. **A finer default grid** (160 or 240 levels): 3.3× to 4.6× the host
   memory, the same wall time; not converged (160 → 240 still moves Mace Head
   by +0.40%).
5. **A meteorology-defined grid** (FLEXPART-style, 74 levels): 1.6× the
   host memory of 40 levels, the same wall time; its answer sits between the
   40- and 80-level grids, so it does not by itself remove the sensitivity.
6. **The closure on native levels** is not indicated: the closure is not the
   cause.

## Regenerating

From the worktree root, with `PYTHONPATH=src` and the project venv;
`$O = $GLIDE_AGENT_OUTPUTS/A5A-GRID`:

```
python scripts/validation/grid_sensitivity/ft_offline.py $O/offline/ft_closure_grids.json --every-hours 6
python scripts/validation/grid_sensitivity/conv_offline.py $O/offline/conv_grids.json --every-hours 6
python scripts/validation/grid_sensitivity/conv_columns.py
python scripts/validation/grid_sensitivity/flexpart_grid.py $O/grids/flexpart.json
# GPU, one run per hold of the shared lock (each 12-14 min):
scripts/validation/grid_sensitivity/sweep.sh $O/records $O/logs closure:40 const:40 const:240 \
    ref40:240 noconv:40 noconv:240 closure:file=$O/grids/flexpart.json cellconv:40 cellconv:240 \
    cellconv:160 noconv:160
python scripts/validation/grid_sensitivity/tables.py $O/records $GLIDE_AGENT_OUTPUTS/A5/records/realmet \
    --out-json $O/tables.json --out-md $O/tables.md
```

The met windows come from A5's cache (read only); the FLEXPART-style grid's
windows are read from the January 2024 store once.
