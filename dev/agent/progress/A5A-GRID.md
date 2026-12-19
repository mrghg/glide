# A5A-GRID — A5a item 5: does the free-troposphere closure explain the vertical-grid sensitivity?

- status: MERGED (PR #102). Summary only: the study, its tables, the working details and
  the regenerate commands are in [docs/validation/grid-sensitivity.md](../../docs/validation/grid-sensitivity.md)
  (cut to this summary by task CONVFIX, 19 Dec 2026; the full chronological file is in git
  history at main 0d98143).
- queue: A   model: claude-opus-5-5   branch: agent/A5A-grid (stacked on agent/A5-convergence, PR #98)
- dates: 2026-12-18 (study, overnight), review 18 Dec 23:21 UTC, response 18 Dec 23:34 UTC (bd7a462)
- scope: A5a item 5 only. No default, no production behaviour and not the vertical grid were
  changed. January 2024 EUROPE store only. One case: 17 Jan 2024, 16 releases × 20,000
  particles, 48 h back, seed 42, Mace Head 10 m 13 UTC, Tacolneston 185 m 13 and 06 UTC.

## What was found (labels as in the page)

- **The free-troposphere closure does not explain the sensitivity** (measured, particle
  runs). With the closure's fields from the 40-level grid on every grid, or a constant
  K = 0.1 m² s⁻¹, the Mace Head 0–40 m 40-vs-240 difference is +1.04% ± 0.05% and
  +1.13% ± 0.07%, as in production (+1.04% ± 0.05%). The closure's fields themselves
  still change from 160 to 240 levels in the column integral (offline; argued to converge
  eventually).
- **Convection carries it at Mace Head and most of it at Tacolneston by day** (measured):
  with convection off, Mace Head −0.02% ± 0.04%, Tacolneston by day +0.24% ± 0.04%. At
  Tacolneston at 06 UTC it persists without convection (+0.38% ± 0.08%). Without
  convection, 160 and 240 levels agree within 0.05% at all three receptor-times.
- **Defect 1, placement** (measured): a convective mover is placed between levels dest−1
  and dest, half a layer below the cell its layer mass and host rule describe; a mover to
  level 0 lands at exactly z = 0. Placement corrected alone: Mace Head 0–40 m −4.81% ±
  0.04% on 40 levels, −2.58% ± 0.06% on 240; the 40-vs-240 sensitivity reverses to
  −1.27% ± 0.08%.
- **Defect 2, bottom-layer mass** (found by the review, B1; reproduced): the per-column
  pressure is constant-extrapolated below ERA5's lowest model level, so p₀ − p₁ is 0.05 hPa
  (median) instead of about 1.2 hPa; the bottom layer is nearly massless. The two defects
  cancel in 0–10 m; correcting the placement alone drains 0–10 m by about 3.5% per event
  (offline).
- **The reversed residual comes from the cloud diagnosis on grid levels** (offline,
  measured by the review and rerun): cloud base, top and flux shift with the grid; fixing
  the cloud to the 240-level one removes most of the 40-vs-240 difference. Argued, not
  measured, for the particle runs.
- A FLEXPART-style 74-level transport grid sits between the 40- and 80-level grids
  (measured); it is not a test of FLEXPART's convection, which runs on native levels.

## Verified

- A5's 40-level record reproduced member by member (largest relative difference 0).
- CPU smoke golden bit-identical at b545c84 with both private switches off (also at 20:02,
  before the convection switch). Command: `CUDA_VISIBLE_DEVICES= GLIDE_AGENT_OUTPUTS=outputs/agents/A5A-GRID
  PYTHONPATH=src OMP_NUM_THREADS=8 python scripts/agent/compare_golden.py tests/golden/smoke_mhd_single_release/cpu`;
  logs `golden-compare/smoke_mhd_single_release-cpu-2026-12-18T232249Z.log` and
  `logs/golden_cpu_b545c84.log`. Coverage: the smoke run fires Emanuel convection in about
  71,500 of 150,974 columns each hour, so it exercises `_redistribute_particles` with the
  switch off.
- Full CPU suite at f9777f1, CUDA hidden: 971 passed, 35 skipped.
- **Not rerun** (default-off switches, golden bit-identical): GPU parity, graph capture,
  well-mixed gates, benchmark.
- Tables recomputed independently by the review (`outputs/agents/A5A-GRID/review/`).

## Not done

- The 80-level points of the variants; constant K and the 40-level closure at 160 levels
  (dropped once convection was found to carry the sensitivity; GPU budget); a closure on
  ERA5's native levels (A5's cache holds only regridded windows; and measured unnecessary);
  separating the cloud-top and detrainment parts of the remainder; a particle run with a
  fixed cloud; a particle run with both convection defects corrected (done since by task
  CONVFIX, behind an option that is off by default; decision 0039 proposed).
- The FLEXPART-style grid was built from the store's geopotential, not FLEXPART's hypsometric
  integration; its met windows are cached in `/scratch/u6za/chxmr.u6za/glide-A5A-GRID-cache`
  (deletable; rebuilt by `run_grid.py --prefetch`).

## Incidents (for the paper's error log)

- (GLIDE, convection) `EmanuelReducedConvection._redistribute_particles` placed movers in
  [z(dest−1), z(dest)] while the layer masses and host layer are centred on the levels.
  A well-mixed ensemble was not kept well mixed (+2.6% to +3.4% in 0–40 m per event against
  the true air mass, real columns). The tests checked stationarity of layer masses under
  the matrix, not of particle positions after placement. Caught by reading the code.
  Every production footprint with `convection.scheme: emanuel_reduced` is affected
  qualitatively (derived from the code); the magnitude is measured for one winter case
  only. Corrected by task CONVFIX behind an option that is off by default (decision 0039,
  proposed): production still has the defect.
- (GLIDE, convection; review B1) the bottom-layer mass, as above. Not caught because no
  test checked well-mixedness below 10 m and the study's own probe used the same flawed
  pressure as its reference. Corrected by task CONVFIX behind the same option, off by
  default (decision 0039, proposed).
- (this task) the first version overstated "the closure's fields converge", "cloud-base
  flux unchanged" and the offline placement sizes (+3.9% to +4.8%, against a flawed
  reference; +2.6% to +3.4% against the true air mass). Corrected after the review.

## Handoff

- Records: `outputs/agents/A5A-GRID/{records,offline,grids,logs,review}/` (main checkout).
- Commands: [docs/validation/grid-sensitivity.md, "Regenerating"](../../docs/validation/grid-sensitivity.md#regenerating)
  (`scripts/validation/grid_sensitivity/run_grid.py` and `analysis.py` since task CONVFIX).
- Follow-ups taken by task CONVFIX: both convection defects behind an option (off by
  default, proposed); the grid-independent cloud diagnosis (option 4 of the page) remains
  open. Decide the v1 grid only after convection is grid-independent: without convection
  40 levels err by +0.2% to +0.4% at 0–40 m and 160 levels are converged.
