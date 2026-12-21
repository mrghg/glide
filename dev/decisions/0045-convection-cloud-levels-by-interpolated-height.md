# 0045 — Convection: cloud base and top by interpolated height (option, default off; proposed)

**Context.** The reduced Emanuel scheme builds its mass-flux matrix from whole grid
cells ([convection.md §5](../../docs/convection.md)):

- the base is $i_b$, the first level above the LCL;
- the top is $i_t$, the first level above $i_b$ with buoyancy $B \le 0$. $B$ at $i_b$ is
  not tested, as in Emanuel's code.

The matrix is therefore piecewise constant in the profiles, and it jumps by a whole
cell's share each time the LCL or the buoyancy crossing passes a level. With
`mass_consistent_layers` (decision 0041), a 40-level footprint still differs from a
240-level one by up to about 1.1% at 0–40 m. Task CONVDAYS put most of that remainder
on how base and top are assigned to the 40-level cells: a diagnosis that moved them to
the *nearest* level carried 48–89% of the swap's effect. Task CLOUDHT derived that the
nearest rule is biased half a cell low, while the default is unbiased (within ±½ cell)
but discontinuous. So the swap did not measure an unbiased assignment.

**Decision (proposed, for Matt's review; the default is not changed).** Option
`convection.emanuel.cloud_level_assignment`. It takes `first_above` (the default,
today's rule) or `interpolated`, and is recorded in `runtime.convection` of
run_metadata.json. With `interpolated`:

- **Base.** $\xi_b$ is the LCL's fractional level index, from ln p interpolated linearly
  between the levels that bracket $p_{\mathrm{LCL}}$.
- **Top.** $\xi_t$ is the first downward zero of $B$ interpolated linearly in $\xi$,
  searched from $\xi_b$ with $B(\xi_b)$ included. If $B(\xi_b) \le 0$, then
  $\xi_t = \xi_b$. If $B$ never falls to zero, $\xi_t$ is the column top.
- **Entrainment.** Each cell entrains in proportion to its mass times the fraction of the
  cell below $\xi_b$.
- **Detrainment.** Each cell receives the integral over its part of
  $[\xi_b, \max(\xi_t, \xi_b + 1)]$ of the same linear 1 → 0 profile. For a cell wholly
  inside the cloud this is today's point weight.
- **The one-cell floor.** It stops a zero-depth cloud from jumping between cells as
  $\xi_b$ crosses a cell bound.
- **Self-transfer.** The diagonal of the updraft (the part of the base cell sent to itself) is
  dropped.
- **Unchanged:** the trigger, $M_b$, the host rule, placement, and every other
  application (exponential, cfl_scaled, substeps). The option works with
  `mass_consistent_layers` on or off.

**Rationale (derived, and measured on unit columns;
`tests/test_convection_cloud_level_assignment.py`).**

- *Conservation and row sums by construction.* The matrix is non-divergent, its rows sum
  to 1 and the layer masses are stationary. This was checked on 400 random columns, in
  both time directions, for every application and with mcl on and off. A well-mixed
  ensemble stays well mixed within the tolerance of decision 0041 (exact operator; 8 real
  January columns on 40 and 240 levels, plus a synthetic column).
- *Continuity.* Sweeping the surface humidity moves the LCL through several levels. The
  matrix's largest change per step is at most 1.9 × the median change under the option;
  under `first_above` the median change is 0 and the jumps are 0.49 (40 levels) and 0.95
  (240 levels) in max |ΔP|. The same holds as the buoyancy zero passes three levels.
- *Convergence.* Both rules have the same continuum limit. The largest difference
  between the two rules' bin-to-bin operators falls from 2.3e-3 to 4.3e-4, from 40 to
  960 levels.
- *Where the updraft goes.* The updraft draws only from cells that overlap
  $[0, \xi_b]$, and deposits only in cells that overlap the cloud.

**What turning it on changes** (measured; with `mass_consistent_layers`; 16 releases ×
20,000 particles, 48 h, paired by member; four January 2024 days;
[grid-sensitivity.md §8](../../docs/validation/grid-sensitivity.md)):
- *40-vs-240-level error in the 0–40 m footprint (R).*
  - 17 Jan Mace Head: −1.10% → **−0.59% ± 0.05%**;
  - 17 Jan Tacolneston by day: −0.86% → **−0.49% ± 0.07%**;
  - 19 Jan Tacolneston by day: −0.53% → −0.10% ± 0.12%;
  - 19 Jan Tacolneston at night: −0.36% → **−0.17% ± 0.04%**;
  - 19 Jan Mace Head: +0.70% → +0.35% ± 0.21%;
  - 29 Jan Mace Head: −1.09% → **−0.74% ± 0.07%** (production +0.02%).
  - 25 Jan Mace Head: −0.21% → +0.03% ± 0.03%; 25 Jan Tacolneston at night: −0.29% → +0.02%;
  - 25 Jan Tacolneston by day: +0.17% → **+0.26% ± 0.06%**, so |R| grows.

  On 40 levels the option raises the 0–40 m footprint by 0.09–0.57% in 8 of 12 entries,
  whatever the sign of R. So |R| falls wherever mcl left it negative: in all 7 such
  entries, by 34–61% of the convective remainder where that is known. |R| grows where R
  is positive (25 Jan Tacolneston by day). Entries without a resolved error change by
  at most 0.05. The 240-level footprint moves by at most 0.18%:
  the change is on the coarse grid.
- *Default (40-level) footprint, against production:* the 0–40 m footprint falls
  0.7–6.2% at Mace Head with both options, against 0.9–6.1% with mcl alone. Most of mcl's
  change remains.
- *Cost:* none resolved. Column state +2% on CPU; GPU run times within node noise.
- *With it off,* outputs are bit-identical: the CPU smoke golden, 234 seeded digests of
  the convection path, and the CUDA smoke golden with compilation on
  (`$GLIDE_AGENT_OUTPUTS/CLOUDHT/logs`). `runtime.convection.cloud_level_assignment` is
  always written.

**A behaviour change beyond the rounding (measured).** By including $B$ at the base, the
option gives a one-cell cloud wherever the parcel is negatively buoyant at the LCL:
- 32% of firing columns in the receptor box on 17 Jan 2024 12 UTC;
- 51–58% on 19 Jan.

The default skips one level there, so those clouds were shallow anyway: median depth
89 m on 40 levels and 17 m on 240 (17 Jan). But on 40 levels its top lies more than
200 m above the option's in 14–17% of firing columns, against 0.7–6.6% on 240 levels.
Skipping one level skips a deeper layer on a coarse grid, so this is itself a grid
dependence of the default. The option removes it. On coarse synthetic columns
(12 levels, 1.8 km cells), two existing behaviour tests fail with the option forced on,
because the default's skip of one 1.8 km level is what lets their cloud reach 11 km.

**Rejected alternatives.**
- *Nearest level* (the CONVDAYS swap): discontinuous where $z_{\mathrm{LCL}}$ crosses a
  cell midpoint, and half a cell low on average.
- *Sub-grid base and top with partial-layer exchange* (split the cells that hold base and
  top): conserving and continuous, and the only rule that places updraft air strictly
  inside $[z_b, z_t]$. But it changes the matrix size per column, the host rule and
  placement, for a gain inside one cell that turbulence erases within minutes (argued).
- *Keeping Emanuel's skip of $B$ at $i_b$*: the skipped layer is one cell, so it is a
  grid-dependent depth, and the matrix jumps as the LCL crosses a level. A fixed skip
  depth would need a new parameter with no basis.
- *A point deposit at the base for zero-depth clouds*: jumps between cells (max |ΔP|
  0.49 per step on 40 levels).

**Status.** Proposed (task CLOUDHT, 21 Dec 2026). Neither this option nor
`mass_consistent_layers` has been adopted; turning either on by default needs Matt's
decision and new golden fixtures. Code: `src/lpdm/convection/emanuel.py`
(`fractional_cloud_extent_columns`, `fractional_detrainment_shares`,
`compute_mass_flux_matrices`). Docs: [convection.md §5](../../docs/convection.md).
Evidence: [validation/grid-sensitivity.md §8](../../docs/validation/grid-sensitivity.md).
