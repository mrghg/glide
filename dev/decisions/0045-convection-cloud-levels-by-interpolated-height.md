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

**Decision (proposed, for Matt's review; the default is not changed; nothing here is
decided).** Option `convection.emanuel.cloud_level_assignment`. It is recorded in
`runtime.convection` of run_metadata.json and takes three values:
- `first_above`: the default, today's rule;
- `interpolated`;
- `interpolated_skip`.

**`interpolated` is two changes**, and the review of PR #119 (21 Dec) made them separable:
1. *Partial cells*: base and top at interpolated heights, with fractional entrainment
   and detrainment (below). Both fractional values make this change.
2. *The top search starts at the base*: B at the base and at $i_b$ is read, so a parcel
   that is not buoyant at the LCL gives a cloud of zero depth (one cell after the floor).
   `interpolated` only. `interpolated_skip` keeps the default's search from $i_b + 1$,
   which is FLEXPART's ICB + 1 (decisions 0031, 0034).

**Which value, if either, is open.** The choice between them is left to the human
(below).

With either fractional value:

- **Base.** $\xi_b$ is the LCL's fractional level index, from ln p interpolated linearly
  between the levels that bracket $p_{\mathrm{LCL}}$.
- **Top, `interpolated`.** $\xi_t$ is the first downward zero of $B$ interpolated
  linearly in $\xi$, searched from $\xi_b$ with $B(\xi_b)$ included. If $B(\xi_b) \le 0$,
  then $\xi_t = \xi_b$. If $B$ never falls to zero, $\xi_t$ is the column top.
- **Top, `interpolated_skip`.** $i_t$ is the default's: the first level above $i_b$ with
  $B \le 0$. $\xi_t$ is the zero interpolated between $i_t - 1$ and $i_t$, or $i_b$ where
  $B(i_b) \le 0$. So $\xi_t \in [i_t - 1, i_t]$.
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
- *Continuity of the partial cells.* Sweeping the surface humidity moves the LCL through
  several levels. Under either fractional value, the matrix's largest change per step is
  at most 1.9 × the median change. Under `first_above` the median change is 0 and the
  jumps are 0.49 (40 levels) and 0.95 (240 levels) in max |ΔP|. The same holds as the
  buoyancy zero passes three levels.
- *A jump that `interpolated` adds* (review; tested). Sweep B at the LCL through zero, on
  40 levels, with B positive above:
  - `interpolated`: the top falls from about 5 km to the base, max |ΔP| 0.31 in one
    step (the review: 0.28);
  - `interpolated_skip`: continuous, 1.4e-5 per step, 1.7 × the median;
  - `first_above`: no jump either.

  The jump is the size of those the partial cells remove, and it sits at the threshold
  FLEXPART's trigger straddles: it fires with a parcel up to 0.9 K colder at ICB, and
  B(ξ_b) ≤ 0 in a third to four fifths of firing columns. `interpolated_skip` keeps the
  default's switches instead: its search start moves a level as the LCL crosses one, and
  it switches with B at $i_b + 1$. On 240 levels that level is about 20 m up, and all
  three rules jump in the review's sweep.
- *Convergence.* Both rules have the same continuum limit. The largest difference
  between the two rules' bin-to-bin operators falls from 2.3e-3 to 4.3e-4, from 40 to
  960 levels.
- *Where the updraft goes.* The updraft draws only from cells that overlap
  $[0, \xi_b]$, and deposits only in cells that overlap the cloud.

**What turning on `interpolated` changes** (measured; with `mass_consistent_layers`; 16 releases ×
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

  - On 40 levels the option raises the 0–40 m footprint by 0.09–0.57% in 8 of 12
    entries and lowers it in none by a resolved amount.
  - The shift tracks the mcl-only error (Pearson −0.93, the review), with a small
    upward offset.
  - |R| falls in all 7 entries where mcl left it negative and resolved: by 34–61% of the
    convective remainder where that is known. That share uses the unpaired seed-42
    convection-off arms on 17 Jan, and with the denominator's error it is 47 ± 4 and
    34 ± 3 on 17 Jan and 61 ± 20 and 54 ± 10 on 19 Jan.
  - Of the 4 positive-R entries, the largest falls (19 Jan Mace Head), two do not move,
    and one grows (25 Jan Tacolneston by day).
  - The 240-level footprint moves by at most 0.18%.

- *The two changes separated* (`interpolated_skip`, 40 levels, 17/19/29 Jan). The
  40-level shift splits between partial cells and the search from the base:
  - 17 Jan Mace Head: +0.54 and +0.04;
  - 17 Jan Tacolneston by day: +0.40 and +0.04;
  - 19 Jan Tacolneston by day: +0.13 and +0.32;
  - 19 Jan Tacolneston at night: +0.14 and +0.06;
  - 29 Jan Mace Head: +0.32 and +0.09.

  R with `interpolated_skip` (each with `interpolated`'s R alongside):
  - 17 Jan Mace Head −0.63% ± 0.05% (−0.59%);
  - 17 Jan Tacolneston by day −0.50% ± 0.07% (−0.49%);
  - 19 Jan Tacolneston by day −0.41% ± 0.13% (−0.10%);
  - 19 Jan Tacolneston at night −0.23% ± 0.04% (−0.17%);
  - 29 Jan Mace Head −0.80% ± 0.07% (−0.74%);
  - mcl alone in the same entries: −1.10, −0.86, −0.53, −0.36, −1.09.

  On 240 levels the two values agree within 0.04. Criterion by criterion:
  continuity and FLEXPART fidelity favour `interpolated_skip`; the 40-vs-240 error
  favours `interpolated` (|R| smaller by 0.04–0.31 in four entries, within 0.03
  elsewhere). Grid-sensitivity §8 has the detail.
- *Default (40-level) footprint, against production:* the 0–40 m footprint falls
  0.7–6.2% at Mace Head with both options, against 0.9–6.1% with mcl alone. Most of mcl's
  change remains.
- *Cost:* none resolved. Column state +2% on CPU; GPU run times within node noise.
- *With it off,* outputs are bit-identical: the CPU smoke golden, 234 seeded digests of
  the convection path, and the CUDA smoke golden with compilation on
  (`$GLIDE_AGENT_OUTPUTS/CLOUDHT/logs`). `runtime.convection.cloud_level_assignment` is
  always written.

**A behaviour change beyond the rounding (measured; `interpolated` only).** By
including $B$ at the base, `interpolated` gives a one-cell cloud wherever the parcel is
negatively buoyant at the LCL:
- 32% of firing columns in the receptor box on 17 Jan 2024 12 UTC;
- 51–58% on 19 Jan.

One-level clouds are not new. The default already makes them in 30–79% of firing columns
on these days, whenever B ≤ 0 at $i_b + 1$; `interpolated` raises the one-cell fraction
on 40 levels by 3 (17 Jan) to 19 (29 Jan) points. On 240 levels all three rules agree
within 0–6 points (the review's `geom.json`). Where `interpolated` makes a zero-depth
cloud, the default's cloud is one level deep: median 99–150 m on 40 levels, 14–22 m on
240.

The default's skip is a grid dependence of the cloud top. On 40 levels the default's top
lies more than 200 m above `interpolated`'s in 14–17% of firing columns, against 0.7–6.6%
on 240. But it is not what moves the footprint (below). On coarse synthetic columns
(12 levels, 1.8 km cells), two existing behaviour tests fail with `interpolated` forced
on, because the skip of one 1.8 km level is what lets their cloud reach 11 km.

**Gaps, required before adoption of either value** (review of PR #119):
- *No gate exercises the option with particles.* The slow tier builds no convection
  scheme in any of its 17 tests; the particle runs of grid-sensitivity §8 are evidence,
  not gates. Missing: a particle-ensemble well-mixed test with convection and the option.
- *The 8 synthetic well-mixed tests of `test_convection_mass_layers.py` prescribe
  i_lcl/i_lnb*, which the option ignores. Forced on, they test the column's own
  one-cell cloud, not their deep cloud. Added: `test_diagnosed_deep_cloud_stays_well_mixed`,
  a cloud of about 270 m to 9.1 km that each fractional value diagnoses itself, on 40 and
  240 levels, both directions (passes).
- *CPU/CUDA agreement.* Added: `test_cpu_and_cuda_agree_with_the_option`, both
  fractional values, float64 (to rounding) and float32. It passes, with a float32
  tolerance on ξ that was set after the first version failed (grid-sensitivity §8).
- *Evidence breadth.* Four January days, one seed each, three receptors. The split of
  the two changes covers 17, 19 and 29 Jan on both grids, not 25 Jan. FLEXPART's source was not re-read: its
  search start is taken from the quotations in decisions 0031 and 0034.

**Rejected alternatives.**
- *Nearest level* (the CONVDAYS swap): discontinuous where $z_{\mathrm{LCL}}$ crosses a
  cell midpoint, and half a cell low on average.
- *Sub-grid base and top with partial-layer exchange* (split the cells that hold base and
  top): conserving and continuous, and the only rule that places updraft air strictly
  inside $[z_b, z_t]$. But it changes the matrix size per column, the host rule and
  placement, for a gain inside one cell that turbulence erases within minutes (argued).
- *Keeping Emanuel's skip of $B$ at $i_b$* was rejected in the first version, on the
  ground that the skipped layer is one cell, a grid-dependent depth. A fixed skip depth
  would need a new parameter. The review pointed out the cheaper form, which needs no
  parameter: partial cells with the default's search. That is now the value
  `interpolated_skip`, not a rejected alternative.
- *A point deposit at the base for zero-depth clouds*: jumps between cells (max |ΔP|
  0.49 per step on 40 levels).

**Status.** Proposed (task CLOUDHT, 21 Dec 2026; revised 22 Dec after the review of
PR #119). Neither fractional value nor `mass_consistent_layers` has been adopted, and
which fractional value, if either, is not decided; turning either on by default needs Matt's
decision and new golden fixtures. Code: `src/lpdm/convection/emanuel.py`
(`fractional_cloud_extent_columns`, `fractional_detrainment_shares`,
`compute_mass_flux_matrices`). Docs: [convection.md §5](../../docs/convection.md).
Evidence: [validation/grid-sensitivity.md §8](../../docs/validation/grid-sensitivity.md).
