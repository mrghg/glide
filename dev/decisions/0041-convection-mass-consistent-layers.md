# 0041 — Convection: layers as the particles' host cells, with their cells' air masses, and movers placed in their cell by mass (option, default off; proposed)

**Context.** Task A5A-GRID and its review found two defects in the reduced
Emanuel scheme's particle redistribution
([validation/grid-sensitivity.md](../../docs/validation/grid-sensitivity.md) §3):

1. a mover is placed uniformly in height between levels `dest − 1` and `dest`,
   half a layer below the cell its layer mass and host rule describe; a mover to
   level 0 lands at exactly z = 0;
2. the per-column pressure is held constant below ERA5's lowest model level
   (about 10 m; the reader regrids pressure linearly in height between model
   levels and constant-extrapolates below), so the bottom layer's centred mass is
   about zero and the next layer's about half its true mass.

A well-mixed ensemble is therefore not kept well mixed. *Measured* (exact
operator, task CONVFIX, `tests/test_convection_mass_layers.py` and
`analysis.py wellmixed`): one backward event raises the 10–40 m share by +4.1%
(shallow cloud) to +6.2% (deep) on synthetic 40-level columns and by +5.1% on
real January 2024 columns (mean of 8 firing columns; +4.1% on 240 levels); in
0–10 m the two errors nearly cancel (+0.5% backward, −2.9% forward). Task CONVFIX corrected both behind one option.

**Decision (proposed, for Matt's review; the default is not changed).** Option
`convection.emanuel.mass_consistent_layers` (boolean, default `false`; recorded
in `runtime.convection` of run_metadata.json). With it on:

- **The layers are the host cells.** Level i's cell runs between the height
  midpoints to its neighbours; level 0's cell is [0, z₁/2], the top level's
  [z_top−½, z_top]. This is the cell the scheme already assigns a particle to
  (nearest level), so nothing else in the scheme changes its meaning.
- **Pressure below the lowest model level is rebuilt from the surface
  pressure,** p(z) = p_s exp(−g z / R_d T_v,0) with the lowest level's virtual
  temperature, for levels below the height of the lowest model level
  (z* = R_d T_v,0 ln(p_s/p₀)/g). This is the reader's own first hydrostatic
  segment (`vertical_grid.model_level_pressure_pa`), so the profile joins the
  reader's at z*. *Measured:* at 17 Jan 2024 12 UTC the rebuilt surface pressure
  differs from an independent ln-p extrapolation of the two lowest levels above
  20 m by 0.35 Pa (production: 120 Pa low).
- **Layer masses are the cells' air masses,** with the pressure at a cell bound
  √(p_i p_{i+1}) (ln p linear in height between levels). They set the
  entrainment shares and the generator.
- **Movers are placed uniformly in air mass within their destination cell,** and
  mapped to height by ln-p interpolation. One uniform draw per mover, the draw
  production already makes.
- **The cloud diagnosis is unchanged** (parcel lift, trigger, DTMIN, M_b, on the
  production pressure). Production's level-0 parcel is the lowest model level's
  air, T, q and p all from that level, as FLEXPART's is (`conv_mod.f90`: the
  parcel starts at `pconv(1)`, the first model level; `psconv` enters only as the
  bottom bound of the first layer, `phconv(1)`). *Measured* (offline,
  `analysis.py diagnosis`, 9 windows 15–17 Jan, receptor box): giving the
  diagnosis the rebuilt pressure instead lowers the box-mean cloud-base mass flux
  by 11–15% (mean 13%) on both 40 and 240 levels and the firing share by about
  one point (98% of firing columns agree), because it pairs 10 m temperature with
  surface pressure.

**What turning it on changes.** All *measured*; one winter case (17 Jan 2024,
16 releases × 20,000 particles, 48 h, seed 42) unless stated; paired by member.

- A well-mixed column stays well mixed in every height bin, forward and backward,
  on 40, 80, 160 and 240 levels. Against the true air mass (built from ERA5's
  137 model levels and the surface pressure, independent of the height grid;
  measured by the independent review of PR #107, 3 windows × 4 grids × 30
  columns): worst column and bin 0.018% after one event, 0.031% after five, 0.05%
  in the long-run limit. The task's own real-column check (50 firing columns × 9
  windows: worst 0.054% per event, 0.092% after five) uses a reference that above
  20 m is the option's own pressure model, so it is not independent there; on
  synthetic columns against the hydrostatic truth, within 0.02% per event and
  0.055% in the long-run limit. With it off, 10–40 m gains +2.4% to +4.3% per event on
  average on real columns (forward and backward, 240 to 40 levels) and 0–10 m
  loses 2.5–2.9% forward.
- Default (40-level) 0–40 m footprint, option on against production: Mace Head
  13 UTC **−4.79% ± 0.04%**, Tacolneston 13 UTC **−3.09% ± 0.06%**, Tacolneston
  06 UTC **−1.61% ± 0.03%**; 1–5 km footprint +13.5%, +6.4%, +6.8%. Against
  task A5A-GRID's placement-only run (same seeds): within 0.05% in 0–40 m. So
  the change in the footprint is the placement's; the bottom-layer mass matters
  for 0–10 m well-mixedness, not for these totals.
- Grid sensitivity, 0–40 m against 240 levels with the option on: 40 levels
  **−1.23% ± 0.07%** (Mace Head), **−0.92% ± 0.04%** (Tacolneston day),
  **−0.39% ± 0.11%** (night); 160 levels +0.24%, +0.13%, −0.15%. Production on 40
  levels: +1.04%, +0.67%, +0.23%. The option does not remove the sensitivity; it
  reverses it, as placement alone did. *Argued, not shown:* the remainder comes
  from the cloud base, top and flux being diagnosed on grid levels (task
  A5A-GRID's offline fixed-cloud test, with index-linear detrainment still
  active; no particle run with a fixed cloud). On 240 levels the option still lowers the Mace Head 0–40 m footprint by
  2.60% ± 0.06%: the placement error does not vanish with refinement.
- A second, more convective case (19 Jan 2024, chosen by a rule recorded with
  the scan at 12:41 UTC, committed at 12:49, before the particle runs): option on against production on 40 levels, 0–40 m, Mace Head
  **−6.09% ± 0.18%**, Tacolneston −2.33% ± 0.04% (day) and −1.75% ± 0.03%
  (night). 40 vs 240 levels: production +4.39%, +0.79%, +0.44%; option on
  +0.70%, −0.53%, −0.36%. The remaining grid sensitivity's sign and size depend
  on the case (larger in magnitude than production's on 17 Jan, smaller on
  19 Jan). In both cases the option shifts the 40/240 ratio downward (Mace Head
  by 2.3 and 3.7 points; the independent review's computation).
- **What the uncertainties cover.** Every ± is a paired standard error over the
  16 hourly releases of one day with one seed: within-case precision, not case
  uncertainty. With two cases nothing can be said about whether the option
  typically shrinks or grows the grid sensitivity. Convection off on 19 Jan, 40 vs 240: +0.18% ± 0.17% (Mace
  Head), +0.18% ± 0.18%, −0.01% ± 0.03% (Tacolneston day, night).
- Runtime: the same operations plus a few gathers per mover. Wall time of the
  48 h runs (GH200, shared node): 723, 784 and 787 s on 40, 160 and 240 levels,
  against 724, 734 and 749 s for placement only (measured once each; the
  difference is within what node sharing gives, not resolved). No host
  synchronisation added; convection runs eagerly outside the compiled step.
- With it off, physics outputs are bit-identical (CPU smoke golden; the
  independent review's byte check of the whole convection path, 114 digests).
  Run metadata gains a key: `runtime.convection.mass_consistent_layers` (false)
  is always written, and the config key changes `resolved_config_sha256` of the
  golden manifests (the fixtures are not edited).

**Added evidence: particles against the well-mixed criterion (task WMPART, 22 Dec
2026).** The checks above apply the scheme's matrix to layer masses; these put particles
through the model's own code (`tests/test_convection_particle_well_mixed.py`,
[convection.md §6](../../docs/convection.md#particles-against-the-well-mixed-criterion)).
The reference is the true air mass, for both configurations alike. *Measured*, 16 cases
(synthetic shallow and deep clouds, 24 real columns on each of 17 and 19 January 2024;
40 and 240 levels; backward and forward):

- With the option on no departure is detected in any case. In 10–40 m the largest measured
  is 0.05% after one event (standard errors 0.02% to 0.04%, largest z 1.9) and 0.58%
  averaged over events 44–200 (0.23% to 0.42%, largest z 2.0). In the ground cell after 200
  events it is +4.3% ± 1.9% (z 2.2), in the model's top cell +2.2% ± 1.1% (z 2.1).
- With it off the criterion fails in every case: 10–40 m gains +1.4% to +6.2% in one
  event, and the gain accumulates. The particles agree with the exact operator in every
  case: nothing beyond the two defects above is resolved.
- In the model with turbulence on (8 real columns, 6 h) convection adds −0.08% ± 0.09% to the
  10–40 m residence with the option and +2.55% ± 0.09% with it off, against a run without
  convection.
- On real meteorology (one winter day, 24 h back, a domain-filling ensemble) convection adds
  +0.19% ± 0.17% (three seeds) to the 10–40 m residence in hours 13–24 with the option and
  +5.5% ± 0.5% (one seed) with it off, against a run without convection. The seeds scatter
  about 1.6 times more than the first error says. That run has departures of its own, so this
  is not evidence that the footprint as a whole meets the criterion: where convection fires
  at least half the time 0–10 m is −2.1% ± 0.3% without convection and −1.7% ± 0.3% with
  the option.
- The real columns' reference is the same hydrostatic integral the reader uses. An independent
  one from ECMWF's level coefficients (the review of PR #123) agrees within 0.02% below 100 m.
- A host cell taken by floor instead of nearest level, or a row of the draw left
  unnormalised, passes the earlier convection tests and fails the new ones.

**Not changed, and why.** The general pressure field that Hanna uses for density
and θ (decision 0025) keeps the constant extrapolation. *Measured*
(`analysis.py hanna-density`): ρ is 0.12% low at the ground level and right from
about 10 m; ∂ln ρ/∂z misses its hydrostatic part (−1.2 × 10⁻⁴ m⁻¹) at the ground
level and half of it at 10 m. *Argued:* the density drift term keeps particles in
proportion to ρ; losing it over the lowest 10 m can change the well-mixed share
there by at most the density change across that layer, about 0.12%. The
footprint's own dry-air density comes from the surface pressure
(`lpdm.air_density`) and is unaffected. A general fix would change Hanna's fields
and the golden output; it belongs in the reader and is left for a separate
decision.

**Rejected alternatives.**

- *Placement corrected alone* (task A5A-GRID's switch): drains 0–10 m by about
  3.5% per event offline.
- *Surface pressure as level 0's pressure for the parcel as well* (FLEXPART's
  half-level bound applied to the parcel): changes M_b by about 13% (above),
  with no FLEXPART basis.
- *Centred half-brackets with the corrected pressure*: the layer masses would
  still not be the host cells' masses, so placement and host rule would disagree
  wherever spacing is uneven. Right in direction but tiny in size: at most
  0.009% per event in any bin on the stretched grids (the independent review's
  mutant).
- *Convection on ERA5's native levels, as FLEXPART does* (cloud diagnosis and
  transport on a fixed column grid, mapped to the transport grid): would remove
  most of the remaining grid dependence (the offline fixed-cloud test of task
  A5A-GRID) but is a development task, not a correction; option 4 of the
  validation page.
- *Placement uniform in height within the cell*: not uniform in air mass, so not
  consistent with the cell masses; the error grows with the cell's depth.

**Status.** Proposed (task CONVFIX, 19 Dec 2026). Turning it on by default needs
Matt's decision and new golden fixtures. Code: `src/lpdm/convection/emanuel.py`
(`surface_consistent_pressure`, `_cell_masses_per_area`,
`_place_in_cell_by_mass`); docs: [convection.md §6](../../docs/convection.md);
evidence: [validation/grid-sensitivity.md §6](../../docs/validation/grid-sensitivity.md). More days
(task CONVDAYS, §7): on 40 levels the option shifts the 0–40 m footprint by −0.7% to −6%
against production, more than the 40-vs-240-level error of either variant, and the
grid comparison alone cannot say which 240-level run is right.
