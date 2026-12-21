# CLOUDHT — cloud base and top by interpolated height (option, off by default)

- status: started; derivation and expectations committed before any particle run
- model: claude-opus-5-5   branch: agent/CLOUDHT (from origin/main 369e676)
- started: 2026-12-21 16:36 UTC   **final report due 2026-12-22 01:36 UTC** (9 h); draft PR due by 18:36 UTC
- limits: 12 CPU threads, 36 GiB host memory (one 240-level run at a time), 3 GPU-hours
  (only through `outputs/agents/gpu_hold.sh`, holds < 25 min)
- rules: `outputs/agents/RULES-2026-12-21.md` (main checkout); records
  `outputs/agents/CLOUDHT/`, large files `/scratch/u6za/chxmr.u6za/CLOUDHT/`
- the human has not decided to adopt this option, nor `mass_consistent_layers`

## 1. Derivation (before any code; detail in docs/convection.md §5)

How the scheme uses the indices (`compute_mass_flux_matrices`), with i_b = i_lcl (first
level above the LCL) and i_t = i_lnb (first level above i_b with B ≤ 0), cells between
height midpoints (with `mass_consistent_layers`; centred half-brackets without it):
- entraining layers: cells 0 … i_b − 1, shares by mass, Σe = M_b. Top of the entraining
  region = lower bound of cell i_b, z_{i_b−½}.
- detraining layers: weights 1 − (k − i_b)/(i_t − i_b) for k = i_b … i_t, so cell i_t gets
  0: the updraft deposits in cells i_b … i_t − 1. A one-layer cloud (i_t = i_b + 1) puts all
  of M_b into cell i_b.
- subsidence: Φ_k = Σ_{≤k} e − Σ_{≤k} d on the interface above cell k: rises to M_b at
  z_{i_b−½}, falls to 0 at z_{i_t−½}. The updraft flux profile therefore spans
  [0, z_{i_t−½}] with its maximum at z_{i_b−½}.
- B at i_b itself is ignored by the top search, so a negatively buoyant first level is
  skipped (the cloud can go on above it); one level higher on the grid, the same column
  can give a one-layer cloud. This is a jump as well.

What this means for "snapping" (derived): the LCL lies in (z_{i_b−1}, z_{i_b}], so the
scheme's effective base z_{i_b−½} lies within ±½ cell of z_LCL and is **unbiased** on
average; likewise the effective top z_{i_t−½} against the buoyancy crossing. The mean
detrainment index is i_b + (D−1)/3 (D = i_t − i_b) against i_b − ½ + D/3 for a linear
profile between the true base and top: **+⅙ cell too high**, whatever D. The swap's
nearest-level rule puts the cell containing z_LCL at the base, so its effective base and top
lie up to one cell below the true ones: on average **½ cell low**. So the swap is not an
estimate of an unbiased height assignment; it lowered the cloud by about three times the
present rule's bias. *Argued consequence:* an unbiased interpolated rule should move R by
only a part of what the swap moved it (if the response is roughly linear in the cloud's
mean height, about a third), not the larger part.

Candidates (each judged on conservation, row sums and well-mixedness, continuity as the
LCL/LNB cross a level, convergence to the present scheme):
- *nearest level* (the swap): conserving and well-mixed (any i_b < i_t gives a
  non-divergent matrix); jumps as z_LCL crosses a cell midpoint; biased ½ cell low;
  converges. Rejected: discontinuous and biased.
- *fractional cells* (chosen): ξ = the fractional level index (height interpolated
  linearly between levels; cell k = [k−½, k+½] in ξ). ξ_b from p_LCL (ln p linear between
  the bracketing levels); ξ_t the first downward zero of B interpolated linearly in ξ,
  searched from ξ_b (B at ξ_b interpolated; ξ_t = ξ_b if B(ξ_b) ≤ 0; the column top if no
  crossing). e_k = M_b · m_k · f_k(0, ξ_b) / Σ, with f the fraction of cell k inside the
  interval; d_k = M_b · ∫_{cell k ∩ [ξ_b, ξ_t]} w dξ / ∫ w, w linear 1 → 0 in ξ (the present
  shape; for a cell wholly inside the cloud the integral equals the present point weight).
  Conserving and row-stochastic by construction (any e, d ≥ 0 with Σe = Σd = M_b and
  Φ ≥ 0, which holds since cumulative e reaches M_b in the cell where d starts);
  continuous in ξ_b, ξ_t, hence in the profiles, except where the first-LNB definition
  itself jumps (a B minimum touching zero), which is the physics' own and remains; converges
  to the same continuum limit as the present scheme (base z_LCL, top the crossing,
  index-linear detrainment). Cell placement and host rule are unchanged.
- *sub-grid base and top with partial-layer exchange* (split the cells containing z_b and
  z_t, a [Z+2]² matrix, host and placement by sub-cell): conserving, well-mixed and
  continuous, and the only one that places updraft particles strictly inside
  [z_b, z_t]. Rejected for now: it changes the matrix size per column, the host rule and the
  placement, for a gain inside one cell that turbulence erases within minutes (argued).
- Not changed: trigger, m_b, and index-linear detrainment (on 40 and 240 levels the index is
  a different function of height, a separate grid dependence; examined offline only).

## 2. Expectations (committed before any particle run; what would count against)

R = 0–40 m footprint, 40 against 240 levels, member-paired (jackknife), option
`interpolated` on both grids with `mass_consistent_layers` on; R_on = `mass_consistent_layers`
only. Seeds: 17 Jan 1042, 19 Jan 42 (pairs with the existing seed-42 records), 29 Jan 3042,
25 Jan 2042, so every arm pairs by member with an existing R_on arm.

- E1 (informative entries 17 MHD, 17 TACd, 19 TACd, 19 TACn): R moves from R_on toward 0, by
  20–50% of R_on − R_off (not the swap's 54–107%; R_off from seed 42): 17 MHD R ≈ −0.8
  (−0.9 to −0.55) at seed 1042, where R_on = −1.10; 17 TACd ≈ −0.5 (−0.65 to −0.3; R_on
  −0.86); 19 TACd ≈ −0.3 (−0.4 to −0.15; R_on −0.53); 19 TACn ≈ −0.25 (−0.3 to −0.15;
  R_on −0.36).
- E2 (19 MHD, 17 TACn, both TACn noisy): no resolved change (|R − R_on| < 0.2).
- E3 (29 Jan MHD, the option-created error R_on = −1.09): reduced but not removed,
  R between −0.9 and −0.4; 29 TACd/TACn within 0.2 of R_on.
- E4 (240 levels, option against R_on's 240-level arm): |shift| at most a third of the
  40-level shift in every entry, and under 0.3% at 0–40 m.
- E5 (40 levels, option against R_on's 40-level arm): 0–40 m up (the clouds' mean height
  falls), +0.2% to +0.6% at Mace Head on 17 and 29 Jan, smaller elsewhere; 1–5 km down.
- E6 (25 Jan, weak convection, if run): every shift and |R − R_on| under 0.3.
- **Against the brief's hypothesis** ("removes the larger part of the remainder"): R
  removing less than half of R_on − R_off in 3 of the 4 informative entries. My derivation
  predicts this outcome. **Against my derivation**: R within 2 paired SE of R_swap in the
  17 Jan entries (then the swap's effect is not mostly its bias), or no resolved change
  anywhere (then neither the bias nor the scatter matters).
- Offline (step 4): the grid difference of the per-event 0–40 m ventilation and of the
  exchange between layers shrinks under `interpolated` against `first_above` in most
  windows; the nearest rule shifts the 40-level operator further than `interpolated`.

## 3. Log

- 16:43 derivation and expectations committed (bca34c9); 16:52 option (3fe516f).
- One change to the design after §1, before any particle run (measured with the unit
  tests' sweeps): with ξ_t = ξ_b a zero-depth cloud is a point deposit, which jumps between
  cells as ξ_b crosses a cell bound (max |ΔP| 0.49 on 40 levels per sweep step). The
  linear detrainment profile now has a depth of at least one cell
  (`FRACTIONAL_MIN_DEPTH = 1`; the floor vanishes in height as the grid is refined).
  After it: 40 levels max |ΔP| 7.9e-3 per step (first_above 0.49), 240 levels 9.8e-2
  (first_above 0.95); the buoyancy-crossing sweep 3.0e-4 (first_above 2.5e-2).
- 16:56 particle runs queued through `gpu_hold.sh` (driver
  `outputs/agents/CLOUDHT/logs/driver1.sh`, code at f383e4f; src unchanged since).
- Offline prototype, 17 Jan, 4 columns per window (not the result): the 40-level V moves
  toward the 240-level V under `interpolated` in most windows; `nearest` moves it away.
- 17:02 offline (step 4) done, before any particle run had started:
  `outputs/agents/CLOUDHT/offline_17_19.{json,md}` (60 columns per window, 4 windows
  per receptor-day). Measured: (a) `interpolated` puts the base at the same height on
  both grids (medians agree to ≤ 4 m; `first_above` to ≤ 10 m, `nearest` 30–70 m low on
  40 levels). (b) It changes the 40-level per-event ventilation V of 0–40 m by at most
  0.5% of V (first_above → interpolated); `nearest` raises it by 7–9%. (c) The grid
  difference V40 − V240 (+0.3 to +1.1e-3, about +1–3% of V) shrinks under
  `interpolated` in 3 of 6 receptor-days and grows in 2 (17 TACn: 0.34 → 0.67e-3); the
  layer-exchange difference grows on 17 Jan and shrinks on 19 Jan. (d) With the
  +⅙-cell bias gone, the 40-level mean detrainment height falls (17 MHD 1223 → 1177 m)
  and moves *away* from the 240-level value (1301 m) at MHD and TACn on 17 Jan, toward it on
  19 Jan: the index-linear profile is a different function of height on the two grids,
  and that, not the base and top, dominates the remaining operator difference.
- **Revised expectation (offline; committed before any particle result):** the option's
  0–40 m shift at 40 levels is small, |shift| < 0.2% in most entries, and ΔR is well
  below E1's 20–50% of the remainder, probably unresolved (< 3 SE) in most entries.
  E1 is now unlikely; §2 stands as written for the record.
- 17:20 option forced on as the default (`allon_plugin`, new name `cloudht`; with
  `conv`) over `tests/test_convection*.py` and `test_near_surface_well_mixed.py`: 18
  fail, against 10 with `conv` alone. The 8 extra: 2 pin the default (mine); 4
  `test_entrainment_is_proportional_to_the_cell_masses` force i_lcl/i_lnb into the
  column state, which the option does not read (it reads ξ); 2 synthetic 12-level columns
  (`test_emanuel_backward_connects…`, `test_convection_fires_in_the_unstable…`) where
  B = −0.01 K at the first level above the LCL: the default skips that level (Emanuel's
  ICB+1 start) and lifts to 11 km; the option, which tests B from ξ_b, gives a one-cell
  cloud. Not gate failures; a behaviour change, below.
- Measured (`logs/depth_probe.py`, receptor box, 17 and 19 Jan 12 UTC): B(i_lcl) ≤ 0 in
  32% / 51–58% of firing columns, and those become one-cell clouds under the option. The
  default's depth there is small anyway (median 89 m on 40 levels, 17 m on 240, 17 Jan;
  124 m and 19 m, 19 Jan), but its top lies > 200 m above the option's in 14–17% of
  firing columns on 40 levels against 0.7–6.6% on 240: skipping one level skips a deeper
  layer on the coarse grid, a grid dependence of the default that the option removes.
  As the grid is refined, the default tends to the option's rule (the skipped layer
  vanishes). Left as designed; reported as a decision for the human.
- 17:35 hold H1 done (17:16:49–17:35:16, 18.5 min, rc 0): 40-level arms of 17, 19, 29 Jan.
  The option's 0–40 m shift on 40 levels (against mcl only, paired): 17 MHD +0.57 ± 0.03,
  TACd +0.44 ± 0.03, TACn −0.03 ± 0.02; 19 MHD −0.16 ± 0.09, TACd +0.45 ± 0.03, TACn
  +0.20 ± 0.02; 29 MHD +0.42 ± 0.03, TACd −0.05, TACn 0.00; 1–5 km down where 0–40 m is
  up (17 MHD −1.67 ± 0.04). E5 met (MHD +0.57 and +0.42). My offline revision (|shift| <
  0.2%) was wrong: V is the backward transfer *out of* 0–40 m, which is the reverse
  subsidence and barely depends on the cloud; the footprint depends on where lofted air
  goes, which V does not see. The offline exchange rows *into* 0–40 m do not predict the
  sign either (17 MHD 1–5 km → 0–40 m: 0.42e-3 → 0.41e-3 on 40 levels, 0.46e-3 on 240).
- 17:50 option off, bit-identical: CPU smoke golden at 1af825e (src as at f383e4f) PASS
  bit-identical; seeded digests (`logs/offbytes.py`, CONVFIX's review script extended to mcl
  on; 17 Jan 13 UTC window, 40 and 80 levels, 3 applications × mcl off/on: column state,
  P both directions, fmass, a seeded 200k-particle redistribution, diagnostics) 234 of 234
  identical to main 369e676.
- 17:55 slow tier (conv,cloudht as defaults; `tests/slow_tier.sh`, 4 threads, running):
  `test_backward_footprint_equals_forward_concentration` [convective_surface] (sum ratio
  1.00894, frac 0.896) and [convective_above_h] (frac_agree 0.8938 < 0.90) FAIL. These
  tests run with convection off (no `convection` in tests/test_reciprocity.py), so neither
  option has a code path there; substep-error.md records the same 0.894 failure on code
  bit-identical to main with `drift_displacement: full` (the default), at 4 and 8 threads,
  and convective_surface sums of 1.003–1.011 off. ALLON passed them with `half` on. Not
  attributed to the option; to be confirmed by a rerun without the plugin (exact match).
- 18:25 hold H2 done (18:12:21–18:25:09, 12.8 min; lock asked 17:35:20): 240 levels, 17 Jan
  s1042. R (0–40 m, 40 vs 240): MHD −0.59 ± 0.05 (mcl only −1.10), ΔR +0.51 ± 0.03, 47% of
  R_off − R_mcl (R_off at s42); TACd −0.49 ± 0.07 (−0.86), ΔR +0.37 ± 0.03, 34%; TACn
  −0.11 ± 0.10, ΔR −0.04 ± 0.02. Option's shift at 240 levels +0.06 ± 0.02 (MHD, TACd),
  a tenth of the 40-level one. E1 (17 Jan entries), E2 (17 TACn), E4 met; against the
  derivation's criterion not met (R_swap at s42: −0.16 and −0.29, > 2 SE away).
- 18:33 convection well-mixed gates with the option on (`allon_plugin` conv,cloudht; -k
  well_mixed over test_convection_mass_layers.py and mine; `tests/wm_on.log`): 28 passed,
  0 failed; option code ran in all 28. Values (exact operator, no noise): synthetic columns
  ≤ 0.009% per event in any bin, ≤ 0.014% after 5; real January columns ≤ 0.009% per event,
  ≤ 0.077% after 5 (0–10 m; tolerance 0.2% per event); long-run limit ≤ 1.5e-4.
- Cost (measured, `logs/cost_probe.txt`, CPU, one 17 Jan window, 4 threads, best of 3):
  column_state +2% (40 and 240 levels), transition_matrices within ±8% (noise). The three
  joined 40-level runs took 1,086–1,096 s against 1,060–1,076 s for CONVDAYS's joined
  mcl-only runs (node shared; not resolved).
