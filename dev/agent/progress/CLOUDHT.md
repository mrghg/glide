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

### 2b. Expectations for the variant (committed 21 Dec ~23:40 UTC, before its code and runs)

Variant = interpolated geometry with the default's top search (from the first level above
the LCL level, FLEXPART's ICB + 1; no zero depth from B at the base). Basis: the review's
17 Jan 40-level run (variant shift +0.54/+0.40/−0.02 against `interpolated` +0.57/+0.44/
−0.03) and its offline one-cell fractions (40 levels: variant 30/45/44% against
`interpolated` 33/59/65% and first_above 30/48/46% on 17/19/29 Jan): the variant's clouds
are first_above's, so expect most of the shift to survive, less of it where `interpolated`
adds the most one-cell clouds (29 > 19 > 17 Jan).
- X1 (17 Jan): R within 0.1 of `interpolated` − 0.04: MHD ≈ −0.63, TACd ≈ −0.53, TACn
  ≈ −0.1 (noise).
- X2 (19, 29 Jan): R between R_mcl and R_interp, closer to R_interp (≥ 50% of the
  `interpolated` 40-level shift kept): 29 MHD −0.95 to −0.70; 19 TACd −0.35 to −0.05;
  19 TACn −0.30 to −0.15; 19 MHD between +0.35 and +0.70 (noisy); 29 TACd/TACn within
  0.15 of both.
- X3: the variant's 240-level arm within 0.1 of `interpolated`'s at 0–40 m everywhere.
- Against: the variant keeping < 50% of the shift at 29 MHD (then the skip removal
  carries most of it there) or more than `interpolated` anywhere by > 3 SE.

## 3. Log (times UTC, 21 Dec; detail in docs/validation/grid-sensitivity.md §8)

- 16:43 derivation and expectations committed (bca34c9); 16:52 option (3fe516f).
- Design change after §1, before any particle run (measured, unit sweeps): a zero-depth
  cloud as a point deposit jumps between cells as ξ_b crosses a cell bound (max |ΔP| 0.49
  per step on 40 levels), so the detrainment profile has a depth of at least one cell
  (`FRACTIONAL_MIN_DEPTH = 1`). After: max |ΔP| per step 7.9e-3 (40 levels; first_above
  0.49), 9.8e-2 (240; 0.95); buoyancy-crossing sweep 3.0e-4 (first_above 2.5e-2).
- 16:56 particle runs queued through `gpu_hold.sh` (`logs/driver1.sh`, code f383e4f; src
  unchanged since). 17:02 offline (step 4) done, `offline_17_19.{json,md}`: the option puts
  the base at the same height on both grids (≤ 3 m; first_above ≤ 10 m; nearest 30–70 m
  low); it changes the 40-level per-event lift V of 0–40 m air by ≤ 0.5% (nearest +7–9%);
  V40 − V240 shrinks in 3 of 6 receptor-days, grows in 2; with the ⅙-cell bias gone the
  40-level mean detrainment height falls, away from 240's on 17 Jan, toward it on 19 Jan.
  **Revised expectation then (before any particle result):** |shift| < 0.2%, E1 unlikely.
  That was wrong (17:35): V is the backward transfer *out of* 0–40 m (reverse subsidence)
  and does not see where lofted air goes.
- 17:20 option forced on (`allon_plugin` name `cloudht`, with `conv`) over the convection
  and near-surface tests: 18 fail against 10 with `conv` alone. Extra 8: 2 pin the
  default; 4 force i_lcl/i_lnb, which the option does not read; 2 synthetic columns where
  Emanuel's skip lifts to 11 km and the option gives a one-cell cloud.
- `logs/depth_probe.py` (17/19 Jan 12 UTC): B(i_lcl) ≤ 0 in 32–58% of firing columns
  (one-cell clouds under the option); default top > 200 m above the option's in 14–17%
  of firing columns on 40 levels, 0.7–6.6% on 240: the skip is a grid dependence the
  option removes; left as designed, a decision for the human.
- 17:35 H1 (17:16:49–17:35:16): 40-level arms 17, 19, 29 Jan. 17:50 option off:
  CPU smoke golden PASS bit-identical (1af825e); 234/234 seeded digests (`logs/offbytes.py`,
  mcl off/on, 3 applications, 40/80 levels) identical to main 369e676.
- 18:25 H2 (18:12:21–18:25:09; asked 17:35:20). 18:30 well-mixed gates with the option on:
  28 passed; ≤ 0.009% per event, ≤ 0.077% after 5. Cost: column_state +2%, else noise.
- 19:09 slow tier (conv,cloudht; 1 h 46 min): 13 pass, 4 fail (reciprocity
  convective_surface, convective_above_h 0.894, stable_surface: as substep-error.md
  records on main with `drift_displacement: full`; straddling_stencil as in ALLON); the
  option's and mcl's code ran in 0 of 17 tests (convection off there).
- 19:35 driver1's third sweep and driver2 stopped by PID (driver3: golden before 25 Jan).
  Full CPU suite at f912d0a: 1169 passed, 32 skipped, 16 deselected, 1 failed
  (test_micro_cpu_cases…, load-dependent; passed alone).
- 20:16:57 CUDA golden hold ended in 0 s (my error: the worktree's gpu_env.sh looks for
  .venv in the worktree). Re-queued after 25 Jan (`logs/driver4.sh`, main's gpu_env.sh).
- H7 22:30:30–22:51:21: CUDA smoke golden, compiled, option off: PASS, bit-identical
  (0 cells differ, endpoints identical). GPU total 102 min over 8 holds.

## 4. Results so far (R = 0–40 m, 40 vs 240 levels, %; tables: `analysis.py cloudht-tables`)

- 17 Jan s1042 (H2): MHD −0.59 ± 0.05 (mcl only −1.10), ΔR +0.51 ± 0.03, 47% of
  R_off − R_mcl (R_off at s42); TACd −0.49 ± 0.07 (−0.86), +0.37 ± 0.03, 34%; TACn no
  change. Shift at 240 levels +0.06 ± 0.02 (a tenth of 40's).
- 19 Jan s42 (H3, 19:01:49–19:13:45): MHD +0.35 ± 0.21 (+0.70), ΔR −0.34 ± 0.12 (2.8 SE);
  TACd −0.10 ± 0.12 (−0.53), +0.43 ± 0.04, 61%; TACn −0.17 ± 0.04 (−0.36), +0.19 ± 0.02,
  54%. Shift at 240 levels ≤ 0.18 ± 0.08.
- 29 Jan s3042 (H4, 19:51:31–20:03:34): MHD −0.74 ± 0.07 (mcl only −1.09; production
  +0.02), ΔR +0.35 ± 0.03: reduced, not removed (E3 met); TACd, TACn ΔR ≤ 0.05 (E3 met).
- 25 Jan s2042 (H5 20:51:25–21:04:15, 40 levels; H6 21:33:51–21:46:47, 240): MHD −0.21 →
  +0.03 ± 0.03; TACn −0.29 → +0.02 ± 0.05 (ΔR +0.31 ± 0.04, shift +0.33: E6 narrowly
  missed); TACd +0.17 → +0.26 ± 0.06 (ΔR +0.09 ± 0.02: |R| grows). Over 12 entries the
  option raises the 40-level 0–40 m footprint by 0.09–0.57% in 8, whatever R's sign, so
  |R| falls in all 7 entries where mcl left it negative and resolved, and grows at 25 TACd.
- Against the expectations: E1 met in 3 of 4 (19 TACd removed more than the range); E2
  17 TACn met, 19 MHD |ΔR| 0.34 > 0.2 but under 3 SE; E4 met; E5 met. Share removed: 2 of
  4 informative entries below half, so neither the brief's criterion (< half in 3 of 4)
  nor mine against the derivation was met.
