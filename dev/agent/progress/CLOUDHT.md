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

Condensed (full text in git history at 2bf0bb2 and in docs/convection.md §5):
- The default's cloud is whole cells: entrain 0 … i_b − 1, index-linear detrainment over
  i_b … i_t; it jumps by a cell's share as the LCL or the B crossing passes a level. B at
  i_b is not read by the top search (the skip).
- Derived: the effective base is unbiased within ±½ cell; mean detrainment ⅙ cell high;
  the CONVDAYS nearest rule ½ cell low, so the swap moved the cloud about three times the
  default's bias. Argued consequence: an unbiased rule moves R by a part of the swap's
  effect, not the larger part.
- Chosen: fractional cells (ξ_b from ln p_LCL, ξ_t the first zero of interpolated B from
  ξ_b, partial-cell e and d, one-cell detrainment floor). Rejected: nearest level
  (discontinuous, biased); sub-grid cells (changes matrix size, host rule, placement).
- Review (21 Dec 23:27): `interpolated` is two changes, partial cells and the search from
  the base; the variant `interpolated_skip` (partial cells, default search) was added.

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
- Before any particle run: a zero-depth point deposit jumps between cells (max |ΔP| 0.49),
  so the detrainment depth is floored at one cell (`FRACTIONAL_MIN_DEPTH = 1`).
- 16:56 particle runs queued (`logs/driver1.sh`, code f383e4f). 17:02 offline:
  `offline_17_19.md`. My revised expectation from it (|shift| < 0.2%) was wrong: V is the
  backward transfer out of 0–40 m and does not see where lofted air goes.
- 17:20 option forced on over the convection tests: 18 fail against 10 with `conv` alone
  (extra 8: 2 pin the default, 4 force i_lcl/i_lnb, 2 synthetic skip cases).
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
  option raises the 40-level 0–40 m footprint by 0.09–0.57% in 8 (the shift tracks R_mcl,
  Pearson −0.93; one of four positive-R entries moved the wrong way, 25 TACd).
- Against the expectations (restated after the review): E1 R ranges met in 3 of 4, its
  share criterion in 2 of 4 (61%, 54% on 19 Jan above 50%); E2 17 TACn met, 19 MHD not
  (|ΔR| 0.34 > 0.2, under 3 SE); E3 met; E4 (committed "in every entry") not met: 19 MHD
  240-level +0.18 ± 0.08 > |−0.16| (29 TAC formally, noise); E5 met; E6 narrowly missed.
  The brief's criterion and mine against the derivation: neither met.

## 5. Review of PR #119 (from 23:27 UTC; limit 02:56; GPU ≤ 70 min more)

- 23:28 X1–X3 committed (0c75dae) before the code; 23:29 `interpolated_skip` (7c0a354,
  two lines in `fractional_cloud_extent_columns`); runner variant `cloudhtskip`.
- H8 23:33:31–23:51:45 (18.2 min): `interpolated_skip` 40 levels, 17/19/29 Jan. 17 Jan
  record identical in every observable to the review's independent patch.
  Separation (40-level shifts, interp vs mcl = skip vs mcl + interp vs skip): 17 MHD
  +0.57 = +0.54 + 0.04; 17 TACd +0.44 = +0.40 + 0.04; 19 TACd +0.45 = +0.13 + 0.32;
  19 TACn +0.20 = +0.14 + 0.06; 29 MHD +0.42 = +0.32 + 0.09. My argued "skip is the
  larger candidate" withdrawn (true only at 19 TACd).
- 240-level variant arms: H9 00:10:12–00:22:05 (29 Jan), H10 00:40:19–00:52:49 (19),
  H11 01:00:55–01:13:26 (17). R variant (interpolated; mcl): 17 MHD −0.63 (−0.59; −1.10),
  17 TACd −0.50 (−0.49; −0.86), 19 TACd −0.41 (−0.10; −0.53), 19 TACn −0.23 (−0.17;
  −0.36), 29 MHD −0.80 (−0.74; −1.09). X3 met (240-level difference ≤ 0.04).
  X1 met; X2 met except 19 TACd (R −0.41 outside −0.35 to −0.05: the variant keeps 29%
  of the shift there); "against" not triggered at 29 MHD (79% kept). X3 pending.
- New tests (55 in the file): B(base) sweep (variant ratio 1.7; interpolated max |ΔP|
  0.31, the check fails for it, asserted); diagnosed deep cloud well-mixed (first
  version changed T, q without p and failed under first_above too: a test artefact,
  fixed by integrating p); CPU/CUDA agreement (queued, `logs/driver6.sh`).
- convmem_micro: new test failed before the fix (`tests/convmem_newtest_before_fix.log`),
  passes after.
- mcl-only arms' commits: small CPU reruns from old src and HEAD identical in all
  observables (`logs/defaultpath_oldmain_check.txt`). My mistake: those four CPU runs
  (12 threads) overlapped the 40-level hold's 12 threads for about 2.5 min (23:37–23:40).
- 00:00 convection tests at defaults + convmem (b01d16c): 187 passed, 3 skipped (CUDA).
  Seeded digests at b01d16c: 234/234 identical to main.
  CPU smoke golden at b01d16c: PASS, bit-identical. Compiled CUDA golden not rerun
  (default-path change: one membership test in eager code; digests identical).
- CPU/CUDA tests: H12 01:19:10–01:19:25 failed (float32 ξ_t tolerance 1e-4, off by
  1.2e-4; set before deriving it). Test revised: float64 (1e-9) and float32 (1e-3,
  derived, disclosed); H13 01:20:15–01:20:29: 5 passed (with mcl's). GPU this round
  55.6 min (holds H8–H13).
