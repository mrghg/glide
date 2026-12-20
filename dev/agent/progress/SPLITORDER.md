# SPLITORDER — the order of advection and turbulence within a step

Exploratory task, NOT in the human's pre-approved list; nothing merges without him.
Branch `agent/SPLITORDER` from origin/main e14c6f2. Draft PR only.
Started 2026-12-19 23:16 UTC (`date -u`). Deadline for the final report: **2026-12-20 05:16 UTC**;
draft PR by 01:16 UTC. Limits: 12 CPU threads, 25 GB, 2 GPU-hours (holds < 25 min, logged).
Decision number: 0043 is taken by ALLON (PR #113), so this takes **0044** (proposed).

## Code reading and derivation (23:20–00:10 UTC, before any run)

Written out in docs/validation/step-splitting.md §1–2 and physics.md §6 (the full notes
are in this file's history at commit 8901ec6): one-sided orders err by
±(Δt/2)[U(z_n) − U(z_0)], symmetric is second order; the forward harness ran the same
order as the backward run.

## Expectations, written before any run (question 2)

(a) Reciprocity (half kick on, as the review; surface receptors; rows h/10, columns 3 km).
- bwd AV / fwd AV (today): the reviewer's pattern (convective rows 7–12 near +11%, far −3%).
- bwd AV / fwd TF and bwd TF / fwd AV (mirrors): flat within noise; fwd TF equals the
  reviewer's `cf_VA` maps bit for bit.
- bwd TF / fwd TF: the pattern reversed, same size: rows 7–12 near ≈ −7%, far ≈ +2.4%
  (convective); k = 0–1 ≈ −0.7%, k = 10–12 ≈ +2%; agreement ≈ AV/AV's.
- bwd sym / fwd sym: flat, agreement ≈ the mirrors' (0.93).
- The stable low-row far deficit (rows 0–2, k = 10–12, −3% with the mirror): NOT splitting;
  predicted to remain in every mirrored pair and in sym/sym.
- At 30 s: AV/AV pattern about halves row by row; mirrors and sym/sym stay flat.
- Sums unchanged by the arrangement (columns exchange material).
Counts against: TF/TF not reversed; sym/sym keeping > 1/4 of the AV/AV pattern; mirrors
not flat; sums moved by more than their noise.

(b) Real footprints (Jan 2024; MHD 10 m 13 UTC, TAC 185 m 13 UTC and 06 UTC 17 Jan, one more
stable night; 16 members paired; arrangement minus today).
- 0–40 m total: |Δ| < 0.2% everywhere (no first-order mechanism moves the total).
- Along-wind: the shift is (Δt/2)ΔU between the counted (0–40 m) and the release height:
  MHD 10 m ≈ 0 (both near the ground); TAC 185 m: TF − AV ≈ −Δt(U_185 − U_sfc) ≈ 100–350 m
  toward the receptor (night larger); symmetric half of it. First moment of the 0–40 m
  footprint: ≤ 0.1% relative; near/far split ≤ 0.1 percentage point.
- Per-cell rms relative change over the 90% cells: systematic part ≲ 0.5%, the rest noise.
- At 30 s the AV − symmetric differences halve.
- So: immaterial against the 1% tolerance on the ~25 km output grid. Counts against: a
  resolved (> 3 s.e.) change > 0.5% in the 0–40 m total or first moment.

## Status (03:10 UTC; final)

- [x] option on every path, 28 tests (`tests/test_step_splitting.py`), draft PR #114 (23:37)
- [x] CPU smoke golden at the default: bit-identical at 058c95f (`golden/smoke_cpu_1.out`)
- [x] reciprocity: seeds 1, 4, 7 at 60 s, seeds 1, 4 at 30 s (`recip/`, `recip/tables.txt`)
- [x] real met: jan17 60 s and 30 s, jan25n 60 s (jan25n 30 s cancelled); GPU holds 33.6 min
- [x] docs page, decision 0044 (proposed), physics.md §3/§6 entry, decisions README row
- [x] full CPU suite at 111766c: 1 failed (`test_scheme_kwargs_forwards_meander_only_for_
  hanna`: it lists every forwarded keyword; my option added one; fixed in beb9b09 as
  HALFKICK did); 1163 passed, 32 skipped, 16 deselected (preflight). Rerun at beb9b09:
  1164 passed, 32 skipped, 16 deselected.
- [x] CPU golden at 5332eb1: bit-identical (`golden/smoke_cpu_2.out`)

## Results against the expectations (filled as they come)

- fwd TF equals the review's `cf_VA`: bit for bit at seed 1 (4 threads); at seeds 4 and 7
  (run with 2 threads) equal to 1e-11 relative, not bitwise (thread count, argued).
- Mirrors and SYM/SYM flat against each other (≤ 0.1% paired), AV/AV the review's pattern,
  TF/TF reversed at the same size, the sums unchanged, the stable low-row far deficit
  left in the mirror (−3.2 ± 1.5%), the AV/AV pattern halved at 30 s: all as expected.
- TF/TF agreement is NOT ≈ AV/AV's (expectation wrong): 0.926 ± 0.012 against 0.872 ±
  0.025 (convective), 0.916 against 0.898 (stable).
- Real met jan17 at 30 s (12 h): all changes small; TAC night total +0.42 ± 0.11% (TF),
  +0.18 ± 0.08% (SYM); first moments within 0.11 km.

- Real met jan25n (night, 60 s, 16 members, 24 h; measured 01:45): MHD 10 m TF−AV first
  moment +2.44 ± 0.15 km (+0.35%), share < 100 km −1.33 ± 0.04% rel, total −0.07 ± 0.03%;
  SYM−AV about half (+1.07 km). Prediction (MHD ≈ 0, near/far ≤ 0.1 pp) FAILED. TACn 185 m
  TF−AV first moment −0.41 ± 0.14 km (predicted 100–350 m toward the receptor: agrees),
  total −0.42 ± 0.09% (predicted |Δ| < 0.2%: FAILED).
- Expectation for hold 4 (jan25n at 30 s, 12 h; written 01:50 before it ran): if the MHD
  shift is a first-order splitting term, TF−AV first moment over ages < 12 h halves from
  +1.59 ± 0.09 km (60 s) to about +0.8 km; SYM−AV from +0.63 to about +0.3 km. Counts
  against: a 30 s value above 3/4 of the 60 s one, beyond 3 s.e.

- DEFECT OF THE OPTION FOUND (measured 01:50, `diag/below_ground.py`, `.json`): under
  `turbulence_first`, and the second half leg of `symmetric`, the advection comes after the
  turbulence step's ground reflection, so the resolved w can leave a node below the ground,
  where the gridder drops it from the footprint (layers [0, 40) m ...). Reciprocity column
  with w added, 20 steps of 60 s from 0–40 m: below ground at the nodes 0 (AV) / 1.1% (TF)
  / 0.6% (SYM) at w = 0.01 m/s, 0 / 4.2% / 2.1% at 0.03 m/s (stable); 0 / 0.4% / 0.2% and
  0 / 1.4% / 0.7% (convective). None at w ≤ 0 and none in the reciprocity runs (w = 0). So
  the real-met TF and SYM differences mix the order's effect with this loss. STOP RULE (my
  pre-stated real-met expectations failed): physics not changed; the fix (reflect at the
  ground after the last leg, as the turbulence step does) is left for the human.
  Hold 4 cancelled before it ran, so its expectation was not tested.
- My mistake: before the first commit I ran only tests/test_reciprocity.py and
  tests/test_hanna.py, not tests/test_main_config.py, so the forwarding test failure was
  found only by the full suite.

- Second defect (fresh-context review, 03:05): static `_half_leg_alphas` gives no
  shift when the midpoint weight is exactly 0/1 (midpoint on a met timestamp,
  7200/dt odd), so it disagrees with the runtime path. It does not touch dt = 60 or 30 s. Not fixed (stop rule).

## Incidents

- 23:4x Launched a third reciprocity process past the 12-thread limit; killed by PID at once.
- Prefetch: two runs collided in one run directory under outputs (rmtree crash); run
  outputs moved to scratch. `--prefetch` without `--met-cache`, and the store glob (the
  worktree has no `data/`), fixed in the runner.
- 23:54 The CPU golden failed to start: the worktree has no `data/`; linked only the Dec 2023
  and Jan 2024 stores (gitignored symlinks) and reran.
- 23:58 Replanned the GPU queue (one run per hold was too slow to get through the lock):
  stopped my own waiting chains by PID, requeued as three holds of several runs side by side.
- 01:12 The first hold had waited an hour for the lock (other agents' holds). Stopped my
  queue script (not its waiting hold) and queued holds 2 and 3 at once as separate waiters.

## Second round (from 03:10 UTC; limit 05:39 UTC, 60 GPU-min)

Fixes in 36fbc83 (both defects); tests fail on the unfixed hanna.py/main.py (6 of 10).
Expectations for the post-fix real-met runs (written 03:18, before they ran; same cases,
seed 42, AV runs unchanged by construction so not rerun):
- The fix only restores node deposits lost below the ground, so totals can only rise
  against the pre-fix TF/SYM runs. TAC jan17 night total TF−AV stays ≥ +0.6% (it was
  +0.78 ± 0.10%); TAC jan25n TF−AV (−0.42%) moves up toward 0 or above.
- MHD jan25n 0–3 h total (−0.90%) moves toward 0.
- The MHD jan25n first-moment shift (+2.44 km) survives at more than half its size: the
  loss was at most a few % of near-ground deposits, too little to move the first moment
  by 0.35% unless strongly biased in space. Counts against: TF−AV below +1.2 km.

Post-fix results (hold A 03:52:34–04:04:09, 11.6 GPU-min; measured, TF−AV, 16 members):
MHD jan25n first moment +1.62 ± 0.14 km (was +2.44), total +0.27 ± 0.03% (was −0.07),
0–3 h total −0.31% (was −0.90); per-age-band shifts nearly unchanged (0–3 h +0.70 km, was
+0.77). TAC jan17 night total +0.98 ± 0.10% (was +0.78); SYM +0.53% (was +0.41). All four
expectations above met. The fix raised TF totals by 0.03–0.34% (never lowered, as argued).
Expectations for hold B (written 04:08, before it ran): jan25n, fixed code, w = 0 (seed
1042) and w kept (seed 2042), TF−AV each. (a) Replicate s2042: MHD first moment within
2 SE of +1.6 km. (b) w = 0: if the resolved w (beyond the ground loss now fixed) drives
the MHD shift, it falls below +0.5 km; I expect it NOT to (argued: per-age-band shifts
grow with age, as from a small change in the particles' mean height and so mean wind,
which the column read can make without w); counts against: < +0.8 km.
Checks at the fixed code (98d8c79): CPU smoke golden PASS bit-identical
(`golden/smoke_cpu_3.out`); seeded digests equal to main e14c6f2 (`digests/`); full CPU
suite 1173 passed, 32 skipped, 1 failed (test_convmem_scripts micro memory measurement
under node load; passes 2/2 alone on the branch, 1/1 on main), preflight deselected.
Hold B requested 04:07:26, started 04:36:05 (lock held by others until then).
Hold B 04:36:05–04:45:08 (9.0 GPU-min; phase 2 total 20.6, all phases 54.2). MHD jan25n
TF−AV: seed 2042 +1.49 ± 0.49 km (expectation (a) met); w = 0 (seed 1042) +3.79 ± 0.18 km,
0–3 h total −1.71% (expectation (b) met: not the resolved w). With w = 0 total changes can
only come from the column read position (argued). Per-band shift mechanism (column read
via heights vs non-telescoping height term) NOT identified: needs a variant, not done.

## Third round (review findings; from 06:00 UTC, limit 07:10, CPU only)
Checked each finding of outputs/agents/SPLITORDER/review/REVIEW.md; all accepted, with:
- Mechanism: reproduced with my own 6 h CPU pair + code (mechanism/telescoped.py): shift
  +1.01 ± 0.12 km, telescoped +0.69 km (reviewer 0.61; bilinear vs nearest-column receptor
  wind), remainder +0.31 ± 0.12. Decomposition reproduced (decompose.py): re-weight
  +0.86 ± 0.14, within +0.76 ± 0.02 km. Reservation: the reviewer's below-40 m particles
  move only +0.08 km at 6 h, so the within-band footprint shift is not simply displacement
  of counted particles; how it divides is left open (page says so).
- Estimators: reproduced t = −2.5 (MHD jan17 moment), +2.6 / +2.3 (TACd total / moment).
- Cell rms bootstrap SD 0.20% (reproduced). Cost paired SE 0.55% (taken from reviewer).
- Seed 2042: not a layout or runner difference (same records). Member maps diverge in all
  members at once at ages 9–12 h (L1 0.03→0.08; seed 42 0.03→0.04): the shared default
  generator desynchronised. Candidate: convection's position-dependent draw count (code
  read); a 4×2000 CPU pair made identical draw sequences, so not reproduced. Paired SE still
  valid (independent members), not efficient; unpaired values given.
- Tests: tests/test_step_splitting_coverage.py (9): reviewer's hook test + varying-field
  column/leg-time test; scratch-src mutations each caught (mutations_coverage.log).
- Not done: src docstring/assert for `_half_leg_alphas` (documented in the page instead,
  to keep src identical to the compiled-golden commit).
