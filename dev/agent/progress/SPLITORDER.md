# SPLITORDER — the order of advection and turbulence within a step

Exploratory task, NOT in the human's pre-approved list; nothing merges without him.
Branch `agent/SPLITORDER` from origin/main e14c6f2. Draft PR only.
Started 2026-12-19 23:16 UTC (`date -u`). Deadline for the final report: **2026-12-20 05:16 UTC**;
draft PR by 01:16 UTC. Limits: 12 CPU threads, 25 GB, 2 GPU-hours (holds < 25 min, logged).
Decision number: 0043 is taken by ALLON (PR #113), so this takes **0044** (proposed).

## Code reading (question 1; read 23:20–23:40 UTC)

Per outer step (backward, `t_cursor` → `t_cursor − Δt`), on every path today:
1. node deposit (trapezoid, decision 0029) at the step's upper node, before anything moves;
2. RK2 advection with U at the particle's starting (x, y, z); both stages at the step's
   midpoint time; the probe moves z by the resolved w only (turbulent z is not in it);
3. turbulence step at the ADVECTED column (h, u*, σ, wind axes read at the advected x, y),
   n sub-steps of OU + displacement + interface + reflection; meander at the outer dt;
4. convection (first step of each met bracket); 5. `endpoint` deposit (non-default) /
   escape check.
Dynamic CPU path: 2 in `main._run`, 3 in `HannaScheme.step`. Static path: 2+3 in
`HannaScheme._step_core` (one compiled graph). Forward harness (`tests/test_reciprocity.py`
`run_particles`): 2 (wind-negated window) then 3 with `_forward_in_time`: the SAME order.
So time (midpoint) is symmetric under reversal; the height of the advection wind and the
column of the turbulence step are not: each direction uses the start height for U and the
end column for turbulence, in its own direction of integration.

## Derivation (before any run)

U depending on z only (horizontally uniform, steady): backward node-n position under
advect-first (AV) is x0 − Δt Σ_{j<n} U(z_j) (left sum), turbulence-first (TF) the right sum,
the continuous path (to O(Δt²) per step, trapezoid) the mean of the two. Telescoping:
x_AV − x_exact = +(Δt/2)[U(z_n) − U(z_0)] (downwind of exact, i.e. short of the upwind
travel, when the particle has risen into faster wind), x_TF − x_exact = −(Δt/2)[...] exactly
opposite. A boundary term: it does not grow with time; per node it depends only on the
current and the release height. Neither order is more accurate; both are first order with
opposite signs. Symmetric (half advection, turbulence, half advection; Strang) is the
trapezoid: O(Δt²). With U(x, z, t) the same holds at leading order (the horizontal variation
is handled by RK2 inside each leg). Turbulence column: AV reads it at the step's backward
end, TF at its start, symmetric at the midpoint (first, first, second order). Cost of
symmetric: two RK2 legs = 4 wind evaluations (8 grid_samples of the two met times) per step
against 2 (4); TF costs nothing extra.

Forward run of the reciprocity test under AV: forward displacement error −(Δt/2)(U_end −
U_start) in its own direction, so b/f displacement difference Δt[U(z_S) − U(z_R)], as the
reviewer found; backward AV is the exact mirror of forward TF (and TF of AV, symmetric of
symmetric).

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
