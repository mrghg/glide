# SECHECK — are the member-based standard errors of the real-meteorology studies sound?

- status: DONE (draft PR #110); seeds 4-6 run 20 Dec 07:25-08:20, report ~08:40 UTC
- **review round: started 2026-12-20 00:02 UTC, report due 02:32 UTC** (lock wait bounded to 01:32)
- lock not obtained 00:04-01:55 (queue4); coordinator extension at 02:45: one waiter until 03:32
  (queue5), report by 04:15 UTC
- model: claude-opus-5-5   branch: agent/SECHECK (from origin/main 4f1cfc9)
- started: 2026-12-19 19:43 UTC   **final report due: 2026-12-20 00:43 UTC**
- scope: a study; no change under `src/`. Limits: 8 CPU threads, 20 GB host, 3 GPU-hours.
- records: `outputs/agents/SECHECK/` (main checkout); met cache copy
  `/scratch/u6za/chxmr.u6za/SECHECK/met` (from `glide-A5A-SUB-cache/met`).

## Plan (written before any run)

**What a member is (derived from the code; detail in docs/validation/standard-errors.md).**
Member k of site j is release `16j + k` of one `kind: samples` batch (TAC 185 m, TAC 10 m,
MHD 10 m; 16 each). Its release times come from a CPU generator seeded `seed + release index`;
its turbulence, start-velocity and convection draws are its own elements of tensors drawn from
torch's default CUDA generator, seeded once per run with `seed`. Nothing random is drawn once
per batch and applied to all members, and the meteorology is deterministic. So, given the code,
the 16 members of one case are independent and identically distributed and the member SE is a
consistent estimate of the seed-to-seed sd of that case's ratio (15 dof each).
What it cannot see: anything shared between *cases*. Runs with the same seed and particle layout
consume the same random numbers member by member: on different nights (the A5A-SUB and HALFKICK
nights are all seed 42), and between settings with the same count (grids, options). Pooled or
cross-case statements that treat cases as independent then understate their errors.

**Test (pre-stated).** Per case c (night x site), seeds s (42 plus new), the 32-vs-128 ratio
e_cs with member SE σ_cs. Q_c = Σ_s (e_cs − ê_c)²/σ_cs² (ê_c inverse-variance mean) is
λ²·χ²(R_c − 1) if the true seed sd is λ·σ. λ̂² = ΣQ/Σ(R_c − 1), CI from χ² quantiles, checked
by a Monte Carlo null that also draws the SEs with 15 dof. Pooled, and by 185 m / 10 m, stable /
other (MHD on these nights is convective at 06 UTC).

**Budget and power.** Hold = 2 new seeds of one night (128 x 2 and 32 x 2, 3 at once, ~15 min).
Nights in order 19, 29, 4, 17 Jan (production), 2 new seeds each = 4 holds, then a third seed
per night if the lock allows. Seeds `100000 + 1000·day + 100·replicate` (100 apart: no shared
release streams; distinct per night so new-seed cases share nothing).
Pooled dof and 95% CI for λ if λ̂ = 1 / power of a one-sided 5% test at λ = 1.3, 1.5, 2:
- 4 nights x 3 sites x 2 new seeds: 24 dof, λ in 0.78-1.39; power 0.61 / 0.88 / 1.00.
- with a third seed: 36 dof, 0.81-1.30; 0.74 / 0.96 / 1.00.
- one site class (4 cases, 2 new seeds): 8 dof, 0.68-1.92; 0.33 / 0.55 / 0.87.
So an inflation of 1.5 or more is detectable pooled; 1.2-1.3 is not reliably detectable.

**Expected result (derived): λ ≈ 1 within a case.** Against: a pooled CI for λ excluding 1
(lower bound above 1). A cross-case component is tested from the existing seed-42 records
(member correlation between nights at one seed) and, as control, between my nights (distinct
seeds: expected 0).

**Added 20:00 UTC after the coordinator's message (before the runs it concerns).** Also run
64 sub-steps at the new seeds, to test the HALFKICK review's 64-run offset. Expected (derived):
it is seed 42's draw shared by every night (all seed-42 64-runs use the same random numbers);
then the offset δ = F64/[F128 + (F32 − F128)/3] − 1 pooled over independent new seeds is within
2 SE of 0. Against: new seeds give δ < 0 beyond 2 SE at TAC 10 m. Vertical grid: A5's 240-level
48-h run used 29.5 GB host memory (over my 20 GB), so the grid replicates are A5's case at 12 h,
40 vs 240 levels, 32 sub-steps, four new seeds (no seed-42 arm at 12 h), met cache on the device
(`realmet_on_device.py`), paired by member within a seed.
Power of the offset test: production per-case SE of δ at TAC 10 m is 0.078% (median, seed-42
records), so six independent new-seed cases pool to about 0.032%: an offset of −0.10% to
−0.15% would show at 3-5 SE; one of −0.06% or less would not be resolved.

**Added 00:10 UTC 20 Dec, after the review and before the runs it concerns: Tacolneston 185 m.**
Runs: (f) 19 Jan, 128 sub-steps, seed 42, 12 h, at the record's own tree e145f29e (src differs
from main in 11 files), compared bit for bit with A5A-SUB's record; then new seeds 1x9300 ...
1x9600 on 19 and 29 Jan at 32 and 128 (as many as the lock allows). Statistic: TAC 185 m,
0-40 m, 32 vs 128, member-paired. Pre-stated reading:
- λ̂_new = the variance-ratio λ̂ over the *new seeds only* (seed 42 left out), MC 95% CI.
  d42 = seed 42's entry minus the new-seed mean of its night, averaged over 19 and 29 Jan, its SE
  with the two seed-42 errors correlated at the measured 0.85.
- "Member SE understates at 185 m": λ̂_new's 95% lower bound above 1.
- "Seed 42 was a high draw": λ̂_new's CI contains 1 and d42 > 0 beyond 2 SE.
- Neither: CI contains 1 and d42 within 2 SE: the excess is not reproduced (chance among the
  pre-stated subgroups). If (f) is not bit-identical: a code difference; the rerun replaces
  the record as the seed-42 arm and the test is redone.
- Power (χ²): new-seed dof 4 (one hold) gives about 0.65 at λ = 2; dof 8 about 0.87.

## Done (first round; figures as revised after the review)
- Identity: main 4f1cfc9 reproduces A5A-SUB's 19 Jan seed-42 32-sub-step record bit for bit.
- Cross-case sharing at seed 42 (measured): member r 0.3-0.6; pooled SEs x1.50-2.22 (joint
  jackknife). Seed test, pre-stated nights: λ̂ 1.37 (0.92-2.21); run means 1.07 (0.85-1.28);
  TAC 185 m 2.04 (1.13-5.73, P 0.007). Grid (12 h): 0.63 (0.34-2.25). Detail: the page.

## 185 m runs after the review (measured; holds 03:13-03:33, 07:25-07:46, 08:00-08:20, 20 Dec)
- (f) 19 Jan, n128, s42, 12 h, at the exported tree e145f29e: **bit-identical** to A5A-SUB's
  record in all 8 observables (`/scratch/u6za/chxmr.u6za/SECHECK/rerun_f/`). No code difference.
- Seeds 3-6 (119300-119600, 129300-129600) at 32 and 128: six new seeds per night. Rule of 00:10
  applied unchanged. TAC 185 m new seeds alone: λ̂ 0.99 (MC 0.63-1.67, 10 dof, P 0.54; power
  0.89 at λ = 2). Seed 42 − new-seed mean: 19 Jan +0.31% ± 0.13% (z 2.5), 29 Jan +0.33% ±
  0.13% (z 2.6); d42 +0.32% ± 0.12% (z 2.7). **"Seed 42 was a high draw": supported.** "Member
  SE understates at 185 m": not supported. (After seed 3 alone: 1.26, 0.70-3.54, 4 dof.)
- Primary row 1.04 (0.78-1.30, 36 dof); run means 0.94 (0.78-1.05); §4 upper bound 1.30; 12
  entries below 2σ at it. Control cell TAC 185 m 128: −0.01 ± 0.03 over 96 pairs (was +0.21).

## Review response (20 Dec; review `outputs/agents/SECHECK/review/REVIEW.md`)
Each finding rechecked here before changing the page (measured unless said).
1. Primary row: agreed. Recomputed 1.37 (MC 0.92-2.21, P 0.065) on 19+29 Jan; relabelled, A5's
   batch shown as added afterwards; §4 uses the primary's upper bound (2.21, then 1.67 with the
   third seeds). (My plan named 4 and 17 Jan too; I
   wrongly let A5's batch stand in for 17 Jan.)
2. 64 test: agreed, z +2.04 fails "within 2 SE": now "inconclusive by its own rule". Same-night
   −0.17% ± 0.08%, MHD new seeds −0.134% ± 0.071% reproduced. HKLOOSE recomputed from its raw
   records: TAC 10 m +0.023% ± 0.051% (4 seeds), −0.028% ± 0.035% with seed 43, against seed
   42 −0.153% ± 0.060%: matches the review. K_eff recomputed: r 0.37 (hk, 8) and 0.29 (prod, 5),
   2.2 and 2.3; prod-vs-hk δ r 0.84-0.96. Page cites HKLOOSE as the stronger evidence.
3. 185 m leaning: agreed on the data then (r 0.85 measured; ρ = 1 P 0.011, 0.014 with TACn).
   The third seeds and (f) then moved the reading the other way (above); the page says so.
4. Jackknife SE uncertainty: agreed; z ranges and t15 P added (2.2 → 1.4-3.0). HALFKICK's rule
   checked in `dev/agent/progress/HALFKICK.md` on main: "confirmed-as-noise if within 2 SE":
   page now says confirmed as noise.
5. Seed 43: agreed. Shifted-member r recomputed: −0.71 to +0.33, mean −0.03 (15 cells). The
   device generator is seeded with the run seed whatever `rng_streams` says (main.py 1829-1851,
   read). Mechanism and the `rng_streams` caveat added to §3 and §5.
6. List: agreed. CLAIMS extended from a scan of every "x% ± y%" in the two pages on main
   (e14c6f2) to all particle-run entries with z 2-4.5; the "below 2 at 2.21" list is now
   generated (38 entries); "2-3.5" fixed; the z 1.9 entry relabelled "never a 2σ result"; grid
   replicates stated to bound nothing for the 48 h entries; λ for grid/option = extrapolation.
Minor: 7 r 0.55-0.99 (0.84-0.98 at TAC) recomputed; 8 range 1.50-2.22; 9 control cell named
(r +0.208 ± 0.061 mine; P 0.006 the review's permutation); 10 order row provenance; 11 equal
weights; 12 "z recomputed", HALFKICK stated 3.3; 13 `rng_streams` (rec. 2); 14 data link advice
(and my own worktree link replaced by one link to the Jan 2024 store); 15 `MAIN` from git, §6
before §7. Also fixed the incomplete run example. No disagreements.

## Not done
- 4 Jan night, third seeds of 19/29 Jan, 64 at 19 Jan, 17 Jan production seeds and grid seeds
  3-5: queued, never got the lock (21:23-23:40 UTC the lock went to other agents); withdrawn.
- Half-kick option runs at new seeds (HALFKICK checkout): not run (lower priority than the
  coordinator's list; the option's seed-42 runs are near-duplicates of production's).
- A designed test of a batch-level component (members in separate batches): not run; the code
  has none, and only TAC 185 m hints at an excess.

## Incidents
- Hold 1 (19:48 UTC) failed in 10 s: the worktree has no `data/era5-arco` (gitignored);
  symlinked it to the project store (untracked). About 1 GPU-minute.
- The two concurrent 240-level runs peaked at about 20 GB host memory together (at the limit);
  the runner then allowed one fine-grid run at a time.
- `kill $(pgrep -f queue3.sh)` matched and killed my own tool shell as well as missing the
  queue (pgrep matched the command line); no other process affected; the queue was then
  stopped by PID.
- Mid-task plan change after the coordinator's message (64 runs, grid replicates); recorded
  above before those runs.
- 20 Dec 00:04: started the review-round queue with `CUDA_VISIBLE_DEVICES` empty (it would have
  hidden the GPU from the runs); stopped it by PID within 15 s, before it had the lock; restarted.
- 20 Dec 08:22: I updated PR #110's body from `prbody.md` in the shared session scratchpad, which
  another session (CONVDAYS) had overwritten with its own PR body; #110 showed CONVDAYS's text
  for about a minute until I restored it from a private file. Lesson: private subfolder only.

## GPU holds (`outputs/agents/SECHECK/gpu_holds.log`)
19:48 (failed, 10 s); 20:02-20:17 (19 Jan); 20:35-20:55 (29 Jan); 21:11-21:22 (grid);
20 Dec 03:13-03:33 (f + third seeds), 07:25-07:46 and 08:00-08:20 (seeds 4-6). About 108
GPU-minutes. Lock waits without a hold: 00:04-01:55
and 02:47-03:13.

## Regenerate
- `CUDA_VISIBLE_DEVICES="" python scripts/validation/standard_errors/analyse.py` (writes the main
  checkout's `outputs/agents/SECHECK`)
- runs: `scripts/validation/standard_errors/run_seeds.py` (see the page's Regenerating).
