# SECHECK — are the member-based standard errors of the real-meteorology studies sound?

- status: DONE (draft PR #110); report 2026-12-19 ~23:45 UTC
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

## Done
- **Identity check (measured):** 19 Jan, 32 sub-steps, seed 42, on main 4f1cfc9 (src tree
  7834bf16) reproduces A5A-SUB's record (tree b8835ced) bit for bit (`check/`). The new seeds
  run the model of the seed-42 arm.
- **Cross-case correlation (measured, existing records):** member k of one night against member
  k of another at seed 42: r 0.3-0.6; on the 32-vs-128 influence 0.25-0.41. Pooled statements
  over seed-42 nights: SE x1.5-2.1 by the joint jackknife (docs page §3).

- **Seed test (measured; `outputs/agents/SECHECK/analysis.md` §2).** Production 32 vs 128,
  0-40 m: λ̂ 1.26, 95% 0.87-1.91 (MC), 15 dof: λ = 1 not rejected (expected result met; the
  against-criterion, lower bound > 1, not met). Run means at one count: 1.07 (0.85-1.28,
  54 dof). By site: TAC 10 m 0.76, MHD 0.79; **TAC 185 m 1.88 (1.10-4.56, P 0.01)**, all from
  the seed-42 entries (highest on all three nights); new seeds alone 1.49 (0.73-8.9, 2 dof).
  Undetermined whether a shared seed-42 draw or a real underestimate at 185 m.
- **Grid (measured):** A5's case, 12 h, 40 vs 240, seeds 317100/317200: λ̂ 0.63 (0.34-2.25).
- **64-run offset (measured):** seed 42 TAC 10 m δ −0.10% ± 0.06% (prod, joint jackknife),
  −0.14% ± 0.06% (half kick; same draw, r 0.8-0.97); new seeds (29 Jan, 2) **+0.11% ± 0.05%**.
  Pre-stated: within 2 SE of 0 at new seeds: met at 2.0 SE (edge). Supported, not settled.
- **Pooled statements (measured, joint jackknife):** half-kick TAC 185 m at 32 +0.18%: z 4.1 →
  2.2; TAC 10 m at 64 −0.13%: −3.6 → −1.8; HALFKICK H0 test +0.23%: 3.1 → 1.8 (H0 not refuted);
  A5A-SUB order p = 1.16 ± 0.12 → ± 0.18.
- Detail, claims table with z before/after: `docs/validation/standard-errors.md`.

## Not done
- 4 Jan night, third seeds of 19/29 Jan, 64 at 19 Jan, 17 Jan production seeds and grid seeds
  3-5: queued, never got the lock (21:23-23:40 UTC the lock went to other agents); withdrawn.
- Half-kick option runs at new seeds (HALFKICK checkout): not run (lower priority than the
  coordinator's list; the option's seed-42 runs are near-duplicates of production's).
- Not checked: main reproduces the seed-42 *128*-sub-step records bit for bit (only 32 checked).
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

## GPU holds (`outputs/agents/SECHECK/gpu_holds.log`)
19:48 (failed, 10 s); 20:02-20:17 (19 Jan); 20:35-20:55 (29 Jan); 21:11-21:22 (grid). About
47 GPU-minutes.

## Regenerate
- `CUDA_VISIBLE_DEVICES="" python scripts/validation/standard_errors/analyse.py --out outputs/agents/SECHECK`
- runs: `scripts/validation/standard_errors/run_seeds.py` (see the page's Regenerating).
