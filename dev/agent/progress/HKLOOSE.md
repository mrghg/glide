# HKLOOSE — the 64-sub-step offset, and the half kick's cost on the compiled path

- status: DONE (draft PR #112; decisions for the human in the PR and the final report)
- model: claude-opus-5-5   branch: agent/HKLOOSE (from origin/main e14c6f2)
- started: 2026-12-19 20:49 UTC   **final report due 2026-12-20 01:19 UTC** (4.5 h);
  draft PR due 22:19 UTC
- limits: 8 CPU threads, 20 GB, 2 GPU-hours (shared lock, holds < 25 min, logged in
  `outputs/agents/HKLOOSE/gpu_holds.log`)
- no change to model behaviour: no default, fixture or tolerance changed; nothing under `src/`
  changed (CPU smoke golden bit-identical at 9e74cdc, 4 threads:
  `outputs/agents/HKLOOSE/golden_cpu_9e74cdc.txt`)
- draft PR #112 (opened 21:03 UTC)

## Summary of findings (details and tables: docs/validation/substep-error.md, "The 64-sub-step offset")

- **A: the offset is best read as one seed-42 realisation, not a count effect.** At one seed and
  count, cases share much of the draw sequence particle for particle (one batch, generators
  seeded by `release.seed`, a fixed order until a data-dependent convective draw). Member
  footprints correlate across nights at 0.45 at the same count and production against the option
  at 0.94 (measured). The seed-42 cases are about 2.2 independent ones (1.9–3.4). With the joint
  jackknife the TAC 10 m δ at 64 is −0.14% ± 0.061% (z −2.2), unremarkable among 15 shared
  offsets (Σz² 14.2, expected 15). Five other seeds pool to −0.03% ± 0.035%: excludes −0.15%, not
  about −0.08%; seed 42 against them is 1.8–1.9σ. SECHECK's production seeds (29 Jan): +0.11% ±
  0.05%, inconclusive by the pre-stated rule. Code: H2–H6 refuted. Cross-over (A2) not run.
- Pooled seed-42 means show no count from 8 to 64 resolved from 128 with the option; that does
  not show fewer than 32 sub-steps suffice (single cases and the convective column at 8–16).
- **B:** both options compile cold without graph break (about 16–17.5 min). Warm, interleaved,
  3 runs per arm: step phase half − full −0.7% ± 1.3%, no cost resolved (hold B2, coordinator).

## A. Pre-stated hypotheses and tests (written 20:54 UTC, before any new run)
(Committed 21:01:11 in 64aea42: after hold A1 started its runs at 20:55:36, before any result at
21:06. Text below unchanged since.)

Established from the records before this was written (see the docs page): with the option on,
seed 42, TAC 10 m, the 64-run sits below the mean of the 32 and 128 runs in 8 of 8 cases; seed
43 on 19 Jan does not show it. And (the observation that led to H1) member values of the same
seed and count correlate across *different* cases (nights) at r = 0.45 (TAC 10 m), against
0.13 between different counts. Hypotheses, each with the test that could refute it:

- **H1, a shared realisation.** All 48 releases are one batch and the turbulence noise comes
  from the device generator seeded with the run seed, drawn in a fixed order, so at one seed and
  count particle j gets the same normals in every case; the count changes how the stream is
  consumed, so each (seed, count) is its own realisation and it is shared by every case run with
  that seed. 9 of 9 is then one draw, not nine. *Test:* runs at widely separated seeds, distinct
  per case. H1 predicts the TAC 10 m offset d = ln F64 − ln F32 (option on, where 32 vs 128 is
  flat) pools to within 2 SE of zero. **Refuted** if it pools to −0.08% or below at |z| > 2.
  Second test: in SECHECK's production replicates (independent seeds per night), the 64 arm
  against 32 and 128 shows no offset beyond 2 SE once the first-order trend is fitted.
- **H2, a count-specific code path** (the static loop, a chunking, a loop bound, the draw
  order, a dtype path differing at 64). *Tests:* code reading for every use of the count;
  the seed test above (H2 predicts the offset persists at new seeds); a CPU closed column at
  32, 48, 56, 64, 72, 80, 96, 128 with independent noise, option on (known answer 1): H2 on the
  CPU path predicts a 64-specific departure beyond 2 SE. (CPU column cannot see a CUDA-only path;
  the seed test can.)
- **H3, batch layout / memory-driven batching** varying with the count. *Test:* the run logs:
  the batch plan is the same at every count (config forces one batch of 48 releases).
- **H4, output cadence / trapezoid** interacting with the sub-step length. *Test:* code reading
  (does the footprint accumulation see the sub-steps at all?), and the seed test.
- **H5, meteorology interpolation times** depending on the sub-step. *Test:* code reading (is
  the met interpolated per outer step or per sub-step?), and the seed test.
- **H6, something numerical about the 0.9375 s sub-step.** 60/32, 60/64, 60/128 are all exact in
  binary; neighbour counts in the CPU column and (if GPU time allows) on real meteorology.

**Expectation (stated before the runs):** H1. At independent seeds the 64-offset vanishes in the
seed mean; single-seed count comparisons are then unresolved below about 2–3 member-jackknife SE
*per seed*, however many cases share that seed. **Against my expectation:** the offset persists
at new seeds (pooled ≤ −0.08%, |z| > 2), or the CPU column shows a 64-specific departure.

GPU hold A1 (queued 20:55 UTC; option on, 12 h, 16 × 20,000, as HALFKICK item 4): 32 and 64 at seeds 100042,
200042 (19 Jan 06 UTC) and 300042, 400042 (29 Jan 06 UTC); 4 slots.

## B. Pre-stated

Compiled CUDA path (`GLIDE_COMPILE=1`), inductor cache under `/scratch/u6za/chxmr.u6za/HKLOOSE/`.
Expect the option's step-phase cost to be within run-to-run scatter (one multiply-subtract per
particle and sub-step). Against: a difference above 2× the scatter, or a graph break / extra
compile with the option only.

## A, hold A1 result and A2 pre-statement (21:15 UTC)

A1 (measured, `outputs/agents/HKLOOSE/a1`): TAC 10 m δ = ln F64 − ln F32 at the four new seeds
+0.05 ± 0.10, −0.00 ± 0.08, −0.02 ± 0.11, +0.15 ± 0.15 (%); with seed 43, pooled −0.03% ± 0.03%,
against seed 42's −0.15% ± 0.03% (± 0.054% with the same-seed correlation). Not refuted by the
pre-stated rule (it needed ≤ −0.08% at |z| > 2); an offset of −0.15% persisting at new seeds is
3.4 SE from what they give.

A2 pre-statement (written before the hold): the same four seeds crossed over to the other night
(100042, 200042 on 29 Jan; 300042, 400042 on 19 Jan), 32 and 64, option on. H1 predicts (i) the
member correlation of F between the two nights at the same seed and count is about 0.3–0.5 (seed
42 gives 0.45 at TAC 10 m), and about 0 between different seeds; (ii) the TAC 10 m δ pooled over
the eight new-seed runs within 2 SE of zero. **Against H1:** same-seed cross-night r below 0.15
at TAC 10 m, or the pooled δ ≤ −0.08% at |z| > 2.
GPU neighbour counts (48–96) on real meteorology dropped (decided before A2): at one seed and
one night each entry's SE (≈ 0.08%) is as large as the offset, so they could not tell a
count-specific path from a per-(seed, count) realisation; the seed test already answers that.
A2 changed at 22:25 UTC, before it ran (the lock had not come back in 75 min): cut to two seeds
crossed over (100042 on 29 Jan, 300042 on 19 Jan; 32 and 64), run inside hold B1 while the
compile is CPU-bound, two at a time. Same predictions and same criteria against H1.
A2 dropped at 23:42 UTC, not run: the lock had not come back since 21:12, and the coordinator
advised closing A (SECHECK reached the same reading independently) and giving the hold to B.

## B
Hold B1 (00:19:20–00:37:45 UTC): a cold `GLIDE_COMPILE=1` compile, full and half at once, 2-h
benchmark copy, gpu_env.sh toolchain, caches on scratch. Both completed (about 16–17.5 min, one
concurrent run each), `compiles=2`, no graph break; about 15 min of Python-side tracing before
inductor wrote anything. Against the pre-statement: no graph break or extra compile with the
option. A warm hold B2 was queued at 00:38 and stopped by me at 00:46 without the lock.
Hold B2 05:03:23–05:10:43 UTC was run by the coordinating session (`hold_b1_block.sh b2`,
unchanged): warm-start 2-h pair (51.5 / 51.7 s wall), then six 12-h runs, one at a time,
interleaved F H F H F H, all rc 0. I checked these from `bench/b2_t*.md` and the logs on scratch
(05:11 UTC). Step phase (s): full 19.60, 19.05, 19.68; half 19.02, 19.47, 19.44. Half − full =
−0.13 ± 0.25 s (Welch), −0.7% ± 1.3%; pairs −0.13 ± 0.29 s; wall +1.4% ± 0.9%. Every run
logged `compiles=2` and no graph-break or recompile line. Against the pre-statement: the
difference is within the scatter (run SD 0.25–0.34 s), and there was no graph break or extra
compile with the option. The expectation holds (measured).

## GPU time
Hold A1 20:55:36–21:11:52 UTC (16.3 min: eight eager real-meteorology runs, option on, four at
once; `outputs/agents/HKLOOSE/a1/gpu_holds.log`). Hold B1 00:19:20–00:37:45 (18.4 min). Total 34.7 min of 120 in my holds; B2 (7.3 min) was
the coordinator's.

## Not done
- A2 (cross-over between nights) and GPU neighbour counts 48–96: dropped, see above.
- SECHECK's production arms for 4, 17 and 19 Jan were not yet recorded; only 29 Jan is used.

## Review of PR #112 (applied 01:03–01:15 UTC 20 Dec; `outputs/agents/HKLOOSE/review/REVIEW.md`)
Each finding checked against the code and rerun records (`outputs/agents/HKLOOSE/fix/`, from
`count-offset`, which now gives the joint jackknife). I agree with all nine and the minor items:
1. Scope: agreed; the 17 Jan entries reproduce (+0.96% ± 0.24% at 8, ln). The cost of resolving
   0.2% (derived) is 1–2 GPU-hours for 5 cases; 10–18 cases would be about 4–7 h serial.
2. 0.13: agreed; my release-draw attribution was argued and SECHECK measured r ≈ 0.
3. Draw list: agreed; `rand_like` at hanna.py 2498 and the conditional `rand` at emanuel.py 1880.
4. χ²: agreed. With joint-jackknife z, Σz² = 14.2 against E = 15 (chance about 0.5).
5. Joint jackknife adopted on the page and in 0042; z −2.2 (δ), −1.8 (64 vs 128), +2.2 (185 m,
   32 vs 128) now match SECHECK. n_eff 1.9–3.4 is the review's bootstrap, not rerun.
6. Production new seeds: agreed, now "inconclusive by the pre-stated rule".
7. Agreed. 3.4 SE (mine) against SECHECK's 3.6: the rounded −0.15% against seed 42's −0.153%.
8. Agreed; the eager comparison is removed, not reworded into a speed-up.
9. Agreed; SECHECK's p = 1.16 ± 0.18 cited.
No disagreement on substance. Production's different-count r (+0.39 at TAC 10 m) is
shown but not explained: I have no tested explanation.

## Incidents
- The GPU lock is on NFS (/home is nfs4). My hold B1 waited from 21:12 and lost every race
  to other agents' newer waiters (SECHECK starved too, from 21:22). A 2 s non-blocking poll
  (22:49–23:30) did no better. Recorded for the operators: blocked flock on NFS is not FIFO.
- A first A2 waiter, launched in a backgrounded `&&` list, ran twice in parallel. I killed
  the duplicate by PID before it acted.
- I overwrote `hold_b1.sh` while a bash process was still executing it (bash reads scripts
  incrementally); that process then exited without logging. No GPU work was affected.
- Progress-file times: I first wrote 21:20 and 22:27 for things done at 20:54 and 22:25;
  corrected. The 20:54 cannot be checked from git; the commit time (21:01) can.

## Regenerate
- Tables: `analysis.py count-offset` over `M/HALFKICK/item4 M/A5A-SUB/item4 M/SECHECK/records`;
  `M/HALFKICK/item4 M/HKLOOSE/a1 --hi 0`; `M/HALFKICK/item4 --lo 128 --mid n --hi 0`
  (M = outputs/agents of the main checkout; outputs in `M/HKLOOSE/fix/`).
- New-seed runs: `runner.py gpu-runs M/HKLOOSE/a1 2024-01-19:6:32:100042 ... --slots 4
  --drift-displacement half --met-cache /scratch/u6za/chxmr.u6za/HKLOOSE/met`.
- Column: `runner.py specs wm_counts`, `launch` (3 jobs), `analysis.py wm ... wmn_stable_on`.
