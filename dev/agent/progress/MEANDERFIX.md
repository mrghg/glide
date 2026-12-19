# MEANDERFIX — stationary start of the meander velocities, behind an option

- status: IN PROGRESS
- queue: ad hoc (19 Dec 2026 run; brief from the coordinating session)   model: claude-opus-5-5
  branch: agent/MEANDERFIX (from origin/main 0d98143)
- started: 2026-12-19 12:21 UTC. **Final report due 18:21 UTC** (draft PR due 13:51 UTC).
- limits: 12 CPU threads, 20 GB, 1.5 GPU-hours (under the shared lock, holds < 25 min).
- outputs: `outputs/agents/MEANDERFIX/` (main checkout); large files
  `/scratch/u6za/chxmr.u6za/MEANDERFIX/`.

## Plan and what I expect (written before running anything)

1. **Option** `turbulence.meander.stationary_start` (default false; refused when the meander
   is off). The private `_meander_stationary_start` of task MEANDER becomes this option;
   behaviour as decision 0037: standard normals ξ stored at initialisation, multiplied at
   the particle's first active step (the step boundary of decision 0036) by the σ_m that
   step interpolates, on both paths and in forward mode. Draws: a CPU `torch.Generator` of
   the scheme's own, seeded from a seed DERIVED (SHA-256) from `torch.initial_seed()` and a
   fixed tag, so it is not `seed + k` for any small k (the release-time generators are
   `seed + release_idx`), and it takes nothing from the default generators.
   Expect: option off bit-identical to main (CPU smoke golden; CUDA compiled if budget);
   `resolved_config_sha256` of every fixture changes (new key), reported, fixtures untouched.
2. **Tests** (tolerances from sampling noise, stated in each test before running):
   - first-step meander velocities N(0, σ_m²): |mean| < 5 s.e., |var − 1| < 5 s.e.
     (s.e. of a variance √(2/n));
   - |corr| < 4/√n with the turbulent start ξ, with the release-time draws of the same
     seed (release 0 = seed), and between u and v;
   - **sharper analytic test through `_run`**: in a horizontally uniform met the small-scale
     turbulence does not depend on x, y, and the meander noise is drawn whether or not
     σ_m = 0, so a run with σ_m > 0 and the same run with σ_m = 0 (same seed) differ per
     particle by exactly the meander displacement. Its variance must equal the discrete OU
     formula: stationary start for the option on, zero start for off. Expect agreement within
     4 s.e. (√(2/n)), and the wrong start's formula rejected by > 10 s.e. at 1 h;
   - static/dynamic paths; graph: one graph, no recompile, option on.
   Would count against: the paired displacement variance off the formula beyond 4 s.e.
3. **Harness residual** (no meander, up to −6.4% in `near` flank rows): investigated by a
   sub-agent (Opus, own worktree); if the model, stop and report.
4. **Real meteorology** (January 2024 EUROPE store only). Rule fixed before any result:
   receptors MHD 10 m and TAC 185 m (the earlier study's); night releases 02:00–03:00 UTC,
   24 h backward, 5 members × 100,000 particles per release, the smoke configuration, paired
   runs option off/on with the same seed. Nights: set H = 5 Jan (the earlier study's high-σ_m
   night) and the date of the highest σ_m at MHD 10 m (mean of the 00:00 and 03:00 windows
   of the earlier σ_m record, `outputs/agents/MEANDER/sigma/jan2024`; if it is 5 Jan, the
   next); set O = 15, 27, 9, 21 Jan in that order (fixed calendar dates, not chosen by σ_m;
   a date already in H is replaced by the next in 3, 12, 24), run in the order H then O as
   the GPU budget allows (at least as many O as H).
   Expect (from MEANDER, 18 Dec): ring sums within 0.2% on ordinary nights, up to about
   0.5% in the receptor cell on 5 Jan; single 25 km cells with ≥ 0.5% of the footprint:
   ≤ 0.3% rms beyond noise on ordinary nights, about 2% rms (single cells to about 6%) on
   high-σ_m nights, negative along the plume axis and positive beside it; domain and
   regional sums and footprint × a smooth emission field (Gaussian of ≥ 100 km scale):
   change ≤ 0.2%, below the particle noise of one production release.
   Would count against "small for an inversion": a regional or smooth-field change > 0.5%
   beyond noise, or per-cell changes with no axis/flank pattern.
5. Decision record (proposed), docs, tidy of `MEANDER.md` and the scripts.

## Log
- 12:21 start. 12:27 sub-agent (Opus, own worktree) launched on the no-meander harness residual.
- 12:30 night selection applied from the met record only (`outputs/agents/MEANDERFIX/real/night_selection.txt`):
  highest MHD σ_m night 22 Jan (0.29 m/s; TAC's highest is 5 Jan, 0.57). H = {5, 22 Jan};
  O = {15, 27, 9, 21 Jan} (none in H).
- 12:33 option and tests committed (dcf590c); draft PR #106 opened 12:34.
- 12:40 stream changed (740c38c) after reading RNGSTREAM's branch: torch's CPU `manual_seed`
  keeps 32 bits of a seed, so the meander start now draws from numpy PCG64 seeded by
  `SeedSequence(run seed, spawn_key=(101, batch))` (Box–Muller on raw outputs), the same
  construction as RNGSTREAM's `lpdm.rng_streams` (their purposes 1, 2).
- 12:50 my mistake: the new test of where σ_m is read (static path, 50 m/s wind) first
  expected u_m/σ_m(start position) to have variance above 1; σ_m falls in the direction of
  the backward advection, so it is below 1 (0.43 in band 0). The test's criterion,
  N(0, 1) at the advected position, passed on the first run; only the wrong-way check was
  corrected (now < 0.8), and the test docstring says so.
- 12:47 CPU smoke golden, option off: PASS, bit-identical footprint and endpoints
  (`outputs/agents/MEANDERFIX/golden/smoke_cpu_dcf590c.log`; the run used the src of dcf590c,
  the record is stamped a0dc79d, whose src differs only in the option-on draw). NOTE
  `resolved_config_sha256` differs: new smoke hash 2c7a82c35e42301b474a673dde232280b01b2c4b48ee7f13194f887b90f69c3c;
  deleting the new key from the run's config gives the fixture's 02d73850… exactly.
- 13:01 targeted CPU tests (test_main_config, test_random_start, test_hanna,
  test_reciprocity_meander): 142 passed, 1 failed: `test_scheme_kwargs_forwards_meander_only_for_hanna`
  compares `_scheme_kwargs` with an exact dict, which lacked the new key; the key added
  to the expected dict (the test checks the plumbing, no tolerance involved); 51/51 pass.
- Inversion quantities from MEANDER's kept stores (5 Jan, shipped grid; 15 Jan, fine grid):
  `outputs/agents/MEANDERFIX/real/inversion_MEANDER_records.md`.
- 13:04–13:28 GPU hold 1 (24 min): CUDA smoke golden, compiled, option off: PASS (0 cells
  differing, endpoints identical, `compiles=2`, no "WON'T CONVERT";
  `outputs/agents/MEANDERFIX/golden/smoke_cuda_compiled.log`). Cold compile took most of the
  hold, so the compiled option-on smoke run in the same hold was cut by the hold's timeout
  (no output; my misestimate). Real-meteorology pairs switched to eager (as MEANDER's) and the
  waiting 5 Jan job restarted eager (it had not got the lock).
- Analytic displacement (CPU, 200,000 per release): option on −0.07%/+0.07%, off −0.11%/−0.20%
  from each start's discrete OU variance (s.e. 0.22%); the other start's formula 21–27% away.
  `outputs/agents/MEANDERFIX/synthetic/analytic_*.json`. The two cases give identical
  variances (same draws; one check, not two).
- 13:57 full CPU suite at 92c3abd (6 threads, `--deselect tests/test_shipped_configs_preflight.py`,
  16 deselected): 1058 passed, 31 skipped, 0 failed, 47 min
  (`outputs/agents/MEANDERFIX/logs/cpu_suite_92c3abd.log`).
- 14:03 5 Jan pair done (seed 21, PCG64 stream; a replication of MEANDER's seed-1 5 Jan with
  other draws): TAC night receptor cell +0.42% ± 0.10% (MEANDER +0.49% ± 0.04%), 12 cells
  with ≥ 0.5%: 1.96% rms (MEANDER 2.00%), largest +5.93% ± 0.28% (+6.18%); MHD night nothing
  beyond noise. Inversion quantities ≤ 0.09% except the British Isles box for TAC, +0.319% ±
  0.036% (systematic; the box's east edge (2° E) is 60 km from Tacolneston). `outputs/agents/MEANDERFIX/real/2024-01-05/`.
- 14:28 22 Jan pair done (MHD's highest-σ_m night; Storm Isha's strong winds): MHD night
  0.27% rms beyond noise over 50 cells (largest −2.5% ± 0.6%), TAC night nothing beyond noise;
  inversion quantities ≤ 0.07%. High σ_m at the receptor alone does not make the effect: in a
  strong wind the plume is long and wide compared with σ_m τ_m (*argued*).
- 14:28–14:32 GPU hold 4 (4 min): compiled smoke (CUDA graph, 4 sub-steps, 6 h) option on and
  off: both `compiles=2`, no "WON'T CONVERT"; metadata echoes `stationary_start` true/false;
  footprints finite, totals within 0.006%, 120 cells differ (the start changes the draws'
  use, as expected). `outputs/agents/MEANDERFIX/golden/smoke_cuda_compiled_c4_{on,off}.log`.
- 14:44 15 Jan pair done (O night 1): MHD night 0.19% rms beyond noise over 54 cells, TAC
  none; inversion quantities ≤ 0.02%. GPU queue stopped to stay in budget (mine 64.6 min).
  27 Jan (O night 2) ran on the CPU (5 × 20,000 particles per release; the eager GPU step is
  launch-bound, so fewer particles would not have saved GPU time).
- 15:30 sub-agent's residual report (wording corrected after review S3): the no-meander
  residual has two sources, both known model properties that production runs carry, not
  harness errors. (1) The model reads h after each step's advection, the step's end forward
  and its start backward, so a backward run is U·Δt/2 from a centred read (error of order
  U·Δt·∂h/∂x, HXREC open issue 2; −4.3% ± 0.5% on `near`'s flank, +2.6% ± 0.4% on `low`'s
  axis when the forward's read is moved). (2) A point release aliases against cell edges on
  the step lattice (+1.93% downwind in `stable_low`). The corrected harness copies (1) into
  the forward reference and spreads the release, so the test isolates the meander start
  but no longer sees (1). A centred read is a follow-up, not done. Left: about −1% to −2% common offset for the
  650–750 m inlet (h uniform too; HXREC open issue 3) and a possible 1-point flank remainder
  (2.4 s.e.). With the new harness, near at σ_m 0.45: stationary start every row −0.84 to
  −0.86% (the case's common offset); zero start axis +8.3%, flank −22.8%. Its +1.93% ± 0.01%
  release-width change reproduced from its records by me. Sub-agent GPU 18.0 min. Merged its
  branch (conflict in `backward_run` resolved: both the config key and the release spread).
  After the merge: reciprocity_meander/hx/pulse + meander_start 33 passed, 2 skipped (slow tier).
- 15:39 27 Jan pair (CPU, 20,000/release, 33 min per run, 10 GB RSS) done: nothing beyond noise
  (MHD 0.10%, TAC 0.00% rms beyond noise; inversion quantities ≤ 0.10%).
  Four-night table and expectation check in VALIDATION.md ("Real meteorology, four nights");
  two expectations missed (22 Jan MHD 0.27% not ~2%; 5 Jan TAC box +0.32% > 0.2%, < 0.5%).
- 15:35 residual_table.py folded into `residual_study.py table` (output identical, checked).
  0040, turbulence.md §7 filled.
- 15:55 CPU smoke golden at the final src head 37a6852, `--exact`: PASS (bit-identical, endpoints
  identical; NOTE config hash) — `outputs/agents/MEANDERFIX/golden/smoke_cpu_37a6852.log`.
- 16:29 full CPU suite at 37a6852 (6 threads, `--deselect tests/test_shipped_configs_preflight.py`):
  1060 passed, 31 skipped, 16 deselected, 0 failed (`outputs/agents/MEANDERFIX/logs/cpu_suite_37a6852.log`).
  GPU total: mine 64.6 min, sub-agent 18.0 min, 82.6 of 90.

## Independent review of PR #106 (16:30–16:55): findings and what changed
Read in full (`outputs/agents/MEANDERFIX/review/REVIEW.md`); each finding checked against the
code or records before acting. Agreed with all; no disagreement to record.
- S1/S2 (checked: the key was a counter on the scheme; the reviewer's reuse test fails on
  2bf6c0c): the stream is now keyed by release, SeedSequence(seed, (101, release_idx)), each
  release's own particles in generation order; the runtime passes the particles' release
  indices only with the option on. New tests: reused scheme = fresh scheme (on and off); three
  `samples` releases together (two start late in the batch) and one per batch give identical
  starts, equal to `meander_start_normals(seed, r, n)`; a release alone and among others.
  Real-met records used the old keying; not rerun (the start's distribution is unchanged).
- S3, S4, M1, M3, M4, M6, M7: wording in 0040, turbulence.md §7, VALIDATION.md, MEANDER.md,
  this file and the PR body. M5: the host cast to the run's dtype before the copy.
- M2, M8: noted, no change (M8 is harmless: later seeds give partial masks).
- Tests after the review (CPU, 17:05): targeted set (test_meander_start incl. the analytic and
  coupling tests, test_reciprocity_meander, test_window_cache, test_main_config,
  test_random_start, test_main_runtime one_graph/recompile/meander) 126 passed; two test-local
  `initialize_state` wrappers in test_reciprocity_meander took `**kw` for the new argument, and
  the default-stream test now asserts "same release, same ξ" (it asserted the old batch
  counter). CPU smoke golden at af687aa (src as final): PASS, bit-identical.
