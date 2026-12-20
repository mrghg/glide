# ALLON — the four proposed options turned on together (study; no default changed)

- Started 2026-12-19 20:49 UTC; **final report due 2026-12-20 03:49 UTC**; draft PR due by 22:49.
- Branch `agent/ALLON` from origin/main e14c6f2 (all four options present, each off).
- Limits: 16 CPU threads, 35 GB, 3.5 GPU-hours (holds < 25 min, shared lock).
- Records: `outputs/agents/ALLON/` (main checkout); maps and caches under
  `/scratch/u6za/chxmr.u6za/ALLON/`.
- Options ("all on"): `simulation.rng_streams: independent` (0039, *rng*),
  `turbulence.meander.stationary_start: true` (0040, *meander*),
  `convection.emanuel.mass_consistent_layers: true` (0041, *conv*),
  `turbulence.drift_displacement: half` (0042, *half*).

## Where the options can interact (from the code, before running; argued)

1. *Random streams.* rng draws release times/heights from
   `PCG64(SeedSequence(seed, spawn_key=(1|2, i)))`; the meander start from
   `(101, i)` with entropy `torch.initial_seed()` (= the run seed). Disjoint keys:
   no shared state. Neither consumes torch's default generators, conv makes the
   same one uniform per mover as production, half draws nothing. So with rng off
   the default-generator noise is the same draw in every arm (arms pair member by
   member); with rng on the release times change, so any arm with rng is only
   loosely paired with an arm without it (positions differ from the release on).
2. *Hanna step and start-up.* half acts on the vertical displacement inside the
   sub-step loop; meander on the horizontal meander velocity at the first active
   step (marker `meander_unstarted`, an extra input to the compiled path). They
   meet only through σ_m read at the particle's position (horizontal after
   advection); no shared state. The static/compiled path carries both: one graph
   expected.
3. *Convection and turbulence.* conv moves particles once per met interval,
   eagerly, outside the compiled step; half changes the near-ground profile
   between events. Coupled only through the particle heights (second order:
   product of two few-% changes, ≲ 0.2% expected).
4. *Release times.* rng changes which step each particle starts at (0036);
   meander ξ are per particle in generation order, unaffected.

## Expectations, stated before running (argued from the single-option records)

- Tests (CPU suite, defaults forced on by a plugin): failures only where a test
  pins the default by design (default value asserted, bit-identity to a stored
  draw or golden fixture, pinned numbers); no gate failure.
- Gates with only half exercised (well-mixed, steady/moving-h/hx/pulse
  reciprocity) give half-alone values exactly (bit-identical): all-on adds
  nothing there; meander reciprocity is the one slow test with two options.
- 17 Jan grid case (48 h, 40 levels, 32 sub-steps), 0–40 m, all on vs off:
  the sum of the singles: conv −4.8% (MHD 13), −3.1% (TAC 13), −1.6% (TAC 06);
  half ≈ −3% at TAC 06 (stable), within ±0.7% in the day; meander and rng
  ≈ 0 on totals. So about −4.5%, −3%, −4.5%.
- **Interaction** test: I = (on − rng) − Σ_{half,meander,conv}(single − off),
  each term member-paired (on and rng share release times; the singles share
  the off arm's). An interaction is |I| > 3 SE on a 0–40 m total, or a per-cell
  rms of I beyond noise. rng − off is tested separately for mean zero.
- Sub-steps with all on (8, 16, 32 vs 128): as half alone (≤ 0.4% on the
  nights); an interaction is all-on minus half-alone (32 vs 128) > 3 SE.
- Grid with all on (40 vs 240): as conv alone (17 Jan −1.2, −0.9, −0.4%;
  19 Jan +0.7, −0.5, −0.4%); an interaction is a difference > 3 SE.

## Status (revised after the review of PR #113; times in the commit log)

- CPU suite all on: 30 fail / 1106 pass / 32 skip; each failure from one option alone.
- Slow tier all on: 16 pass, 1 fail ([straddling_stencil], known). Steady/moving-h = half
  alone by construction; hx/pulse pass at 3 seeds.
- 17 Jan grid: additive within 0.36% on layer totals (TACn conc 0.71%). half×conv at MHD
  real (pooled −0.15% ± 0.03%). TACn half×meander: seeds disagree at 3.0 SE, at the
  SECHECK receptor: not established.
- Sub-steps (paired SEs now): 32 within 0.3% of 128 (one seed); all on − half alone at
  MHD day −0.44% ± 0.09% (−5.1 SE): pre-stated criterion MET. Grid exception 3.8 SE paired.
- Total change: conv 57–147% of the 0–40 m fall (5 of 6), 90–99% of the 1–5 km rise;
  12 h nights at 128 vs 128: −0.7% to −0.9% at TAC.
- GPU: 186 min in 10 holds before the review; after it one golden hold 03:32:55–03:39:38
  (lock asked 03:10:09): total 193 min. That hold ran the CUDA smoke golden *eager*
  against a compiled fixture (8.3e-4 in the total): not a valid comparison. Compiled at
  main e14c6f2 it passes bit for bit (coordinator, outputs/agents/MAIN/).

## Review of PR #113: response per finding

All findings checked against my records; I agree with every one.
- B1 (paired SEs): reproduced; `analysis.py` now uses one joint jackknife for both
  differences (no other unpaired combination in the module: the replicate pools
  independent seeds). Tables regenerated; page and 0043 rewritten. Added: the hx/pulse
  "combined SE" against half alone double-counts the shared forward run (lower-bound z).
- B2 (subset): per-option balance and "What all-on does not fix" added to page and 0043;
  no recommendation between all four and three-without-conv.
- Should-fix: TACn reading, 0043 checklist items (legacy regression test, migration note,
  PR #108, 0044 order, forward_rows, generate_batch_particles), cost and parity wording,
  0.71% caveat, mask rule, hold-log exit statuses (runner fixed; runs re-read), the
  `corr` command, the unclear gates paragraph, OU label: all done.
- One nuance: the reviewer's 12 h "−0.7% to −0.9%" compares all on at 128 with production
  at 128; I report that (all on at 32 against production at 128 is −0.4% to −0.7%).

## Incidents

- 03:40 I reported the CUDA smoke golden comparison as a FAIL of unestablished cause. The
  run was eager (as the coordinator's instruction said) against a compiled fixture, and
  compare_golden's own NOTE said so ("torch.compile is off in this run but on in the
  fixture's"; threads 4 against 8). Of my three candidate causes (a main.py change after
  the fixture; compiled against eager; CUDA atomics) the second was right, and I should
  have acted on the NOTE instead of listing it as one candidate. The coordinator's compiled
  run at main passes bit for bit. Page, 0043 and PR corrected at about 04:30.

- My `analysis.py` combined two member-paired SEs in quadrature (sub-step and grid
  difference columns), so "27/27 under 3 SE" was wrong; found by the review. My mistake.
- My hold logs recorded `date`'s exit status, not the job's (found by the review).

- 21:41 first GPU queue launch would have run 3 jobs × 2 threads beside the 12-thread suite
  (over 16): I stopped my own waiting processes by PID before the lock was taken and relaunched
  with 1 thread per job.
- 21:47 stopped my CPU smoke (own PID) during a test rerun to stay within threads; restarted
  21:59 at 2 threads.
- 22:44 stopped my compiled off_s42 run (own PID) in the compiled hold: a cold compile would
  not fit; the hold then timed out during on_s1042 (rerun in a later hold).
- CPU compile probes failed at 22:40 (system g++ rejects -std=c++20); I read only the last
  line of their logs (blank) and wrote into the docs that they had timed out. Corrected
  at 01:47 after reading the logs in full. My mistake.
- My plugin's sub-step counter, inside the compiled region, caused the 12 recompile failures of
  the first suite run (42 → 30 after the fix). Not an options issue.

## Regenerate

- CPU suite all on: `ALLON_OPTIONS=all ALLON_COUNTS=<jsonl> PYTHONPATH=src:scripts/validation/allon
  python -m pytest -p allon_plugin --deselect tests/test_shipped_configs_preflight.py`
- GPU runs: `python scripts/validation/allon/run_allon.py hold OUT JOB ...`
  (jobs `grid:ARM:LEVELS:CASE[:SEED]`, `night:ARM:DAY:HOUR:N`).
- Tables: `python scripts/validation/allon/analysis.py all REAL TABLES`; replicate:
  `analysis.py replicate REAL 90001`.
