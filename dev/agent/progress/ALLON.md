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

## Status (22:20 UTC)

- CPU suite all on (plugin): 30 fail / 1106 pass / 32 skip; all 30 classified, none a model
  fault (`tests/failure_classification.json`; checks with scratch copies of 5 tests).
- 17 Jan grid, six arms: additive within 0.35% on 0–40 m (I/SE −2.0, −2.0, +0.1);
  TACn `conc` I = −0.70% ± 0.17% (−4.1 SE). Combination arms queued to locate it.
- Missed expectation: half in the day is +1.0% (MHD, TACd), not within ±0.7%.
- Running: slow tier (CPU 8 thr), CPU smoke (2), meander reciprocity rng+half (4);
  GPU queue: compiled smoke + CUDA tests, combos, nights, L240, day, bench.

## Incidents

- 21:41 first GPU queue launch would have run 3 jobs × 2 threads beside the 12-thread suite
  (over 16): I stopped my own waiting processes by PID before the lock was taken and relaunched
  with 1 thread per job.
- 21:47 stopped my CPU smoke (own PID) during a test rerun to stay within threads; restarted
  21:59 at 2 threads.
- My plugin's sub-step counter, inside the compiled region, caused the 12 recompile failures of
  the first suite run (42 → 30 after the fix). Not an options issue.

## Regenerate

- CPU suite all on: `ALLON_OPTIONS=all ALLON_COUNTS=<jsonl> PYTHONPATH=src:scripts/validation/allon
  python -m pytest -p allon_plugin --deselect tests/test_shipped_configs_preflight.py`
- GPU runs: `python scripts/validation/allon/run_allon.py hold OUT JOB ...`
  (jobs `grid:ARM:LEVELS:CASE`, `night:ARM:DAY:HOUR:N`).
