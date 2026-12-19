# HALFKICK — correct the drift displacement in the turbulence sub-step (A5b candidate 1)

- status: IN PROGRESS
- queue: A (A5b, first candidate)   model: claude-opus-5-5   branch: agent/HALFKICK (from origin/main 0d98143)
- started: 2026-12-19 12:21 UTC   **final report due 22:21 UTC** (10 h); draft PR due 14:21 UTC
- limits: 24 CPU threads, 40 GB, 4 GPU-hours (GPU under the shared lock, holds < 25 min, logged in
  `outputs/agents/HALFKICK/gpu_holds.log`)

## Plan and pre-stated expectations (written before the runs they concern)

- **Option.** `turbulence.drift_displacement: full | half` (default `full`, bit-identical to main).
  `half` displaces with w' − ½Δ·a, the kick computed in the loop from the same drift and Δ as the
  velocity update. Expect: CPU smoke golden comparison identical to the fixture with the option
  off (only the `resolved_config_sha256` NOTE, because the key is new).
- **Closed columns (item 2).** Expect, with the option on, the 0–40 m / lowest-5% occupancy within
  the noise of 1 at every count from 8 to 64 in the stable and neutral columns, and within about
  0.005 in the convective one (the review's column left −0.013 at 4 and ≤ 0.002 from 8); with it
  off, the known first-order error (+0.02 stable, −0.01 convective at 32). **Against the change:**
  an option-on error at 32 larger than the option-off one in any regime, or an option-on error
  that does not fall with the sub-step. Tolerances are set from the pilot's measured noise and
  written below before the full runs.
- **Transient (item 2).** Expect the spread of a release (backward, from a 0–40 m layer, first
  1–3 h) to stay first order with the option on (the review: not a second-order scheme), with an
  error at 32 no larger than off. **Against:** option on further from the fine reference than off.
- **Reciprocity, steady stable column (item 2).** Prior evidence: 1.101 ± 0.021 off and
  1.029 ± 0.019 on at 128 (A5A-SUB `item2f/steady_recip.md`). Required with the option on at 128:
  the ratio within 2 SE of 1 (with the SE of this run). This is a requirement on evidence already
  seen (the 1.03), so it is weak as a test; stated as such.
- **Convective daytime cases (item 4), selection rule fixed before looking at any daytime
  surface field:** release 12:00–13:00 UTC, 12 h back, the same three receptors and configuration
  as the nights. Candidates: every day of January 2024 in the EUROPE store. Classify TAC at
  12 UTC exactly as `A5A-SUB/met/classify_nights.py` classifies 06 UTC (ERA5 h, u*, upward
  sensible heat flux at the TAC grid point; GLIDE's regime threshold h/L < −1 convective). Take
  the two days with the most negative h/L at TAC at 12 UTC. If fewer than two qualify, fill with
  the days most convective at MHD at 12 UTC. MHD's regime is reported, not selected on otherwise.
- **Fine reference for item 4:** the option on at 128 sub-steps. Credible if (a) the closed
  columns show the option-on error at 64 and 128 within the noise of zero, and (b) on the real
  nights option-on 64 against 128 is small compared with the 8/16/32 errors (it bounds a
  first-order residual at 128 by about the 64-vs-128 step). Stated against (b) when measured.

- **Closed-column tolerances (item 2), stated 12:50 UTC from the pilot, before the full runs.**
  Pilot (`outputs/agents/HALFKICK/wm_pilot`, one chunk of 25,000 at 32, seed 10): 0–40 m
  residence per metre over the column mean, off / on: stable 1.0287 / 0.9998, neutral 1.0031 /
  0.9999, convective 0.9835 / 0.9974, SE 0.0042–0.0060 per chunk (particle SE, delta method).
  Full runs: 4 chunks (100,000; SE about 0.002–0.003), 4–128 sub-steps coupled to 128, seed 11.
  Tests, option on, each regime: (A) |r − 1| ≤ 0.010 at n = 8, 16, 32, 64 (about 3–5 SE;
  production at 32 fails it in the stable column); (B) |r(n) − r(128)| ≤ 0.005, paired, at
  n = 16, 32, 64; (C) at n = 32, in the stable and convective columns, the paired on − off
  difference has the sign opposite to off's error and the option-on error against 128 is at most
  a third of the option-off error against 128. n = 4 (and B at n = 8) reported, not tested.
- **Interface test (item 2), stated before the runs (12:45 UTC).** Decision 0028's `open2h`
  harness (`scripts/validation/wm_near_surface/interface_study.py`, uniform in [0, 2h], the
  interface at h, a lid at 2h; exact answer 1 in every band), B7's three regimes, n = 8, 16, 32,
  variants `prod` and `half`, seeds 1–5 × 20,000. Seed s.d. of a 50 m band there 0.003–0.046, so
  the SE of a 5-seed mean is up to about 0.02. Required with the option on: every band
  (h−200…h−50, h−50…h, h…h+50, h+50…h+200) within ±0.05 of 1 at n = 16 and 32, and not further
  from 1 than production by more than 2 SE of the paired (same-seed) difference. Expected: the
  stable h−50…h deficit of production (−0.056, −0.033, −0.016 at 8, 16, 32 in 0028's table)
  shrinks with the option. **Against:** a band outside ±0.05, or the option worse than
  production beyond 2 SE.

- **Item 3, the 185 m residual (stated 13:05 UTC, before any GPU run).** A5A-SUB: with the
  option, 32 vs 128 at TAC 185 m +0.42% ± 0.18% (17 Jan), +0.30% ± 0.10% (19 Jan); TAC 10 m
  +0.13%, +0.02%; synthetic night −0.01% ± 0.06%. Hypotheses, each with its refutation:
  - H0 (noise/selection): two entries at 2.3σ and 3σ. Test: the six nights with the option,
    pooled inverse-variance, 185 m minus 10 m, member-paired within a night. H0 is refuted if the
    pooled 185 m residual exceeds 3 SE; confirmed-as-noise if it is within 2 SE of 0.
  - H1 (the interface rule): the TPM97 rule is first order where A ≠ 0 beside h and the option
    moves the crossing by O(AΔ²). Test: 19 Jan, option on, interface rule off (`free_interface`)
    at 32 and 128, member-paired with the rule-on runs. H1 predicts the 185 m 32-vs-128 residual
    falls by at least half and to within 2 SE of 0, with the 10 m inlet unchanged. Refuted if
    the change in the residual is within 2 SE of 0.
  - H2 (inlet relative to h, by the night rule): if the residual is tied to the inlet near or
    above h, it is larger on A/B nights (25, 29, 19, 17 Jan) than on C nights (4, 2 Jan).
    Refuted if the C nights show the same residual (difference within 2 SE).
  - H3 (horizontal inhomogeneity, terrain or mean vertical motion: real-met features the
    synthetic night lacks) is what is left if H1 and H2 are refuted and H0 is refuted; not
    tested directly here (argued).
- **Item 3, steady reciprocity (stated 13:05 UTC).** Hypothesis: with the option, what is left
  (1.029 ± 0.019 at 128) is noise. Test: the `recip` set (option on, backward 4 × 25k and
  forward 8 × 25k at 32 and 128, 2 + 4 at 256, new seeds), pooled with A5A-SUB's option-on runs
  where the configuration is identical. Refuted if the ratio at 128 departs from 1 by more than
  3 SE; also reported: the forward run's 32-vs-128 move (A5A-SUB +3.1% ± 2%).

## Results (measured unless marked)

- **Closed columns: PASS all pre-stated tests** (`wm/wm_<regime>_<off|on>.md`; 4 x 25,000, coupled
  to 128, seed 11; `analysis.py wm`, A5A-SUB's estimator with the well-mixed start weights). 0–40 m
  residence per metre over the column mean at 4 / 8 / 16 / 32 / 64 / 128 (SE about 0.002):
  stable off 1.249 / 1.122 / 1.060 / 1.030 / 1.015 / 1.008, on 1.002 / 1.000 / 1.000 / 1.001 /
  1.001 / 1.001; neutral off 1.035 / 1.017 / 1.008 / 1.003 / 1.001 / 1.000, on 0.998 / 0.999 /
  0.998 / 0.998 / 0.998 / 0.999; convective off 0.862 / 0.937 / 0.967 / 0.981 / 0.987 / 0.991, on
  0.984 / 0.997 / 0.996 / 0.995 / 0.995 / 0.994. (A) |r − 1| ≤ 0.010 at 8–64 with the option:
  worst 0.0055 (convective 64). (B) paired |r(n) − r(128)| ≤ 0.005 at 16–64: worst +0.0023 ±
  0.0006 (convective 16). (C) at 32 the option's paired change is opposite to the off error
  (stable −0.030, convective +0.014) and its error against 128 is 0.0001 (stable) and 0.0013
  (convective) against off's 0.0217 and 0.0097. Reported, not tested: n = 4 with the option is
  +0.0010 (stable), −0.0097 (convective) against 128. Note: the convective column's 0–10 m
  approaches about 0.988 at 128 from both sides (off from below, on from above: on 8 − 128
  +0.012 ± 0.001, 32 − 128 +0.004 ± 0.001), so a deficit of about 1% there is not a sub-step
  error of either option (A5A-SUB saw the same +0.004 residual).
- **Interface test: FAILS as pre-stated (2 of 24 tested entries)** (`outputs/agents/HALFKICK/
  interface/table.md`, 5 seeds x 20,000, paired by seed). Every band is within ±0.05 of 1 with the
  option (worst 1.029, neutral h+50…h+200, the same in production: 1.030). The second clause
  fails at n = 16 in two bands where production happens to sit at 1: stable h…h+50 production
  1.002 ± 0.013, option 1.011 ± 0.013, paired +0.009 ± 0.002; neutral h−50…h 1.000 ± 0.015 against
  1.013 ± 0.013, paired +0.013 ± 0.003. The option's paired shift there falls with the sub-step
  (stable h…h+50: +0.019, +0.009, +0.003 at 8, 16, 32): a first-order change at h, as derived
  (the crossing moves by O(AΔ²)); its absolute error is not resolved by 5 seeds (seed SE 0.013).
  Elsewhere the option removes production's stable deficit below h (h−50…h at 16: 0.975 → 0.998;
  at 8: 0.967 → 1.008). STOP RULE applied: no physics change follows (none was planned); the
  failure is reported as found.
  - Post hoc (labelled so; does not change the verdict): 15 more seeds (6–20) at n = 16 in the
    two columns (`interface/more_open2h_*`). With 20 seeds, stable h…h+50: production
    0.982 ± 0.006, option 0.992 ± 0.007 (paired +0.010 ± 0.002): the first five seeds had put
    production at 1.002 by chance, and the option is the nearer to 1. Neutral h−50…h: production
    1.000 ± 0.005, option 1.007 ± 0.004 (paired +0.008 ± 0.002): the option is further from 1, by
    less than 2 of its SEs.

- **Gate values** (`gates/gate_values.md`; the gates' own harnesses imported unchanged, seeds
  1, 2 and the test's own; the option's loop count is 360 (near-surface) or 120 (σ-floor) in
  every option-on run and 0 in every option-off run). Near-surface, lowest 5% / 0–40 m, off → on,
  mean of 3 seeds: stable 8: 1.081/1.071 → 1.000/0.997; 16: 1.038/1.035 → 0.999/0.998; 32:
  1.032/1.026 → 1.013/1.007; convective 8: 0.943/0.917 → 1.000/1.005; 16: 0.977/0.968 →
  1.006/1.008; neutral 8: 1.014/1.017 → 0.997/0.995 (tolerance ±0.09: all pass either way). The
  test's own seed reproduces the reviewer's A5A-SUB values to the last digit. σ-floor exchange
  ratio across a stable top (band 0.98–1.32; 1 in the short-sub-step limit), seeds 0–2, off → on:
  16: 1.161 ± 0.022 → 1.068 ± 0.018; 32: 1.096 → 1.055; 64: 1.072 → 1.030.

- **Existing turbulence gates with the option forced on** (`gates/pytest_fast_on.log`, 13:16-13:37
  UTC; `runner.py pytest`, per-test counts): 79 passed, 17 skipped (slow release checks, run
  separately), 11 deselected; 5,462 option-on sub-step loops, 2.83e9 particle-sub-steps. The option
  was exercised in 42 of the 79 passing tests: near-surface 3/3, BL-top 6/6 (3 slow skipped),
  σ-floor 3/33, reciprocity 19/21 (+ moving h 5/8, pulse 3/6, meander 2/5, hx 1/6); 0 in the 30
  σ-floor gradient-function checks, the reciprocity bookkeeping tests (`test_reciprocity_tools`,
  verdict and empty-selection tests) and both `test_physics.py` well-mixed tests (they do not
  build a `HannaScheme` loop).

- **CPU smoke golden, option off** (`golden_cpu_off_7711f49.txt`; `compare_golden.py
  tests/golden/smoke_mhd_single_release/cpu`, 8 threads, fresh run on /scratch): PASS,
  bit-identical footprint and endpoint particles. NOTE as expected: `resolved_config_sha256`
  fixture 02d73850d768f24ad781fe3a73d35696e318c2b7b60041b47f4728d41d0fff75 → new
  0f03dc5d0675d45c3a4a43c78c83635b92c5b545db1a4ec93506501a5b2c4696 (the smoke config, shared by
  the CPU and CUDA fixtures); dropping `turbulence.drift_displacement` from the fresh run's
  resolved config gives the fixture's hash back. The `ab_multisite_perf/cuda` fixture's hash
  changes the same way; its new value needs a run and was not measured. Fixtures not edited.

- **Real meteorology, 17 Jan night with the option** (one GPU hold, 14:02:55-14:15:54 UTC, all five
  counts together): the 32 and 128 runs reproduce A5A-SUB's plugin records bit for bit (every
  member's 0-40 m footprint identical), so the option in the model is the diagnostic that was
  measured.

## Not done / incidents / regenerate

- incidents (own):
  - 12:37-12:56 the GPU queue was restarted three times before any hold ran (first one hold for
    all five counts, which can exceed the 24-min timeout; then reordered to put the day cases
    before the remaining nights). Each stop was by PID; one stray flock of the old queue was found
    and stopped (logged in `item4/gpu_holds.log`). No GPU time used by any of them.
  - The two day-case prefetches shared one run tag and collided; 27 Jan completed, 17 Jan was
    rerun under its own tag.
  - The first run of the existing gates with the option (12:49-13:10, 79 passed) is **invalid**:
    `pytest -p runner` loads pytest's built-in `_pytest.runner`, not this study's plugin, so the
    option was never on (caught because the per-test counts were missing). Kept as
    `gates/invalid_pytest_p_runner_builtin.log`; replaced by `runner.py pytest`, which passes the
    module to `pytest.main(plugins=...)`; the plugin now forces the option (runs through
    `lpdm.main` pass the config's "full" explicitly).
