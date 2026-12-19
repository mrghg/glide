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

- **Item 3, steady reciprocity, second test (stated 15:15 UTC, before the runs).** The forward run
  carries the remaining dependence (+3.2% ± 1.2% from 32 to 128, unpaired). Set `recip_coupled`:
  option on, 32 and 128 coupled (n_fine 128, same seed), 4 x 25,000, backward and forward, with
  the interface rule (`prod`) and without it (`free_interface`). (a) Noise hypothesis: the paired
  forward 32 − 128 is within 2 SE of 0; refuted if beyond 3 SE. (b) Interface hypothesis (the rule
  is first order where the drift is non-zero beside h, and the forward run must cross h upward to
  reach the row): with the rule off, the paired forward 32 − 128 falls by at least half; refuted
  if the change is within 2 SE of 0.

- **Item 3, the 185 m residual, seed test (stated 17:50 UTC, before the run).** Observation
  (measured, 17, 19, 25, 29 Jan): TAC 185 m with the option is not monotone in the count — at 32
  it is +0.42, +0.30, −0.86 (± 0.77), +0.27% against 128, but at 16 +0.73, +0.03, +0.59, −0.08% and
  at 8 +0.97, +0.27, +1.09, +0.01%. A first-order error would give e8 : e16 : e32 = 15 : 7 : 3
  against 128. Hypothesis H0b: the 32-vs-128 residual on 19 Jan is tied to the seed-42 streams (the
  two runs share releases and draws), not a sub-step error. Test: 19 Jan, option on, seed 43,
  counts 8, 16, 32, 64, 128 (one hold). H0b refuted if seed 43's TAC 185 m 32-vs-128 is beyond 2 SE
  of 0 and within 2 SE of seed 42's +0.30%; supported if within 2 SE of 0 and more than 2 SE (of
  the difference) from +0.30%; otherwise undecided.

## Results (measured unless marked; tables and detail in docs/validation/substep-error.md)

- **Closed columns: PASS** all three pre-stated tests (`wm/wm_*.md`); worst option-on error 0.0055
  (convective 64), worst paired step to 128 +0.0023 ± 0.0006; at 32 the option's error against 128
  is 0.0001 (stable) and 0.0013 (convective) against 0.0217 and 0.0097 off.
- **Interface: FAILS as pre-stated, 2 of 24 entries** (`interface/table.md`): all bands within
  ±0.05, but at 16 the option is further from 1 than production by more than 2 paired SEs in the
  stable h…h+50 (+0.009 ± 0.002) and neutral h−50…h (+0.013 ± 0.003) bands. STOP RULE applied:
  no physics change (none planned). Post hoc 20 seeds: stable band production 0.982, option 0.992;
  neutral 1.000 and 1.007 (`interface/more_open2h_*`).
- **Gate values** (`gates/gate_values.md`): the option brings every near-surface value to within
  0.013 of 1 at 8–32 and the σ-floor exchange ratio from 1.161 to 1.068 at 16; loop counts > 0 in
  every option-on run, 0 off; the test's own seed reproduces the reviewer's A5A-SUB values.
- **Existing gates, option forced on** (`gates/pytest_fast_on.log`): 79 passed, option active in 42
  (the other 37 run no turbulence loop); slow release checks in `gates/pytest_slow_on.log`.
- **CPU smoke golden, option off: PASS bit-identical** (`golden_cpu_off_7711f49.txt`).
  `resolved_config_sha256` 02d73850… → 0f03dc5d0675d45c3a4a43c78c83635b92c5b545db1a4ec93506501a5b2c4696
  (smoke config; dropping the new key restores the fixture's). `ab_multisite_perf` changes too
  (not measured). Fixtures not edited.
- **Transient** (`transient/<case>.md`; release rows 175–195 m stable (trs185) and convective
  (trc185), 0–10 m stable (trs005); 3 h backward, open interface; 2 x 25,000, coupled to 256):
  with the option every mean-height and below-40 m error is smaller than off at every count and
  age, or within noise (trs185 mean z at 32: −0.006 m against −0.18 m at 3 min, −0.04 m against
  −2.0 m at 3 h; fraction below 40 m at 1 h +0.0005 ± 0.0009 against +0.0035 ± 0.0010). Against
  (pre-stated, not quantified): the spread (sd z) of the convective release at 3 min changes sign
  and is about as large with the option (n = 8: +0.092 ± 0.020 m against −0.076 ± 0.021 m off; n =
  32: +0.022 against −0.020; spread 115 m). Short-age order: trs185 mean-z error halves per
  doubling ×3.6, ×2.7, ×2.3 (8→64) with the option, ×2.1–2.3 off.
- **Steady reciprocity** (`recip/recip.md`; new seeds, option on): B/F 1.048 ± 0.014 at 32,
  1.025 ± 0.013 at 128, 1.015 ± 0.019 at 256. Item-2 requirement (this run at 128 within 2 SE of 1):
  1.9 SE, PASS (weak, as stated). Pooled with A5A-SUB's option-on chunks (same column and
  procedure, other seeds): 1.026 ± 0.011 at 128 (2.4 SE), 1.051 ± 0.011 at 32. Item-3 hypothesis
  "the rest is noise": not refuted at the 3-SE line, not confirmed either. The forward run still
  moves +3.2% ± 1.2% from 32 to 128 (backward +0.7% ± 1.0%), so the remaining dependence is in the
  forward run (surface source, receptor 17 m above h).
- **Coupled steady reciprocity** (`recip_coupled/table.md`): coupling bought little (the interface
  draw is not coupled and crossings drive this case). Forward 32/128 − 1, paired: −1.89% ±
  0.74% (2.6 SE): (a) neither confirmed as noise (> 2 SE) nor refuted (< 3 SE); with the unpaired
  `recip` estimate (independent seeds) the forward move is −2.3% ± 0.6% (derived, inverse-variance),
  so the remaining forward dependence looks real. (b) **Design showed nothing**: with the rule off
  the forward residence in the row falls from 382 to 7 (and backward rises from 790 to 5,490), so
  the switch changes the answer too much for its 32-vs-128 change (+29% ± 8%) to attribute anything.
- **Slow gates (GLIDE_SLOW_TESTS=1, 4 threads)**, option forced on (`gates/pytest_slow_on.log`,
  1 h 48 min, option active in all 17): 16 passed, 1 failed,
  `test_reciprocity_fails_when_the_physics_is_broken[straddling_stencil]` (the planted fault gives
  verdict "pass": not detected). Option off, the same test and its case
  (`gates/pytest_straddling_off.log`): **both fail on the code as on main** — the fault test with
  verdict "insufficient" (32 cells tested), and the gate itself,
  `test_backward_footprint_equals_forward_concentration[convective_above_h]`, with verdict "fail"
  (frac_agree 0.894 at 4 and at 8 threads, identical; with the option 0.906, "pass"; the
  pass line is 0.9, `gates/pytest_convabove_off_8threads.log`). A pre-existing failure of an existing
  gate at this code (option off is bit-identical to main), borderline on its agreement fraction;
  not investigated further (STOP RULE: recorded, no physics change). For the human.
- **Item 3, H1 (interface rule) REFUTED** (`item4/switch_free_interface_19jan.md`; 19 Jan, option on,
  rule off by the `free_interface` switch in the run's process, member-paired with the rule-on
  runs; GPU 16:08:46-16:19:24): TAC 185 m 32-vs-128 +0.30% ± 0.10% with the rule, +0.35% ± 0.08%
  without, change +0.05% ± 0.07% (within 2 SE of 0; H1 needed a fall of at least half). The switch
  did act: it moves the 128 footprint by +8.7% (TAC 185 m) and −21.7% (MHD).
- **Cost (item 1)** (`bench/eager_*.{md,json}`; `benchmark.py`, ab_multisite_perf cut to 12 h back,
  12 releases x 20,000, 960 steps, GH200, eager, synchronised phase timers, interleaved full,
  half, full, half in one hold 16:59:41-17:22:56): process wall 349.7, 351.1 s (full) and 350.3,
  340.6 s (half); step phase 324.7, 328.3 ms/step (full) and 329.5, 315.8 (half). Difference
  −1.2% ± 1.9% in the step phase (mean of two, spread as SE): **not measurable** at ±2%. Full
  runs reproduce each other bit for bit; the half run's endpoints differ (option active).
  Compiled cost not measured: the compiled run (`GLIDE_COMPILE=1`) had not left torch.compile after
  13 min at GPU 0%, so I stopped it (by PID) and ran eager.
- **Full CPU suite** (`pytest_full_cpu.log`, at 41194d0, 8 threads, data visible,
  `--deselect tests/test_shipped_configs_preflight.py`): 1053 passed, 31 skipped, 16 deselected.
- **17 Jan night**: option runs at 32 and 128 reproduce A5A-SUB's plugin records bit for bit.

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
