# HALFKICK — correct the drift displacement in the turbulence sub-step (A5b candidate 1)

- status: IN PROGRESS
- queue: A (A5b, first candidate)   model: claude-opus-5-5   branch: agent/HALFKICK (from origin/main 0d98143)
- started: 2026-12-19 12:21 UTC   **final report due 22:21 UTC** (10 h); draft PR due 14:21 UTC
- limits: 24 CPU threads, 40 GB, 4 GPU-hours (shared lock, holds < 25 min, `item4/gpu_holds.log`)

## Plan and pre-stated expectations (written before the runs they concern)

- **Option.** `turbulence.drift_displacement: full | half` (default `full`, bit-identical to main).
  `half` displaces with w' − ½Δ·a. Expect: CPU smoke golden identical with the option off (only
  the `resolved_config_sha256` NOTE, because the key is new).
- **Closed columns (item 2).** Expect, with the option on, the 0–40 m / lowest-5% occupancy within
  the noise of 1 at every count from 8 to 64 in the stable and neutral columns, and within about
  0.005 in the convective one (the review's column left −0.013 at 4 and ≤ 0.002 from 8); with it
  off, the known first-order error (+0.02 stable, −0.01 convective at 32). **Against the change:**
  an option-on error at 32 larger than the option-off one in any regime, or an option-on error
  that does not fall with the sub-step. Tolerances are set from the pilot's measured noise and
  written below before the full runs.
- **Transient (item 2).** Expect the spread of a release (backward, from a 0–40 m layer, 1–3 h) to
  stay first order with the option, error at 32 no larger than off. **Against:** option further off.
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

- **Closed columns: PASS** A, B, C (`wm/wm_*.md`); worst option-on error 0.0055; at 32 the error
  against 128 is 0.0001 (stable) and 0.0013 (convective), against 0.0217 and 0.0097 off.
- **Interface: FAILS, 2 of 24 entries** (`interface/table.md`): at 16, stable h…h+50 (+0.009 ±
  0.002) and neutral h−50…h (+0.013 ± 0.003) further from 1 than production beyond 2 paired SE.
  STOP RULE: no physics change. Post hoc 20 seeds: stable 0.982 vs 0.992; neutral 1.000 vs 1.007.
- **Gate values** (`gates/gate_values.md`): near-surface within 0.013 of 1 at 8–32; σ-floor ratio
  1.161 → 1.068 at 16. **Fast gates, option forced on** (`gates/pytest_fast_on.log`): 79 passed,
  option active in 42. **Slow gates** (`gates/pytest_slow_on.log`): 16 of 17 passed;
  `[straddling_stencil]` fails. Off (`gates/pytest_straddling_off.log`,
  `gates/pytest_convabove_off_8threads.log`): it fails too, and so does the gate
  `test_backward_footprint_equals_forward_concentration[convective_above_h]` (frac_agree 0.894 <
  0.90 at 4 and 8 threads; option on 0.906): **an existing gate fails on main's code** — recorded,
  not investigated (STOP RULE). For the human.
- **CPU smoke golden, option off: PASS bit-identical** (`golden_cpu_off_7711f49.txt`; src
  unchanged since). `resolved_config_sha256` 02d73850… → 0f03dc5d0675d45c3a4a43c78c83635b92c5b545db1a4ec93506501a5b2c4696.
- **Transient** (`transient/*.md`): option errors smaller everywhere (trs185 mean z at 32: −0.006
  against −0.18 m at 3 min; −0.04 against −2.0 m at 3 h) except the convective release's sd at
  3 min (n = 8: +0.092 ± 0.020 against −0.076 ± 0.021 m): pre-stated "against" holds there.
  Order per halving 2.3–3.6 with the option, 2.1–2.3 off. (Releases were 175–195 m and 0–10 m,
  not the "0–40 m layer" of the statement.)
- **Steady reciprocity** (`recip/recip.md`): 1.048 ± 0.014 (32), 1.025 ± 0.013 (128, 1.9 SE:
  item-2 PASS, weak), 1.015 ± 0.019 (256); pooled with A5A-SUB 1.026 ± 0.011 (2.4 SE: noise
  hypothesis neither refuted nor confirmed). Coupled (`recip_coupled/table.md`): forward
  32/128 − 1 −1.89% ± 0.74% paired (combined with `recip`: −2.3% ± 0.6%, derived): the forward
  dependence looks real. Interface-off design **showed nothing** (rule off moves the answer 50x).
- **Item 3, H1 (interface rule) REFUTED** (`item4/switch_free_interface_19jan.md`): 19 Jan TAC 185 m
  32-vs-128 +0.30% ± 0.10% with, +0.35% ± 0.08% without the rule; change +0.05% ± 0.07%.
- **Cost** (`bench/eager_*`; 12 releases, 960 steps, eager, interleaved): step 324.7, 328.3 ms
  (full), 329.5, 315.8 (half): −1.2% ± 1.9%, **not measurable**. Compiled not measured (cold
  torch.compile still running after 13 min at GPU 0%; I stopped it by PID).
- **Full CPU suite** (`pytest_full_cpu.log`, 41194d0, `--deselect tests/test_shipped_configs_preflight.py`):
  1053 passed, 31 skipped, 16 deselected.
- **Real met** (`item4/realmet_table.md`; 6 nights + 2 days, option on, vs option-on 128): TAC 185 m
  pooled +0.15, +0.06, +0.18 ± 0.04, −0.00% at 8, 16, 32, 64; TAC 10 m and MHD within 0.07% at
  8–32. Max |e| + 2 SE: 2.3, 2.0, 2.4, 2.3% (all from 25 Jan 185 m, SE 0.6–0.8%); without it 1.5,
  1.3, 1.0, 1.5%. Reference: (a) holds, (b) borderline (17 Jan 64 vs 128 +0.32% ± 0.24%). Walls
  (5 counts at once) 133–139, 206–211, 318–325, 491–503, 770–863 s. 17/19 Jan 32 and 128 reproduce
  A5A-SUB bit for bit.
- **Item 3, 185 m:** H0 REFUTED by the rule (six nights 185 − 10 m at 32 +0.23% ± 0.07%, 3.3 SE),
  but not sub-step-like (pooled 8/16/32: +0.17, +0.05, +0.22%; first order would be 15 : 7 : 3).
  H1 REFUTED (above). H2 REFUTED (A/B +0.24% ± 0.09%, C +0.21% ± 0.12%). H3 untested.
  **H0b (seed) SUPPORTED** (`item4/seed43_19jan.md`, GPU 18:31:40–18:44:59): 19 Jan seed 43, TAC
  185 m 32 vs 128 −0.26% ± 0.15% (seed 42: +0.30% ± 0.10%; difference −0.56% ± 0.16%, 3.5 SE);
  the 128 footprints agree (+0.18% ± 0.18%). The 19 Jan residual does not reproduce. Either the
  seed-42 entry was a selected fluctuation, or the member jackknife underestimates run-to-run
  spread (argued; one comparison cannot tell). So H0's refutation above is not secure.

## Not done / incidents

- Not done: compiled-path cost; H3; a seed-replicate check of the member-jackknife SEs.
- Incidents (own): GPU queue restarted three times before any hold (12:37–12:56, stops by PID, one
  stray flock stopped, no GPU used); two prefetches shared a tag (17 Jan rerun); the first gate
  run with the option was **invalid** (`pytest -p runner` loads pytest's built-in plugin; kept as
  `gates/invalid_pytest_p_runner_builtin.log`, replaced by `runner.py pytest`, which forces the
  option); first CPU golden failed for want of the Dec 2023 store link (record renamed `_FAILED_`);
  `bench_hold.sh` edited while running (restarted by PID); the compiled benchmark stopped by PID
  after 13 min in torch.compile (logged in `item4/gpu_holds.log`).
