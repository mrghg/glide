# HALFKICK — correct the drift displacement in the turbulence sub-step (A5b candidate 1)

- status: DONE (draft PR #105; decisions for the human in decision 0042 and the PR)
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

- **Item 3, seed test (stated 17:50 UTC, before the run).** H0b: the 19 Jan 32-vs-128 185 m residual
  is tied to the seed-42 streams. Test: seed 43, all counts. Supported if within 2 SE of 0 and more
  than 2 SE from +0.30%; refuted if beyond 2 SE of 0 and within 2 SE of +0.30%.

## Results (measured unless marked; tables and detail in docs/validation/substep-error.md)

- **Closed columns: PASS** A, B, C (`wm/wm_*.md`); worst option-on error 0.0055; at 32 the error
  against 128 is 0.0001 (stable) and 0.0013 (convective), against 0.0217 and 0.0097 off.
- **Interface: FAILS, 2 of 24 entries** (`interface/table.md`): at 16, stable h…h+50 (+0.009 ±
  0.002) and neutral h−50…h (+0.013 ± 0.003) further from 1 than production beyond 2 paired SE.
  STOP RULE: no physics change. Post hoc 20 seeds: stable 0.982 vs 0.992; neutral 1.000 vs 1.007.
  The criterion's failure stands; the review's reading (bulk tilt, not interface) is in the page.
- **Gates** (`gates/`): values near-surface within 0.013 of 1 at 8–32, σ-floor 1.161 → 1.068 at 16.
  Option forced on, at the tests' seeds only: fast 79 passed (active in 42); slow 16 of 17,
  `[straddling_stencil]` fails on and off (no power: fault applied to the forward runs too). The
  gate `test_backward_footprint_equals_forward_concentration[convective_above_h]` fails on main's
  code at its seed (0.894 < 0.90; 0.906 on): **seed noise, not a fix — claim withdrawn** (review:
  fails at 1 of 6 seeds off and on).
- **CPU smoke golden, option off: PASS bit-identical** (`golden_cpu_off_7711f49.txt`; again at d758aa2,
  `golden_cpu_off_d758aa2.txt`). `resolved_config_sha256` 02d73850… → 0f03dc5d0675d45c3a4a43c78c83635b92c5b545db1a4ec93506501a5b2c4696.
- **Transient** (`transient/`): errors smaller everywhere except the convective release's sd at
  3 min (n = 8: +0.092 ± 0.020 vs −0.076 ± 0.021 m): pre-stated "against" holds there (8e-4 of
  the spread). Releases were 175–195 m and 0–10 m, not the stated "0–40 m".
- **Steady reciprocity** (`recip/`): 1.048 ± 0.014 (32), 1.025 ± 0.013 (128, item-2 PASS, weak),
  1.015 ± 0.019 (256); pooled 1.026 ± 0.011. Coupled (`recip_coupled/`): forward 32/128 − 1
  −1.89% ± 0.74%; interface-off design **showed nothing** (rule off moves the answer 50x).
- **Item 3, H1 (interface rule) REFUTED** (`item4/switch_free_interface_19jan.md`): 19 Jan TAC 185 m
  32-vs-128 +0.30% ± 0.10% with, +0.35% ± 0.08% without the rule; change +0.05% ± 0.07%.
- **Cost** (`bench/eager_*`, eager, interleaved): step phase −1.2% ± 1.9%, **not measurable**.
  Compiled not measured (cold torch.compile > 13 min; stopped by PID).
- **Full CPU suite** (`pytest_full_cpu.log`, 41194d0, `--deselect tests/test_shipped_configs_preflight.py`):
  1053 passed, 31 skipped, 16 deselected.
- **Real met** (`item4/realmet_table.md`): pooled differences vs 128 within 0.2% at every inlet
  and count; walls 133–139, 206–211, 318–325, 491–503, 770–863 s at 8–128 (5 at once); 17/19 Jan
  32 and 128 reproduce A5A-SUB bit for bit. Tolerance table: a noise bound (review finding 4).
- **Item 3, 185 m:** H0 refuted by the rule (+0.23% ± 0.07%) but not sub-step-like; H1, H2 refuted;
  H3 untested; **H0b supported**: seed 43 gives −0.26% ± 0.15% against +0.30% ± 0.10% (19 Jan).

## Review of PR #105 (`outputs/agents/HALFKICK/review/REVIEW.md`), each finding checked

1. Reciprocity: agreed. Recomputed from `review/recip/steady_*.jsonl`: sum fails 11/27 → 0/27,
   cell 11 → 6, verdict 16 → 6; `convective_above_h` per seed as stated; moving-h mean sum
   1.0065 → 1.0001 (review says 1.0066: rounding). Checked in the code that `straddling_stencil`
   applies the fault to the forward runs. My "the option fixes the gate" withdrawn everywhere.
2. Interface: agreed with the bulk-tilt reading (my "change at the interface" was wrong). Added
   the crossing test (`test_hanna.py`, transmit and reflect). Split-at-crossing: follow-up only.
3. 64-sub-step offset: confirmed at TAC 10 m, F32 > F64 in 9/9, F64 < F128 in 8/9 (review: 7/9).
   The 185 m residual is not established as a sub-step error.
4. Tolerance table: agreed, a noise bound; replaced by pooled per-count differences.
5. Release seeds `seed + index`: confirmed in `config.py`.
6. Steep column (old A5A-SUB.md 393–397) restored in decision 0042 and physics §8; lost prose in
   the page. Minor: 4σ exceedance noted; non-Hanna schemes now log a warning (`main.py`,
   default-neutral, tested); convective transient noted as immaterial.
7–8. Decision renumbered 0042; `origin/main` 4f1cfc9 merged (two conflicts resolved). At the merge
   (`merge/`): targeted tests 311 passed, 3 skipped; CPU golden at defaults PASS bit-identical
   (NOTE: `resolved_config_sha256` only); full suite (deselect preflight) 1136 passed, 32 skipped.

## Not done / incidents

- Not done: compiled-path cost; H3; the 64-sub-step offset's cause; split-at-crossing interface.
- Incidents (own): GPU queue restarted three times before any hold (12:37–12:56, stops by PID, one
  stray flock stopped, no GPU used); two prefetches shared a tag (17 Jan rerun); the first gate
  run with the option was **invalid** (`pytest -p runner` loads pytest's built-in plugin; kept as
  `gates/invalid_pytest_p_runner_builtin.log`, replaced by `runner.py pytest`, which forces the
  option); first CPU golden failed for want of the Dec 2023 store link (record renamed `_FAILED_`);
  `bench_hold.sh` edited while running (restarted by PID); the compiled benchmark stopped by PID
  after 13 min in torch.compile (logged in `item4/gpu_holds.log`).
