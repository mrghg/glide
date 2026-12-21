# COMBO — the four options with the current and the symmetric step order

A study (no default changed, no fixture regenerated, nothing under `src/` edited). Task from
the coordinator, 21 Dec 2026; the external review `PR-108-114-REVIEW.md`, first finding.
Branch `agent/COMBO` from `origin/agent/SPLITORDER` (3afd5d6) with `origin/main` (369e676)
merged in (merge commit 0229f44; no conflicts; `src/` unchanged by it; it brought main's
#108–#113 test and fixture-manifest changes, 5 files under `tests/`).
Draft PR against `agent/SPLITORDER`.
Started 2026-12-21 15:33 UTC (`date -u`). **Final report due 2026-12-21 23:33 UTC.**
Limits: 16 CPU threads, 36 GiB host, one 240-level job at a time (none planned),
4 GPU-hours (holds < 25 min under `flock` + `timeout -k`, each job's own exit status logged).

Detail: docs/validation/options-and-step-order.md (§1 code reading, §2 expectations, §3
budget, written before any run). Runner `scripts/validation/combo/runner.py`.

## Expectations, committed before any GPU run (summary of the page's §2)

- Interaction I = (SYM/AV − 1)_on4 − (SYM/AV − 1)_off on jan17 (MHD, TACd, TACn) and jan25n
  (MHD, TACn), 24 h, seed 42, against SPLITORDER's post-fix records: |I| ≤ 0.15% on totals,
  ≤ 0.3 km on the first moment, all within 3 SE. Interaction = > 3 SE recurring (≥ 2 SE,
  same sign) in a second receptor-case or on3; or per-cell rms of I beyond noise > 0.5%.
- Part 3 (own seed per case, 48 h, all four on): SYM − AV 0–40 m ≤ 0.6% (TAC 185 m night,
  positive), ≤ 0.25% elsewhere; moment ≤ 0.3%; per-cell systematic rms 0.3–1.0%; localized
  source at the receptor 1–3% at TAC 185 m night, < 1% at surface receptors and upwind.
- Pairing r ≥ 0.9 unless the convection draw count differs (nights, non-convective day).
- Part 4: 32 within 0.3% of 128 under SYM; D = r_SYM − r_AF within 3 SE, |D| ≤ 0.2%.
- Part 2: failures only expects-default / old-reference; compiled SYM+all4 one graph,
  completes; compiled ≈ eager within seed noise; parity within ~2 SE; default CUDA golden
  bit for bit.
- Part 5: half alone in the harness; mirror and SYM:SYM agreement ≈ 0.92 at the surface,
  ~0.02 below the null 0.943; straddling stencil undetected under every ordering (cause to
  be tested: joint selection vs the fault being in both directions).

## Cases and seeds (each case its own seed, ≥ 48 apart; arms of a case share it)

| case | receptor, release | seed |
| --- | --- | --- |
| tacn17 | TAC 185 m, 06 UTC 17 Jan (stable night) | 3001 |
| tacn25 | TAC 185 m, 06 UTC 25 Jan (stable night) | 3101 |
| mhd19 | MHD 10 m, 13 UTC 19 Jan (convective day) | 3201 |
| mhd15 | MHD 10 m, 13 UTC 15 Jan (convective day, CONVDAYS S_M) | 3301 |
| tac10d18 | TAC 10 m, 13 UTC 18 Jan (day, CONVDAYS S_T) | 3401 |
| mhd25d | MHD 10 m, 13 UTC 25 Jan (CONVDAYS N, least convective) | 3501 |
| jan17, jan25n | SPLITORDER's cases (interaction replicas) | 42 (as the reused records) |
| sub17n, sub17d | TAC 185 m, TAC 10 m, MHD 10 m, 06 and 12 UTC 17 Jan, 12 h | 3601, 3701 |

## Status (23:05 UTC)

- [x] draft PR #115; part 2 tests (no fault; `tests/failure_classification.json`)
- [x] compiled all4+SYM and all4+AV complete (compiles=2); default CUDA golden PASS bit for bit
- [x] CPU/CUDA parity (3 seeds, within 1.8 SE); compiled vs eager (one seed, not resolved)
- [x] part 3 (six cases), interaction replicas, localized sources, sub-steps (two cases)
- [x] reciprocity 4 seeds × 4 cases + planted fault (mechanism measured)
- [x] H7 eager cost, H7b compiled cost (not resolved: +2.6 ± 5.1% eager, +1.6 ± 2.0% compiled)
- [x] H8 on3 pairs tacn17, mhd19: conv × order within 1.6 SE (§4.8); other on3 dropped
- GPU total: 175.0 min (2.9 h) over 12 holds (follow-up P1–P3: 25.8 min) (H1–H3 via flock before the wrapper)
- [x] full CPU suite at defaults, 6 threads, `--deselect tests/test_shipped_configs_preflight.py`:
  1187 passed, 1 failed (convmem micro timing; passes alone), 32 skipped, 16 deselected (49.7 min)
- [ ] final page and PR body

## Follow-up (coordinator, 20:39 UTC): near-receptor change at TAC 185 m

- Budget: 100 GPU-min, until 23:40 UTC. Predictions committed 856e303 (doc §2, follow-up).
- P1 (queued 20:43): tacn17 s3001 24 h, AV/SYM at 30 s × 16 sub-steps, AV/SYM/TF at 60 s.
- P1 done 21:24–21:34 (9.9 min): D30/D60 0.64 ± 0.11 (near 0–3 h), TF mirrors; production −3.2 ± 0.4%
  vs SYM60 (paired), −4.5 ± 1.3% vs SYM30; cross-step r 0.0–0.2.
- P2 done 22:02–22:12 (9.1 min): tacn29 s3801, tacn31 s3901: near 0–3 h +0.92%, +0.21% (same
  sign, much smaller than 17 Jan's +3.3%); TAC10 −0.1%.
- P3 done 22:51–22:58 (6.9 min): tacn17 s3051 AV/SYM 30 s: D30 +1.61 ± 0.30%; two-seed
  D30/D60 = 0.55 ± 0.08 (near 0–3 h). STOP file: jobs/STOP.
- (c) derived: horizontal boundary term, δ = ½·60 s·4.5 m/s = 135 m → +0.3% (0–3 h) and
  +0.8–0.9% (all ages) within 50 km (`analysis.py shiftpred`), against +3.3% and +3.75%.

## GPU holds (minutes of lock held)

| hold | jobs | minutes | job rc |
| --- | --- | --- | --- |
| H1 | compiled all4+SYM s42; tacn17, mhd19 on4 AV/SYM | 19.4 | all 0 |
| H2 | tacn25, mhd15 on4 AV/SYM | 15.4 | all 0 |
| H3 | mhd25d, tac10d18 on4 AV/SYM | 15.6 | all 0 |
| H4 | compiled default golden (PASS, bit-identical); jan17, jan25n on4 AV/SYM | 21.3 | all 0 |
| H5 | sub17n on4 AV/SYM × 32/128; compile all4+AV (16.9 min cold) | 20.6 | all 0 |
| H6 | sub17d on4 AV/SYM × 32/128; compiled SYM s1042, s2042; eager SYM s42 | 15.8 | all 0 |
| H7 | eager cost, 6 bench runs interleaved (exclusive) | 17.0 | all 0 |
| H7b | compiled cost, 6 smoke runs interleaved (warm cache) | 8.9 | all 0 |
| H8 | on3 AV/SYM for tacn17, mhd19 | 15.2 | all 0 |
| P1 | tacn17 s3001 24 h: AV/SYM 30 s, AV/SYM/TF 60 s | 9.9 | all 0 |
| P2 | tacn29 s3801, tacn31 s3901, AV/SYM 60 s, TAC185 + TAC10 | 9.1 | all 0 |
| P3 | tacn17 s3051 24 h, AV/SYM 30 s | 6.9 | all 0 |

From H4 (16:38) holds go through `outputs/agents/gpu_hold.sh` (coordinator's change at
~16:35: fair node-local queue; one waiter per agent). My chain of H4–H6, not yet queued,
was stopped by PID and requeued as one chain through the wrapper: H4 (golden +
interaction replicas), H5 (sub17n + compile all4+AV), H6 (sub17d + compiled SYM
s1042/s2042 for parity + eager SYM s42), H7 (eager cost), H7b (compiled cost), H8 (on3).

## Incidents

- 15:4x UTC: my first CPU met-cache prefetch launched ten cases into one output directory;
  `run_realmet --prefetch` names its run by hours and seed only, so they collided. I stopped
  them by PID and relaunched each into its own directory. No met data written in error.
- 16:0x UTC: `runner.py recip` first launch failed at once (KeyError: the variant loop had
  its key and value swapped). Fixed; relaunched. No records written by the failed launch.
- 16:0x UTC: my first `change` table printed the 1–5 km total in km (unit chosen by "km" in
  the label). Fixed before any number was used.
- Another process (pytest in the main checkout, not mine, ~6 CPUs) shares the node; left alone.
- Correction (17:56): I first wrote here that SPLITORDER already contained 369e676. It did
  not; the merge was clean and left `src/` unchanged, but added 5 test/manifest files.
