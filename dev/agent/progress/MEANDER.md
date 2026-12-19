# MEANDER — does the zero start of the meander velocities matter?

- status: MERGED (PR #97, 18–19 Dec 2026). Follow-up: task MEANDERFIX (PR #106) made the
  stationary start an option, `turbulence.meander.stationary_start` (default off;
  proposed decision 0040).
- queue: A (ad hoc, assigned in-session by the operator through the coordinating session,
  18 Dec 2026; a measurement study before the `v0-physics` tag)   model: claude-fable-5-2
  branch: agent/MEANDER-start (from origin/main c6a7634)
- started: 2026-12-18   updated: 2026-12-19 (cut to a summary by MEANDERFIX; the full
  file is in git history at 0d98143)

## Where the detail is
- How the meander is integrated, what the zero start removes (derived), the study's
  summary: [docs/turbulence.md §7](../../../docs/turbulence.md#7-meander-unresolved-mesoscale-motion).
- Every table (σ_m statistics, synthetic forward/backward, real-meteorology rings and
  single cells, the member-independence check):
  [docs/VALIDATION.md §3, "How the meander velocities start"](../../../docs/VALIDATION.md#how-the-meander-velocities-start--test_reciprocity_meanderpy).
- The independent review: `outputs/agents/MEANDER/review/REVIEW.md` (main checkout).
- Records: `outputs/agents/MEANDER/` (main checkout): `synthetic/main/*.json`,
  `real/<dir>/*.json`, `profile/*.json`, `sigma/jan2024/`, `golden/`, `logs/`,
  `mq_queue.log` (every GPU job with its times). Kept stores:
  `real/jan15/run_2024-01-15_s1_*`, `real/jan05/run_2024-01-05_s1x5_*`,
  `real/jan15_fine/run_2024-01-15_s11x5_*`.

## What was found (summary; *measured* unless marked)
- σ_m in the January 2024 EUROPE store (248 three-hourly windows): median 0.06–0.09 m/s,
  99th percentile 0.37–0.46, maximum 1.2–1.7 (10–700 m). Mace Head 10 m: mean 0.19,
  maximum 0.40; Tacolneston 185 m: mean 0.09, maximum 0.68 (night of 5 Jan).
- *Derived*: from rest the displacement variance is the stationary one less
  (σ_m τ_m)²(1 − e^{−t/τ_m})²; the plume is too narrow by at most σ_m τ_m (0.18 km at
  0.1 m/s, 0.81 km at 0.45 m/s, τ_m = 1800 s). For uniform σ_m; "for the rest of the run"
  on real meteorology is *argued*.
- Synthetic forward/backward (prescribed uniform σ_m, rows 2.8 km wide 11–19 km upwind):
  at 0.45 m/s the zero start is 7–11% too high on the axis row and 21–47% too low beside
  it; the stationary start is within −3 to +2% of the forward, but under this harness it
  does not return every row to the no-meander residual (`near` flank −2.97% ± 0.43% at
  0.45 m/s against −6.43% ± 0.82% with no meander; that residual was not explained by
  MEANDER; MEANDERFIX traced it to the column read after each step's advection and the
  point release's step lattice, and with a harness that copies both into the forward
  reference the stationary start puts every row of `near` at 0.45 m/s at the case's
  common offset, one seed). A source 58 km wide does not see the start (within 0.2%).
- Real meteorology, same-seed pairs, 0–40 m footprint, all ages: rings of 25 km cells
  within 0.2% on 15 Jan; on 5 Jan +0.49% ± 0.04% in Tacolneston's own cell at night.
  Single 25 km cells on that night: 2.0% rms (to +6.2% ± 0.3%), −1% along the plume and
  + beside it. Single 2.8 km cells on 15 Jan: 1.0–1.5% rms at three of four releases.
  Ring sums hide the change (axis and flank cells change in opposite senses).
- Members of one GPU run are independent samples (the independent review's six-run test,
  between/within variance ratios 1.17, 0.96, 0.63, 0.65, 0.71). The "ten times too alike"
  reading of one five-member group (seed 11) was a rare low draw (P ≈ 6 × 10⁻⁴, picked from
  about 40 comparisons), corrected after the review.
- Side finding: in `stable_low` with no meander the backward footprint aliases against the
  particles' 300 m along-wind spacing (U·Δt); up to about 1.5 points of that case's −2.5%
  downwind residual (`cell_profile.py`).

## Verified (at the PR #97 head)
- CPU suite at 0685a3e: 950 passed, 35 skipped, 0 failed, twice
  (`outputs/agents/MEANDER/logs/cpu_suite_rs.log`); 14 new tests.
- Golden, flag off: CPU smoke bit-identical (`golden/smoke_cpu_head_compare.json`); CUDA
  compiled smoke bit-identical, `compiles=2`, no "WON'T CONVERT"
  (`golden/smoke_cuda_c_compare.json`, `golden/smoke_cuda_c.log`).
- The start checked at every particle's first active step in every synthetic run.
- CPU/GPU cross-check of the start: the synthetic study gives the same paired change on
  CPU (dynamic path) and GPU (static path): `stable_low`, 0.45 m/s, downwind/wide
  +1.48% ± 0.08% and +1.52% ± 0.01%.
- Not established by MEANDER: why its CPU suite skipped three more tests than STATUS.md
  recorded for main (none in a file it touched); and whether an eager CUDA run is expected
  to match a compiled fixture (an eager comparison against the compiled CUDA fixture
  failed, 982 cells, release totals to 8.3e-4; an environment mismatch, not a result).
- Not verified by MEANDER: the start under `torch.compile` / graph capture; σ_m read
  after rather than before the step's advection (the unit tests had no wind). Both are
  covered by MEANDERFIX's tests.

## Reproduce
- `run_synthetic.py --table outputs/agents/MEANDER/synthetic/main`
- `run_real_pairs.py --summary|--table|--cells outputs/agents/MEANDER/real/<dir>`
- `cell_profile.py --compare A.json B.json`; `sigma_m_stats.py --store … --every-hours 3`
  (all in `scripts/validation/meander_start/`; run with `PYTHONPATH=src`).

## Not done by MEANDER (as of 18 Dec, 16:06 UTC)
- A same-seed repeat of the 5 Jan fine-grid pair with stores kept; a third date (22 Jan);
  `near` at 0.1 m/s second seed; a third synthetic seed; separate seeds 3–5 on 15 Jan.
- FLEXPART's own start of its mesoscale velocities was not looked up.
- More dates and nights, a unit test with wind and σ_m varying along it, and a compiled
  run with the start on: taken up by MEANDERFIX.

## Incidents (18 Dec 2026; detail in git history at 0d98143)
- /home quota outage 09:22–09:28 UTC (another agent's 71 GB met cache): GPU queue lost its
  log writes and stopped; one record written at 09:21:51 validated against its kept store;
  the CPU suite rerun. Further quota failures at 09:57 and 10:01, session killed at 10:06:
  one partial run removed and rerun; two records of the window validated; suite rerun.
- A GPU golden comparison run eager against a compiled fixture (RESULT: FAIL, 982 cells):
  wrong environment, not a result; the valid compiled run passed. Lesson: run
  `compare_golden.py` in the environment its fixture records.
- The first CPU golden comparison ran on uncommitted source; rerun at the committed head.
- A queued job stopped by me (14:34) after a 20-minute cold compile; rerun in full later.
- "248 hourly windows" corrected to three-hourly; a by-eye dismissal of lattice aliasing
  corrected by `cell_profile.py` before it was written anywhere.
- Shared scratchpad: draft `pr_body.md` overwritten by another task's file (prefixed names
  since).
- "Members ten times too alike" (wrong, see above): written in five places, corrected
  after the review. Cause: one 4-df sample s.d. picked from 40 comparisons was compared
  with pooled estimates without computing the chance of it.

## Review (independent, 18 Dec): all findings accepted
- F1 member independence: accepted, see above. F2 (A5's noise estimates): noted for A5.
- F3 the private start is correct; two test gaps (wind; compile): closed by MEANDERFIX.
- F4 the synthetic test verifies the start only to the no-meander residual: accepted; the
  residual is MEANDERFIX's item 2.
- F5 one seed per date and grid, two dates: accepted; MEANDERFIX extends the dates.
- F6 wording (0.7–0.8 km at the 99th percentile; wind 1.8–4.9 m/s; 0–0.36% in 8 km
  blocks; "for the rest of the run" argued): corrected.

## Handoff (superseded)
- The decision MEANDER left (keep the zero start, adopt the stationary start before the
  freeze, or after it) is now set out in the proposed decision 0040 (MEANDERFIX), with the
  option in place and off by default.
