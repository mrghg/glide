# WMPART — a particle-level well-mixed test through the convection scheme

- status: DONE, draft PR #123, for review
- started: 2026-12-22 06:56 UTC, reported 10:00; independent review applied from 11:00 (see "Review")
- model: claude-opus-5-6   branch: agent/WMPART (from origin/main 369e676)
- limits: 12 CPU threads, 30 GiB, 60 GPU-minutes (holds through `gpu_hold.sh`, each under 25 min)
- rules: `outputs/agents/RULES-2026-12-21.md` (main checkout). Nothing under `src/` is edited.

## Design (written and committed before any particle run)

**Criterion and reference.** An ensemble distributed in proportion to air mass must stay so. Reference:
total (moist) air mass, (p(a) − p(b))/g, because the scheme's layer masses are Δp/g of the full pressure
(checked in the code; not dry air). Synthetic columns: hydrostatic truth on a 0.5 m grid. Real columns:
integrated from the surface pressure through ERA5's 137 model levels (the method of the PR #107 review's
`wm_true.py`). No layer mass of the scheme and no height grid enters either. Column 0–15 km, all of it.

**Start.** Independent draws, uniform in true air mass over 0–15 km (not stratified, so the null is exact).

**Runs.** (a) `run_events`: `maybe_convect` event after event, nothing else: host cell, draw, placement.
(b) `run_model`: `lpdm.main._run` on a frozen motionless window, dynamic and static path, turbulence off (a
pass-through scheme object; no configuration key switches it off) and on (Hanna, shipped settings), with a
no-convection control when it is on. Backward is what the runtime does; forward is the same
`maybe_convect` with the scheme's own `transition_matrices(backward=False)`. 40 and 240 levels; synthetic
shallow (0.6–1.6 km) and deep (0.9–11 km) clouds; real firing columns of 17 and 19 January 12 UTC.

**Statistics.** Bins 0–10, 10–40, 40–100, 100–1,000 m, 1–5, 5–15 km (5 degrees of freedom).
- `final`: counts after the last event: exactly multinomial under the criterion, Pearson's chi-square.
- `mean`: each particle's occupancy averaged over records; covariance over particles. Carries the power.
- `first`: change over event 1, particle by particle (start noise cancels): the per-event departure.
- Largest bin departure with its error is reported with each. Level of each test 1e-4, so the family of
  about 40 assertions has a false-positive rate under 0.5% (seeds are fixed, so a pass is reproducible).

**Power** (derived, exact operator, `design()`; a defect modelled as a source raising one bin's share by b
per event, taken from the rest of the column; its departure **accumulates** until convection exchanges the air):

| tier | particles × events | b detected | power, source in 10–40 / 40–100 m | 0–10 m |
|---|---|---|---|---|
| default suite, CPU | 5e5 × 200 | 0.5% | ≥ 0.99 / 1.00 | 0.36–0.87 |
| slow, CPU | 4e6 × 300 | 0.15% | 1.00 / 1.00 | 0.42–0.88 |
| slow, CUDA | 3.2e7 × 400 | 0.05% | 1.00 / 1.00 | 0.58–0.96 |

Sampling error of the record mean, 10–40 m: 0.64–0.84%, 0.18–0.24%, 0.05–0.08%. A single snapshot of
1e6 particles has 1.6% there, so one event cannot show 0.05%: that would need 1e10 particles.

**Predictions.**
- *Option on:* no departure; p > 1e-4 in every case. The exact operator's own long-run departure is up to
  0.03% (the reader's pressure is linear in height between model levels); at the CUDA power that alone
  rejects 0.01–1.4% of the time. **Against:** any p < 1e-4, or a departure where the operator shows none.
- *Default (full-layer placement):* fails, by the operator's numbers within sampling error. First event, 10–40 m:
  synthetic +6.2% / +4.1% backward (deep / shallow, 40 levels), +4.6% / +3.1% forward; +5.3% / +3.4% and
  +3.6% / +2.4% on 240. It accumulates: after 100 events without turbulence 10–40 m holds about 1.9–3.1 times
  its share. **Against:** a chi-square of (particles − operator) with p < 1e-4.
- *Turbulence on:* the control departs by itself (sub-step error, a few % near the ground). Option minus
  control: zero within error. Default minus control: positive in 0–40 m, largest just after an event, smaller
  than without turbulence because the boundary layer mixes it away: +0.5% to +3% in the time mean.
**Default configuration in the suite.** Asserted to depart as the operator does, built from the configuration's own
default, so it documents the failure and must be rewritten when the default flips.

## Real meteorology: design and predictions (written before any run with convection)

`domain`: 1e6 particles (16 releases, own seeds) fill 60° W–30° E, 30–75° N, 0–15 km in proportion to air mass at
13 UTC, 17 January 2024, and are followed back 24 h through `lpdm.main._run` with ERA5 winds, Hanna turbulence and
convection, on the cached 40-level windows (no store opened). The footprint's residence per 3° cell, bin and hour is
divided by the air mass there in that hour's window: 1 under the criterion. Evaluated on 51° W–0°, 39–66° N; "often" =
cells whose columns fire at least half the time. Arms: no convection (control), default, option.
- The control is not 1: air enters the box from outside untagged (mostly aloft, from the east going back), the
  interpolated winds do not conserve mass, turbulence has its sub-step error. No size predicted.
- *Option minus control:* zero within error in every bin below 1 km. **Against:** more than 4 SE.
- *Default minus control:* positive in 0–10 and 10–40 m, larger in the "often" cells, +0.5% to +3% there.
- Expected error of a difference: about 0.5–1.5% in 10–40 m; a departure under about 2% in "often" cells is not resolved.

## Results (every departure is from the true air mass; measured unless labelled)

**Events, CUDA** (4e6 particles; first = 100 one-event runs, mean = records over events 44–200; 32 cases, seeds
20001–23232; `events_cuda.json`; CPU repeat with 4.8e5 particles, seeds from 1001, agrees). 10–40 m:
- Option: no departure detected. Largest after one event 0.05% (SE 0.02–0.04%, largest z 1.9), in the mean 0.58% (SE 0.23–0.42%,
  largest z 2.0). Smallest criterion p 0.017 of 48. Exact operator ≤ 0.03%.
- Default: fails 16 of 16. First event +1.41 ± 0.02% to +6.24 ± 0.03%; mean +60% to +209%. Against the operator:
  smallest p 0.006 of 48; no particle-only departure is resolved in 10–40 m (but see "Found, not fixed": the zero draw).
- Option, after 200 events: ground cell largest +4.3 ± 1.9% (z 2.2), top cell +2.2 ± 1.1% (z 2.1). (The CPU run had one
  top cell at 3.2 SE of 32 looks, 240 levels, 19 Jan backward; new seeds gave −0.9 ± 1.1%.)

**Through `_run`, no turbulence, 24 h, 8 real columns, CUDA, 1.6e7 particles** (`model_cuda.json`): option, residence
departure 10–40 m +0.03 ± 0.49%, endpoint p 0.98; default +34.7 ± 0.4%, p against the operator 0.97. Dynamic = static.

**Mutants** (scratch copies of `src/`, never committed). The review's 27, rerun on the pinned tests (`run_mutants27.sh`, `mutants27_new.txt`,
`mutants27_old.txt`): table in `docs/convection.md` §6. After the pin, the default's 16–28 m mass +50% / +10% and cloud flux × 2 / × 1.1 fail 3 of 12
each (0 before); the forward matrix used backward 2 (0 before). Missed by the default tier: 16–28 m mass +1% and +3%, ground-cell mass +10%,
the neighbour's column, another column's matrix; the older tests catch all five. Only the new tests catch the floor host, the
unnormalised row and a biased draw. My own first set (`mutate.py`, `run_mutants.sh`) agrees where they overlap.

**Real meteorology** (`domain_table_3seeds.txt`; seeds 11, 12 and the review's 13; hours 13–24; bins 0–10, 10–40, 40–100, 100–1,000 m, %).
All 153 inner cells: control −0.73 ± 0.23, −0.09 ± 0.20, −0.30 ± 0.19, −1.63 ± 0.14; option −0.43 ± 0.30, +0.25 ± 0.26, −0.04 ± 0.22,
−1.63 ± 0.15; default (seed 11 only) +4.37 ± 0.55, +5.11 ± 0.53, +4.80 ± 0.47, +1.58 ± 0.29. Difference from the control: option +0.16 ± 0.21,
**+0.19 ± 0.17**, +0.06 ± 0.15, −0.05 ± 0.09; default +5.38, **+5.54 ± 0.45**, +5.64, +3.45. The 134 "often" cells: control −2.06 ± 0.25 and
option −1.74 ± 0.27 in 0–10 m, so that shortfall is not convection's; default minus control +6.1, +6.2, +6.1 (± 0.3–0.4).
My prediction for the default (+0.5% to +3%) was too low by 2 or more. Seed scatter exceeds the errors (chi-square 5.0 and 12.5 for 2 in
10–40, 40–100 m). 5–15 km: −12% in every arm: untagged air entering through the sides (by longitude, hour 24: within 4% at 28–40° W,
−44% at the west edge, −88% at the east).

**Follow-up at seed 12** (rule written before the run: within 2 SE of 0 is noise). Seed 11's option minus control was +0.9 to +1.2% (≤ 3.2 SE); seed 12
gave −0.13 ± 0.25% (10–40 m) and −0.32 ± 0.21% (40–100 m): noise by that rule, and seed 13 agrees.

**Turbulence on, 8 real columns** (`model_turb.json`, 6 h, seed 63; paired, 0–10 / 10–40 / 40–100 / 100–1,000 m, %): option minus control
−0.06 ± 0.07, −0.08 ± 0.09, +0.09 ± 0.09, +0.06 ± 0.03; default minus control +2.40, +2.55, +2.58, +1.60 (± 0.02–0.09). With
half drift, independent streams and stationary meander too (`model_turb_adopted.json`, 3 h, seed 64): option minus control +0.27 ± 0.25, +0.30 ± 0.20,
+0.23 ± 0.14, −0.02 ± 0.04.

**Tiers:** default 12 passed (65–75 s, 8–10 threads); slow CPU 12 passed (15 min); slow CUDA 13 of 13 passed (the last five in H6). Full CPU suite 1153
passed, 57 skipped (46 min; before the review, not rerun: nothing under `src/` changed).

**GPU:** H1 1.8 (stopped by me, sized 27 min against its 15 min cap), T1 0.3, H2 8.3, H3 15.1, H4 15.6, H5 15.5; for the review H6 10.8: 67.3 min.

## Review (independent, of head 4e267d8; `outputs/agents/WMPART/review/REVIEW.md`), applied 22 Dec
- Text: real winds, errors as measurements, power for steady errors, reference shares the reader's integral, zero draw.
- The default tests pin the operator's first event (+6.22, +4.62, +5.09%) within 0.1 point, about 2% of it. Fixed before any mutation
  run; float32 noise on t, q, p moves the value by < 0.001 point if equal pressures stay equal (0.08 point if not: the default gives the
  ground layer no mass at all, since its two lowest levels have the same pressure, so rounding decides its row).
- The review lists 6 failures for "another column's matrix"; its own output and my rerun show none (0 of 12).

## Found, not fixed (on `main`; `scripts/validation/conv/found_not_fixed.py`)
- **Batch dependence.** convection.md §1 intends one event "exactly once whenever the cursor crosses into a new bracket". It is
  applied at the batch's first step there, to particles already released. A 12:30 release alone gets the whole 12–13 event; with a 13:00
  release in its batch, none until 12:00. `batch` (16 releases, 137 m, 1 h back, default): 0–40 m residence alone / batched
  +22.1 ± 0.6% with Hanna, +149 ± 2% without turbulence; option +15.7 ± 0.6%. A 10 m release in another column: −0.35 ± 0.23%. Hour-long releases ending
  on the hour (the shipped configurations) do not depend on their batch (`release_windows.py`).
- **Zero draw.** `torch.searchsorted(row.cumsum(1), 0)` returns 0 whatever the row (`_redistribute_particles`). `zero-draw`: 9 of 1.2e8
  particles at 8 km above a 1.6 km cloud sent to the ground cell (2⁻²⁴: 7.2), either setting. `right=True` would remove it (not tested here).

## Incidents
- No git hooks are installed, so commits do not run pre-commit; da1c145 has unused imports (fixed next commit). Run by hand since.
- First versions of the tests shared one seed across cases; found in the slow CPU output, fixed to one seed per case, all rerun, none failed.
- `design` and `operator_shares` first used float32 row sums; normalised as the particle path does (long-run operator values moved by < 0.01%).
- `adopted` arms failed once in H4 (meander not enabled); rerun in H5.

## Regenerate (worktree root, `PYTHONPATH=src`; `P` = `python scripts/validation/conv/particle_well_mixed.py`; CUDA under `gpu_hold.sh`)
`P events OUT --device cuda --n 4000008 --events 200 --first 100 --seed 20000`; `P model OUT --device cuda --paths dynamic,static --n 4000000
--releases 4 --hours 24 --dt 1800 --seed 61`; `P model OUT --turbulence --device cuda --arms none,default,option --n 240000 --hours 6
--bins-per-hour 4 --dt 60 --seed 63`; `P domain OUT --seed 11`; `P domain OUT --arms none,option --n 100000 --seed 12` (and 13);
`P domain-table STEM11 STEM12 STEM13`; `python scripts/validation/conv/found_not_fixed.py batch` (`--option --seed 200`;
`--column 0 --height 10 --seed 400`) and `zero-draw`.
