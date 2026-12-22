# WMPART — a particle-level well-mixed test through the convection scheme

- status: DONE, draft PR #123, for review
- started: 2026-12-22 06:56 UTC   **final report due 2026-12-22 12:26 UTC** (5.5 h); draft PR due by 08:56 UTC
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
- `final`: counts after the last event. Particles stay independent draws from the reference under the
  criterion, whatever the number of events: exactly multinomial, Pearson's chi-square.
- `mean`: each particle's occupancy averaged over records; covariance over particles. Carries the power.
- `first`: change over event 1, particle by particle (start noise cancels): the per-event departure.
- Largest bin departure with its error is reported with each. Level of each test 1e-4, so the family of
  about 40 assertions has a false-positive rate under 0.5% (seeds are fixed, so a pass is reproducible).

**Power** (derived, exact operator, `design()`; a defect modelled as a source raising one bin's share by b
per event, taken from the rest of the column; its departure accumulates until convection exchanges the air):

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
- *What another outcome would mean.* Option departs and the operator does not: an error only the particle
  path has. In 0–10 m or the lowest cell: the ground (host of z near 0, movers to level 0). Near a cloud
  boundary at every level: host rule or placement draw. Top bin: the top cell (host clamp). Dynamic and
  static differ: the cursor loop. CPU and CUDA differ: the draw or the search.
- *Top cell:* detrainment weight is zero at the cloud top and the flux into the last level is zero, so the
  top level never receives a mover, even for a cloud that reaches it (derived); it can only be tested directly.
- *Turbulence on:* the control departs by itself (sub-step error, a few % near the ground). Option minus
  control: zero within error. Default minus control: positive in 0–40 m, largest just after an event, smaller
  than without turbulence because the boundary layer mixes it away: +0.5% to +3% in the time mean.
- *Mutants:* half a cell low, floor host: caught at the default tier. One matrix row not normalised: NOT caught,
  because the particle path renormalises the row (derived). Uniform in height, 1% in one layer mass: missed at
  the default tier (existing exact tests see them); perhaps seen at the CUDA tier.

**Default configuration in the suite.** A test that asserts the departure agrees with the operator's, built
from the configuration's own default, so it documents the failure and must be rewritten when the default flips.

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
- Option: first event zero within ±0.02–0.04%, mean within ±0.2–0.4%; smallest criterion p 0.017 of 48. Exact operator ≤ 0.03%.
- Default: fails 16 of 16. First event +1.41 ± 0.02% to +6.24 ± 0.03%; mean +60% to +209%. Against the operator:
  smallest p 0.006 of 48. **Particles and operator agree; no departure is particle-only.**
- Ground cell and top cell, option, after 200 events: within ±1.9% and ±0.3–1.1%, all under 2.3 SE. (The CPU run had one
  top cell at 3.2 SE of 32 looks, 240 levels, 19 Jan backward; new seeds gave −0.9 ± 1.1%.)
- Movers at exactly z = 0: 2–42 of 480,000 with the default, none with the option.

**Through `_run`, no turbulence, 24 h, 8 real columns, CUDA, 1.6e7 particles** (`model_cuda.json`): option, residence
departure 10–40 m +0.03 ± 0.49%, endpoint p 0.98; default +34.7 ± 0.4%, p against the operator 0.97. Dynamic = static.

**Mutants** (scratch copy of `src/`, never committed; `mutate.py`, `run_mutants.sh`; default tier, 12 tests):

| mutation | default-tier tests failing | existing convection tests |
|---|---|---|
| host cell by floor | 12 of 12 | none of 111 |
| placement low by 0.5 / 0.1 / 0.02 cell | 8 / 8 / 7 | fail (0.02: 23) |
| one row's draw not normalised, +10% / +1% | 11 / 6 | none of 111 |
| one row wrong: diagonal +0.1 | 10 | 1 |
| one row scaled by 1.1 | 0: the particle path renormalises it (harmless) | 0 |
| uniform in height | 1 (half-cell test) | 2 |
| one layer mass +1% / +10% / +30% | 0 / 6 / 8 | fail (1%: 12) |

+1% in one layer mass moves 10–40 m by 0.3–0.4% in the long run: power (derived) under 0.001 at the default tier, 0.003–0.03
slow CPU, 0.81–1.0 slow CUDA.

**Real meteorology, seed 11** (`domain.json`, `domain_table.txt`; 153 inner cells, 85% of columns firing). Hours 13–24, all inner
cells, residence over air mass − 1, bins 0–10, 10–40, 40–100, 100–1,000 m (%):
control −1.0 ± 0.4, −0.4 ± 0.3, −0.8 ± 0.3, −1.9 ± 0.3; default **+4.4 ± 0.6, +5.1 ± 0.5, +4.8 ± 0.5, +1.6 ± 0.3**;
option −0.1 ± 0.6, +0.6 ± 0.5, +0.3 ± 0.5, −1.7 ± 0.3.
- Default minus control, "often" cells: +6.1, +6.2, +6.1 (± 0.3–0.4), still growing at 24 h. My prediction (+0.5% to +3%) was too low by 2 or more.
- Option minus control, hours 13–24: +0.9 ± 0.5, +1.0 ± 0.5, +1.2 ± 0.4 (up to 3.2 SE; the bins are correlated); zero in
  hours 1–12. Under the pre-stated 4 SE, but not dismissed as noise.

**Follow-up, written before running it:** control and option again, seed 12, 1.6e6 particles (2e6 planned, cut before the run for GPU time; error of the difference about ±0.35%).
Test: option minus control, inner cells, hours 13–24, 10–40 and 40–100 m, seed 12 alone. If noise: within 2 SE of 0. If real: about
+1% again. A real one need not be an error of the option: the control itself is 1–2% short of air near the ground
(turbulence and wind errors), and convection that mixes correctly refills it; then the option arm would be nearer 1 than the control
in both seeds. An error of the option would put it further from 1 than the control.

**Follow-up result, seed 12:** option minus control, inner cells, hours 13–24: 10–40 m −0.13 ± 0.25%, 40–100 m −0.32 ± 0.21%:
within 2 SE of 0, so seed 11's +1% was noise by the rule above. The two seeds differ by 3.5 combined SE in 40–100 m, so errors
from 16 releases are probably somewhat too small. The run's air mass (window pressure) is within 0.06% of a hydrostatic integral below 1 km.

**Turbulence on, 8 real columns** (`model_turb.json`, 6 h, seed 63; paired, 0–10 / 10–40 / 40–100 / 100–1,000 m, %): option minus control
−0.06 ± 0.07, −0.08 ± 0.09, +0.09 ± 0.09, +0.06 ± 0.03; default minus control +2.40, +2.55, +2.58, +1.60 (± 0.02–0.09). With
half drift, independent streams and stationary meander too (`model_turb_adopted.json`, 3 h, seed 64): option minus control +0.27 ± 0.25, +0.30 ± 0.20,
+0.23 ± 0.14, −0.02 ± 0.04.

**Tiers:** default 12 passed (75 s, 8 threads); slow CPU 12 passed (15 min); slow CUDA 8 of 13 passed (all six 40-level cases, one 240-level, the
model loop), five 240-level cases not run (GPU budget). Full CPU suite 1153 passed, 57 skipped (46 min).

**GPU:** H1 1.8 (stopped by me, sized 27 min against its 15 min cap), T1 0.3, H2 8.3, H3 15.1, H4 15.6, H5 15.5: 56.5 of 60 min.

## Incidents
- No git hooks are installed, so commits do not run pre-commit; da1c145 has unused imports (fixed next commit). Run by hand since.
- First versions of the tests shared one seed across cases; found in the slow CPU output, fixed to one seed per case, all rerun, none failed.
- `design` and `operator_shares` first used float32 row sums; normalised as the particle path does (long-run operator values moved by < 0.01%).
- `adopted` arms failed once in H4 (meander not enabled); rerun in H5.

## Regenerate (worktree root, `PYTHONPATH=src`; `P` = `python scripts/validation/conv/particle_well_mixed.py`; CUDA under `gpu_hold.sh`)
`P events OUT --device cuda --n 4000008 --events 200 --first 100 --seed 20000`; `P model OUT --device cuda --paths dynamic,static --n 4000000
--releases 4 --hours 24 --dt 1800 --seed 61`; `P model OUT --turbulence --device cuda --arms none,default,option --n 240000 --hours 6
--bins-per-hour 4 --dt 60 --seed 63`; `P domain OUT --seed 11`; `P domain OUT --arms none,option --n 100000 --seed 12`; `P domain-table STEM`.
Not run: `GLIDE_SLOW_TESTS=1 pytest tests/test_convection_particle_well_mixed.py -k "240-cuda and not backward-real"` (11 GPU-min).
