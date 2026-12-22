# WMPART — a particle-level well-mixed test through the convection scheme

- status: IN PROGRESS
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
