# CONVDAYS — the vertical-grid error on more January days, with and without the convection option

- status: DONE, draft PR #111 (study only: no change to `src/`)
- queue: run of 19 Dec 2026   model: claude-opus-5-5   branch: agent/CONVDAYS (from origin/main 4f1cfc9)
- started: 2026-12-19 19:43 UTC   **final report due 2026-12-20 02:43 UTC** (7 h); draft PR due by 21:43 UTC
- limits: 10 CPU threads, 30 GB host memory, 4 GPU-hours (GPU only under the shared lock, holds < 25 min)
- rules: `outputs/agents/RULES-2026-12-19.md` (main checkout); records `outputs/agents/CONVDAYS/`

## Case-selection rule (written and committed before any scan, particle run or footprint)

Meteorology only, production scheme, the stretched 40-level grid, windows read from the
January 2024 store (`analysis.py pick-days`).

- **Candidate release days** D = 3..31 January 2024, except 17 and 19 (already run). Each
  day is one run with the study's three receptor-times: Mace Head 10 m at 13 UTC (MHD),
  Tacolneston 185 m at 13 UTC (TACd) and at 06 UTC (TACn), 48 h back.
- **Upwind sector of a receptor-time.** From the met window that starts at the release
  hour's 6-hourly slot (12 UTC for 13 UTC releases, 06 UTC for 06 UTC; t_alpha 0.5), the
  mean wind over the levels at or below 1,500 m AGL at the grid point nearest the
  receptor. The sector is every column 50–1,000 km from the receptor whose bearing from it
  lies within ±45° of the direction the wind comes from.
- **Convective index I** of a receptor-time: the sector mean of the cloud-base mass flux
  M_b (non-firing columns count as 0; `column_state`, t_alpha 0.5), averaged over the four
  6-hourly windows (starting 00, 06, 12, 18 UTC) whose start lies in (release − 24 h,
  release]. The sector stays the one fixed at the release hour.
- Per day: I_M = I(MHD); I_T = mean of I(TACd) and I(TACn); I_max = max(I_M, I_T).
- **Picks, in this order** (each from the days not yet picked; ties to the earliest day):
  1. S_M, strongly convective upwind of Mace Head: the largest I_M;
  2. S_T, strongly convective upwind of Tacolneston: the largest I_T;
  3. N, non-convective at both: the smallest I_max;
  4. W, weakly convective: I_max closest to the median of I_max over all candidates;
  5. (budget permitting) S2, the largest I_max; 6. N2, the smallest I_max.
- The scan also reports 17 and 19 January's indices, for context only.

## Budget, run order and what is dropped first (written before any run; full text in 042c246)

Six runs a day (three variants × 40 and 240 levels), 12–14 min each. 240-level runs (29 GiB)
run one per hold; 40-level runs may share holds. 4 GPU-hours ≈ 3–4 days. Order: (1) S_M, S_T
production and option on; (2) second seed 1042 (release seeds 1042–1089, no overlap with
42–89), option on, 40 and 240, on 17 Jan and S_M; (3) N, W production and option on;
(4) convection off on S_M, S_T, W, N. Dropped first: convection off on N, then on W, then W.

## Expectations, written before any particle run of a new day (and what would count against)

R = 0–40 m footprint, 40 against 240 levels, paired over 16 members (member-based SE);
R_prod, R_on, R_off for production, option on, convection off; Δ_on = option on against
production on 40 levels.

- X1 convective days (S_M, S_T): R_prod > 0 at Mace Head and Tacolneston by day, between
  +0.5% and +5%; R_off within ±0.4%; R_on of either sign, |R_on| < |R_prod| at Mace Head
  unless the day is shallow like 17 January; Δ_on at Mace Head −3% to −7%.
- X2 non-convective day (N): |Δ_on| < 1.5% and |R_prod|, |R_on| < 0.5% at all three
  receptor-times; R_off within ±0.4%.
- X3 weakly convective (W): between X1 and X2.
- X4 Tacolneston at 06 UTC: R_off within ±0.4% on every day; R_prod and R_on smaller in
  magnitude than at 13 UTC.
- X5 seed: the second seed's R differs from the first by less than 2 combined
  member-based SEs in at least 5 of 6 entries (if the member SEs are realistic).
- **Against the current reading** ("convection carries most of the grid error; the
  option changes it, does not remove it, and can reverse its sign"):
  (a) on a convective day |R_off| at least half of |R_prod| at Mace Head or Tacolneston
  by day (convection would not carry most); (b) |R_on| < 0.2% at all three
  receptor-times on every convective day (the option would remove it); (c) R_prod not
  larger on the convective days than on N.

## Offline prediction for item 4 (written before any new particle run)

Measure (`analysis.py ventilation`, option on, offline, no particle run): V_g = the
sector-mean fraction of the 0–40 m air that one backward event lifts above 40 m (exact
operator, non-firing columns 0), in the upwind sector of each receptor-time, over the four
6-hourly windows of the 24 h before release; D = V40 − V240 (paired by window, the same
columns on both grids). Argued mechanism: a grid that ventilates the lowest 40 m more
leaves fewer backward particles there, so R_on < 0 where D > 0.

- **Prediction:** over all receptor-times of all days (17 and 19 January included),
  (i) sign(R_on) = −sign(D) in at least 3 of 4 entries where |R_on| > 3 SE and
  |D| > 2 SE(D); (ii) Spearman ρ(R_on, −D/V240) ≥ 0.5.
- **Against:** sign agreement at or below one half, or ρ < 0.3: then the offline
  ventilation measure does not predict the remainder, and I will say so. Between the two:
  inconclusive. Cloud base, top, m_b and firing share are reported per entry as
  diagnostics; they are not the test.

## The picks (`analysis.py pick-days`, scan 19:49–19:54 UTC; record `offline/pick_days.json`)

I in kg m⁻² s⁻¹; flow = wind direction (from) at the release slot. S2, N2: 22, 21 Jan.

| pick | day | I_M | I_T | flow at MHD / TAC 13 / TAC 06 |
|---|---|---|---|---|
| S_M | 15 Jan | 0.0130 | 0.0108 | 31 / 318 / 316 |
| S_T | 18 Jan | 0.0126 | 0.0090 | 349 / 334 / 326 |
| N | 25 Jan | 0.0024 | 0.0018 | 216 / 229 / 215 |
| W | 29 Jan | 0.0076 | 0.0019 | 1 / 215 / 233 |
| context: 17 Jan | | 0.0129 | 0.0079 | 17 / 24 / 287 |
| context: 19 Jan | | 0.0092 | 0.0064 | 201 / 266 / 300 |

Median I_max 0.0075. 19 Jan has a lower index than 17 Jan (a regime label, not a predictor).

**Per-case expectations (before any run of these days):** 15 and 18 Jan as X1, close to
17 Jan (R_prod MHD +0.5% to +3%, R_on −1.5% to +0.5%, Δ_on MHD −4% to −6%); 25 Jan as
X2; 29 Jan: Mace Head between X1 and X2 (R_prod +0.2% to +1.5%, Δ_on −2% to −4%),
Tacolneston as X2.

## Run plan and revisions (queues `logs/driver*.sh`, holds `logs/holds.log`)

20:03: 40-level runs share holds (2 at once 824–830 s vs 742–790 s alone); 240-level runs
alone. 21:10: 240-level prefetches (up to 33 GB) may not overlap a 240-level run; dropped
convection off on 25/29 Jan and the 15 Jan 240-level seed. 22:50: 25 Jan ahead of the
240-level seed. 00:35: lock waits ~35 min; self-contained holds first (17 Jan 240-level
seed, 15 Jan 40-level seed, convection off at 240 on 18/15 Jan), 25 Jan last. All
revisions were for time and memory, none chosen from footprints.

## Results (measured unless labelled; detail and tables in docs/validation/grid-sensitivity.md §7)

- Runs: 15 and 18 Jan, production and option on, 40 and 240 levels; convection off at
  40 levels only. Second seed on 17 Jan: 40 levels for both variants, 240 levels with the option on. 25 and 29 Jan have
  no runs: the GPU lock waits were 15–45 min per hold.
- R, 0–40 m, 40 vs 240, 12 receptor-times on 4 days (17, 19, 15, 18 Jan), seed 42:
  - production −0.52% to +4.39%, median +0.59%, mean +0.86% ± 0.35% (entries as the unit);
  - option on −1.23% to +0.70%, median −0.41%, mean −0.41% ± 0.14%; mean |R| 0.53%
    against 0.94%;
  - the option lowers R in every entry (by 0.18 to 3.70 points). It raises |R| by at
    most +0.25 ± 0.07 points (17 Jan Tacolneston by day) and lowers it by up to 3.70 points;
  - option vs production on 40 levels: Mace Head −1.96% to −6.09%.
- Convective share (17 and 19 Jan only): all of the Mace Head error; about 2/3 to 3/4 by
  day at Tacolneston.
- Night-time Tacolneston, production: +0.44%, +0.23%, +0.06% and −0.52% ± 0.12% (18 Jan);
  the sign changes with the day.
- Offline ventilation prediction: **failed**. V40 > V240 in all 18 entries, so the sign
  test (8 of 9) is uninformative. Spearman ρ(R_on, −D/V240) = −0.39 (predicted ≥ 0.5). The
  cause of the remainder stays argued.
- SECHECK point: in these records members correlate across days at r ≈ 0 (R residuals)
  and 0.04–0.14 (levels); the member-jackknife error of the mean equals the naive one.
  The distribution is nevertheless quoted with entries as the unit.
- Expectations: X1 met on 18 Jan and partly missed on 15 Jan (Δ_on −1.96%, outside the −3%
  to −7% expected; |R_on| = |R_prod| at Mace Head). X4 met for production. X5: 40-level
  levels 6 of 6; R_on 2 of 3 (TACn −0.39 ± 0.11 against −0.07 ± 0.10, 2.2 SE, so a best estimate). X2, (a) and (c) not testable. (b) not met.

## Not done

- 25 and 29 Jan particle runs; convection off at 240 levels on the new days; any second
  seed on a second case (15 Jan) (all queued in `logs/driver7.sh`; the lock
  did not come free in time).

## Incidents

- The 18 Jan 240-level prefetch peaked at 32.2 GiB RSS (`/usr/bin/time`), over the 30 GB
  limit, while it replayed cached windows (about 20:41–20:47). I stopped it by PID once
  its misses were written, and serialised prefetches after that.
- 240-level particle runs (the brief's configuration) logged a peak RSS of 28.6–29.9 GiB
  (30.7–32.1 GB). Task total in 30 s samples: up to 30.4 GiB. That is at the limit, and
  over it if the limit is decimal GB. The 15 Jan 240-level prefetch (17.0 GiB) overlapped two
  40-level runs.
- The queue was replaced seven times by hand (`driver.log`), each time between steps or
  while a sweep was waiting for the lock. No hold was cut.
- The 19 Jan offline windows were read from task CONVFIX's scratch met cache (read only).

## Checks and regenerate

- GPU: 8 holds, 111.3 min in all, the longest 18.2 min (`logs/holds.log`).

- `tests/test_convection_mass_layers.py`, `tests/test_ft_fields_override.py`: 46 passed,
  1 skipped (CUDA), CPU. No src change, so no golden comparison.
- `scripts/check_docs_math.py` on the touched docs: OK. Regenerate commands: page,
  "Regenerating".

## Addition, 20 Dec (second phase: 3 h 30 min from 01:52 UTC, 2 GPU-hours, 36 GiB)

Seeds, written before any run of this phase (release streams seed + i, i < 16; every pair
≥ 48 apart; distinct per new case so members do not share random numbers across cases):
- 25 Jan 2042, 29 Jan 3042 (new cases, both variants, 40 and 240 levels);
- convection off at 240 levels on 15 and 18 Jan: seed 42, to pair with the existing 40-level arms;
- second seed on 15 Jan: 4042 (option on); second seed on 18 Jan: 5042 (production).
Records `records2/`, logs `logs2/`; expectations for 25 and 29 Jan unchanged (above).

**Expectation for item (4), before running it.** 18 Jan Tacolneston 06 UTC, production,
seed 5042: R within 2 combined SE of the seed-42 value (−0.52% ± 0.12%), i.e. between
about −0.86% and −0.18%. *Against* "the night-time sign changes by day": R(5042) ≥ 0, or a
difference beyond 2 combined SE. The sign change is called established only if the
inverse-variance mean of the two seeds is below 0 by more than 3 SE; otherwise the
night-time production entry is a best estimate.

**Diagnosis swap (reviewer's proposal, first in the queue), prediction before running.**
`run_grid.py --variant diag240`: the option on at 40 levels, with fires, m_b, CAPE and cloud
depth from the matching 240-level window, LCL and LNB mapped to the nearest 40-level index
by height (LNB moved one level above the LCL where they coincide: 24–39% of firing columns
in two test windows). Profiles, layer masses, detrainment and placement stay on 40 levels.
17 and 19 Jan, seed 42, paired with the existing 240-level option-on runs: R_swap.
- *If the remainder comes from the diagnosed values*, R_swap falls to within noise of the
  convection-off error on both days: |R_swap − R_off| < 3 SE (R_off at Mace Head −0.02% and
  +0.18%), i.e. Mace Head about 0 rather than −1.23% and +0.70%.
- *Refuted* if R_swap stays within 2 SE of R_on on both days at Mace Head (the values are
  not the cause, and what is left is the representation on 40 levels: quantised LCL/LNB,
  index-linear detrainment). Between: the values carry part, stated as the fraction
  (R_on − R_swap)/(R_on − R_off) per receptor-time.
