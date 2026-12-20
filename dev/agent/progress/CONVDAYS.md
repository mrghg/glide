# CONVDAYS — the vertical-grid error on more January days, with and without the convection option

- status: DONE, draft PR #111 (study only: no change to `src/`)
- queue: run of 19 Dec 2026   model: claude-opus-5-5   branch: agent/CONVDAYS (from origin/main 4f1cfc9)
- started: 2026-12-19 19:43 UTC   **final report due 2026-12-20 02:43 UTC** (7 h); draft PR due by 21:43 UTC
- limits: 10 CPU threads, 30 GB host memory, 4 GPU-hours (GPU only under the shared lock, holds < 25 min)
- rules: `outputs/agents/RULES-2026-12-19.md` (main checkout); records `outputs/agents/CONVDAYS/`

## Case-selection rule (committed 042c246 at 19:47 UTC, before any scan or run; full text there)

Meteorology only (`analysis.py pick-days`, whose docstring is the rule). Candidate days are
3–31 Jan except 17 and 19. Index I of a receptor-time = the sector-mean production M_b on
40 levels (non-firing columns count as 0), averaged over the four 6-hourly windows of the
24 h before release. The upwind sector is 50–1,000 km, ±45° of the 0–1,500 m wind at
release. I_M = I(MHD); I_T = the mean of I(TACd) and I(TACn). Picks, in order: S_M = max
I_M; S_T = max I_T; N = min max(I_M, I_T); W = the max closest to the median; then S2
and N2 if budget allows.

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

## Offline prediction for item 4 (committed b8c6da8, before any new particle run; full text there)

V = the sector-mean fraction of 0–40 m air that one option-on event lifts above 40 m, over
the 24 h before release; D = V40 − V240. Argued mechanism: R_on < 0 where D > 0.
Prediction: (i) sign(R_on) = −sign(D) in ≥ 3 of 4 clear entries; (ii) Spearman
ρ(R_on, −D/V240) ≥ 0.5. Against: agreement ≤ 1/2 or ρ < 0.3.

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

## Run plan, first phase (queues `logs/driver*.sh`, holds `logs/holds.log`)

40-level runs shared holds (2 at once 824–830 s, 3 at once 1,071–1,080 s, against
742–790 s alone). 240-level runs ran alone. 21:10: 240-level prefetches (up to 33 GB) were
not allowed to overlap a 240-level run, so I dropped convection off on 25 and 29 Jan.
**Departure from the stated order, after results:** at 00:34, with the 15 and 18 Jan results
known, I put the 240-level seed, the 15 Jan seed and convection off at 240 levels ahead of
25 Jan (step 3 before step 4 had been stated). At 01:35 I dropped 25 Jan from the last
hold. The reasons given were lock waits and self-contained holds.

## Results of the first phase (detail and tables: docs §7)

12 receptor-times on 17, 19, 15 and 18 Jan (convective top of the month: index ranks 1, 3,
4, 11 of 29). Per-receptor means and the two 240-level references are in docs §7. The
offline ventilation prediction failed (ρ = −0.39). It was not a fair test, because the
remainder lives at ages over 12 h and over 0–1,000 m. The second seed on 17 Jan TACn
option-on differs by 2.2 member SE.

## Review of PR #111 at 3c6712e (`review/REVIEW.md`): all eight should-fix accepted

Each finding was checked against my own records with `convdays-tables`. The same-receptor
r, age split, |R| counts and per-receptor values all reproduce. Applied in docs §7:
1. Same-receptor correlation; the SECHECK contrast was removed.
2. Convective-top selection; per-receptor table; figures without 19 Jan MHD.
3. "Narrower spread" corrected.
4. Both 240-level references, 6 of 12, and the column "40 on vs 240 prod".
5. SECHECK's Tacolneston factor applied.
6. Age split, and "not a fair test".
7. Per-case expectations.
8. The 00:34 reordering.

Minor items:
- record paths are now independent of the working directory;
- the `run_grid.py` docstring is fixed;
- decision 0041 points to §7;
- this file is trimmed.

One nuance: "mostly over 12 h" holds as 57–100% of each clear entry. The part over 24 h
ranges from about 10% (17 Jan TACd) to 75% (17 Jan MHD).

## Incidents (first phase)

- The 18 Jan 240-level prefetch peaked at 32.2 GiB, over the then 30 GB limit, at about
  20:41–20:47. I stopped it by PID once its misses were written.
- 240-level runs peaked at 28.6–29.9 GiB.
- The queue was replaced by hand seven times, always between steps or while waiting. No
  hold was cut.
- First phase GPU: 8 holds, 111.3 min.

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
- *Outcome* (measured; hold 02:30–02:45; records2). Values are R_on → R_swap, then the
  fraction of R_on − R_off removed:
  - 17 MHD: −1.23 → −0.16, 0.88 ± 0.06, R_swap − R_off −0.14 ± 0.08 (within noise);
  - 17 TACd: −0.92 → −0.29, 0.54 ± 0.04;
  - 17 TACn: −0.39 → −0.47, −0.10 ± 0.03 (no effect);
  - 19 TACd: −0.53 → +0.20, 1.03 ± 0.26;
  - 19 TACn: −0.36 → +0.02, 1.07 ± 0.15;
  - 19 MHD: +0.70 → +0.75, uninformative, since R_on − R_off was only +0.51 ± 0.32.

  The refutation criterion (R_swap ≈ R_on at MHD on both days) is not met. The
  "within noise" prediction is met at 17 MHD, at 19 TACd and TACn, and at 19 MHD
  (1.8 SE), but not at 17 TAC. **The diagnosed values carry most of the option-on
  remainder in 4 of the 5 informative entries.** In the same entries the swap also removes
  most of the 40–1,000 m deficit and the 1–5 km excess. The rest (half of 17 TACd, all of
  17 TACn) is argued to be representation on 40 levels. The 17 TACn R_on itself did not
  reproduce with seed 1042.
