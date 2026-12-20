# CONVDAYS — the vertical-grid error on more January days, with and without the convection option

- status: second phase done 20 Dec 04:37 UTC, draft PR #111 (study only: no change to `src/`)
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

All checked with `convdays-tables`, and all reproduce. They are applied in docs §7: (1)
same-receptor r, SECHECK contrast removed; (2) convective-top selection, per-receptor table,
figures without 19 Jan MHD; (3) "narrower" corrected; (4) both 240-level references, 6 of 12,
"40 on vs 240 prod"; (5) SECHECK's Tacolneston factor; (6) age split, not a fair test;
(7) per-case expectations; (8) the 00:34 reordering. Minor items also done: record paths
independent of the working directory, `run_grid.py` docstring, pointer from decision 0041.
Nuances:
- "mostly over 12 h" holds as 57–100% of each clear entry;
- the reviewer's "fires in about 97% of columns" does not match `ventilation.json`
  (17 Jan 70–90%, 25 Jan 40–51%), which does not affect their argument.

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
- *Outcome* (measured; corrected after review 2). R moved to within noise of R_off at
  17 MHD, 19 TACd and 19 TACn, and about half-way at 17 TACd (0.54 ± 0.04). It did nothing
  at 19 MHD, where the prediction failed in substance, or at 17 TACn, which is unresolved
  because its R_on did not reproduce at seed 1042. The swap changed the assignment rule as
  well as the values, so the cause is open until runs C and D (below).

**Second phase, what ran and what did not** (holds `logs2/holds.log`, queues `logs2/driver*.sh`).
Lock waits were 10–26 min per hold.
- Ran: diagnosis swap (17 and 19 Jan); 40-level production and option on, 25 Jan (s2042);
  40-level production, 29 Jan (s3042); 240-level production, 25 Jan. 240-level option on, 25 Jan. Phase 2 GPU: 4 holds, 57.3 min (longest 17.9).
- 25 Jan production R: +0.17, +0.46, +0.44 (X2's |R_prod| < 0.5% met). Δ_on at 40 levels:
  −0.88, −0.75, −1.98 (X2's |Δ_on| < 1.5% missed at night). R_on −0.21, +0.17, −0.29 (|R_on| < 0.5% met); |R_on| − |R_prod| +0.03, −0.29, −0.16:
  the option does not worsen the grid error on the non-convective day.
- Not run, exact commands (from the worktree root, `D=outputs/agents/CONVDAYS`,
  `MC=/scratch/u6za/chxmr.u6za/CONVDAYS/metcache`; `run_grid.py sweep $D/records2 $D/logs2 --own-cache $MC`):
  `--threads 3 convfix:40@jan29%3042+convfix:40@jan15%4042+closure:40@jan18%5042`;
  `--threads 8 closure:240@jan29%3042 convfix:240@jan29%3042 noconv:240@jan15 noconv:240@jan18
  convfix:240@jan15%4042 closure:240@jan18%5042` (convection off at 40 levels exists for 15
  and 18 Jan at s42).

**Third phase (from 04:41 UTC, 2 h 15 min, 75 GPU-min; queue `logs2/driver12.sh`).** Order
as asked: item 4 (18 Jan production s5042, 40 then 240), convection off at 240 on 18 and 15
Jan, 29 Jan at 240 (production, then option on), 15 Jan s4042 option on at 240. The
40-level runs of 29 Jan and of the 15 Jan seed share item 4's 40-level hold at no extra
hold cost. Expected to fit: about 68 of the 75 min, so the last two 240-level runs are
likely left over.

**Review 2 (`review2/REVIEW.md`), checked.** The scheme takes the first level above the LCL
and the first level above that with B ≤ 0 (`emanuel.py:885–907`). The LCL pressure is the
same on both grids. My nearest-level mapping lowered 42.6% of bases and 40.5% of tops by
one level (17 Jan 12 UTC, reproduced offline). So the swap changed the rule as well as the
values. Accepted.

**Runs C and D, prediction before running** (17 Jan, seed 42, option on, 40 levels;
`run_grid.py --variant diag240rule` / `diag240mb`; identity tested in
`tests/test_convdays_diagnosis_swap.py`).
- C: 240-level fires and m_b, with the scheme's own rule. Base = the run's own LCL index; top
  = the first 40-level at or above the 240-level buoyancy crossing. Offline: tops are the
  same in 90%, two or more levels lower in 7%.
- D: the run's own fires, LCL and LNB, with the 240-level m_b (ratio 0.976).

What each result would mean:
- If R_C is within 2 SE (paired, against R_swap) of R_swap at Mace Head (−0.16%), the
  240-level values carry the remainder.
- If R_C is within 2 SE of R_on (−1.23%), the nearest-level rule carries it.
- Between: shared, reported as a fraction.
- D is expected near R_on: |R_D − R_on| < 0.15 points at Mace Head (from the reviewer's
  linear bound of 0.12%). A larger shift would mean amplitude matters non-linearly.
- *C and D outcome* (measured; hold 05:30–05:44, 14.4 min). R_C: MHD −1.11, TACd −0.77, TACn
  −0.61. R_D: −1.13, −0.85, −0.43. Share of the swap's change: C 0.11 ± 0.01 (MHD) and
  0.23 ± 0.02 (TACd); D 0.10 and 0.10. So the nearest-level assignment rule carries about
  90% (MHD) and 77% (TACd) of the swap's effect. The values carry the rest, at MHD entirely
  through m_b amplitude (D ≈ C). D is within the predicted 0.15 at MHD. The C criteria give
  "between", with the rule dominant. 17 Jan only.
- *Item 4 outcome* (measured; 18 Jan production, s5042 against s42). TACn −0.73 ± 0.12
  against −0.52 ± 0.12 (1.2 combined SE): within 2 SE, so the expectation is met. The
  inverse-variance mean is −0.63 ± 0.08: 7 SE below 0, or 3.7 SE with SECHECK's factor 2.
  **Night-time sign change established** by the pre-stated criterion. Also MHD +1.50
  against +1.48 (0.3 SE) and TACd +1.12 against +0.75 (1.9 SE).
