# CONVDAYS — the vertical-grid error on more January days, with and without the convection option

- status: third phase (review 2, runs C and D) 20 Dec, draft PR #111 (study only: no change to `src/`)
- queue: run of 19 Dec 2026   model: claude-opus-5-5   branch: agent/CONVDAYS (from origin/main 4f1cfc9)
- started: 2026-12-19 19:43 UTC   **final report due 2026-12-20 02:43 UTC** (7 h); draft PR due by 21:43 UTC
- limits: 10 CPU threads, 30 GB host memory, 4 GPU-hours (GPU only under the shared lock, holds < 25 min)
- rules: `outputs/agents/RULES-2026-12-19.md` (main checkout); records `outputs/agents/CONVDAYS/`

## Case-selection rule and budget (committed 042c246 at 19:47 UTC, before any scan or run)

Meteorology only (`analysis.py pick-days`; its docstring is the rule). Candidates: 3–31 Jan,
excluding 17 and 19. The index I is the upwind-sector production M_b on 40 levels over the
24 h before release. Picks, in order: S_M = max I_M; S_T = max I_T; N = min max(I_M, I_T);
W = the max closest to the median. Run order and what was dropped first are in 042c246.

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

## Offline ventilation prediction (committed b8c6da8 before any new run): failed (ρ = −0.39); docs §7.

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

## First phase (queues and holds in `logs/`; results in docs §7)

There were 12 receptor-times on 17, 19, 15 and 18 Jan, at index ranks 1, 3, 4 and 11 of 29.
**Departure from the stated order, after results** (00:34): the 240-level seed, the 15 Jan
seed and convection off at 240 levels were put ahead of 25 Jan, which was dropped at 01:35.
The second seed on 17 Jan TACn option on differs by 2.2 member SE.

## Review of PR #111 at 3c6712e (`review/REVIEW.md`): all eight should-fix accepted

All eight reproduce with `convdays-tables` and are applied in docs §7, as are the minor
items. One reviewer figure, "fires in about 97% of columns", does not match
`ventilation.json` (17 Jan 70–90%, 25 Jan 40–51%); it does not affect their argument.

**Incidents, first phase:** the 18 Jan 240-level prefetch peaked at 32.2 GiB (limit then
30 GB) and was stopped by PID. GPU: 8 holds, 111.3 min.

## Addition, 20 Dec (second phase: 3 h 30 min from 01:52 UTC, 2 GPU-hours, 36 GiB)

Seeds, written before any run of this phase (streams seed + i; every pair ≥ 48 apart):
25 Jan 2042, 29 Jan 3042, 15 Jan second seed 4042, 18 Jan second seed 5042. Convection off at
240 levels uses 42, to pair with the 40-level arms. Records `records2/`, logs `logs2/`.

**Expectation for item (4), before running it.** 18 Jan Tacolneston 06 UTC, production,
seed 5042: R within 2 combined SE of the seed-42 value (−0.52% ± 0.12%), i.e. between
about −0.86% and −0.18%. *Against* "the night-time sign changes by day": R(5042) ≥ 0, or a
difference beyond 2 combined SE. The sign change is called established only if the
inverse-variance mean of the two seeds is below 0 by more than 3 SE; otherwise the
night-time production entry is a best estimate.

**Diagnosis swap (`--variant diag240`), prediction before running (d4e74cb; full text there).**
Success meant R_swap within 3 SE of R_off on both days (Mace Head about 0, rather than −1.23%
and +0.70%). It would be refuted if R_swap stayed within 2 SE of R_on at Mace Head on both
days.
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
- The exact commands not run in phase 2 were all run in phase 3 (below).

**Third phase (04:41–07:45 UTC, 75 + 40 GPU-min; queues `logs2/driver12.sh` and
`driver13.sh`).** The order was as asked: item 4, convection off at 240 levels on 18 and 15
Jan, 29 Jan at 240 levels, then the 15 Jan s4042. After review 2, driver12 was stopped at
04:58, in its first hold (that sweep was kept), and driver13 put C and D next.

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
- *Convection off at 240 levels, 15 and 18 Jan* (measured). R_off is +0.05, +0.28 and −0.10
  (15 Jan) and −0.01, −0.17 and −0.93 (18 Jan). Convection carries all of the production
  error at MHD on four days and half to all of it at TACd. At night it is mixed. Check (a)
  is met only at 15 Jan TACd (R_off +0.28 against R_prod +0.52).
- *15 Jan s4042, option on* (measured): MHD −0.38, TACd +0.04, TACn −0.26, all within 1.1
  combined SE of s42. X5: 8 of 9 R entries with a second seed are within 2 SE.
- *29 Jan* (measured, s3042). R_prod +0.02, +0.56, +0.08; R_on −1.09, +0.25, +0.01. The
  per-case expectation is missed at MHD (no production error) and met for Δ_on. At MHD the
  option creates a −1.1% error: |R_on| − |R_prod| = +1.07 ± 0.12, reproduced from the raw
  JSON.
- *Six days* (18 entries): mean |R| 0.73 for production against 0.47 for option on; without
  19 Jan MHD, 0.51 against 0.46. |R_on| > |R_prod| in 8 of 18. Tables in `tables3.md`.
- *Third phase GPU:* 8 holds, 105.8 min. The logs2 total is 163.1 of 172. Host peak 30.3
  GiB. Every queued command ran.

**C and D on 19 Jan, prediction before running** (07:26 UTC; seed 42, option on, 40 levels,
against the existing 19 Jan 240-level option-on run). The informative entries are TACd
(R_on −0.53, R_swap +0.20) and TACn (R_on −0.36, R_swap +0.02); MHD was uninformative
(the swap moved it −0.05 ± 0.09). Let s_C = (R_on − R_C)/(R_on − R_swap), C's share of the
swap's change.
- *C ≈ R_on* (within 2 paired SE; s_C near 0): the assignment rule carries the swap's effect
  on 19 Jan too, as on 17 Jan (s_C 0.11 and 0.23).
- *C ≈ R_swap* (s_C near 1): on 19 Jan the 240-level values carry it, and the 17 Jan
  attribution does not generalise. The rule's share would then differ by day.
- *Split* (neither): both carry a part, reported as s_C with its jackknife SE. With 17 Jan,
  the two-day statement gives the rule's share as 1 − s_C per entry, with the range between
  days.
- *Expected, from 17 Jan:* s_C 0.1–0.3 at TACd and TACn. D (240-level m_b only): |R_D − R_on|
  < 0.15 points.
- *19 Jan C and D outcome* (measured; hold 07:46–08:00, 14.5 min; reproduced from raw JSON).
  R_C: TACd −0.15, TACn −0.22; R_D: −0.48, −0.32. s_C is 0.52 ± 0.03 and 0.35 ± 0.03: a split
  result, and the expected 0.1–0.3 was **missed**. D is within 0.15. Two days, four entries:
  the values carry 0.11–0.52 (mean 0.30; amplitude 0.07–0.10), the rule 0.48–0.89 (mean 0.70).
  The scatter runs by day. Tables in `tables4.md`.
