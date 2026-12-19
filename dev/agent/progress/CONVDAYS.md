# CONVDAYS — the vertical-grid error on more January days, with and without the convection option

- status: IN PROGRESS (study only: no change to `src/`)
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

## Budget, run order and what is dropped first (written before any run)

Each day needs 6 runs (production, option on, convection off; 40 and 240 levels), 12–13 min
each (CONVFIX holds: 12.5–14 min). 240-level runs take about 29 GiB host memory, so they
run one per hold; 40-level runs (6.5 GiB) may run up to three at a time in one hold if a
first test shows that this does not lengthen them much. 4 GPU-hours is about 18 single
holds: 3 full days, or 4 days if 40-level runs share holds; the lock is shared by four
agents tonight, so fewer may be reached. Order (most informative first):

1. S_M and S_T, production and option on, 40 and 240 levels;
2. second seed (1042; release seeds 1042–1089 do not overlap 42–89): option on, 40 and
   240 levels, on 17 January (A5's cache) and on S_M; production at 40 levels alongside;
3. N and W, production and option on, 40 and 240;
4. convection off, 40 and 240, on S_M, S_T, W, then N.

Dropped first: convection off on N; then convection off on W; then day W; then S2/N2 are
never started.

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
