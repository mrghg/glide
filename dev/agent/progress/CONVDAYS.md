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

## The picks (`analysis.py pick-days`, scan 19:49–19:54 UTC; record `offline/pick_days.json`)

Index I in kg m⁻² s⁻¹ (sector mean m_b over the 24 h before release); wind direction at
the release slot, degrees from.

| pick | day | I_M | I_T | flow at MHD / TAC 13 / TAC 06 |
|---|---|---|---|---|
| S_M | 15 Jan | 0.0130 | 0.0108 | 31 / 318 / 316 |
| S_T | 18 Jan | 0.0126 | 0.0090 | 349 / 334 / 326 |
| N | 25 Jan | 0.0024 | 0.0018 | 216 / 229 / 215 |
| W | 29 Jan | 0.0076 | 0.0019 | 1 / 215 / 233 |
| (S2, N2) | 22, 21 Jan | | | not planned |
| context: 17 Jan | | 0.0129 | 0.0079 | 17 / 24 / 287 |
| context: 19 Jan | | 0.0092 | 0.0064 | 201 / 266 / 300 |

Median I_max over the 27 candidates 0.0075. S_M and S_T are northerly outbreaks like
17 January; W is convective upwind of Mace Head only (Tacolneston in south-westerly,
non-convective flow), so it adds a receptor contrast. 19 January, the largest production
grid error so far, has a lower index than 17 January: the index is a regime label, not
yet a predictor.

**Per-case expectations (before any run of these days):** 15 and 18 Jan as X1, close to
17 Jan (R_prod MHD +0.5% to +3%, R_on −1.5% to +0.5%, Δ_on MHD −4% to −6%); 25 Jan as
X2; 29 Jan: Mace Head between X1 and X2 (R_prod +0.2% to +1.5%, Δ_on −2% to −4%),
Tacolneston as X2.

## GPU plan as launched (20:03 UTC; `logs/driver.sh`)

A first hold of two 40-level runs side by side (17 Jan, seed 1042) took 824 and 830 s
against 742–790 s alone (CONVFIX): two runs per hold nearly double the throughput, so
40-level runs share holds (two or three), 240-level runs run alone. The queue follows the
order above; the convection-off runs of 25 and 29 Jan are last and are the first dropped.

**Revised at 21:10 UTC (before any 240-level run of a new day).** Lock waits and the
240-level prefetches (13–14 min each, which may not overlap a 240-level run within 30 GB)
leave about 200 GPU-minutes. Kept, in order: 15 and 18 Jan (all three variants), the second
seed at 240 levels on 17 Jan, 25 and 29 Jan production and option on, convection off at
240 levels on 15 and 18 Jan, then 29 Jan's 240-level pair. Dropped: convection off on
25 and 29 Jan, and the second seed at 240 levels on 15 Jan (15 Jan keeps a 40-level
second seed: unpaired level and paired option-vs-production checks). Queue
`logs/driver4.sh`.

**Revised at 22:50 UTC** (lock waits of 15–25 min per hold). Before any 240-level run of
25 January, its pair moves ahead of the 240-level second seed. The second seed on two
cases is kept at 40 levels: 17 January (done) and 15 January (option on, in the 25 January
40-level hold). It is an unpaired check of each run's level against the member SEs. The
240-level seed check on 17 January follows if the lock allows. Queue `logs/driver5.sh`.
