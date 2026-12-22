# NEARREC — why the step order changes the near-receptor footprint on some stable nights

Diagnosis only: nothing under `src/` is edited; hooks live in
`scripts/validation/combo/nearrec.py` (monkeypatched inside the runner). Branch
`agent/NEARREC` from `origin/agent/COMBO` (010820e); draft PR against `agent/COMBO`.

- Started 21 Dec 2026 23:02 UTC (`date -u`). **Final report due 22 Dec 06:02 UTC.**
  Draft PR due 01:02 UTC.
- Limits: 12 CPU threads, 30 GiB, 90 GPU-minutes (holds < 25 min, `gpu_hold.sh` only).
- Records: `outputs/agents/NEARREC/` (main checkout); large files
  `/scratch/u6za/chxmr.u6za/NEARREC/`.

## Hypotheses and predictions (committed before any run, 21 Dec 23:07 UTC, ab55933)

The full statement, with what was read from the code, is §1–2 of
`docs/validation/near-receptor-step-order.md`. Notation: D = SYM/AV − 1 of the 0–40 m
footprint within 50 km of Tacolneston at ages 0–3 h (185 m inlet); R3 = the whole-domain
0–40 m residence at 0–3 h; g = h − z (the particle's distance below the boundary-layer
top it is given).

Read from the code (static path, `HannaScheme._step_core`): the whole column (h, u*,
shf, sp, T → L, w*, the σ/T_L profiles, the interface σ's, the FT closure at h, the
density, the wind axes, σ_m) is read ONCE per outer step at the horizontal position after
the leading leg (AV: end-of-step position; TF: start; SYM: half way), always at the
step's midpoint time t_α. h is constant through the 32 sub-steps. The sub-steps start at
the height after the leading leg (the RK2 leg moves z by the resolved w only). The
footprint is deposited at the step nodes, before the step moves anything, in every order.

| | mechanism | sign of D | Δt | inlet 185 vs 10 m | h − z_inlet | sub-steps | decisive test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | T acts at z after the leg's vertical move (backward −wΔt under AV, −½wΔt under SYM, 0 under TF), so g_AV − g_SYM = +½wΔt | D > 0 if w < 0 (subsidence) near the inlet | linear | none at 10 m | largest for small g > 0 | none | AV with the leg's vertical move put after T (AVz0) → D mostly gone; uniform column, constant h, w ≠ 0 shows D with sign of −w, w = 0 gives bitwise zero |
| H2 | column (h above all) read at the post-leading-leg position: AV sees h half a step further up the backward path than SYM | D > 0 if h falls going upwind along the path (U·∇h > 0 forward) | linear | none at 10 m | largest for small g > 0 | none | AV with the column read at the half-advected position (AVc½) → R3 and D as SYM; AV with it at the start (AVc0) → as TF; h-only version (AVh½) isolates h; uniform column with h(x) shows D ∝ U·∂h/∂x·Δt |
| H3 | counting at a half-step offset | — | — | — | — | — | argued absent (nodes at step boundaries in every order); test: residence at the node against mid-step from the per-step diagnostic → differ by ≪ D |
| H4 | ground reflection of a leg's resolved-w crossing | ~0 | — | — | — | — | count leg crossings (expected < 0.1% of 0–40 m particle-steps) |
| H5 | time of the met relative to the legs | 0 | — | — | — | — | t_α is the same in every order: uniform column with h(t) only → bitwise zero |

Combined (H1 + H2), derived: the leading leg changes the gap by Δg_leg = −Δt(U·∇h − w)
(backward), so AV acts at g + Δg_leg and SYM at g + ½Δg_leg, and
D ≈ ½Δt (U·∇h − w) · ∂ln R/∂g, first order, mirrored for TF. The sensitivity
∂ln R/∂g is measured directly by AV runs with h offset by ±δ (δ = 10 m).
Expected (argued): H2 carries most of it (U ≈ 8 m s⁻¹ at 185 m against |w| of order
1 cm s⁻¹, so a 1 m km⁻¹ gradient of h is already as large as the w term).

**Counts against the mechanism:** AVc½ (or AVz0 + AVc½ together) does not move AV's R3
at least two-thirds of the way to SYM (paired, > 3 SE short of it), or the δh
sensitivity times the measured ½Δt(U·∇h − w) misses D by more than a factor 2.

**Predictor (stated before the night runs; values committed with the runs, §5 of the
page):** P = ½Δt (U·∇h − w) at 185 m averaged over the 3 h backward mean-wind path from
the receptor, from ERA5 alone, with 17 January's measured ∂ln R/∂g for every night; plus
the condition g = h − 185 m > 0 at the receptor (else no near-receptor footprint).

## G1 outcome (23:21 UTC; detail in the page) and expectations for hold G2 (committed 23:26 UTC)

G1 (17 Jan, seed 3001, 4 h, 11 variants): the column read position, h alone, closes the
gap (AVcm share 0.93 ± 0.07 near, AVhm 0.89 ± 0.06); AVc0 ≈ TF, TFce ≈ AV; AVz0 (H1)
0.19 ± 0.06; h ± 10 m changes the near footprint by +185% / −62%. The inlet is ABOVE h
at the receptor at 06 UTC on 17 Jan (167 m): my committed predictor condition
"h − 185 m > 0 at the receptor" is false on the very night with the largest effect.

Expected in G2, before it runs:
- 17 Jan, own seed 4001 (4 h): SYM/AV − 1 near 0–3 h within 2 SE of +3.3%; AVcm and
  AVhm each close ≥ 2/3 of it.
- 17 Jan, 30 s / 16 sub-steps, seed 3001: SYM/AV − 1 ≈ +2% (COMBO +2.1 ± 0.3%);
  AVcm/SYM − 1 within 2 SE of 0 at 30 s as at 60 s.
- AV with h ± 2 m: about ±20% near (local d ln R/dh ≈ 0.1 per m).
- 29 Jan (seed 3801): from ERA5 the near-path gap term is mostly w (−0.29 m of
  −0.23 m per leg; U·∇h +0.06 m), so AVz0 should close more of SYM − AV than AVcm
  (AVz0 share > 0.5, AVcm share < AVz0's, possibly negative).
- The one-line change in a scratch copy of `src/` (column read half way along the AV
  leg, `outputs/agents/NEARREC/srcfix.diff`): AV_fix as AVcm, SYM/AV_fix − 1 within 2 SE of 0.

## G2 outcome (23:33 UTC)

Second seed (4001): D +3.70 ± 0.33%, AVcm share 0.87 ± 0.06, AVhm 0.86 ± 0.07. 30 s:
AVcm share 0.81 ± 0.07. h ± 2 m: +23% / −18% near (d ln R/dh = 0.10 per m). 29 Jan:
AVz0 share 0.98 ± 0.05, AVcm 0.15 ± 0.04 (as predicted: there it is w). Scratch-src
one-line change: SYM/AV_fix − 1 = +0.23 ± 0.25% near (from +3.33%).

## Predictions for the eight other nights (committed 23:34 UTC, f392de0, before their runs)

From ERA5 alone (`analysis.py predictor`, `outputs/agents/NEARREC/predictor.json`), the
form revised after G1/G2 and after seeing 17/29/31 (so those three are not a test):
the leading leg's gap change dg_leg = −Δt(U·∇h − w) on the 185 m mean-wind path within
50 km; sign of D = sign of −dg_leg; size D_mix = −(dg_leg/2)·d ln K/dh with
K ∝ z^0.8 h^0.2 (1 − z/h) (Hanna stable), for an inlet inside the boundary layer; the
capture regime (inlet above h on the near path, as 17 Jan) is not covered by D_mix.
On the known nights D_mix gives +1.3% (29 Jan, measured +0.92%) and +1.8% (31 Jan,
measured +0.21%; inlet near h on half the path): factor 1.4–9 high.

| night (seed) | g at 06 UTC | dg_leg near | predicted sign | D_mix (near 0–3 h) |
| --- | ---: | ---: | --- | ---: |
| 5 Jan (6001) | +345 m | +1.45 m | negative | −0.12% |
| 11 Jan (6101) | +198 m | +3.15 m | negative | −0.32% |
| 14 Jan (6201) | +90 m | −0.70 m | positive | +0.41% |
| 16 Jan (6301) | +70 m | −0.50 m | positive | +0.46% |
| 18 Jan (6401) | +81 m | +1.46 m | negative | −0.34% |
| 19 Jan (6501) | +24 m | −0.43 m | positive | +0.62% |
| 27 Jan (6601) | +63 m | −0.51 m | positive | +0.28% |
| 28 Jan (6701) | +139 m | −0.09 m | positive | +0.02% |

Expected: none of the eight above 1% near the receptor (all have h well above the inlet
on the near path); the sign right on at least 6 of the 8 where resolved; sizes within a
factor of 3 where |D| > 0.2%. TAC 10 m on every night: |D| < 0.3%. Counts against: a
resolved |D| > 1% on any of them, or the sign wrong on 3 or more resolved nights.

## Expectations for hold G5 (committed before it runs; short runs, 4 h)

- 31 Jan (seed 3901): SYM/AV − 1 near ≈ +0.2% (COMBO); from ERA5 the near-path gap
  change is mostly the h gradient (U·∇h part −0.86 m, w part +0.13 m per leg), so AVcm
  should close more than half of SYM − AV and AVz0 little (if D is resolved).
- 17 Jan (3001): TF with the column read half way (TFcm) within 2 SE of SYM.
- 29 Jan (3801): AVz0cm within 2 SE of SYM (AVz0 0.98 + AVcm 0.15).

## G3 outcome (00:10 UTC) and additions to G5 (committed before G5 runs)

G3 (11, 16, 18, 19 Jan, 24 h): near 0–3 h SYM/AV − 1 = +0.47 ± 0.04%, +0.58 ± 0.05%,
+0.55 ± 0.04%, +1.05 ± 0.04%. **The predicted sign is wrong on 11 and 18 January**
(predicted −0.32% and −0.34% from a positive dg_leg); 16 and 19 have the predicted sign
and sizes 1.3× and 1.7× D_mix; 19 January reaches +1.05% (expected none above 1%).
Added to G5 (4 h; seeds of the 24-h runs): 11 and 19 January, AV, SYM, AVcm, AVz0,
AVz0cm. Expected: 11 Jan, ERA5 path terms both negative (U·∇h −0.046 m s⁻¹; w
+6.7 mm s⁻¹), so AVcm and AVz0 shares ≤ 0 and AVz0cm share < 0.5, the rest being the
horizontal boundary term or something not in the hypotheses; if AVz0cm closes it
instead, the single mean-wind path misreads the gradients where the particles are.
19 Jan: w part dominant (as 29 Jan): AVz0 share > 0.5, AVcm small.

## Status

- [x] hypotheses committed and pushed (ab55933)
- [x] idealised column (CPU) launched; stratified cases running
- [x] real night, variants and per-step diagnostics (GPU): G1, G2
- [ ] predictor and other nights
- [x] Q4 scratch-src test, Q5 prose sign, page, 0044 addition, draft PR #120 (23:37 UTC)
- [ ] predictor against the nights (G3, G4)

## GPU holds (own log: `outputs/agents/NEARREC/gpu/gpu_holds.log`; jobs `jobs/G*.tsv`)

- G1 23:16:11–23:21:22 (5.2 min): 11 variants, 17 Jan, seed 3001, 4 h.
- G2 23:26:24–23:33:31 (7.1 min): 17 Jan seed 4001 (4), 30 s (3), h ± 2 m (2),
  29 Jan (4), scratch-src AV_fix and SYM (2).
- G3 23:51:45–00:10:12 (18.5 min): 11, 16, 18, 19 Jan, AV and SYM, 24 h.
- G4: 5, 14, 27, 28 Jan (queued 00:12). G5: short variant runs (after G4).

## Incidents (including my own mistakes)

- Two of my pre-stated expectations were wrong in detail: the uniform idealised column
  is not *bitwise* identical across orders (interpolation rounding; agreement 0.01%),
  and leg ground crossings are 0.1–0.5% of 0–40 m particle-steps, not < 0.1%.
- My committed predictor condition "h − 185 m > 0 at the receptor" is false on
  17 January itself (h 168 m at 06 UTC): the largest effect is in the capture regime
  (inlet above h), which the condition excluded. Stated in the page.
- A first background launch failed (`$O` unset in a backgrounded `&&` chain); relaunched.
- Stopped my own column runs by PID to stay within 12 threads or as superseded: colB
  (143643), colA (143568), colD (153913), colE (157646, 153914). The progress file
  timestamps "23:40"/"23:30" written ahead of the clock were corrected to the commit times.
- During GPU holds four GPU jobs (1 thread each) ran beside 8–12 column threads: up to
  about 16 threads briefly, above the 12 of the brief.
