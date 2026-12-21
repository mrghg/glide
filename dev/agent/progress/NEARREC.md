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

## G1 outcome (23:21 UTC; detail in the page) and expectations for hold G2 (23:30 UTC)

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

## Status

- [x] hypotheses committed and pushed (ab55933)
- [ ] idealised column (CPU)
- [ ] real night, variants and per-step diagnostics (GPU)
- [ ] predictor and other nights
- [ ] Q4 scratch-src test, Q5 prose sign, page, 0044 addition, PR

## GPU holds (own log: `outputs/agents/NEARREC/gpu_holds.log`)

(none yet)

## Incidents

(none yet)
