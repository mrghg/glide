# A5A-GRID — A5a item 5: does the free-troposphere closure explain the vertical-grid sensitivity?

- status: CLAIMED
- queue: A   model: claude-opus-5-5   branch: agent/A5A-grid (stacked on agent/A5-convergence, draft PR #98)
- started: 2026-12-18   updated: 2026-12-18
- scope: A5a item 5 only (items 1–4, the sub-step error, are another agent's). No default,
  no production behaviour and not the vertical grid are changed. January 2024 EUROPE store only.
- plan:
  1. Write down how the closure computes its fields and predict its grid dependence (below),
     then check offline on A5's saved met windows (no particle run):
     `scripts/validation/grid_sensitivity/ft_offline.py`.
  2. Private test-only hook in `HannaScheme._free_trop_fields` (class attribute
     `_ft_fields_override`, default `None`; no configuration key), used by the study's run
     script for two variants: (a) the closure's stack computed on the 40-level grid and
     interpolated linearly in height to the run's grid; (b) a constant free-troposphere
     diffusivity (K = 0.1 m² s⁻¹, the closure's floor; T_Lw = 100 s, the closure's fallback;
     σ_w = σ_uv = 0.0316 m s⁻¹). Bit-identity test and CPU smoke golden comparison for the
     default path.
  3. Reproduce A5's 40-level record (`realmet_L40_dt060_n032_p20000x16_h48_cuda_s42`) with this
     build, then rerun the grid comparison (40, 80, 160, 240 levels; A5's seeds, counts and
     scripts; one run holds all three receptors) for each variant. Variant (a) at 40 levels is
     the default path by construction (reference grid = run grid), so its 40-level point is the
     reproduction run.
  4. If the closure does not explain it: one switch at a time (only as time allows).
  5. FLEXPART-style grid (model-level heights at one reference column): only as time allows.
  - GPU runs: A5 measured ~1,100 s wall per 48 h grid run (16 × 20,000 particles × 3
    receptors) and peak host RSS 6.1 / 11.6 / 21.1 / 29.5 GiB at 40 / 80 / 160 / 240 levels,
    device 1.8–5.3 GiB. Estimate per run: 20 min, same memory (variant (a) adds one 40-level
    window on the host, < 1 GiB). Stop at 40 min or twice the memory. 1 + 3 + 4 = 8 runs,
    ~2.5 GPU-hours, one run per GPU hold (≤ 25 min).
- done:
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none so far
- incidents: none so far
- question:
- handled:
  - in-session: 2026-12-18 the operator (via the coordinating session) assigned A5a item 5
    only, to run unattended overnight, stacked on PR #98; report due 00:30 UTC 19 Dec.

## Step 1: how the closure builds its fields, and the prediction (written before any run)

Written 2026-12-18 ~20:15 UTC from `src/lpdm/turbulence/hanna.py` (`_free_trop_fields`,
`free_trop_diffusivity`, `free_trop_sigma_TL`, `_vertical_gradient`, `_column_turbulence`,
`_vertical_coefficients`) and `src/lpdm/vertical_grid.py` / `met_reader.py`
(`compute_agl_regrid_weights`, `apply_agl_regrid`, `_resample_hour_to_agl`). Before writing it I
had seen only a 3-window test of the offline script at 40 levels (mean K in every band above
2 km within 3% of the 0.1 m² s⁻¹ floor).

**The meteorology on the grid.** ERA5 model levels (137 in the store; ~75 below 15 km) are
interpolated per column, linearly in height above ground, onto the run's AGL grid (sub-surface
levels excluded, constant extrapolation below the lowest and above the top model level). On a
grid finer than ERA5 the gridded profile is therefore ERA5's own piecewise-linear profile,
sampled; refinement adds no information, only more samples of the same line segments.

**The closure** (per window, at the window midpoint, on the grid, cached per window):

- θ = T (p₀/p)^κ with each column's own pressure on the grid (decision 0025);
- ∂θ/∂z, ∂u/∂z, ∂v/∂z by `_vertical_gradient`: centred differences over levels k−1 and k+1
  (a span of two grid spacings) using the grid heights; one-sided at the bottom and top levels;
- N² = (g/θ) ∂θ/∂z; S² = (∂u/∂z)² + (∂v/∂z)²; Ri = N² / max(S², 10⁻⁸ s⁻²);
- l = κz / (1 + κz/λ), λ = 100 m (so l ≈ 100 m above a few hundred metres);
- f(Ri) = (1 − Ri/0.25)² for 0 ≤ Ri < 0.25, √(1 − 16 Ri) for Ri < 0, 0 for Ri ≥ 0.25;
- K = l² √max(S², 10⁻⁸) f(Ri), clamped to [0.1, 50] m² s⁻¹;
- T_Lw = 0.5/N clamped to [1, 1000] s where N² > 10⁻⁶ s⁻², else 100 s; σ_w = √(K/T_Lw)
  (≥ 10⁻³); σ_uv = σ_w; T_Luv = T_Lw.

A particle above the boundary-layer height (ERA5 `blh` at its column, not a grid quantity)
takes σ_w and T_Lw trilinearly interpolated from this stack, separately, so the K it sees
between levels is (lerp σ_w)² · lerp T_Lw, and the drift is a ±1 m finite difference of σ_w² on
the free-troposphere side. The density drift's ∂ρ/∂z uses the same centred stencil.

**Prediction (argued).** With l ≈ 100 m, l²S is ~10–50 m² s⁻¹ for any realistic shear, so K
sits at the 0.1 floor wherever Ri ≥ 0.25 and jumps to O(1–50) in thin layers where Ri < 0.25:
the field is close to two-valued, and what matters is the volume fraction of sub-critical
layers. A coarser grid takes the gradients over a wider span, which smooths the shear maxima
(and inversion N² maxima) that set Ri < 0.25, so a coarse grid should have *fewer* sub-critical
points and less mean K. On a grid finer than ERA5, the centred difference returns the native
segment's gradient everywhere except within one grid spacing of an ERA5 level, so the fields
should *converge*, with differences between successive grids shrinking roughly as the grid
spacing (∝ 1/N) — not growing. ERA5's spacing below 5 km is reached at ~80 levels, but above
5 km (278 m at 5 km, coarser above) the 80-level grid is still coarser than ERA5, so some change
is expected up to ~160 levels aloft. Hence the prediction: the closure's fields change from 40
to 80 to 160 levels, mostly above 5 km and in a small volume fraction, and change little from
160 to 240. If that holds, the closure could explain part of the 40 → 160 difference but not
steps that *grow* from 120 → 160 → 240; the particle runs (variants (a) and (b)) are the test.
