# CONVFIX — convection placement and bottom-layer mass, behind an option (default off)

- status: DONE, draft PR #107 (not for merge; the option's default is the human's decision)
- queue: run of 19 Dec 2026   model: claude-opus-5-5   branch: agent/CONVFIX (from origin/main 0d98143)
- started: 2026-12-19 12:21 UTC   **final report due 2026-12-19 21:21 UTC** (9 h); draft PR due by 14:21 UTC
- limits: 20 CPU threads, 35 GB host memory, 3.5 GPU-hours (GPU only under the shared lock, holds < 25 min)
- rules: `outputs/agents/RULES-2026-12-19.md` (main checkout)

## Design (decided before any run; justification in the decision record)

- One option, `convection.emanuel.mass_consistent_layers` (bool, default `false`).
- With it on, the convective layers are the host cells the scheme already uses (the
  cells between height midpoints around each level; level 0's cell is [0, z1/2], the top
  level's [z(top-1/2), z_top]):
  - **layer masses** are the air masses of those cells: interface pressures at the height
    midpoints by ln-p interpolation, √(p_i p_{i+1});
  - **the pressure below ERA5's lowest model level** is rebuilt hydrostatically from the
    surface pressure `sp` (with the lowest level's T_v, exactly the reader's own first
    segment in `model_level_pressure_pa`), inside convection only;
  - **movers** are placed uniformly in air mass within the destination cell (dest 0 in
    [0, z1/2], the top level in its upper half cell), mapped to height by ln-p interpolation.
- The cloud diagnosis (parcel lift, LCL/LNB, trigger, DTMIN and M_b) keeps the production
  pressure: production's level-0 parcel is the lowest model level's air (T, q, p all from
  it), as FLEXPART's parcel is (FLEXPART's `pconv(1)` is the first model level; `psconv`
  enters only as the bottom of the first layer, `phconv(1)`). Feeding `sp` to the parcel
  would pair 10 m temperature with surface pressure. So the brief's third arm ("option on
  with the cloud diagnosis unchanged") is the option itself; what the diagnosis would do
  with the corrected pressure is measured offline instead.
- The general pressure field (Hanna's density and θ) is not changed. Its own error below
  10 m is measured offline and reported, not fixed.

## Expectations, written before running (and what would count against)

- E1 offline well-mixed test (synthetic and real 17 Jan columns, backward and forward):
  option on keeps every height bin (0–10, 10–40, 40–100, 100–300, 300 m–1 km, 1–2, 2–5,
  5–15 km) within 0.2% per event of the true air mass. Option off: 0–40 m about +2.5 to
  +3.4% per event on real columns, 0–10 m near 0 (the two errors cancel). **Against:** any
  bin off by more than 0.2% per event with the option on (my acceptance test; STOP rule).
- E2 particle runs, 40 levels, option on against production, paired: Mace Head 0–40 m
  −4.3% to −4.9% (near the placement-only −4.81%), Tacolneston by day about −3%, at night
  about −1.5%. Option on against placement-only (A5A-GRID `cellconv`, same seeds): 0–40 m
  within ±0.3%. **Against:** Mace Head outside −3.5% to −6%.
- E3 grid sensitivity with the option on, 40 vs 240: close to placement-only (MHD about
  −1.1% to −1.4%, TACd about −0.8% to −0.9%, TACn about −0.3% to −0.5%): the fix does not
  remove the grid sensitivity, because the cloud base, top and flux stay diagnosed on grid
  levels. Night-time Tacolneston is not expected to lose its sensitivity (it persists with
  convection off, +0.38% ± 0.08%). **Against E3:** a 40-vs-240 difference within ±0.2% at
  all three receptor-times would mean the mass error, not the cloud diagnosis, carried the
  reversed residual.
- Extra convective case, rule fixed at 12:40 UTC before looking at any candidate: among
  release days 19–30 January 2024, the day whose 13 UTC met window (production scheme,
  40 levels, t_alpha 0.5) has the largest mean cloud-base mass flux over all columns of
  the receptor box (lon −20..10, lat 45..62; non-firing columns count as 0); ties to the
  earliest. Same receptors and hours as the study (Mace Head 13 UTC, Tacolneston 13 and
  06 UTC), 16 members, 48 h; production and option on, 40 and 240 levels, paired.
- Interpretation recorded at 12:41 UTC, before results: "the 13 UTC met window" is the
  window from 12 to 13 UTC, sampled at t_alpha 0.5 (the window a 13 UTC release starts in).
  Chosen by `analysis.py pick-case`: **19 January 2024** (box-mean M_b 0.00671, firing
  share 0.80; next 22 January, 0.00637). Record `offline/pick_case.json`.

## Results (all measured unless labelled; records under `outputs/agents/CONVFIX/`)

- **E1, acceptance: PASS.** Exact operator, option on, every bin within 0.2% per event:
  real columns (50 × 9 windows, 40/80/160/240 levels, both directions) worst column and
  bin 0.054% per event, 0.092% after 5; mean ≤ 0.008%. Synthetic ≤ 0.02%. Option off:
  10–40 m +2.4% to +4.3% per event (mean), 0–10 m −2.5% to −2.9% forward
  (`offline/wellmixed_real.json`; suite `tests/test_convection_mass_layers.py`).
- **E2: as expected.** 40 levels, option on vs production, 0–40 m: MHD −4.79% ± 0.04%,
  TACd −3.09% ± 0.06%, TACn −1.61% ± 0.03%. vs placement-only: within 0.05%.
- **E3: as expected** (TACd 0.02 outside my range, within one SE). 40 vs 240 with the
  option: MHD −1.23% ± 0.07%, TACd −0.92% ± 0.04%, TACn −0.39% ± 0.11%. Not within
  ±0.2%, so the mass error did not carry the reversed residual.
- Extra case 19 Jan (production and option, 40 and 240): option vs production at 40
  levels MHD −6.09% ± 0.18%, TACd −2.33% ± 0.04%, TACn −1.75% ± 0.03%; 40 vs 240
  production +4.39% / +0.79% / +0.44%, option +0.70% / −0.53% / −0.36%.
- Diagnosis on rebuilt pressure (alternative not taken): box M_b −11% to −15%
  (`offline/diagnosis_on_rebuilt_pressure.json`).
- Hanna's general pressure field: ρ 0.119% low at z = 0, ∂lnρ/∂z misses −1.2e-4 m⁻¹ at
  z = 0 and half at 10 m (`offline/hanna_density_error.json`); argued ≤ 0.12% effect.
- Tables: `tables.md` (`analysis.py convfix-tables`). Docs: grid-sensitivity.md §6.

## Consolidation (step 4)

- `grid_sensitivity/` is now `run_grid.py` (runs, `sweep`, FT variants folded in) and
  `analysis.py` (all analyses). Old → new map in grid-sensitivity.md "Regenerating".
- Verified: `tables` md and json byte-identical to A5A-GRID's; `conv-columns` identical;
  `conv-offline`, `conv-wellmixed-true`, `conv-profile` identical on the windows rerun
  (every 24 h, 40 levels); `flexpart-grid` byte-identical; `ft-closure` identical to the
  old script at this code and within 1e-12 of the 18 Dec record; `fixture` reproduces
  `tests/data/convfix_columns_jan2024.npz` exactly.
- A5A-GRID.md cut to 74 lines; unique content moved to the page's appendix.

## Incidents

- 12:31 UTC, first GPU sweep: `data/era5-arco` missing in the worktree, run failed after
  8 s inside the lock (logged). Symlinked the data directory (gitignored); relaunched.
- 12:55 UTC, my mistake: launched the jan19 sweep with `CUDA_VISIBLE_DEVICES=""`, which
  the runs would inherit. Stopped it (my PIDs) while it was still waiting for the lock; no
  run started. The sweep now refuses to start with the GPU hidden.
- My new cell-mass test first expected 2e-3 everywhere; interior cells are off by up to
  1% because the reader regrids pressure linearly in height (not the option). Tight check
  kept below 50 m, 1.5e-2 elsewhere, reason in the docstring. A wrong expectation in a
  test written today, not a loosened existing test.

## Checks

- Full CPU suite, 13:01–13:46 UTC, src as at the final head (`--deselect tests/test_shipped_configs_preflight.py`, data
  visible): 1059 passed, 2 failed, 32 skipped. The 2 failures were
  `tests/test_convmem_scripts.py`: `scripts/agent/convmem_micro.py` builds a
  `ColumnConvection` by filling every unnamed field with zeros, so the new
  `layer_pressure_pa` field was a tensor and the option looked on. Fixed at ceeb6f2 (the
  field named None); that file then 5 passed.
- CPU smoke golden: **PASS, bit-identical** at ceeb6f2 and again at fded161 (0 cells
  differ; endpoints identical; 11:06 wall, 7.5 GiB). Logs
  `golden-compare/smoke_mhd_single_release-cpu-2026-12-19T{135038,142627}Z.log`.
- Fresh-context review (Opus subagent, read-only): no correctness bugs; it noted no
  placement test had columns with different pressures (added at fded161: fails if the
  column index is dropped, checked by mutation) and that the placement took the log of
  every column's pressure each event (now gathers first; same values).
- `resolved_config_sha256` with the new key (fixtures NOT edited): smoke
  (cpu and cuda manifests) `02d73850…` → `ca8042f8b195eea172b0526d08641088b0eecaff51b67eec75d33412d0600b06`
  (fresh run; without the key the fresh config hashes to the fixture's value);
  ab_multisite_perf/cuda `f82bc4bf…` → `ee2b97ee1ff385c755ad4c45509d7124baa83477c224fb3e885284dd8d5165ad`
  (derived from the YAML the way the run builds it; reproduces the old value without the key).
- `scripts/check_docs_math.py` (venv) on touched docs: 7 problems, all in
  docs/convection.md and all present on main (same 7); none added.
- CPU/CUDA parity test (`-k cuda`), 16:45:59–16:46:10 UTC under the lock: 1 passed.
- GPU: 9 holds, 5,487 s (1.52 h) of 3.5 h; every hold under 25 min (`logs/holds.log`).
  The lock was contended: the 19 January runs waited from 12:55 to 15:13 for their first hold.

## Not done

- A convection-off run for 19 January (its non-convective grid sensitivity is not separated).
- 80-level runs with the option; more seeds or cases.
- The general pressure fix in the reader (measured, argued small, left for a decision).
- A grid-independent cloud diagnosis (option 4 of the page): the remaining step.

## Review response (review of fadc703, `outputs/agents/CONVFIX/review/REVIEW.md`), from 17:36 UTC

- E4, written 17:37 UTC before launching, convection off on 19 Jan, 40 vs 240, 0–40 m:
  MHD within ±0.3% (on 17 Jan convection carried all of MHD's sensitivity); TACd +0.1% to
  +0.4%, TACn +0.2% to +0.5% (17 Jan: +0.24%, +0.38%). **Against** the attribution of the
  option-on residual to convection: MHD convection-off beyond ±0.5%, i.e. comparable to the
  option-on +0.70%. The same 16 releases and seed as the other 19 Jan arms.
- S1 tolerance rule, written 17:39 UTC before measuring anything: the new tests are exact
  (no Monte-Carlo noise, so "noise" is zero; the only spread is over the parametrisation).
  Each new tolerance = 2 × the largest error the design achieves over that test's
  parametrisation, rounded up to one significant figure. Measured on the design first,
  then fixed in the test, then run against the reviewer's mutants (none tuned after).
