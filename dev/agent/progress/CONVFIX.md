# CONVFIX — convection placement and bottom-layer mass, behind an option (default off)

- status: DONE, draft PR #107 (not for merge; the option's default is the human's decision)
- queue: run of 19 Dec 2026   model: claude-opus-5-5   branch: agent/CONVFIX (from origin/main 0d98143)
- started: 2026-12-19 12:21 UTC   **final report due 2026-12-19 21:21 UTC** (9 h); draft PR due by 14:21 UTC
- limits: 20 CPU threads, 35 GB host memory, 3.5 GPU-hours (GPU only under the shared lock, holds < 25 min)
- rules: `outputs/agents/RULES-2026-12-19.md` (main checkout)

## Design (decided before any run; full text in decision record 0041 and convection.md §6)

- One option, `convection.emanuel.mass_consistent_layers` (default `false`): layers = host
  cells (height midpoints), masses = the cells' air masses with pressure below the lowest
  model level rebuilt from `sp`, movers uniform in air mass in their cell; cloud diagnosis
  on production pressure (as FLEXPART's parcel from `pconv(1)`); Hanna's pressure unchanged.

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
- Extra convective case, rule fixed at 12:40 UTC before looking at any candidate (self-reported;
  recorded with the scan at 12:41 as the code's docstring, committed 12:49; review M5): among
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

- **E1, acceptance (option on): PASS**; worst 0.054%/event, 0.092% after 5, against a
  reference that above 20 m is the option's own model (review S2). **E1, option off:
  missed** (0–10 m forward −2.5% to −2.9%, not near 0). `offline/wellmixed_real.json`.
- **E2: as expected.** 40 levels, option on vs production, 0–40 m: MHD −4.79% ± 0.04%,
  TACd −3.09% ± 0.06%, TACn −1.61% ± 0.03%. vs placement-only: within 0.05%.
- **E3: as expected** (TACd 0.02 outside my range, within one SE). 40 vs 240 with the
  option: MHD −1.23% ± 0.07%, TACd −0.92% ± 0.04%, TACn −0.39% ± 0.11%. Not within
  ±0.2%, so the mass error did not carry the reversed residual (cause: argued, review S3).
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
- Verified: `tables`, `conv-columns`, `flexpart-grid`, `fixture` byte-identical; other
  legacy commands identical on the windows rerun; `ft-closure` within 1e-12 of its record.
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
- S1 tests (fcb7486): long-run well-mixed (8 cases, tol 2e-3, design 5.5e-4), exact cell
  masses on an isothermal column (tol 4e-13), entrainment ∝ cell masses captured inside
  `transition_matrices` (tol 9e-16), same destination and within-cell draw on vs off (tol
  2e-12). Reviewer's 6 mutants, now (`logs/mutants_after_review.txt`): arith_mean → the 2
  isothermal tests (+ the old [40]); uniform_height → same-draw test (+ old [39]);
  no_entrain_mass → 4 entrainment tests (was 0); old_masses → entrainment ×4 + stationary;
  dry_tv → rebuild [23]; no_rebuild → 27. The long-run test catches only no_rebuild at its
  rule-set tolerance (2× of 5.5e-4 rounds up to 2e-3; the mutants' long-run errors are
  0.14–0.2% by the reviewer's truth). The tiny tolerances (≤ 2e-12) are rounding-level and
  may need re-measuring on other CPUs. Tolerance of the old cell-mass test unchanged.
- S2: I corrected the label (not a new fixture): "true air mass" now only for the synthetic
  hydrostatic truth; real-column evidence against the true air mass cited as the reviewer's.
- S3: cause of the remainder now "argued" in physics.md, page §6, 0041; ± described as
  within-day spreads; E3's wording above is the pre-stated text, kept as written.
- S4: restored in A5A-GRID.md (scope, incident scope, "off by default, proposed", golden
  command/coverage, not-done items, FLEXPART caveat, follow-up, labels, SE, date) and the
  prediction's qualifier in the page appendix. I agree with every S4 item.
- S5: reviewer's full suite at fadc703 (theirs, measured): 1062 passed, 32 skipped, 0
  failed. Mine at fcb7486 (later commits docs/analysis only): 1077 passed, 32 skipped, 16
  deselected, 0 failed (44:26; `logs/full_suite_final.log`).
- M1: `runtime.convection` did not need to change with the option off; I always write the
  key so a run states its setting (the brief asked for it in run metadata). Docs say
  "physics outputs bit-identical; run metadata gains a key". M2, M9 in page §6. M6: E1's
  option-off part was missed: 0–10 m forward −2.5% to −2.9% (reviewer: −2.4% to −4.2%), not
  near 0. M7 in 0041. M8 in page §6. I agree with all minor items.
- E4 result (noconv 19 Jan, 40 vs 240, 0–40 m): MHD +0.18% ± 0.17%, TACd +0.18% ± 0.18%
  (both as expected), TACn −0.01% ± 0.03% (missed: expected +0.2% to +0.5%). "Against"
  not met (MHD within ±0.5%). GPU holds 17:52:50–18:05:22 and 18:19:11–18:31:40 (1,501 s;
  task total 6,988 s = 1.94 h). Data link now per store (Jan 2024, Dec 2023 EUROPE only).
