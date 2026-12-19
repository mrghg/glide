# RNGSTREAM — independent random streams for release draws (option, default off)

- status: DRAFT PR #104 (not to be merged before the human decides on decision 0039)
- model: claude-opus-5-5   branch: agent/RNGSTREAM (from origin/main 0d98143)
- started: 2026-12-19 12:21 UTC   final report due: 2026-12-19 17:21 UTC (draft PR due 13:51 UTC)
- limits: 10 CPU threads, 20 GB, 30 GPU-minutes
- records: `outputs/agents/RNGSTREAM/` in the main checkout; large files `/scratch/u6za/chxmr.u6za/RNGSTREAM/`

## Expectations, written before running

- Audit: expect exactly one same-state pair in a seeded CPU run (release 0's generator and torch's
  default CPU generator, both MT19937 seeded with the run seed), coupling release 0's times to the
  Hanna start u' (and `samples` heights to v' when the batch holds one release). Also expect
  cross-run sharing between consecutive seeds: release i of a run with seed s uses the stream of
  release 0 (and of the default generator) of the run with seed s + i. CUDA: no identity expected.
- With the option on: the identity must fail (residual of order 1, as for independent draws) and the
  correlations must be consistent with zero; anything else counts against the change.
- Footprint (c): expect no bias detectable at the stated power (the coupling leaves each
  particle's marginal laws unchanged and the starting velocity is forgotten within T_L). A
  significant difference in the ensemble-mean footprint between the two streams would count
  against "equivalent apart from the coupling" and would mean the old coupling biased it.
- A7 SE at K = 10 (d): expect the pair correlation of per-particle contributions to be small
  (|rho| < 0.02), so a bias of the SE below 2%; a larger value would mean the K = 8 advice mattered.

## Pre-registered comparisons (written about 12:34 UTC, before any ensemble run)

- Synthetic paired ensemble (`scripts/ens_synth.py`): seeds 5001-5040 (M = 40), each run in both modes
  with the same seed (paired; seed 5000 was a timing trial and is excluded). n = 1024 per run.
  Run-level functionals: F0 lowest-layer total, F1 = sum x fp / sum fp, F2 = same for y, F3
  lowest layer, first time bin. Test: paired mean difference (independent - legacy) / SE (SE from the
  40 paired differences); "no difference" if |z| < 3 for all four (about alpha = 0.01 overall);
  minimum detectable difference at 80% power = 3.4 SE (wrong: 3.84 SE for |z| < 3; review S3), stated per functional. Per cell (cells with
  mean > 0): count of |paired t| > 3.56 (t_39, two-sided 0.001) against the binomial 99.9% bound.
- Pair correlation (A7 question): rho = corr(L_j, L_(j+8)) over the pairs (j, j + 8) of each block of
  16, per-particle functionals F0, F1-type (sum x fp), F3, pooled over the 40 runs (20,480 pairs,
  SE about 0.007). Derived: with K = 10 (pairs split), E[SE^2] / Var = (1 - rho/(K - 1)) / (1 + rho);
  with K = 2, 4, 8 the SE is unbiased. A K = 10 bias over 2% would need |rho| > 0.018.
  Legacy rho consistent with 0 (|z| < 3) means the K = 8 advice protects against nothing measurable
  in this case; independent rho must be consistent with 0 (anything else counts against the change).
- Result of the first block (measured, `ens_synth_analysis.txt`): all four run-level |z| < 3 (pass by the
  rule above), but F3 z = -2.66 and the independent-mode pair rho for f0 is +0.019 (z = 2.74). Both are
  single marginal entries among many, so before concluding anything: **replication added at 12:53 UTC,
  after seeing block 1**, same script and analysis, fresh seeds 5041-5080 (M = 40). Read as real only
  if the same entry has the same sign and |z| > 2 in the replicate block on its own; the pooled
  80-seed numbers are reported beside it.
- Smoke ensemble (written 12:53 UTC, before any smoke ensemble run; trial seed 6000 excluded):
  configs/smoke_mhd_single_release.yaml with 2,000 particles (timing permitting), seeds 6001-6030
  (M = 30), both modes paired by seed, CPU. Functionals: totals of the 0-40, 40-1000 and 1000-5000 m
  layers, 0-40 m lon/lat centroids, 0-40 m total within 2 degrees of Mace Head. Same paired test
  (|z| < 3 for every functional; MDD at 80% power = 3.4 SE; t_29 per-cell count at 0.001).
  Amended 12:54 UTC after a timing trial (seed 6000, stopped at step 600: about 0.2 s a step at
  8 threads, 5.3 GB): 60 one-day runs would take about 5 h, so the smoke ensemble runs **12 h back**
  (`SMOKE_LENGTH_S=43200`), everything else as above. No ensemble output had been seen.
- Replicate block and pooled result (measured, `ens_synth_analysis_replicate.txt`,
  `ens_synth_analysis_pooled80.txt`, `ens_synth_percell_signflip.txt`): run-level functionals not
  replicated (F3 z = -2.66 then +3.01, opposite signs, 4.0 SE apart, p 0.00025; review fresh seeds
  -0.82 +- 1.56). The pre-registered per-cell count passed in each block (1 and 3 cells, bound 4): by
  the pre-stated rule no per-cell bias was shown. Pooled (not pre-registered) 10 cells against 5;
  the sign-flip Q statistic, written after block 2 was seen, gives Q 1.37 / 1.46 / 1.78 (p <= 0.001).
  Size: about 2% rms per well-visited cell, at most about 1% of mass moved, none in the receptor
  cell (review S1; superseded wording "differences of 3-5%").
- **Arm C added at 13:14 UTC, after seeing the per-cell excess** (mechanism test): legacy draws with each
  release's times shuffled by a permutation from a separate generator (same times, same starting
  velocities, same default stream, coupling broken), seeds 5001-5040. Prediction if the coupling
  causes the per-cell differences: legacy - C shows the excess (mean t^2 well above 1.03, sign-flip
  count above the bound) and C - independent does not. Anything else means the cell differences
  have another cause, which would count against "equivalent apart from the coupling".
- Arm C result (measured, `ens_synth_arms_C.txt`): legacy - C Q = 1.62 (p = 0.0005, 6 cells at
  p < 0.001); C - independent Q = 0.98 (p = 0.79, none). As predicted: the per-cell differences come
  from the coupling, and `independent` matches legacy without it.
- Smoke result (measured, `ens_smoke_analysis.txt`, `ens_smoke_arms.txt`): all six |z| <= 1.01 (pass);
  MDD80 at 3.84 SE 1.5% (0-40 m), 0.97%, 1.46%, 2.0% (near field) (`ens_smoke_analysis_mdd384.txt`;
  superseded 1.3, 0.85, 1.3, 1.8 at 3.4 SE); per cell no excess resolved (Q = 1.31, p = 0.07).

## Findings (detail and numbers in decision 0039)

- Audit table and every dependence: decision 0039, "Context" and "Dependences found". Exact couplings on
  seeded CPU runs only, first batch only: release 0 times -> Hanna start u' (corr(U,|u'|) 0.33; sign
  of u' for the second particle of each pair -0.69 with its time); `samples` heights -> v' (or the next
  release's u'). Consecutive seeds share release streams (CPU and CUDA). torch CPU seeds use 32 bits.
  CUDA: no coupling (measured).
- Option on: couplings gone (measured, CPU and CUDA); footprints equivalent in totals and centroids
  (synthetic 80 seeds, smoke 30 seeds); the legacy coupling biases the synthetic footprint cell by
  cell, about 2% rms in well-visited cells and at most about 1% of mass (post-hoc Q; replicated by
  the review's pre-registered run on seeds 9001-9060; arm C points to the coupling). CPU first batch
  release 0 only; production GPU runs do not have it. A7: K = 10 SE moved by about 1% (at most 1.6%)
  under legacy, weakly attributable (control pair -0.009); the K = 8 advice can go once `independent` is on.
- Against my expectations (written first): I expected no detectable footprint bias; the per-cell
  bias was detected. The A7 expectation (|rho| < 0.02) held.

## Verified

- Golden, option off, CPU smoke at 4247dc7 (src clean): bit-identical (0 cells, endpoints identical);
  the harness prints the expected `resolved_config_sha256` NOTE (`golden-cpu-off-4247dc7.compare.txt`).
- Tests: `tests/test_rng_streams.py` 10 passed. Targeted (rng_streams, release_generator,
  sample_release, main_config, subset_noise, footprint_subsets, main_runtime, convergence grading and
  analysis): 284 passed, 1 skipped (CUDA), `pytest_targeted.log`. Full CPU suite at 4247dc7 (GPU hidden,
  8 threads, `--deselect tests/test_shipped_configs_preflight.py`, worktree `data/era5-arco` holding the
  two EUROPE stores only): 1048 passed, 31 skipped, 16 deselected, 1 failed, 46 min (`full_suite.log`).
  The failure, `test_convmem_scripts.py::test_micro_cpu_cases_are_measured_in_fresh_processes` (a
  fresh-process memory peak 196,608 B below the 2,764,800 B expected), passed twice on its own
  (`convmem_rerun.log`); no convection or convmem code is touched here, so I read it as load-dependent.
- ruff format and check clean; `scripts/check_docs_math.py` OK on every Markdown file touched except
  `docs/VALIDATION.md`, which has the same 50 problems as on main.
- GPU: 3 holds, 2.5 min in all (`gpu_holds.log`).
- After the review (src docstrings changed, e37901e): golden CPU smoke option off rerun
  (`golden-cpu-off-e37901e.compare.txt`): PASS, bit-identical; `tests/test_rng_streams.py` 11 passed.

## Not done

- Production-scale CPU measurement of the per-cell bias (review S5: legacy vs permuted, production
  release duration, 40-60 seeds, a few receptors and seasons, real met, Q and near-receptor table at
  modest n; scale by sqrt(n)): not done. The smoke ensemble does not resolve it per cell.
- Smoke ensemble on CUDA, and the pair correlation in real meteorology (needs per-particle footprints
  on the full grid).
- Per-release starting-velocity streams (would make the starting velocities batch-independent);
  recorded as a rejected alternative / follow-up in 0039.
- Float64 engine dtype: CPU `randn` in float64 uses 64-bit uniforms and does not show the identity
  (measured, `torch_level_cpu.log`), but still reuses the same words; production is float32.

## Incidents

- Timestamps in my pre-registration notes were first written a few minutes ahead of the clock
  (12:40, 12:56, 13:16 for 12:34, 12:54, 13:14); corrected from `date -u` before any result they
  could precede. No result was seen before the note it follows.
- My mistake: the first golden command passed `--output` (compare an existing run) instead of
  `--run-dir`; it failed at once on a missing file and was rerun.
- A timing trial of the smoke case (seed 6000) was stopped by PID at step 600; its run directory was
  deleted.
- One flaky test in the full suite under load (above); not investigated further.

## PR #104 review (16:14 UTC), checked against its records

- Agreed with every finding after checking: S1 sizes (`review/effect_size_*.txt`, `near_receptor_cells.txt`);
  S2 timing of Q (my scripts' times) and the fresh table; S3 (my rerun at 3.84 SE matches
  `equivalence_recompute.txt`, smoke 40-1000 m 0.97% against its 0.96%, rounding); S4 (old text at
  0d98143); S5; minors 1-9 (`torch_uniform_bits.txt`, `uniform_edges.txt`; the rho control is in my own
  `ens_synth_analysis_pooled80.txt`). Disagreements: none of substance. The spawn collision is
  documented, not made impossible: any other key layout changes the pinned values.
- The A5 tidy (bda5b26) is outside the option's scope and can be split into its own PR.

## Regenerate

From the worktree, GPU hidden, `PYTHONPATH=<worktree>/src`; scripts in
`outputs/agents/RNGSTREAM/scripts/` of the main checkout:

- `run_coupling.py <wt> cpu 4096 43 44 45 46 47 48 49 50`, then `summarise_coupling.py <logs>`
  (CUDA: same with `cuda`, under the GPU lock); `torch_level.py`.
- `ens_synth.py <wt> 1024 <dir> <seeds>` (both arms; `ENS_MODES=permuted` for arm C), then
  `analyse_synth.py <dir> 5001 5080` (3.84 SE since the review; `*_mdd384.txt`), `analyse_arms.py <dir> legacy independent 5001 5080`,
  `percell_signflip.py <dir> 5001 5080 synth`.
- `SMOKE_LENGTH_S=43200 ens_smoke.py <wt> 2000 <dir> <seeds>`, then `analyse_smoke.py <dir> 6001 6030`
  and `analyse_arms.py <dir> legacy independent 6001 6030 smoke` (needs the EUROPE stores only).
