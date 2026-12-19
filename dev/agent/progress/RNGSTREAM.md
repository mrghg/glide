# RNGSTREAM — independent random streams for release draws (option, default off)

- status: IN PROGRESS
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
  minimum detectable difference at 80% power = 3.4 SE, stated per functional. Per cell (cells with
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
  replicated (F3 z = -2.66 then +3.01, opposite signs; pooled +0.22). But per cell the pooled 80 seeds
  show a real redistribution: 10 cells at |t| > 3.42 against a 99.9% bound of 5, confirmed by a
  sign-flip test (10 at p < 0.001, 34 at p < 0.01, expected 0.7 and 7.5), mean t^2 1.5-2.1 per time
  bin against 1.03; differences of 3-5% in well-visited cells, no net change in totals or centroids.
- **Arm C added at 13:14 UTC, after seeing the per-cell excess** (mechanism test): legacy draws with each
  release's times shuffled by a permutation from a separate generator (same times, same starting
  velocities, same default stream, coupling broken), seeds 5001-5040. Prediction if the coupling
  causes the per-cell differences: legacy - C shows the excess (mean t^2 well above 1.03, sign-flip
  count above the bound) and C - independent does not. Anything else means the cell differences
  have another cause, which would count against "equivalent apart from the coupling".
