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
