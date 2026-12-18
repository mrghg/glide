# FX-A6 — the slow moving-h surface case after RERUN: production start, updated xfail

- status: PR OPEN #95
- queue: A (coordinator follow-up, 1 Dec 2026)   model: claude-opus-5-5; claude-fable-5-2 (18 Dec, entrained marker removed)   branch: agent/A6-xfail-32
- started: 2026-12-01   updated: 2026-12-18
- plan: the slow test marks the moving-h surface receptor at the default 32 sub-steps as an
  expected failure, with a reason written when 4 of 9 runs failed at 32 (PR #88). RERUN found
  0 of 9 at 32, but with `run_moving_h.py --production-start`, while the slow test used the
  harness's Eulerian start (external review). Run the slow case as pytest runs it, then pick the
  cleanest correct test without making it flaky; keep the regression bound; docs. CPU only,
  8 threads in all (4 + 2 + 2). Outputs: `outputs/agents/fx_A6/` (main checkout).
- done:
  - `tests/test_reciprocity_moving_h.py`: the slow production cases (surface and entrained) now
    start the backward runs as production does (`production_start=True`, decision 0037),
    the start RERUN measured. The planted faults keep the Eulerian start (without the carry
    the production start's unit-variance velocities would never be scaled to σ, a larger fault
    than the one planted). The surface receptor keeps its regression bound (≥ 0.8 agree, sum
    0.99–1.05) and its non-strict imperative xfail, with the reason and the comment updated to
    the RERUN evidence.
  - Docs: VALIDATION.md (the slow-test row; the RERUN A6 note); decision 0027 (the A6 bullet);
    STATUS.md (expected failure "at 16" -> at the default 32).
- verified (measured; CPU, worktree src asserted, `outputs/agents/fx_A6/`):
  - The slow surface case as pytest ran it (origin/main 50c97d7, GLIDE_SLOW_TESTS=1, Eulerian
    start, seed 0, 32 sub-steps; `pytest_surface_default.log`): verdict fail on cells, 0.886 agree
    (35 cells, 2.4% excluded), sum 1.007 (95% range ±2%, ok); bound passed -> XFAIL.
  - Same start, seeds 1-2 (`run_moving_h.py`, `maps_default/`): pass 0.970 / 1.012 and pass
    0.943 / 0.999.
  - After the change (`pytest_prod.log`): surface pass 0.943 / 1.007, entrained pass 0.912 / 1.002,
    identical to RERUN's n32 seed-0 maps; 2 passed in 831 s at 4 threads.
  - Default suite: `test_reciprocity_moving_h.py test_reciprocity.py` 17 passed, 12 skipped.
    ruff clean. The planted-fault slow tests were not rerun (their code path is unchanged).
  - Decision (argued): production start, because the test should exercise production's start
    and then matches the RERUN study; xfail kept, because at 32 one seed passes or fails near the
    0.9 line by chance (Eulerian 2/3, production 3/3 pass, same law) with a +0.7% ± 0.4% excess,
    so removing it would give a test that a harmless change to the random streams could fail.
- review (independent review of #95, 1 Dec):
  - Entrained receptor: it passed seed 0 at 32 by one cell (31 of 34) with no guard, so a change
    to the random streams had a 10-14% chance of failing it for a correct model. It now has the
    surface case's treatment: a regression bound (≥ 0.8 agree, sum 0.95-1.05; measured over every
    entrained run at 16-64: agree 0.882-1.000, sums 0.967-1.013) and a non-strict imperative xfail.
    The bound still fails both planted faults (no carry 0.38-0.40 agree; met reversed 0.12, sums
    0.87-0.89). A 2-of-3-seed rule was rejected: 3x the slow test's cost (~40 min at 4 threads)
    for both cases.
  - Planted-fault wording: the production start without the carry is scaled only by Langevin
    relaxation over T_L (not "never scaled"); keeping the Eulerian start is the conservative choice.
  - Stale "16": module docstring Results now lead with RERUN at 32; STATUS.md and VALIDATION.md
    "shipped 16" sentences say 32 (and that the other outstanding items were measured at 16).
  - Verified after the review fixes (measured): slow production cases 2 passed (`pytest_review.log`,
    824 s at 4 threads, same values as before); default suite of the file 4 passed, 4 skipped; ruff
    clean.
- final (18 Dec 2026, Matt's decision after the merge review): the entrained receptor's xfail and
  bound are removed again. It has no measured error, so marking it only absorbed chance and would
  have reported a fall from 0.91 to 0.80-0.90 agreement as an expected failure. It is held to the
  plan's criteria; it passes seed 0 by one cell, so a failure may be chance (10-14% per seeded case)
  and a person must look. The surface marker and bound are unchanged (`SURFACE_REGRESSION_BOUND`).
  Verified (measured, 18 Dec, CPU 8 threads, c13f822, before this removal; the removal changes no
  run): slow tier 4 passed in 27.5 min, surface 0.943 / 1.007, entrained 0.912 / 1.002, no carry
  0.424 agree, met reversed 0.094 agree and sum 0.865.
- handoff: release reporting must list the surface receptor's xfail explicitly; an entrained
  failure is a failure to investigate.
- proposed follow-ups: (before release sign-off) a multi-seed slow test (e.g. pass if ≥ 2 of 3 seeds pass) would give a
  false-fail rate of a few % for a correct model instead of 10–14% per seed, at 3x the cost.
- reference issues: none
- handled:
  - in-session: 2026-12-18 Matt: drop the entrained marker, mark ready, merge.
- incidents: own: the first version of this PR left the entrained case one cell from a hard
  failure with no guard; caught by the independent review, fixed in the same PR.
  The slow test and the RERUN study used different backward starts (same law, different
  draws), so the RERUN 0/9 did not describe the test; caught by the external review of PR #93.
