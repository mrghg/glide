# RECIPGATE — progress

- Task: a proposed reciprocity gate (true mirror, multi-seed rule, a fault it
  can detect); new tests and a document; draft PR against `agent/SPLITORDER`.
- Started 16:35:55 UTC, 21 Dec 2026. **Final report due 00:35 UTC, 22 Dec.**
  Draft PR due by 18:35 UTC.
- Branch `agent/RECIPGATE` from `origin/agent/SPLITORDER` (3afd5d6), merged
  `origin/main` 369e676 (merge e12d543; no conflicts).
- Limits: 24 CPU threads, 30 GiB, no GPU (`CUDA_VISIBLE_DEVICES=""`), no SLURM.
- Specification: `docs/validation/reciprocity-gate.md` Part A, committed before
  any run (commit recorded below).

## Expectations (before running)

See the page's §A8. Against the proposal: null rejection rate above about twice
nominal; the correct model failing more often than designed; a gross fault
missed.

## Log
- 16:42 spec committed (7eee09b) before any run; harness b2cd14b; runs from a
  frozen copy of b2cd14b under /scratch/u6za/chxmr.u6za/RECIPGATE/code_b2cd14b.
- Draft PR #118 opened 16:53.
- Reproduction (measured): seed 0, half kick, same order: backward and forward
  maps equal the A6TABLE record (`halfkick_d64c1aa/convective_surface_n32.npz`)
  bit for bit; seed 1, true mirror: equal SPLITORDER's
  `recip/convective_surface_s1_half_bAV_fTF.npz` bit for bit; run_cases
  `--forward-split turbulence_first` (new flag) gives that record's verdict
  (0.8951, sum 0.99625) and its forward map to 3e-11 (3 threads against 4).
- Stencil (measured): `tests/test_hanna.py::test_drift_stencil_stays_on_the_particles_side_of_h`
  fails (3 of 3) when a scratch copy of `src/` lets the stencil straddle h
  (`mutation_stencil{,2}.diff/.log` in the records).
- `run_cases.py --table` before/after the new flag: identical (`table_before_after.diff`, empty).
- Incident (mine): `run_gate.py` named its done-markers with `Path.with_suffix`,
  which cuts `drift0.01` to `drift0` (markers collided; tasks with a dot could be
  skipped). Outputs (npz) were named right. Fixed 17:15 (skip on the npz);
  the leftovers rerun in the second task list.
- 17:35 phase-2 task list (`tasks_p2.txt` = phase 1 + straddling at the full
  kick, seeds 8–15 for the graded faults and configurations, 4 h stable runs,
  stable_above_h at 64 sub-steps and 30 s × 16); started by `launch_p2.sh`
  (PID-chained after the phase-1 workers).
- Interim (measured, seeds 0–3): the correct model passes the proposed gate in
  all five cases at k = 1, 2, 4. stable_above_h has $T^2$ 28.9 on 13 blocks at
  k = 4 (p = 0.007, not below 0.001) in every pairing: backward exceeds forward
  by 22–27% in rows 3–6 at k ≥ 6 (z 2.6, 3.8). To be resolved at 24 seeds.
- Candidate (d) (symmetric coverage) added to the analysis: it returns
  "insufficient" for the straddling stencil at every seed (forward sensitivity
  lost to the backward rule 13–14%), and passes the correct model.
- 18:46 phase 1 done (480 tasks); 19:40 phase 2 done; phase 3 (64 sub-steps,
  stable, seeds 8–23) relaunched with 3 workers (launch_p3.sh, PID 28053; the
  first launcher, PID 7483, stopped by PID) to leave threads for the suites.
- 19:47 full analysis (`analysis_p2.json`, `analysis_p2_tables.md`, bootstrap
  200 × 4 seeds × 5 cases). Results written into the page (B0–B6) and 0046.
- 19:41 full CPU suites started at HEAD (3cd6444) and at the base e12d543 (a
  detached worktree under /scratch/u6za/chxmr.u6za/RECIPGATE/base_wt), 4
  threads each, junit XML in `outputs/agents/RECIPGATE/tests/`.
- 19:50 slow tests of the new file (GLIDE_SLOW_TESTS=1, 4 threads) started.
- Finding (measured): the bootstrap of the mixed design puts the block test's
  0.1% tail at 0.25% (10/4,000); not tuned, recorded as a decision for the
  human.
- Finding (measured): the stable_above_h excess seen at 4 seeds (T² 28.9/13)
  regressed with more seeds (23.9/14 at 24, p = 0.047): chance.
- 20:15 phase 3 done; 20:19 final analysis (`analysis_final.json`,
  `analysis_final_tables.md`); B6 rewritten: 64 sub-steps at 24 seeds
  +0.5 ± 1.3%, 4 h runs +0.1 ± 0.4% (8 seeds). The 8-seed paired 64 − 32
  difference (+4.1 ± 1.5%, 2.7 SE) regressed to +1.7 ± 1.7% at 24 seeds.
- 20:31 base suite (e12d543): 1188 passed, 32 skipped, 0 failed (46.6 min).
  20:37 HEAD suite: 1205 passed, 41 skipped, 0 failed (53.0 min); per-test
  comparison of the junit XML: 26 new tests (all in the new file), 0 removed,
  0 pre-existing tests with a different outcome (`tests/suite_comparison.txt`).
- 20:38 slow tests of the new file: 9 passed, 47.5 min at 4 threads (node
  loaded by the two suites). Rerun at 8 threads for the budget.

## Incidents
- Mine: the done-marker naming bug in `run_gate.py` (above). No result was
  lost; valve 0.05 tasks skipped in phase 1 ran in phase 2.
- Mine: the first phase-3 launcher was set for six workers, which with the
  two suites would have gone over 24 threads; stopped by PID before it started
  any worker, and relaunched with three.
- Mine: the thread limit was exceeded briefly: the quick straddling test (4
  threads, about 2 min, 17:24) and single-threaded analyses (17:31–18:50)
  ran beside the six 4-thread workers (24 threads).
- Mine: early in the analysis I printed a "derived power" for the correct
  model from four seeds that suggested stable_above_h would fail at k = 8; it
  was the plug-in estimator on a chance excess, which regressed at 24 seeds.
- Shell `sleep` returned at once in this environment; waits used Python.

## Regenerate
- Runs: `run_gate.py worker ROOT outputs/agents/RECIPGATE/tasks_p3.txt
  --index 0 --of 1 --threads 4 --expect-src <code>/src` (any number of
  workers; claims are exclusive files), from a copy of the branch.
- Analysis: `analyse_gate.py ROOT OUT.json --null-records
  outputs/agents/A6TABLE/null --max-seed 23 --boot 200`, then
  `analyse_gate.py --tables OUT.json`.
- Slow tests: `GLIDE_SLOW_TESTS=1 pytest tests/test_reciprocity_gate_v2.py -k proposed_gate`.
- 21:24 slow tests at 8 threads: 9 passed, 45.4 min (A7 budget 45 min: at the
  edge). Recorded in B7.
