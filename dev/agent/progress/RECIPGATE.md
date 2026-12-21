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
