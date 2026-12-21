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
