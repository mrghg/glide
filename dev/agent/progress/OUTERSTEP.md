# OUTERSTEP — is the symmetric step converged at 60 s?

Study only: nothing under `src/` is edited; hooks live in `scripts/validation/combo/outerstep.py`
(inside the runner's process). Branch `agent/OUTERSTEP` from `origin/agent/NEARREC` (690adad);
draft PR against `agent/NEARREC`.

- Started 22 Dec 2026 06:56 UTC (`date -u`). **Final report due 12:56 UTC.** Draft PR due 08:26 UTC.
- Limits: 12 CPU threads, 30 GiB, 170 GPU-minutes (holds < 25 min, `gpu_hold.sh` only).
- Records: `outputs/agents/OUTERSTEP/` (main checkout); large files
  `/scratch/u6za/chxmr.u6za/OUTERSTEP/`.

## Committed before any run

Criterion, predictions, power and design: `docs/validation/outer-step-convergence.md` §1–3.
Two choices beyond the brief:
- Common random numbers across outer steps (the brief expects unpaired runs). Distribution
  unchanged; it is what makes 17 January decidable in the budget. Checked against
  production-stream records.
- The 10 m inlet is released with the 185 m one on 17 January (case `os17`).
