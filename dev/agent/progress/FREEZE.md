# FREEZE — last physics PR before the v0-physics freeze

- status: IN PROGRESS
- queue: A (coordinator's FREEZE task, approved by Matt 30 Nov 2026)   model: claude-opus-5-5   branch: agent/FREEZE (from agent/FIXREGEN, PR #87 at d414218)
- started: 2026-11-30   updated: 2026-11-30
- plan: (2) merge the trapezoid half-deposits into one deposit per node, verified equal to the unmerged rule on CPU before anything else changes; (1) release timing, decision 0036; (3) default `n_substeps` 32, decision 0027 revised; (4) regenerate the fixtures and the benchmark once at 32 with `regenerate_golden.sh --overwrite`, CPU/GPU parity. Outputs under `outputs/agents/FREEZE/` of the main checkout.
- done:
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none
- incidents:
- question:
- handled:
  - in-session: 2026-11-30 coordinator: FREEZE task (Matt approved the three changes and one GPU hold of up to 35 min for the 32-sub-step reference regeneration).
