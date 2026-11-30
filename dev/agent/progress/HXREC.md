# HXREC — reciprocity for an elevated receptor downwind of a horizontal change in h

- status: IN PROGRESS
- queue: A (ad-hoc, from the Codex reciprocity/sub-step recommendation of 30 Nov 2026, "High
  priority before freeze")   model: claude-opus-5-5   branch: agent/A6-hx (from agent/A6-pulse, PR #89)
- started: 2026-11-30   updated: 2026-11-30
- plan: tests/test_reciprocity_hx.py (steady met with h(x) 400 → 1,000 m along a 5 m/s westerly,
  receptor 650–750 m, upwind and downwind surface patches; backward through `lpdm.main._run`
  writing footprints.zarr; steady forward tracer through the production step); 64/32/16 study on
  the GPU (scripts/validation/reciprocity/run_hx.py); planted shifted-column fault and paired
  splitting measurement on the CPU (hx_paired.py); outputs/agents/HXREC/.
- done:
  - harness and study script (commit 96d976f); smoke at 16 and 64 sub-steps.
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none
- incidents:
- question:
- handled:
