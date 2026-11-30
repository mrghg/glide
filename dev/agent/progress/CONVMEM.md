# CONVMEM — convection memory at scale (chunk the transition matrices if needed)

- status: CLAIMED
- queue: A (ad-hoc, approved by Matt 2026-11-29)   model: claude-opus-5-5   branch: agent/CONV-memory
- started: 2026-11-30   updated: 2026-11-30
- plan: measure peak device memory, convection time per event and the occupied firing
  columns per event on configs/ab_multisite_perf.yaml (40 levels) and an 80-level
  variant, with scripts/agent/convmem_probe.py; estimate the worst case analytically;
  chunk `transition_matrices` over columns only if memory > 20% of the device or
  convection > 10% of wall; benchmark against the A1 baseline (0.125 fp/s).
  GPU runs ~20 min each, ~55 GB host, < 5 GiB device expected.
- done:
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none
- incidents:
- handled:
  - in-session: 2026-11-30 the first session died ~2 min in with nothing committed; resumed on a new node
