# PULSE — application-level reciprocity: written footprint × emission pulse

- status: CLAIMED
- queue: A (ad-hoc, from the Codex reciprocity/sub-step recommendation of 30 Nov 2026)   model: claude-opus-5-5   branch: agent/A6-pulse
- started: 2026-11-30   updated: 2026-11-30
- plan: tests/test_reciprocity_pulse.py (harness + tests), scripts/validation/reciprocity/run_pulse.py
  (16/32/64 study); backward through `lpdm.main._run` with a synthetic `MetReader` writing
  footprints.zarr; prediction from the store with the documented units; forward tracer through the
  production step in forward mode; outputs under outputs/agents/PULSE/; GPU (lock) for the
  ensemble, CPU for the tests.
- done: (in progress)
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none
- incidents: none so far
- question:
- handled:
