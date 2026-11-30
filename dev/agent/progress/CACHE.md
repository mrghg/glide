# CACHE — FIX: Hanna window caches keyed by time only

- status: CLAIMED
- queue: ad hoc (coordinator task, approved by Matt 2026-11-29)   model: claude-opus-5-5   branch: agent/FIX-hanna-cache
- started: 2026-11-29   updated: 2026-11-30
- plan: reproduce stale per-window caches in `HannaScheme` (`_raw_met_cache`, `_window_field_cache`) and `ParticleDryAirDensity` when one instance sees two met sources with the same window times; key them by the met window's identity as well as its start time; regression test in tests/; full CPU suite; short compiled GPU smoke (compiles=2, no WON'T CONVERT).
- done:
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none
- incidents:
- question:
- handled:
  - in-session: 2026-11-30 resumed after the first session died ~2 min in with nothing committed
