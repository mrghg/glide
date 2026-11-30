# PULSE — application-level reciprocity: written footprint × emission pulse

- status: PR OPEN (see PR on branch agent/A6-pulse)
- queue: A (ad-hoc, from the Codex reciprocity/sub-step recommendation of 30 Nov 2026)   model: claude-opus-5-5   branch: agent/A6-pulse
- started: 2026-11-30   updated: 2026-11-30
- plan: tests/test_reciprocity_pulse.py (harness + tests), scripts/validation/reciprocity/run_pulse.py
  (16/32/64 study); backward through `lpdm.main._run` with a synthetic `MetReader` writing
  footprints.zarr; prediction from the store with the documented units; forward tracer through the
  production step in forward mode; outputs under outputs/agents/PULSE/.
- done:
  - tests/test_reciprocity_pulse.py: `WindowReader` (synthetic met into `_run`), `pulse_config`
    (RunConfig: Hanna + meander, no convection, dry_air, trapezoid, `kind: samples` members),
    `predict_from_store` (documented units only), `forward_run` (forward tracer, receptor counted
    with 1/ρ_d at the production sample times), three tests (by-hand store arithmetic and quick
    end-to-end in the default suite; slow release check at 16 sub-steps).
  - scripts/validation/reciprocity/run_pulse.py (study runner + pooled `--table`),
    pulse_planted_faults.py (faults patched into `_deposit_step`), pulse_coverage.py.
  - Study: 16/32/64/128 sub-steps, 7–10 M backward and forward particles per count, CPU and GPU
    (outputs/agents/PULSE/tables.md). Predicted enhancement vs 64: 16 −2.15% ± 0.14%, 32
    −0.72% ± 0.12%, 128 +0.26% ± 0.14%. (B − F)/F: +0.53, +0.37, +0.16, +0.08% (± 0.11–0.14).
  - Planted faults: reading one age bin old −17.6%, density applied twice −17.9%; writer age bin
    one old −4.7%, writer without 1/ρ_d +22.3%; all fail the slow criterion.
- verified: the three PULSE tests pass with GLIDE_SLOW_TESTS=1 (CPU, 8 threads: 165 s, 41 s, 2 s);
  ruff clean. Independent fresh-context review of the harness (subagent): no correctness bug in
  units, normalisation or time conventions; its fixes applied (t quantile, equal emission cohorts,
  source-layer depth, table filter). No src/ change, so no golden/parity/capture runs. Full
  default suite not rerun (only new test and script files).
- docs: docs/VALIDATION.md §3 (new section, results, tests) and §6 (summary, release checklist
  item 5); docs/physics.md §4 (paragraph).
- handoff: Matt's 1% tolerance against 64: 16 fails (resolved), 32 meets it against 64 but is on
  the tolerance against 128 (−0.97% ± 0.14%). The decision between 32 and 64 depends on whether
  the reference is 64 or the converged limit. Study runs used the forward before the review's
  equal-cohort fix (effect < 0.01%, derived: ≤ 45 extra particles in ~10^4 per cohort).
- proposed follow-ups:
  - Receptor sampling: production starts each release at the step boundary at or below its
    release time, so a 1-h receptor window is sampled half a step early; for this pulse the
    predicted enhancement is +0.65–0.67% relative to the continuous window (measured on the forward
    side). Consider releasing at the exact time (a partial first step) or documenting the bias.
  - The forward–backward difference of +0.4–0.5% at 16/32 sub-steps, shrinking with refinement:
    worth a moving-h vs steady split (as A6 did) to confirm it is the near-surface sub-step error.
  - A real-met variant of the pulse case; a case with convection.
- reference issues: none
- incidents: my first GPU forward run advected twice (the static path folds advection into the
  step on CUDA); caught at once by a 3x disagreement with the CPU forward; the harness now forces
  the dynamic path and asserts `not step_includes_advection`.
- question:
- handled:
