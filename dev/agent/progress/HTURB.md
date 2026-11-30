# HTURB — Vertical-gradient correction for horizontal turbulent velocities (decision 0035)

- status: CLAIMED
- queue: A   model: claude-opus-5-5   branch: agent/HTURB-gradient
- started: 2026-11-29   updated: 2026-11-30
- plan: Requested by Matt (approved 29 Nov 2026; follow-up from decision 0032 and the ROT review). Rescale u′, v′ by σ(z_new)/σ(z_old) every sub-step (Thomson's u′w′·∂lnσ/∂z term, integrated exactly), on both step paths through the shared sub-step loop, along/cross by their own σ in the wind frame; the interface rule stops scaling u′, v′ when the correction is on (no double count at h); the end-of-step σ is reused as `sigma_last` (no extra evaluations). Private A/B switch for the old behaviour. Files: src/lpdm/turbulence/hanna.py, tests/test_horizontal_gradient.py (new), small test updates, dev/decisions/0035 (new) + README index, docs/physics.md, docs/turbulence.md, STATUS.md. Effect: paired CPU runs (Mace Head smoke, Tacolneston stable night; ≥ 3 seeds); compiled GPU smoke under the GPU lock (~5 min, < 10 GB). Outputs: outputs/agents/HTURB/.
- done:
- verified:
- docs:
- handoff:
- proposed follow-ups:
- reference issues:
- incidents:
- handled:
  - in-session: 2026-11-29 Matt asked for this task (spec in the session prompt); open a PR, do not merge.
  - in-session: 2026-11-30 coordinator: the first session died about 2 minutes in with nothing committed; resumed on another node.
