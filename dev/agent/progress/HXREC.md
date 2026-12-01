# HXREC — reciprocity for an elevated receptor downwind of a horizontal change in h

- status: PR OPEN #90 (draft)
- queue: A (ad-hoc, from the Codex reciprocity/sub-step recommendation of 30 Nov 2026, "High
  priority before freeze")   model: claude-opus-5-5   branch: agent/A6-hx (from agent/A6-pulse, PR #89)
- started: 2026-11-30   updated: 2026-11-30
- plan: tests/test_reciprocity_hx.py (steady met, uniform 5 m/s westerly, h(x) 400 → 1,000 m along
  the wind; receptor 650–750 m; a surface patch under the shallow and one under the deep layer);
  backward through `lpdm.main._run` writing footprints.zarr (PULSE's `WindowReader`, `pulse_config`),
  steady prediction from the store with the documented units; steady forward tracer through the
  production step in forward mode, started over the patch in x (the met varies in x) with the y
  start integrated as PULSE does; GPU study at 16/32/64/128 (run_hx.py), paired CPU runs for the
  faults and the outer-step splitting (hx_paired.py); outputs/agents/HXREC/.
- done:
  - harness, study and paired scripts; `near` case (transition 7 km upwind, 2.75 km wide on a 0.01°
    met grid), `far` case (20 km upwind, 11 km wide, 0.04°: insensitive to the transition, kept as a
    mass budget), `uniform` control (h = 1,000 m), `uniform_rho` diagnostic (ρ_d constant in the BL).
  - `eulerian_release` diagnostic (backward releases from the Eulerian Gaussian via
    `initialize_state` + the first-step carry), `column_shift` planted faults (shift, frozen column).
  - study: near case 16/32/64/128 sub-steps, production and Eulerian release, 2–8 M particles per
    count; uniform, uniform_rho, 30 s outer step; far case at 32/64; paired fault/splitting runs.
- results (measured, near case, 64 sub-steps; tables in outputs/agents/HXREC/tables.md):
  - production release (w′ = 0) vs forward: upwind −2.81% ± 0.11%, downwind −16.5% ± 0.2%;
    with Eulerian release: −1.80% ± 0.12%, −1.36% ± 0.22%. The downwind gap is the release start
    (uniform control: −16.0% → −0.3%), not the horizontal variation.
  - outer-step splitting (order in Δt argued, not shown; needs outer-step refinement in the
    transition case): the column is read after the advection, so forward and backward see the
    transition U·Δt = 300 m apart: backward read 300 m downwind +1.09% ± 0.32%, forward read 300 m
    upwind −1.23% ± 0.43% on the upwind patch (paired). Eulerian backward vs the forward with the
    read moved back by U·Δt (removes only the mean-advection offset; turbulent displacement and
    noise still differ): −0.80% ± 0.17% (upwind), −1.02% ± 0.32% (downwind).
  - residual ≈ −1% shared with the uniform column (−1.1% ± 0.3% upwind); unchanged with ρ_d
    constant (−1.4%) and with Δt = 30 s at the same sub-step length (−1.4%). Unexplained.
  - sub-step change of the production prediction vs 64, paired by seed (the counts share seeds):
    32: upwind −0.084% (95% −0.478% to +0.311%), downwind −0.657% (95% −1.428% to +0.114%), t with
    4 d.o.f. Both point estimates inside ±1%; upwind resolves equivalence, downwind is
    inconclusive. 16: −0.52%, −1.85%; 128: +0.12%, +0.48% (2 pairs each). (An earlier unpaired
    version, ±0.11%/±0.19%, treated the shared-seed runs as independent; corrected after review.)
  - faults: h frozen at the receptor's column +9.0–9.3% (slow test fails it); one met cell (787 m)
    +2.60% ± 0.27% (paired); start-of-step column +1.09% ± 0.32% (paired). Far case: one 3.15 km
    cell +0.6% ± 0.5% (unresolved: design insensitive).
- verified: default-suite tests pass; slow test passes (14 min 55 s, 8 CPU threads; upwind
  −0.23% ± 0.84%, downwind −3.26% ± 1.01% within 95% + 1.5%; fault upwind +9.0% fails);
  ruff clean. No src/ change, so no golden/parity/capture runs. Independent fresh-context review
  (subagent): forward normalisation consistent with the backward prediction (derived), the
  Eulerian-release patch correct on both step paths (measured); fixes applied: "exact reversal"
  reworded (the reversed read still differs by the step's turbulent displacement, ~60 m, first
  order averages out), the planted-fault guard now checks the static path (GLIDE_STATIC_SUBSTEPS),
  run_hx.py box default follows the case.
- docs: docs/VALIDATION.md §3 (new section), docs/physics.md §4 (paragraph) and §8 (zero-start row).
- handoff:
- proposed follow-ups:
  - decide the release start before the freeze (Eulerian Gaussian at release vs w′ = 0).
  - test reading the column at the advection midpoint (a candidate, with outer-step refinement in
    the transition case to show the order) — a physics change.
  - isolate the ≈1% elevated-receptor residual with A6's cell-level machinery in a uniform column.
- reference issues: none
- incidents: the first (far) design was insensitive to the transition (deep layer well mixed long
  before the receptor: a one-cell shift of h moved it +0.6% ± 0.5%); caught by the planted fault,
  redesigned (near case). A queue-restart wait (`pgrep -f` matching its own command line) idled the
  GPU for 8 minutes.
- question:
- handled:
  - in-session: 2026-12-01 coordinator review of PR #90 (four fixes): paired 32-vs-64 changes
    (`paired_change` in run_hx.py; downwind inconclusive), zero-arrival guard + test, the
    shifted-read and midpoint wording, the table's box width (case default, printed). Merged
    origin/main via the coordinator's e292fff.
