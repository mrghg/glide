# 0043 — Turning on the four proposed options together: what it changes, in what order, and what is still missing (proposed)

**Context.** Four options were added on 19 December 2026, each off by default and
each tested and reviewed with the others off:

| Decision | Option | What it does |
| --- | --- | --- |
| [0039](0039-independent-release-streams.md) | `simulation.rng_streams: independent` | a release's times and heights from their own PCG64 streams (removes a CPU-only coupling with the starting velocities, and the sharing of release streams between consecutive seeds) |
| [0040](0040-stationary-meander-start.md) | `turbulence.meander.stationary_start: true` | meander velocities start from N(0, σ_m²), not 0 |
| [0041](0041-convection-mass-consistent-layers.md) | `convection.emanuel.mass_consistent_layers: true` | convective layers are the host cells with their air masses; movers placed by mass |
| [0042](0042-half-kick-drift-displacement.md) | `turbulence.drift_displacement: half` | each sub-step displaces with w′ − ½Δ·a (removes the first-order well-mixed error) |

Task ALLON ran them together
([docs/validation/all-options-on.md](../../docs/validation/all-options-on.md)). This
record is the checklist for turning them on by default before the `v0-physics` tag. It
changes nothing itself: the decision is the human's. Labels: measured (M), derived
(D), argued (A).

TBD-BODY

**Status.** Proposed, 20 Dec 2026 (task ALLON). Number 0043 was the next free one on
`main` and on the open pull requests when written; renumber if another record takes it
first.
