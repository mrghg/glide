# 0037 — Released particles start with turbulent velocities drawn from the local Eulerian distribution

**Context.** Production released every particle at $u' = v' = w' = 0$
(`HannaScheme.initialize_state`). docs/physics.md §8 called this harmless:
particles equilibrate within one $T_L$, shorter than the release window. The
HXREC study (PR #90, `outputs/agents/HXREC/tables.md`,
`dev/agent/progress/HXREC.md`) measured otherwise for an elevated inlet:
- *Measured* (backward against forward, a surface source 1–5 km upwind of a
  700 m inlet, 64 sub-steps): with the zero start the backward
  prediction is **−16.5% ± 0.2%** (moving $h$) and −16.0% (uniform $h$) against
  the forward answer; drawing each released particle's velocities from
  $N(0, \sigma^2)$ at its release position brings it to **−1.4%** (−0.3% with
  uniform $h$).
- *Argued:* a particle released at rest at 700 m needs about $T_{Lw}$ to reach
  its turbulent velocity, so the plume's first descent towards the surface is
  delayed, and a source close to the receptor loses most of its sensitivity.
  Equilibration within one $T_L$ is fast compared with the release window, but
  not compared with the travel time to a near source.

**Decision.** Each released particle starts with $u' \sim N(0,\sigma_u^2)$,
$v' \sim N(0,\sigma_v^2)$, $w' \sim N(0,\sigma_w^2)$, with $\sigma$ evaluated
at the particle when it first moves (Matt approved, 30 Nov 2026; task FREEZE).
- *How.* `initialize_state` stores standard normal draws $\xi$ as $u', v', w'$
  with `sigma_last` = 1 (all three). A particle's first step applies the
  outer-step σ carry of decision 0028, $u' \to u' \cdot \sigma(\text{now}) /
  \sigma_{\text{last}}$, which with `sigma_last` = 1 gives $\xi\,\sigma$, with σ
  from the step's own Hanna coefficient evaluation, at the particle's position
  at the start of its first step and that step's meteorology time weight. No new
  coefficient code, no evaluation outside the step.
- *Where σ is evaluated.* At the start of the particle's first step, after the
  runtime's advection on the dynamic path or inside the folded advection on the
  static path, exactly where the carry evaluates σ for every later step. That is
  the release position moved by at most one step of mean wind (about 600 m at
  10 m s⁻¹), at the release height; the step's time weight, not the release
  instant (decision 0036 puts the release within half a step of it). *Argued:*
  σ varies over hundreds of metres in height and tens of kilometres
  horizontally, so the difference is far below the effect being fixed.
- *Wind frame* (decision 0032). The state holds u′, v′ east/north; the step
  rotates them to along/cross-wind before the carry. A pair of independent
  standard normals is unchanged in distribution by a rotation, so along-wind
  $u' \sim N(0, \sigma_u^2)$ and cross-wind $v' \sim N(0, \sigma_v^2)$ in either
  frame (*derived*; tested in both frames).
- *Paths, directions, reproducibility.* The draws are made once per batch, in
  `initialize_state`, with the device's default generator, which the run seeds
  (decision 0021): reproducible per seed, no host synchronisation, nothing
  inside the captured step. The static (mask-gated) and dynamic paths start from
  the same state; a particle not yet released keeps its draw and `sigma_last` = 1
  until its first active step (the step's masks keep inactive rows). The scheme's
  forward mode uses the same state and carry. The meander velocities still start
  at 0 (not part of this decision).
- `_zero_start` (private, tests only) restores the zero start.

**Rejected alternatives.**
- *Evaluate σ at the exact release position and time in a separate call at
  activation.* It needs a second coefficient evaluation per step (or a host-side
  check for newly active particles), for a change in σ that one step of mean
  advection makes negligible; the carry already is the step's evaluation.
- *Keep the zero start and document it.* A 16% under-prediction for a near
  source from an elevated inlet is not a documentation matter.
- *Draw at release from a dedicated generator.* The run-seeded default generator
  already makes runs reproducible; a separate stream would add state for no gain.

**Evidence** (`tests/test_random_start.py`, *measured*): after one very short
step (0.6 s), u′/σ_u, v′/σ_v, w′/σ_w (σ at the end position) have mean within
0.06 and variance within 0.08 of N(0, 1) in each of five height bands, in a
stable and a convective column, in the wind and grid frames; the planted zero
start leaves their variance below 0.5; the static and dynamic paths agree; a
particle released a step late keeps its draw and is N(0, 1) once it moves. The
HXREC uniform-$h$ case with the production path (`_run` at this code, so the
random start of this decision; 32 sub-steps, 400,000 backward particles, CPU,
one seed; HXREC's `run_hx.py --case uniform --no-forward`; outputs
`outputs/agents/FREEZE/hx/uni32/`): downwind patch 5.263 ± 0.017 (×10⁻⁹)
against HXREC's forward 5.283 ± 0.021 at 64 sub-steps, **−0.4% ± 0.5%**, where
the zero start gave 4.437 (−16.0%); upwind patch −2.1% ± 0.5% (HXREC's
Eulerian-release diagnostic at 64: −1.1%). The forward is HXREC's and at 64
sub-steps, so this pairs counts 32 and 64 (decision 0027: about −0.5% on the
downwind patch, HXREC tables).

**Consequences.** Every footprint changes; most near an elevated inlet's nearby
sources. The golden fixtures and the benchmark are regenerated with this change
(task FREEZE, with decisions 0036 and 0027's move to 32 sub-steps). The pulse
study's sub-step numbers (decision 0027) predate it. docs/physics.md §8.

**Status.** Accepted, 30 Nov 2026 (task FREEZE).
