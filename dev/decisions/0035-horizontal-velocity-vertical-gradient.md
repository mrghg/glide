# 0035 — Hanna turbulence: a well-mixed correction for the vertical gradient of σ_u, σ_v

**Context.** GLIDE's horizontal turbulent velocities $u'$, $v'$ follow
Ornstein–Uhlenbeck processes with $\sigma_u$, $T_{Lu}$ and $\sigma_v$, $T_{Lv}$
at the particle's height, re-evaluated every sub-step (decision 0027). The
vertical velocity carries Thomson's (1987) well-mixed drift; the horizontal
ones carried none. $\sigma_u$ and $\sigma_v$ vary with height (stable:
$2.0u_\ast(1 - z/h)$ and $1.3u_\ast(1 - z/h)$; neutral: $\propto e^{-3fz/u_\ast}$
and $e^{-2fz/u_\ast}$; convective: constant), so a particle moving vertically
carried its $u'$ into heights where $\sigma_u$ differs. Only two things rescaled
$u'$, $v'$ for a change of $\sigma$: the interface rule on transmission through
$h$, and the $\sigma$ carry between outer steps (decision 0028). The decision-0032
tests found the consequence (*measured*, `outputs/agents/ROT/logs/turning_series.log`):
in a uniform stable column the normalised horizontal velocity variance
$\langle u'^2/\sigma_u^2\rangle$ of the particles above $0.75h$ drifted to about
2 within an hour, in both horizontal frames. FLEXPART v11 has the same omission
(*read*: `turbulence_mod.f90` 66–76, the OU updates of `turbvel%u` and `%v` with
no gradient term).

**Decision.** After every sub-step's displacement, rescale

$$
u' \to u'\,\frac{\sigma_u(z_{\rm new})}{\sigma_u(z_{\rm old})}, \qquad
v' \to v'\,\frac{\sigma_v(z_{\rm new})}{\sigma_v(z_{\rm old})},
$$

with $z_{\rm old}$ the height at which the sub-step's coefficients were
evaluated and $z_{\rm new}$ the height after the displacement, the interface
rule and the ground reflection. In `HannaScheme._integrate_vertical_substeps`:

- **Both step paths.** The dynamic (CPU) and static (CUDA-graph) paths share the
  sub-step loop, so one implementation serves both. One division and one multiply
  per component per sub-step; static shapes, no host synchronisation
  (decision 0004). With every particle active the paths stay bit-identical
  (test). Inactive particles on the static path have $\Delta t = 0$, so $z$ does
  not move and the ratio is exactly 1.
- **No new evaluations.** $\sigma(z_{\rm new})$ of sub-step $i$ is the
  coefficient evaluation that starts sub-step $i + 1$, made anyway (decision
  0027). After the last sub-step it is $\sigma$ at the end position, which the
  step already evaluated for the next step's carry (`sigma_last`, decision
  0028); that evaluation moved into the loop (the `sigmas_at` callable) and its
  result is returned and stored as `sigma_last`, so the number of profile
  evaluations per step is unchanged.
- **Wind frame** (decision 0032). Inside an outer step $u'$, $v'$ are the
  along-wind and cross-wind components and $\sigma_u$, $\sigma_v$ the along-wind
  and cross-wind standard deviations; each component is rescaled by its own
  ratio. The axes are fixed within the step, so the rescale commutes with the
  rotation to east/north for the displacement. In the grid frame (and at the
  calm fallback) the components are east/north with the same $\sigma$s.
- **Boundary-layer top** (decision 0028). The interface rule still decides
  transmission or reflection, scales $w'$ and the overshoot, but no longer
  scales $u'$, $v'$: the rescale, with $\sigma$ evaluated at the particle on each
  side, already contains the jump. Writing the ratio for a transmitted particle
  as $\frac{\sigma_B(z_{\rm new})}{\sigma_B(h)}\cdot\frac{\sigma_B(h)}{\sigma_A(h)}\cdot\frac{\sigma_A(h)}{\sigma_A(z_{\rm old})}$
  shows the interface's $\sigma_B(h)/\sigma_A(h)$ as its middle factor; applying
  it again would count the jump twice. A reflected particle stays on side $A$ and
  is rescaled by $\sigma_A(z_{\rm new})/\sigma_A(z_{\rm old})$ (TPM leave it
  unchanged, which is the same in their piecewise-constant setting).
- **Between outer steps** the $\sigma$ carry (0028) is unchanged: it rescales by
  $\sigma$ now over `sigma_last`, which is $\sigma$ at the end position with the
  previous step's meteorology, the value the last sub-step's rescale ended at.
  Each change of $\sigma$ along a particle's path is applied once: changes with
  height within the step by the sub-step rescale, changes in time and in the
  column (advection, the step's horizontal turbulent displacement, the met
  interpolation, $h$ moving) by the carry.
- **$w'$** is unchanged: its gradient term is the drift.
- **A/B switch.** `HannaScheme._no_horizontal_gradient_correction` (private, no
  configuration sets it) restores the behaviour before this record, bit for
  bit: no sub-step rescale, and the interface rule's $u'$, $v'$ scaling.

**Derivation** (*derived*). Take Hanna's statistics at a point: $u'$, $v'$, $w'$
Gaussian, zero mean, independent of one another (no $u'w'$ covariance), with
$\sigma_u(z)$, $\sigma_v(z)$, $\sigma_w(z)$; horizontally homogeneous. The
well-mixed density is $p_a = \rho(z)\,P_u(u)\,P_v(v)\,P_w(w)$, $P_i$ the Gaussian
of standard deviation $\sigma_i(z)$. Thomson's (1987) condition for a model
$du_i = a_i\,dt + \sqrt{B_{ii}}\,d\xi_i$ with $B_{ii} = 2\sigma_i^2/T_{Li}$ is
$a_i p_a = \tfrac12\partial_{u_i}(B_{ii}p_a) + \phi_i$, with
$\sum_i \partial_{u_i}\phi_i = -\partial_t p_a - \partial_z(w\,p_a)$ and
$\phi_i \to 0$ as $|\mathbf u| \to \infty$. The stationary right-hand side
splits as

$$
\partial_z(w\,p_a) = P_uP_v\,\partial_z(w\,\rho P_w) + w\,\rho P_w P_v\,\partial_z P_u + w\,\rho P_w P_u\,\partial_z P_v .
$$

The first term is the vertical problem GLIDE already solves ($\phi_w$, giving
the drift $\tfrac12(1 + w'^2/\sigma_w^2)\partial_z\sigma_w^2 + (\sigma_w^2/\rho)\partial_z\rho$
of physics.md §3.3). Assign the second to $\phi_u$. With
$\partial_z P_u = P_u(u^2/\sigma_u^2 - 1)\,\partial_z\ln\sigma_u$ and
$\partial_u(uP_u) = P_u(1 - u^2/\sigma_u^2)$,

$$
\phi_u = u\,w\,\partial_z\ln\sigma_u\;p_a ,
\qquad
a_u = -\frac{u}{T_{Lu}} + u\,w\,\frac{\partial\ln\sigma_u}{\partial z},
$$

since $\tfrac12\partial_u(B_{uu}p_a)/p_a = -u/T_{Lu}$; likewise for $v$. (In
several dimensions $\phi$ is unique only up to a divergence-free addition; this
is the choice that leaves the vertical equation as it is and each horizontal
component dependent only on its own $\sigma$, the natural one for independent
components.) The new term is $u\,\frac{d}{dt}\ln\sigma_u(z(t))$ along the
trajectory ($dz/dt = w$), so on its own it gives $\frac{d}{dt}(u/\sigma_u) = 0$:
over any displacement, whatever its path or duration,
$u \to u\,\sigma_u(z_{\rm new})/\sigma_u(z_{\rm old})$. That is the exact integral,
not a discretisation. It depends only on the end points, so it is the same in
backward time, where GLIDE's model is the forward model written for
$(z, -w')$ (decision 0028): the displacement changes sign and the rescale by
end points does not care. It is the spatial counterpart of the carry, which is
the exact integral of the time term $u\,\partial_t\ln\sigma_u$ (0028), and the
same as TPM's (1997, §5) rule for $u_H$ across an interface, keeping
$u'/\sigma_u$ (0028).

**Why a sub-step keeps a well-mixed state well mixed** (*derived*). A
sub-step is (1) the OU update at fixed $z_{\rm old}$, with $\sigma(z_{\rm old})$,
$T_L(z_{\rm old})$; (2) the vertical displacement, interface rule and ground
reflection, which act on $(z, w')$ only and use random numbers independent of
$u'$; (3) the rescale. Suppose that at the start, conditional on $(z, w')$,
$u' \sim N(0, \sigma_u(z)^2)$. (1) preserves that exactly for any $\Delta t$
(the exact OU step, physics.md §3.2), and $u'$ stays independent of $w'$.
(2) maps $(z_0, w_0) \to (z_1, w_1)$ without looking at $u'$, so conditional on
the whole vertical path $u' \sim N(0, \sigma_u(z_0)^2)$. (3) maps that onto
$N(0, \sigma_u(z_1)^2)$. So after the sub-step $u' \mid (z_1, w_1) \sim N(0, \sigma_u(z_1)^2)$
again, *whatever* the vertical scheme did to the distribution of $(z, w')$.
The joint density is $p_v(z, w)\,P_u\,P_v$ with $p_v$ the vertical scheme's own,
so the horizontal velocities add no error to the well-mixed state at any
sub-step length, and the vertical gates (near-surface, boundary-layer top,
$\sigma$ floor) carry over unchanged. In a horizontally uniform column the
heights are in fact bit-identical with and without the correction once the
horizontal displacement is switched off (*measured*, test below): $u'$, $v'$
reach $z$ only through the column the next step samples. Exceptions: the
$4\sigma$ clip truncates the tail beyond $4\sigma$ (6×10⁻⁵ of the distribution;
the rescale preserves $|u'|/\sigma$, so the clip binds no more than before);
the outer-step carry is exact for a change in time and *argued* for the
horizontal move (0028). Before this record step (3) was missing, so $u'$ at
$z_1$ was $N(0, \sigma_u(z_0)^2)$ averaged over where particles came from:
too large where $\sigma_u$ falls with height and particles arrive from below,
as at a stable top.

**What it is not.** It is not the horizontal well-mixed drift
($\nabla_H\!\cdot K$ for horizontal gradients of $K$), which both frames still
lack (decision 0032); that one moves tracer, this one keeps the velocity
statistics right as particles move vertically. Nor a $u'w'$ covariance: Hanna's
scheme has none, and with one the split above and the rescale would change
(cf. TPM 1997 §5, Wilson & Flesch 1993).

**Tests** (`tests/test_horizontal_gradient.py`; *measured*):

- *The column test.* 20,000 particles in $[10\,\mathrm{m}, 0.95h]$ of a
  horizontally uniform column, velocities started from the Eulerian
  distribution, 1 h of 60 s steps, open top. With the correction
  $\langle u'^2/\sigma_u^2\rangle$ and $\langle v'^2/\sigma_v^2\rangle$, at every
  step's end, over all particles and in each band of $z/h$ (quarters, and the
  free troposphere when it holds ≥ 1,000 particles), stay within 6 standard
  errors of 1; stable ($h$ 400 m, $u_\ast$ 0.3 m s⁻¹, $H$ −20 W m⁻²) and neutral
  ($h$ 800 m, $u_\ast$ 0.3 m s⁻¹, 55° N, $\sigma_u$ at $h$ 0.38 of its surface
  value), grid and wind frames. Calibration over 8 seed pairs per regime: the
  worst of the ~600 correlated checks per run was 3.0–4.2 SE in both regimes
  (`outputs/agents/HTURB/logs/column_seeds.log`).
- *The old code fails it.* Stable, uncorrected: 2.28 ($u'$) and 1.98 ($v'$) in
  $0.75h$ … $h$ at 1 h, worst 66 SE (`outputs/agents/HTURB/logs/column_scores.log`).
  The neutral column does not separate the two (worst 3.1 SE uncorrected):
  $T_{Lu}$ there is minutes, short against the time to cross the gradient.
- *Telescoping and no double count at $h$.* With the OU update replaced by the
  identity, $u'_{\rm end}/u'_{\rm start} = \sigma_u(z_{\rm end})/\sigma_u(z_{\rm start})$
  (and $v'$) to rounding for every particle over one step in a neutral column
  straddling $h$ (over 100 crossers), both frames. Planted bugs
  (`outputs/agents/HTURB/logs/planted_bugs.log`): the interface scaling applied
  on top of the rescale fails this and the column test (both regimes); dropping
  the end-of-step rescale fails this test only; the inverse ratio fails this and
  the stable column test.
- *Vertical motion unchanged*: heights and $w'$ bit-identical with and without
  the correction (horizontal displacement off), $u'$, $v'$ not.
- *Static/dynamic parity*: bit-identical, both switch settings, both frames
  (stable column, particles on both sides of $h$); the wind-frame parity tests of
  decision 0032 (degrees, metric, bf16; uniform and sheared wind) pass with the
  correction on. This test uses zero wind with every particle active, so parity
  for *inactive* particles under the correction is covered by argument only
  (*argued*): on the static path an inactive particle has $\Delta t = 0$, its
  $z$ does not move, both $\sigma$s of each ratio are the same evaluation at the
  same height, so the ratio is exactly 1, and the end-of-step `where` restores its
  state anyway.

**Effect** (*measured*; paired runs, same seed with and without the correction,
CPU, 20,000 particles, 24 h backward, code e56b6eb; each change is the
correction minus the A/B switch, in per cent. Paired values are given as
mean ± sd over the 3 seeds, with SE = sd/√3 the standard error of the paired
mean and t = mean/SE; with 2 degrees of freedom |t| = 4.3 is p = 0.05. Each
paired mean is judged against its SE, not against the unpaired seed-to-seed
spread, which is quoted only for scale; `outputs/agents/HTURB/logs/paired_se.log`):

| | Mace Head smoke, 10 m, 1 Jan 2024 00 UTC | Tacolneston 185 m, stable night 31 Jan 2024 03 UTC |
| --- | --- | --- |
| 0–40 m footprint, per seed | +0.04, +0.05, −0.09 | −0.20, +0.09, −0.43 |
| 0–40 m footprint, mean ± sd (SE; t) | +0.00 ± 0.08 (0.05; 0.0) | −0.18 ± 0.26 (0.15; −1.2) |
| total footprint, mean ± sd (SE; t) | −0.00 ± 0.01 (0.008; −0.2) | −0.00 ± 0.003 (0.002; −0.7) |
| 0–40 m plume width major, mean ± sd (SE; t) | +0.00 ± 0.02 (0.01; 0.4) | −0.18 ± 0.18 (0.11; −1.7) |
| 0–40 m plume width minor, mean ± sd (SE; t) | +0.09 ± 0.08 (0.05; 2.0) | +0.09 ± 0.37 (0.22; 0.4) |
| endpoint spread at 24 h, major, mean ± sd (SE; t) | −0.12 ± 0.17 (0.10; −1.3) | −0.01 ± 0.74 (0.43; 0.0) |
| endpoint spread at 24 h, minor, mean ± sd (SE; t) | **−0.165 ± 0.079 (0.045; −3.6, p ≈ 0.07)** | −0.24 ± 0.68 (0.39; −0.6) |
| for scale: seed-to-seed rms, 0–40 m / total | 0.48 / 0.04 | 0.50 / 0.01 |
| 0–40 m cell-by-cell L1, paired / seed to seed | 0.007 / 0.042 | 0.016 / 0.031 |

(Plume widths are footprint-weighted principal-axis standard deviations; logs
`outputs/agents/HTURB/logs/compare_mhd.log`, `compare_tac.log`; configs
`outputs/agents/HTURB/configs/`, runs `outputs/agents/HTURB/runs/`.) The
footprint effect is **small (≤ 0.2%) and not resolved** by 3 seed pairs: no
footprint total or 0–40 m width has |t| above 2. The one paired change near
significance is the Mace Head endpoint minor-axis spread, −0.165 ± 0.079%
(sd), about 3.6 SE, but p ≈ 0.07 with 2 degrees of freedom; it narrows, the
direction the idealised column below predicts for most particles. At 24 h on a
0.35° grid the horizontal spread comes from the resolved wind and the meander,
and Hanna's horizontal $K$ adds little to it (decision 0032). Where the
boundary-layer turbulence itself sets the spread the effect is a few per cent:
in the idealised stable column (no mean wind, 3 seed pairs,
`outputs/agents/HTURB/logs/column_spread.log`) the s.d. of the horizontal
displacement after 1 h is 2–4% smaller with the correction for particles started
below $0.75h$ (along-wind 0.963–0.977, cross-wind 0.974–0.984 of the uncorrected
value, pair-to-pair sd ≤ 0.003) and 2–4% larger at 10–30 min for those started in
the top quarter (which the old code moved downwards with the small $u'$ of the
top); in the neutral column, within ±1.5%. The uncorrected code over-dispersed
the particles that carried large $u'$ upwards and under-dispersed those that
carried small $u'$ downwards; at the scale of a footprint the net was not
resolved in either case tried.

Cost: no new profile evaluations; one division and one multiply per component
per sub-step. CPU smoke wall times were 396–463 s with and without the
correction on a shared node (not a benchmark). Compiled GPU smoke
(`GLIDE_COMPILE=1`, `configs/smoke_mhd_single_release.yaml`, `horizontal_frame:
wind`, correction on, code 295b014): `compiles=2`, no "WON'T CONVERT", exit 0,
7 min 50 s wall including about 5 min of compilation
(`outputs/agents/HTURB/runs/gpu-compiled-smoke.log`).

**Rejected alternatives.**
- *A drift term* $u'w'\,\partial_z\ln\sigma_u$ added to the OU update with a
  finite-difference gradient (the form of the vertical drift). First order in
  the sub-step, needs two more $\sigma$ probes per sub-step, and a stencil that
  must not straddle $h$ (decision 0028); the rescale is exact and free.
- *Rescale once per outer step* with $\sigma$ at the start and end of the step
  (i.e. fold the gradient into the carry). Cheaper by nothing (the sub-step
  coefficients exist anyway) and wrong within the step: the OU updates of the
  later sub-steps would act on $u'$ scaled for another height, and the $4\sigma$
  clip would bind on the wrong $\sigma$.
- *Keep the interface's $u'$, $v'$ scaling and rescale only within each side.*
  Equivalent in principle, but needs $\sigma$ at $h$ on both sides per crossing
  and a side-dependent ratio; evaluating $\sigma$ at the particle on its own side
  already gives the same product.
- *Leave it, as FLEXPART does.* The error is a velocity-statistics error that
  grows over $T_{Lu}$ near a stable top; it is cheap to remove exactly.

**Status.** Proposed with PR (HTURB), 30 Nov 2026; production default when
merged, the old behaviour reachable only through the private switch. Golden
fixtures (stale since 0027) not regenerated. Docs:
[physics.md](../../docs/physics.md) §3.3, §5, §8;
[turbulence.md](../../docs/turbulence.md).
