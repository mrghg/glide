# 0040 — Meander velocities start from their stationary distribution (proposed; option, off by default)

**Context.** Since decision 0037 a released particle's turbulent velocities
$u', v', w'$ start from $N(0, \sigma^2)$ at the particle. Its meander velocities
$u_m, v_m$ (docs/turbulence.md §7) still start at zero and reach
$N(0, \sigma_m^2)$ over $\tau_m$ (1,800 s on hourly meteorology). The
reciprocity argument behind backward footprints assumes the release is drawn
from the stationary distribution of every velocity the particle carries.
*Derived* (uniform $\sigma_m$): the zero start leaves the displacement variance
short by $(\sigma_m\tau_m)^2(1 - e^{-t/\tau_m})^2$ in each horizontal direction,
so the plume is too narrow by at most the length $\sigma_m\tau_m$ (0.18 km at
0.1 m s⁻¹, 0.81 km at 0.45 m s⁻¹). Task MEANDER (PR #97, 18 Dec 2026) measured
it with a private switch. Task MEANDERFIX (PR #106, 19 Dec 2026) made the switch
an option, `turbulence.meander.stationary_start`, **default false**, so nothing
changes unless it is set.

**Proposal (for the human to decide).** Set `stationary_start: true` in the
shipped configurations, or make it the default, before the `v0-physics` tag;
or keep the zero start for the tag and record it as an approximation (the
present state). Task MEANDER's reading (*argued*), which MEANDERFIX's evidence
does not change: the effect is small on the shipped 25 km grid at ordinary σ_m
but systematic, with a known sign; the stationary start is the consistent
physics (decision 0037 and the reciprocity argument) and a small change in code;
its cost is the fixture regeneration and one more round of verification before
the tag.

**What the option does** (`HannaScheme.initialize_state`, `_meander_started`,
`_meander_start_draws`). It follows decision 0037's conventions.
- *Distribution.* $u_m \sim N(0, \sigma_{m,u}^2)$, $v_m \sim N(0, \sigma_{m,v}^2)$,
  with $\sigma_m$ the value the particle's first active step interpolates for its
  own meander update: at the particle's position after the step's mean advection,
  with the step's meteorology window (*measured*: N(0, 1) at the advected position,
  not at the start position, in a 50 m s⁻¹ wind with a steep $\sigma_m$ gradient,
  `test_the_start_reads_sigma_m_where_the_update_does_after_advection`). Where
  $\sigma_m$ varies in space this is the local-equilibrium value, as 0037's σ at
  the particle is.
- *How.* `initialize_state` stores standard normals ξ in `u_meander`, `v_meander`
  and a boolean `meander_unstarted`; the first active step replaces ξ by ξ·σ_m
  before the meander's velocity update, so the first displacement already uses
  N(0, σ_m²); the marker is then cleared. A particle not yet released keeps its
  ξ and marker (late releases: tested on both paths and through `_run`).
- *Release time.* The first active step is the one that starts at the particle's
  release node, the step boundary of decision 0036.
- *Random stream.* Each release's ξ come from a stream of that release's own, numpy
  `PCG64(SeedSequence(entropy=run seed, spawn_key=(101, release_idx)))`, as
  Box–Muller pairs from the raw outputs (`meander_start_normals`), its particles
  in generation order. A release's start therefore depends on the run seed, its
  index and its particle count only: not on its batch, its companions, the batch
  size, or on a scheme object reused across `_run` calls (tested: a reused
  scheme reproduces a fresh one; the same `samples` releases in one batch, two of
  them starting late in it, and one per batch get identical starts). The first
  version (until review of PR #106) keyed the stream by a batch counter held on
  the scheme, which a reused scheme did not reproduce; the real-meteorology
  records below were made with that keying. The distribution of the start is the
  same either way, so they were not rerun. The stream shares no
  state with torch's default generators (which draw the turbulent start and the
  step noise) or with the release-time generators (`seed + release_idx`), and the
  run's other draws are the same with the option on or off, so on/off runs of one
  seed are paired. *Measured*: |r| < 0.009 (4/√n) against u′, v′, w′, against the
  release times of releases 0 and 1 of the same seed, against the next seed's
  start, and between u and v (3 seeds). It is the construction task RNGSTREAM
  proposes for the release draws (`lpdm.rng_streams`, purposes 1 and 2); purpose
  101 is kept clear of them, and on merging the helper can move into that module.
- *Paths, batches, directions.* Both execution paths (the static, compiled path
  gets the marker as one more input; one graph, no recompile with the option on,
  tested on CPU; *measured* on CUDA: compiled smoke runs with the option on and off
  each compile twice, as the default does, with no graph break; rerun at the
  release-keyed stream (head 15ca7df) with the same result, and the option-on
  starts on CUDA are bitwise equal to the CPU's for the same seed and releases) and the scheme's forward mode. Each particle has its own
  draw, so members of a batch stay independent. The draws are made on the host
  once per batch, outside the step: about 0.5 s and 0.7 GB of transient host
  memory per 10 million particles (*measured* by the review), cast to the run's
  dtype before the copy to the device.
- With the option off no draw and no operation is added: CPU smoke golden
  bit-identical; CUDA compiled smoke golden PASS with 0 cells differing and identical
  endpoints; `resolved_config_sha256` changes because the key is new (smoke:
  2c7a82c3…; with the key removed the fixture's 02d73850… is reproduced).

**Evidence.**
- *Analytic, through the production run path* (`paired_meander_displacements`,
  `run_synthetic.py --analytic`): in horizontally uniform steady met nothing else a
  particle does depends on x or y and the meander noise is drawn whether σ_m is 0
  or not, so a run with σ_m and the same seed's run with σ_m = 0 differ per particle
  by exactly the meander displacement. Its variance matches the discrete OU value of
  the configured start, option on and off. *Measured* (200,000 particles per
  release, σ_m = 0.3 m s⁻¹, 90 steps; one s.e. 0.22%): on, −0.07% and +0.07%
  from the stationary formula; off, −0.11% and −0.20% from the zero-start formula;
  each 21–27% from the other start's formula (docs/VALIDATION.md, "The option,
  measured"). A late release (10 steps inactive) gives the same result as one at
  the first node. In the default suite at 20,000 particles, tolerance 4 s.e.
- *Synthetic forward/backward* (MEANDER; docs/VALIDATION.md §3): with a uniform
  σ_m of 0.45 m s⁻¹ the zero start is 7–11% too high on the row of cells under the
  plume axis and 21–47% too low beside it. Under MEANDER's harness the stationary
  start did not return every row to the no-meander residual (`near` flank −2.97% ±
  0.43% against −6.43% ± 0.82% with no meander). That residual (up to 6%) has two
  sources (MEANDERFIX, *measured*, paired), both known properties of the model in
  production, not harness errors:
  - The model reads the boundary-layer height (all column fields) after each
    step's advection: forward in time that is the step's end, backward the step's
    start. So the two directions differ by U·Δt (300 m here), and a backward run
    differs from a centred read by U·Δt/2 (150 m at 5 m s⁻¹ and 60 s, 600 m at
    20 m s⁻¹), an error of order U·Δt·∂h/∂x (HXREC open issue 2). Moving the
    forward reference's read back by U·Δt changed it upwind by up to −4.3% ±
    0.5% (`near` flank) and +2.6% ± 0.4% (`low` axis). The corrected harness
    makes the forward reference copy the backward's splitting, so this test no
    longer sees that error, which production runs carry.
  - A point release puts every backward particle near a multiple of U·Δt from the
    receptor at each step boundary, which aliases against cell edges in weak
    horizontal turbulence (docs/physics.md, known limitations: single crossings);
    +1.93% ± 0.01% downwind in `stable_low`. The corrected harness spreads the
    release over 600 m.
  Neither is a meander property; removing both from the test isolates the meander
  start. With the corrected harness, `near` at 0.45 m s⁻¹
  (one seed, 8 × 250,000 backward, 2,000,000 forward particles): stationary start
  −0.84% ± 0.24% (wide), −0.84% ± 0.30% (axis), −0.86% ± 0.48% (flank), every row
  at the case's common offset; zero start +8.3% ± 0.3% (axis), −22.8% ± 0.4%
  (flank). So under the corrected harness, for `near` at 0.45 m s⁻¹ and one seed,
  the stationary start returns every row to the no-meander offset. The other cases
  have not been rerun with the corrected harness.
- *Real meteorology* (January 2024; MEANDERFIX, *measured*, paired on/off, same seed,
  5 members; docs/VALIDATION.md "Real meteorology, four nights"). Four nights chosen
  by a rule fixed in advance from the meteorology alone: the two high-σ_m nights
  (5 and 22 Jan) and two others (15 and 27 Jan); MHD 10 m and TAC 185 m night
  releases, the shipped 0.25° grid.
  - On 5 Jan at TAC (σ_m 0.57 m s⁻¹) single cells change by 1.9% rms beyond noise
    (largest +5.9% ± 0.3%), and the receptor cell by +0.42% ± 0.10%. This repeats
    MEANDER's result with independent draws.
  - Everywhere else the change is ≤ 0.3% rms beyond noise.
  - On the inversion quantities (domain total, a British Isles box, footprint ×
    100 km or 50 km Gaussians, × a smooth random field) some changes are
    systematic (several standard errors) and their sign varies with site and night:
    on 5 Jan the British Isles box changes by +0.319% ± 0.036% for TAC (the box's
    east edge is 60 km from the receptor) and −0.088% ± 0.012% for MHD, and MHD's
    50 km Gaussian by −0.085% ± 0.020%. On the other nights every quantity changes
    by ≤ 0.1%. These are shifts of the mean, which an inversion's many releases do
    not average away; they are not compared with one release's particle noise.
    Standard errors are from 5 members, so 4 degrees of freedom (a 3 s.e. change
    has p ≈ 0.04).
  - Two expectations stated beforehand were missed. 22 Jan at MHD gave 0.27%, not
    about 2%: the zero start's deficit scales as σ_m², and MHD's σ_m that night
    (0.29 m s⁻¹) is half of TAC's on 5 Jan (0.57), so about 0.5% was the better
    expectation (*derived*); the rest of the gap (strong winds, a plume wide
    compared with σ_m τ_m) is *argued*, not measured. The expectation was
    mis-calibrated: the rule's high-σ_m night at MHD is only 1.5× MHD's median.
    The TAC box exceeded the ≤ 0.2% expected for regional quantities, though it
    stayed under the 0.5% stated as the threshold for "not small".

**What cannot be verified, and why.**
- With σ_m varying in space there is no exact reference: without a drift term the
  meander's stationary state is not N(0, σ_m(x)²) at each point (docs/turbulence.md
  §7, task A03), so "stationary" means locally stationary, an approximation in
  either start.
- Real meteorology has no truth to compare with; the real-meteorology numbers say
  what the option changes, not which start is right. The argument for the
  stationary start is reciprocity and consistency with decision 0037.
- The corrected harness leaves a common offset of about −1% to −2% for the
  650–750 m inlet (with $h$ uniform too; HXREC open issue 3) and possibly a
  1-point remainder on the `near` flank (2.4 s.e.). The forward/backward test
  cannot resolve the meander start more finely than that; the analytic test
  above has no such floor, but it checks only the meander's own displacement in
  uniform meteorology.
- The real-meteorology sample is four nights and one seed per night, in January
  only. The 27 Jan pair ran on the CPU with 20,000 particles because the GPU budget
  ran out. The kilometre-scale grids where MEANDER found larger per-cell changes
  (its 15 Jan fine grid: 1.5% rms) were not rerun.

**Rejected alternatives.**
- *Draw ξ from the default generator* (as 0037 does for u′, v′, w′). Every later
  step's noise would then differ between on and off, so the two could not be
  compared pair by pair; and on the CPU the default generator is release 0's
  release-time stream (task RNGSTREAM).
- *A torch generator with a hashed seed* (MEANDERFIX's first version). torch's CPU
  `manual_seed` keeps 32 bits of a seed, so it can still meet a release generator
  (`seed + k`); PCG64 with SeedSequence cannot.
- *Evaluate σ_m at the exact release position and time*: rejected for 0037's
  reason (a second evaluation per step, for a change one step of advection makes
  negligible).
- *Keep the zero start, documented*: what the default does now; the human's choice.

**Consequences if turned on.** Every footprint with the meander on changes (the
shipped configurations have it on). Turning it on would need, before the tag:
- the well-mixed gates rerun with the option on (`test_near_surface_well_mixed.py`,
  `test_bl_top_well_mixed.py`; they pass with it off);
- the CPU/GPU and static/dynamic parity checks rerun with it on;
- the golden fixtures with the meander on regenerated, and the docs' numbers that
  depend on them updated.

**Follow-up, not done.** A centred read of the column fields (midpoint of the
step's advection, behind an option, off by default) would remove the
O(U·Δt·∂h/∂x) splitting error the forward/backward harness now copies (HXREC open
issue 2).

**Status.** Proposed, 19 Dec 2026 (task MEANDERFIX). The number may need changing:
tasks RNGSTREAM and HALFKICK each propose a 0039.
