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
present state).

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
- *Random stream.* The ξ come from a stream of their own, numpy
  `PCG64(SeedSequence(entropy=run seed, spawn_key=(101, batch)))`, as a
  Box–Muller pair from the raw outputs (`meander_start_normals`). It shares no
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
  each compile twice, as the default does, with no graph break) and the scheme's forward mode. Each
  particle has its own draw, so members of a batch stay independent; the draws
  depend on the batch's position in the run, as the default generator's do.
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
  plume axis and 21–47% too low beside it; the stationary start returns every row to
  the residual the same case has with no meander. That residual (up to 6% with no
  meander) was mostly the harness (MEANDERFIX, *measured*, paired): the forward read
  the boundary-layer depth 300 m downwind of where the backward reads it, and the
  point release aliased against the cell edges on the step lattice. Both are removed
  in the harness (tests only). With the corrected harness, `near` at 0.45 m s⁻¹
  (one seed, 8 × 250,000 backward, 2,000,000 forward particles): stationary start
  −0.84% ± 0.24% (wide), −0.84% ± 0.30% (axis), −0.86% ± 0.48% (flank), every row
  at the case's common offset; zero start +8.3% ± 0.3% (axis), −22.8% ± 0.4%
  (flank). The other cases have not been rerun with the corrected harness.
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
    100 km or 50 km Gaussians, × a smooth random field) the change is ≤ 0.1%,
    except the British Isles box for TAC on 5 Jan: +0.32% ± 0.04%. The box's east
    edge is 60 km from the receptor.
  - Every change is below the particle noise of one production release (20,000
    particles): at most 0.86 of it, and at most 0.13 apart from that box.
  - Two expectations stated beforehand were missed. 22 Jan at MHD gave 0.27%, not
    about 2% (half the σ_m, in strong winds). The box exceeded the ≤ 0.2% expected,
    though it stayed under the 0.5% stated as the threshold for "not small".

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
shipped configurations have it on); golden fixtures with the meander on would be
regenerated; the docs' numbers that depend on them updated.

**Status.** Proposed, 19 Dec 2026 (task MEANDERFIX). The number may need changing:
tasks RNGSTREAM and HALFKICK each propose a 0039.
