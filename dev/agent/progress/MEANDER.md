# MEANDER — does the zero start of the meander velocities matter?

- status: CLAIMED
- queue: A (ad hoc, assigned in-session by the operator through the coordinating session,
  18 Dec 2026; a measurement study before the `v0-physics` tag)   model: claude-fable-5-2
  branch: agent/MEANDER-start (from origin/main c6a7634)
- started: 2026-12-18   updated: 2026-12-18
- how the meander works in the code (read before any run; `src/lpdm/turbulence/hanna.py` at
  c6a7634; every statement here is *derived* from the source, none measured yet):
  - **State.** `initialize_state` creates `u_meander`, `v_meander` (east, north; m/s), both
    **zero**, one per particle, when `meander_enabled`. Nothing else is carried for the meander:
    no `sigma_last`, no flag. A particle not yet released keeps its zeros (the dynamic path
    writes only the active rows; the static path gates the write-back by `active_mask`).
  - **Update, once per outer step** (not sub-stepped), after the turbulence sub-step loop, on
    both paths (`step`, `_step_core`): `sm = (σ_m,u, σ_m,v)` is interpolated (trilinear) to the
    particle's position at the **start of the turbulence part of the step** (after the step's
    mean advection, before the sub-step loop's displacement; z clamped to `z_ubl_m`);
    `u_k = a·u_{k−1} + σ_m·sqrt(1 − a²)·η` with `a = exp(−Δt/τ_m)`
    (`GPUEngine.update_langevin_velocity`, drift 0, η from the default generator); then the
    particle is displaced by `∓u_k·Δt` (`apply_horizontal_turbulence`, − backward, + in the
    scheme's forward mode). With Δt = 60 s and τ_m = 1800 s: a = 0.9672, sqrt(1 − a²) = 0.254,
    so from the zero start the first displacement uses a velocity of s.d. 0.254 σ_m, and the
    velocity variance approaches σ_m² as 1 − exp(−2t/τ_m): 63% after 15 min, 86% after 30 min.
  - **σ_m** (`_meander_sigma_fields`): `coefficient` (0.16) × the standard deviation of the
    grid wind component over the (2r+1)² horizontal stencil (r = 1), per level, from the
    met window's **midpoint** fields (`_window_mid`), cached per met window
    (`_cached_window_field`). So σ_m **varies in space** (horizontally and with height) and is
    **piecewise constant in time**, one field per met window. σ_m,u and σ_m,v differ.
  - **τ_m** is one number for the run, the same for every particle: `timescale_seconds` if
    configured, else half the store's met interval (`bind_met_interval`, called by the runtime
    before the first step; 1800 s on hourly ERA5).
  - **No drift, no rescale.** There is no well-mixed drift for ∇σ_m (decision of 24 Nov 2026,
    docs/turbulence.md §7) and, unlike u′, v′, w′ (decision 0028), no σ carry: when σ_m at the
    particle changes, the velocity keeps its value and relaxes towards the new σ_m over τ_m.
  - **Stationary distribution.** For a uniform σ_m the velocity update is exact, so each
    component is stationary at N(0, σ_m²) with autocorrelation exp(−|t|/τ_m), and the process
    is time-reversible (the reversed stationary OU is the same OU). Where σ_m varies, a
    particle's velocity variance is the exponentially weighted (2/τ_m) average of σ_m² along
    its recent path, not the local σ_m², and without the drift the spatial density is not
    exactly uniform either (docs/turbulence.md §7, task A03). "Stationary start at the
    particle" is therefore taken as N(0, σ_m(x)²) with σ_m at the particle at its first
    step: exact for uniform σ_m, the local-equilibrium approximation otherwise (the same
    reading as decision 0037's σ "at the particle when it first moves").
- plan:
  1. `HannaScheme._meander_stationary_start` (private class attribute, default False, no config
     key, as `_zero_start`): `initialize_state` stores standard normals in `u_meander`,
     `v_meander` and a boolean `meander_unstarted` in the state; a particle's first active step
     multiplies them by the σ_m the step already interpolated at it, before the OU update, so
     the first displacement uses N(0, σ_m²). The draws come from a dedicated generator, so the
     default generator's stream (release velocities, step noise) is the same in both members of
     a zero/stationary pair. Default path: no new draw, no new operation. Tests in
     `tests/test_meander_start.py` (distribution after one step on both paths; late release;
     the default state and one default step bit-identical with the flag off); CPU smoke golden
     comparison, bit-identical.
  2. σ_m from the January 2024 EUROPE store (`scripts/validation/meander_start/sigma_m_stats.py`):
     distribution at 10 m, 185 m, 700 m over land/sea near the UK sites, for the representative
     and high values.
  3. Synthetic forward/backward (`tests/test_reciprocity_hx.py` harness extended; driver
     `scripts/validation/meander_start/run_synthetic.py`): the HXREC uniform-h geometry
     (650–750 m inlet, steady 5 m/s) and a 5–15 m inlet, prescribed uniform σ_m at the
     representative and the high value, meander on in both directions; backward with the zero
     and with the stationary meander start (same seeds) against the forward whose meander
     starts stationary. Patches: HXREC's wide ones (56 km across the wind) and narrow rows on
     and beside the plume axis, because a wide patch integrates the cross-wind meander out
     (*argued*). CPU, 32 sub-steps.
  4. Real meteorology, January 2024 EUROPE store only
     (`scripts/validation/meander_start/run_real_pairs.py`): Mace Head 10 m and Tacolneston
     185 m (a night and a day release), hourly time-ago bins, ≥ 5 seeds, zero against
     stationary with the same seed; 0–40 m footprint by Chebyshev ring and time-ago bin.
     Eager (no compile), GPU under the shared lock or CPU; estimate before each run.
  5. Tables with standard errors, conclusion, options if an effect above about 0.5% is resolved.
  Outputs: `outputs/agents/MEANDER/` in the main checkout.
- done (interim, 18 Dec 2026 11:50 UTC; the runs are still going, the tables below are the
  first ones and will be replaced by the pooled ones):
  - `HannaScheme._meander_stationary_start` (private, default False, no configuration key;
    `src/lpdm/turbulence/hanna.py`), as planned in 1. Production path unchanged (verified below).
  - `tests/test_meander_start.py` (9 tests) and `tests/test_reciprocity_meander.py` (5 tests,
    the harness: prescribed uniform σ_m, the checked start, sources split into rows across
    the wind, the forward tracer with a stationary meander).
  - `scripts/validation/meander_start/sigma_m_stats.py`, `run_synthetic.py`, `run_real_pairs.py`.
  - σ_m in the January 2024 EUROPE store (*measured*, 248 hourly windows, 25° W–20° E,
    40–65° N; σ_m = sqrt((σ_m,u² + σ_m,v²)/2), m/s; `outputs/agents/MEANDER/logs/sigma_jan2024.log`):

    | height (m) | mean | p50 | p90 | p99 | p99.9 | max |
    |---|---|---|---|---|---|---|
    | 10 | 0.086 | 0.062 | 0.177 | 0.366 | 0.590 | 1.246 |
    | 185 | 0.110 | 0.085 | 0.206 | 0.446 | 0.791 | 1.613 |
    | 700 | 0.117 | 0.091 | 0.219 | 0.464 | 0.793 | 1.743 |

    At the sites over the month: Mace Head 10 m mean 0.187 (p90 0.259, max 0.404);
    Tacolneston 185 m mean 0.094 (p90 0.132, max 0.683). The synthetic runs therefore use
    σ_m = 0.1 m/s (representative) and 0.45 m/s (high: the 99th percentile at 185–700 m).
  - What the zero start removes (*derived*, uniform σ_m; docs/turbulence.md §7's two forms):
    Var X from rest is the stationary Var X less (σ_m τ_m)²(1 − e^{−t/τ_m})². The missing
    displacement variance therefore never exceeds (σ_m τ_m)², reached after a few τ_m: with
    τ_m = 1800 s a length of 0.18 km at σ_m = 0.1 m/s and 0.81 km at 0.45 m/s, in each
    horizontal direction. The plume is too narrow by that much in quadrature, at every later
    age; it matters where the sources or the output cells are not much wider than that.
  - First synthetic tables (*measured*; σ_m = 0.45 m/s only, one seed, GPU, 32 sub-steps,
    backward 2,000,000 particles per start in 8 members, forward 2,000,000 per band; ppb for
    1e-6 mol m⁻² s⁻¹; ± is one standard error). Bands as in HXREC: "upwind" is 10.8–18.7 km
    from the receptor (36–62 min of travel at 5 m/s), "downwind" 1.0–4.9 km (3–16 min). Rows
    across the wind: `axis` ±1.38 km, `flank` 1.38–4.15 km either side, `wide` ±29 km.

    | case | source | (B_zero − F)/F | (B_stationary − F)/F | (B_s − B_z)/B_z, paired |
    |---|---|---|---|---|
    | stable_low (5–15 m inlet, h 200 m) | upwind/wide | −0.02% ± 0.21% | −0.12% ± 0.21% | −0.10% ± 0.01% |
    | | upwind/axis | +10.57% ± 0.26% | −0.11% ± 0.24% | −9.65% ± 0.05% |
    | | upwind/flank | −47.19% ± 0.34% | −0.21% ± 0.55% | +88.94% ± 0.65% |
    | | downwind/wide | −2.35% ± 0.13% | −0.86% ± 0.14% | +1.52% ± 0.01% |
    | | downwind/axis | −2.34% ± 0.13% | −0.86% ± 0.14% | +1.51% ± 0.01% |
    | low (5–15 m inlet, HXREC near met) | upwind/wide | +1.82% ± 0.54% | +1.68% ± 0.54% | −0.13% ± 0.06% |
    | | upwind/axis | +11.24% ± 0.71% | +1.99% ± 0.64% | −8.32% ± 0.09% |
    | | upwind/flank | −21.02% ± 0.78% | +1.00% ± 1.04% | +27.88% ± 0.24% |
    | | downwind/wide | +0.51% ± 0.32% | +0.40% ± 0.32% | −0.11% ± 0.01% |
    | | downwind/axis | +0.94% ± 0.32% | +0.40% ± 0.32% | −0.53% ± 0.01% |
    | near (650–750 m inlet) | upwind/wide | −1.98% ± 0.23% | −2.16% ± 0.24% | −0.18% ± 0.09% |
    | | upwind/axis | +7.70% ± 0.34% | −1.42% ± 0.31% | −8.47% ± 0.14% |
    | | upwind/flank | −24.83% ± 0.40% | −3.91% ± 0.47% | +27.84% ± 0.32% |
    | | downwind/wide | −3.34% ± 0.60% | −1.89% ± 0.59% | +1.50% ± 0.06% |
    | | downwind/axis | −2.03% ± 0.61% | −1.89% ± 0.60% | +0.15% ± 0.04% |

    So at the high σ_m the zero start is resolved: rows 2.8 km wide 11–19 km upwind are 8–11%
    too high on the axis and 21–47% too low beside it, and the stationary start removes that
    (its residual against the forward is the HXREC residual of the case, with or without the
    meander start). A source 58 km wide across the wind changes by 0.1–0.2% upwind and by up
    to 1.5% in the first 5 km. σ_m = 0.1 m/s and the other seeds are running.
  - First real-meteorology pair (*measured*, one seed, so no standard error yet; 15 Jan 2024,
    100,000 particles per release, GPU, EUROPE output grid whose cells are about 23 × 26 km):
    (stationary − zero)/zero of the 0–40 m footprint summed over all time-ago bins is between
    −0.24% and +0.40% in every ring of every release (receptor cell: −0.01%, +0.05%, +0.04%,
    +0.02% for MHD night, TAC night, MHD day, TAC day). Replicates are running.
- verified (so far):
  - the two new test modules: 14 passed (CPU, 40 s), at 09e4fb2.
  - CPU smoke golden comparison with the flag off: bit-identical footprint and endpoint
    particles (`outputs/agents/MEANDER/golden/smoke_cpu_compare.json`, RESULT: PASS).
  - full CPU suite: the first run reached 508 passed, 4 skipped before its report was lost to
    the quota outage; the second was killed with the session at 65%; the third is running.
- docs:
- handoff:
- proposed follow-ups:
- reference issues: none
- incidents:
  - **/home quota outage, 18 Dec 2026, about 09:22–09:28 UTC** (process; reported by the
    coordinator and seen here as `Disk quota exceeded`). Another agent's met cache
    (`outputs/agents/A5/metcache`, 71 GB) took the user's /home to its 101 GB limit, so every
    write under /home failed, including this task's outputs, worktree and logs. I did not touch
    that cache; its owner cleared it. Effect on this task, each checked afterwards:
    - the GPU queue (`outputs/agents/MEANDER/mq_worker.sh`) lost its log writes and ended after
      one job without running the rest. No partial output was left (`synthetic/main` did not
      exist). The worker now stops at the first job that leaves no output; queue restarted 09:31.
    - `real/jan15/2024-01-15_s1_stationary.json` was written at 09:21:51, one second after its
      run's last log line and just before the outage. Validated rather than rerun: the run's
      log ends normally, `run_metadata.json` says completed (2,160 steps, seed 1), the record
      parses with 4 releases × 6 regions × 25 bins, and the ring sums recomputed from the kept
      store (`real/jan15/run_2024-01-15_s1_stationary/footprints.zarr`) equal the record's exactly.
    - the first full CPU suite run lost its report (`logs/cpu_suite_interrupted_by_quota.log`:
      pytest INTERNALERROR on a failed flush, after 508 passed and 4 skipped); rerun from the
      start (`logs/cpu_suite.log`).
    - one edit of `run_real_pairs.py` failed with the quota error and left the file as it was
      (checked: compiles, diff as intended); redone.
    - no commit was made in the window (commits at 09:11 and 09:31); `git fsck` clean, branch
      head equals origin's.
    - no record written in the window is pooled without the check above.
- question:
- handled:
  - in-session: 2026-12-18 coordinator (operator's instruction "go ahead with the meander
    check"): task MEANDER as specified in the session prompt.
