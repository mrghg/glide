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
- done:
- verified:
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
