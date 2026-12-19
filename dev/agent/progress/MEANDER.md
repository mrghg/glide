# MEANDER — does the zero start of the meander velocities matter?

- status: PR OPEN #97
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
     (*argued*). CPU, 32 sub-steps. (As run: on the GPU under the
     shared lock, with a CPU cross-check of one case.)
  4. Real meteorology, January 2024 EUROPE store only
     (`scripts/validation/meander_start/run_real_pairs.py`): Mace Head 10 m and Tacolneston
     185 m (a night and a day release), hourly time-ago bins, ≥ 5 seeds, zero against
     stationary with the same seed; 0–40 m footprint by Chebyshev ring and time-ago bin.
     (As run: five members of one run per date stand in for separate seeds, and single
     cells were added to the rings; see done and verified.)
     Eager (no compile), GPU under the shared lock or CPU; estimate before each run.
  5. Tables with standard errors, conclusion, options if an effect above about 0.5% is resolved.
  Outputs: `outputs/agents/MEANDER/` in the main checkout.
- done:
  - `HannaScheme._meander_stationary_start` (`src/lpdm/turbulence/hanna.py`): private class
    attribute, default False, no configuration key, as planned in 1. With it off no new draw
    and no new operation runs (verified below). **Production is unchanged.**
  - `tests/test_meander_start.py` (9 tests: N(0, σ_m²) at the first step on both paths with a
    σ_m that varies in space; a particle released late starts when it first moves; the
    stationary OU displacement variance; the default state and random stream untouched; only
    the meander differs in a full step) and `tests/test_reciprocity_meander.py` (5 tests of the
    forward/backward harness: prescribed uniform σ_m, the start checked at every particle's
    first step, sources split into rows across the wind, the forward tracer with a stationary
    meander).
  - `scripts/validation/meander_start/`: `sigma_m_stats.py` (σ_m in a met store),
    `run_synthetic.py` (forward against backward, both starts, pooled table),
    `run_real_pairs.py` (real-meteorology pairs; `--members`, `--grid fine`, `--keep-store`;
    `--table`, `--summary` for rings, `--cells` for single cells), `cell_profile.py`
    (per-column profile of a synthetic backward footprint).
  - **Results.** `docs/VALIDATION.md` §3, "How the meander velocities start", holds every
    table. In short (*measured* unless marked; ± is one standard error; "stationary" is the
    test-only start, "zero" is production):
    - σ_m, January 2024 EUROPE store (248 three-hourly windows): median 0.06–0.09 m/s, 99th
      percentile 0.37–0.46, maximum 1.2–1.7 (10–700 m). Mace Head 10 m: mean 0.19, maximum
      0.40. Tacolneston 185 m: mean 0.09, maximum 0.68 (the night of 5 Jan).
    - *Derived*: from rest the displacement variance is the stationary one less
      (σ_m τ_m)²(1 − e^{−t/τ_m})². The plume is too narrow along and across the wind by at most
      the length σ_m τ_m: 0.18 km at 0.1 m/s, 0.81 km at 0.45 m/s (τ_m = 1,800 s). This is
      for a uniform σ_m: the deficit is reached within a few τ_m and constant after. That it
      stays for the rest of a run on real meteorology, where σ_m varies along the path, is
      *argued*, not measured.
    - Synthetic forward/backward (steady 5 m/s, prescribed uniform σ_m, rows of cells 2.8 km
      wide 11–19 km upwind; backward 8 members of 250,000 particles per seed and start, forward 2,000,000 per band;
      two seeds at 0.45 m/s and, at 0.1 m/s, for the stable and low cases; one seed for
      `near` at 0.1 m/s and for σ_m = 0). Against a forward run with a stationary meander, at
      σ_m = 0.45 m/s the zero start is 7–11% too high in the row under the axis and 21–47% too
      low in the rows either side; the stationary start is within −3% to +2% of the forward
      there. With no meander at all the same rows differ from the forward by up to 6% (one
      seed; not explained), so the test verifies the stationary start only down to that
      residual, row by row (table in VALIDATION.md §3: e.g. `near` flank −2.97% ± 0.43% with
      the stationary start at 0.45 m/s against −6.43% ± 0.82% with no meander; `low` axis
      +1.95% ± 0.46% against +2.96% ± 0.58%). At 0.1 m/s the zero start
      is 0.5–0.7% too high on the axis and 5.3–5.5% too low on the flanks in the two unstable
      cases, and shows nothing in the stable case, whose plume is narrower than the row. The
      cross-wind fractions match the derived variance (stable case, axis row's share: 0.903
      measured against 0.907 derived from rest; 0.817 against 0.819 stationary; forward
      0.817). A source 58 km wide does not see the start there (within 0.2%). With σ_m = 0
      the two starts give identical footprints.
    - Real meteorology, pairs of the same seed (Mace Head 10 m, Tacolneston 185 m, 02:00 and
      13:00 UTC; 100,000 particles per release sample; 0–40 m footprint, all ages summed;
      (stationary − zero)/zero):
      - Sums over Chebyshev rings of cells, shipped output grid (cells about 23 × 26 km):
        15 Jan (6 pairs) every ring within 0.2%; 5 Jan (5 pairs) the largest change is
        +0.49% ± 0.04% in Tacolneston's own cell at night, and −0.30% ± 0.03% in ring 1 at
        Mace Head at night;
      - **Single cells, shipped grid** (cells with at least 0.5% of the footprint): 5 Jan,
        Tacolneston night (σ_m 0.45–0.68 m/s, wind 1.8–4.9 m/s, boundary layer 160–540 m): 12
        cells holding 40% of the footprint change by 2.0% rms (rms standard error 0.32%; 7 of
        12 beyond 3 standard errors), about −1% along the plume and up to +6.18% ± 0.29%
        beside it. The other three releases of 5 Jan: at most 0.14% rms beyond noise.
      - **Single cells, 2.8 km grid**, 15 Jan (one day, of ordinary σ_m: 0.08–0.19 m/s): 1.47%,
        0.28%, 1.20%, 1.01% rms beyond noise (Mace Head night, Tacolneston night, Mace Head
        day, Tacolneston day), largest single cells +4.6% ± 0.5% and +5.0% ± 0.1%; in 8 km
        blocks 0.26%, 0, 0.17%, 0.36%; in 25 km blocks 0, 0, 0.12%, 0.35%.
        On 5 Jan the 2.8 km rings give +2.1% ± 0.1% in ring 1 and −1.0% ± 0.05% in rings
        2–3 at Tacolneston by night; there is no per-cell table for that date on the fine
        grid, because its stores were not kept.
      - The ring sums hide the change because cells under the plume's axis and cells beside
        it change in opposite senses. My first tables used rings only (as planned in 4) and
        would have under-stated the effect; the per-cell comparison was added on finding
        opposite signs in neighbouring rings.
    - **Conclusion.** The zero start is a resolved under-dispersion, of the size the derivation
      gives. On cells of about 25 km it is under the noise of these runs on the one day of ordinary
      σ_m that was run, and about 2% rms per cell (to 6%) on a night in the top per cent of
      σ_m; on cells of 2.8 km it is 1–1.5% rms per cell (to 5%) on that ordinary day. That is
      above the 0.5% at which the brief asks for options (handoff). **What it rests on**: two
      dates, four releases each, one seed per date and grid (five members of one run; one
      more separate pair on 15 Jan, shipped grid). The "largest" cell of a table is the most
      extreme of 7–62 cells, so its own standard error overstates its significance; the cells
      quoted are 21 and 38 standard errors, where that does not matter.
  - Side findings, not about the meander start (*measured*):
    - In `stable_low` with no meander the backward footprint aliases against the particles'
      own spacing: the receptor's column of cells holds 3.8% more, and the next column 5.1%
      less, than when a stationary 0.45 m/s meander spreads the particles
      (`cell_profile.py`, 400,000 particles per run). The mechanism is the documented one
      (docs/physics.md, known limitations: single crossings with deterministic along-wind
      motion): particles leave a point at step boundaries into a steady uniform wind, so they
      stand near multiples of UΔt = 300 m, and the trapezoid deposit counts half a step at each
      end. It accounts for up to about 1.5 points of that case's −2.5% downwind residual, and
      it is why the zero and stationary starts differ by 1.5% on the wide source there at
      0.45 m/s while the forward does not change with σ_m (0.0% ± 0.2%).
    - Baseline residuals of the new cases with no meander, 32 sub-steps, (B − F)/F, one seed:
      `low` upwind +2.6% ± 0.6% (wide), downwind −0.2% ± 0.3%; `stable_low` upwind
      −0.5% ± 0.2%, downwind −2.5% ± 0.1%; `near` upwind −2.0% ± 0.3%, downwind −2.3% ± 0.6%
      (HXREC's own −1.9% and −2.7%), and −6.4% ± 0.8% in `near`'s flank rows.
- verified:
  - CPU suite at 0685a3e (the `src/` and `tests/` of the head, but for one docstring): 950
    passed, 35 skipped, 0 failed, twice (42 min, 8 threads;
    `outputs/agents/MEANDER/logs/cpu_suite_rs.log`). Main has 971 tests (STATUS.md: 939
    passed, 32 skipped); this branch adds 14, all passing. The 35 skips are 17 slow-tier tests
    and 18 that need data or archives not present in this session (reasons in the log); none
    is in a file this task touches. Why three more skip here than STATUS.md records for main
    was not established. No tolerance loosened, no test deleted or weakened.
  - Golden, CPU smoke, flag off, at the committed head (src clean): bit-identical footprint
    and endpoint particles (`golden/smoke_cpu_head_compare.json`).
  - Golden, CUDA smoke, compiled static path, flag off, at cf48f2f (src clean; the `src/` of
    the head): bit-identical footprint and endpoint particles against the committed fixture
    (`golden/smoke_cuda_c_compare.json`, RESULT: PASS).
  - Graph capture, flag off: that run logs `compiles=2` and no "WON'T CONVERT" line
    (`golden/smoke_cuda_c.log`); the CPU capture guard tests pass in the suite.
    **Not verified**: the stationary start under `torch.compile` (every paired run was eager).
  - Static/dynamic parity: the suite's parity tests pass; the new tests check the stationary
    start on both paths; and the synthetic study gives the same paired change on CPU (dynamic)
    and GPU (static): `stable_low`, 0.45 m/s, downwind/wide +1.48% ± 0.08% and +1.52% ± 0.01%.
  - Well-mixed gates: in the suite, passing (the default path is unchanged).
  - The start was checked at every particle's first active step in every synthetic backward
    run (`first_step_checked` equals the particle count in all 14 records).
  - Records written near the disk-quota episodes were validated (incidents).
  - **Members of one GPU run are independent samples** (established by the independent
    review, not by me; see "review" below). The standard errors of the real-meteorology tables
    come from the five members of one run per date (one more separate pair on 15 Jan), so
    they carry 4 degrees of freedom (5 on 15 Jan, shipped grid) and intervals take Student's
    t: 95% is ±2.8 standard errors with five pairs.
    - The reviewer's measurement (its records, `outputs/agents/MEANDER/review/gpu_static/`;
      I recomputed the ratios from them and get the same): six further GPU static-path runs
      of Mace Head, night of 15 Jan, seeds 1–6, 5 members × 100,000 particles, 4 h. Ratio of
      between-run to within-run variance of the member ring sums: 1.17, 0.96, 0.63, 0.65, 0.71
      (receptor cell, ring 1, rings 2–3, rings 4–10, total; 5 and 24 degrees of freedom; 1 is
      independence). Pooled member scatter in ring 1: 0.42%.
    - What I had seen (*measured*): on 15 Jan the zero-start ring sums of two separate GPU
      runs (seeds 1, 2) agree with the five members of seed 11 in 38 of 40 comparisons; in
      ring 1 of Mace Head by night the five members agree to 0.055% while the separate runs
      lie +0.48% and −0.52% away. Against a scatter of 0.42% a five-member spread of 0.055%
      has probability about 6 × 10⁻⁴ (χ² with 4 degrees of freedom; *derived*), and it was
      found among 40 comparisons: a rare low draw of seed 11, which the reviewer also finds
      in the separately executed fine-grid run of that seed (0.086%), so it is in that seed's
      draws and not a fault of one execution. The separate runs' ±0.5% is what 0.42% gives.
    - My CPU test (dynamic path, 6 global seeds × 8 members × 25,000 particles, that release,
      4 h; `outputs/agents/MEANDER/real/runlevel_mhd_night_cpu/`), restated: member scatter
      0.47%, 1.09%, 1.05%, 0.99%, 0.45% (receptor cell, ring 1, rings 2–3, rings 4–10, total);
      variance ratios 1.11, 0.17, 0.45, 2.70, 1.09 (5 and 42 degrees of freedom). Ring 1's
      0.17 is low (probability 0.03 of a ratio that small) and rings 4–10's 2.70 is high
      (0.03 the other way), so "run means scatter as independent members predict" was too
      strong; nothing in it points to members being alike. Ring 1's 1.09% is 0.54% at
      100,000 particles, which agrees with the GPU's 0.42% within noise (the reviewer:
      variance ratio 0.6, P about 0.06).
    - Paired changes, the one separate pair (seed 1) against the five members, restated: 64
      cells (20 all-age ring sums and 44 hourly bins holding at least 2% of their ring), root
      mean square 1.78 member standard deviations, where 1.55 is expected for 4 degrees of
      freedom once the error of the members' mean is included. My earlier "1.63 where 1.41 is
      expected" is the same result divided by √1.2 on both sides but was labelled as member
      standard deviations, which was wrong. The reviewer, with the 57 hourly cells of
      `--summary`, gets 1.85 where 1.55 is expected. Both selections are right for what they
      count; the cells are correlated; this is weak evidence, of at most a factor of about
      1.2 in the standard errors.
  - **Known limits of the tests of the private start** (the reviewer's list, which I accept):
    the unit tests have no wind, so they cannot tell whether σ_m is read at the particle
    before or after the step's advection (the code reads it after advection, before the
    sub-step loop); and the start is untested under `torch.compile` / graph capture. The
    reviewer's two mutations of a scratch copy (no σ_m scaling; σ_m,v used for u) are both
    caught by `tests/test_meander_start.py`.
- docs: `docs/VALIDATION.md` §3 (new subsection with every table; two rows in the test
  inventory); `docs/turbulence.md` §7 (what the zero start costs); `docs/physics.md`
  approximations table (one row). STATUS.md is not touched: its test count is a measurement
  on `main` at a named commit, and this session skips three more data-dependent tests than
  that measurement. No decision record: nothing was decided.
- handoff:
  - **The decision for the operator: keep the zero start for `v0-physics`, or start the
    meander from N(0, σ_m²).** Nothing here changes production.
    - **A. Keep the zero start, documented** (what this PR leaves). Cost: the measured
      under-dispersion above stays in every footprint of the frozen physics, and the
      approximations table says so.
    - **B. Adopt the stationary start before the freeze.** It is what decision 0037 did for
      the turbulent velocities and what the reciprocity argument assumes; with it every
      synthetic row returns to the residual the case has with no meander (up to 6%, itself
      unexplained; the test cannot show more than that). Work: a decision record;
      promote the private option (and decide the generator: the private option draws from a
      CPU generator of its own so that pairs share every other draw; production could draw
      from the default one); verify graph capture with the start on, parity, the well-mixed
      gates; regenerate the golden fixtures (every meander-on footprint changes) and the
      numbers in the docs that depend on them. Where σ_m varies in space, N(0, σ_m(x)²) at the
      particle is the local-equilibrium approximation, as decision 0037's σ at the particle is.
    - **C. Tag with the zero start and adopt the stationary start in the first physics
      revision after the freeze.** The same work as B, later; the frozen tag carries the
      documented approximation.
    My reading (*argued*; the real-meteorology evidence is two dates and one seed per date and
    grid): the effect is small on the shipped 25 km grid at ordinary σ_m but is
    systematic, not noise, and its sign is known; B is the consistent physics and a small
    change in code, and its cost is the fixture regeneration and one more round of
    verification before the tag.
  - Outputs are in `outputs/agents/MEANDER/` of the main checkout (not committed):
    `synthetic/main/*.json`, `real/<dir>/*.json`, `profile/*.json`, `sigma/jan2024/`,
    `golden/`, `logs/`, `mq_queue.log` (every GPU job with its times). Kept stores (both
    starts): `real/jan15/run_2024-01-15_s1_*`, `real/jan05/run_2024-01-05_s1x5_*`,
    `real/jan15_fine/run_2024-01-15_s11x5_*`.
  - Reproduce the tables: `run_synthetic.py --table outputs/agents/MEANDER/synthetic/main`;
    `run_real_pairs.py --summary|--table|--cells outputs/agents/MEANDER/real/<dir>`;
    `cell_profile.py --compare A.json B.json`.
  - Suggested update to PROGRESS.md "Current state": MEANDER measured (PR #97); the decision
    on the meander start is open.
- proposed follow-ups:
  - If B or C: the work listed under B.
  - `low` case, upwind band, no meander: backward 2.6% ± 0.6% above forward at 32 sub-steps
    (one seed). Not seen in HXREC, whose inlet is at 650–750 m. A second seed and a
    64-sub-step run would say whether it is real.
  - `near` case, flank rows, no meander: backward 6.4% ± 0.8% below forward (one seed). HXREC
    used only wide sources, so the cross-wind shape of that case had not been compared.
  - The reciprocity harness's near-receptor sources alias against the 300 m particle spacing
    in weak horizontal turbulence (above). A receptor box, or a release spread over one step
    of wind in the backward run, would remove it from such tests.
  - More dates and seeds for the real-meteorology part (it rests on two dates and one seed
    per date and grid), if the decision needs the frequency of nights like 5 Jan.
  - A unit test of the private start with a wind and a σ_m that varies along it, and a run
    under `torch.compile`, before the start is promoted (option B or C).
- not done (stopped at 16:06 UTC on the coordinator's instruction to wrap up; nothing below
  was started on the GPU):
  - the GPU member-scatter test I had queued (the independent review then ran its
    equivalent; verified, above);
  - a same-seed repeat of the 5 Jan fine-grid pair with its stores kept (would have given the
    per-cell table on 2.8 km cells for the high-σ_m night, a check that a repeat of one seed
    reproduces a record, and the fine footprint summed onto the shipped grid's cells);
  - a third date (22 Jan, strong wind; expected to show nothing);
  - `near` at σ_m = 0.1 m/s, second seed; a third synthetic seed for every case;
  - the stationary partner of 15 Jan seed 2 (its zero-start run exists and is used only in
    the member check above, not in any table); separate seeds 3–5 on 15 Jan;
  - FLEXPART's own start of its mesoscale velocities was not looked up
    (`GLIDE_FLEXPART_SRC` is not set in this session).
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
  - **Further quota failures at 09:57 and 10:01 UTC, and the session killed at 10:06:04 UTC**
    (process; reported by the coordinator). The work resumed at 11:33 UTC on a new node
    (nid010606, job 9565815). Checked on resuming, before anything was pooled:
    - Records written in 09:20–09:30 or 09:50–10:10 UTC: two. `real/jan15/2024-01-15_s1_stationary.json`
      (09:21:51) is covered above. `synthetic/main/near_sm0.45_n32_s1.json` (10:03:13) loads,
      has every expected field, its log holds the three result lines of a finished run, and
      every value is finite. Neither was rerun.
    - `real/jan15/run_2024-01-15_s2_zero` was being written when the session died: the partial
      directory was removed and nothing from it was pooled. The run was **rerun** from the
      start (finished 13:52:56 UTC). Its killed log is kept as
      `logs/real_jan15_s2_zero_killed_1006.log`.
    - The second full CPU suite run died with the session at 65%
      (`logs/cpu_suite_killed_1006.log`); **rerun** from the start, twice (verified, above).
    - No commit fell in either window; `git fsck` clean; the branch head equalled origin's.
    - The GPU queue was restarted on the new node as `mq_bundle_worker.sh`: it packs jobs into
      lock holds of at most about 22 minutes (hard limit 24.5), and stops if a job leaves no
      output.
  - **A GPU golden comparison run in the wrong environment (mine, 18 Dec 2026, about 13:30 UTC).**
    I queued `compare_golden.py … smoke_mhd_single_release/cuda` through my queue worker, which
    unsets `GLIDE_COMPILE`. The fixture was made with `GLIDE_COMPILE=1`, so the comparison ran
    eager against a compiled fixture and printed RESULT: FAIL (largest release-total difference
    8.3e-4, 982 cells differing). That is a mismatch of environments, not a result about this
    branch, and I did not report it as one. A second attempt with the compiled environment
    failed at once, because the worktree's `scripts/gpu_env.sh` looks for a `.venv` in the
    worktree. Both are set aside under names that say what they are
    (`golden/smoke_cuda_eager_vs_compiled_fixture.rc`, `golden/smoke_cuda_compiled_env_failed.rc`
    and their logs). The valid run sourced the main checkout's `scripts/gpu_env.sh` and ran
    this worktree's code (`golden/smoke_cuda_c_compare.json`; verified, above). Lesson: run
    `compare_golden.py` in the environment its fixture records, which the script prints.
    Whether an eager CUDA run is expected to match a compiled fixture is not something I
    established.
  - **The first CPU golden comparison ran on uncommitted source (mine, 08:57 UTC).** It was
    made before the change was committed (e2ecac7, 09:11), so its record says "src dirty".
    Rerun at the committed head with a clean tree (`golden/smoke_cpu_head_compare.json`):
    bit-identical again.
  - **A queued job stopped by me (14:34 UTC).** The compiled golden run took 20 minutes of a
    lock hold (cold compile cache on the new node; my estimate was 10), so the fine-grid run
    behind it could not finish inside the hold. I stopped that run (my own process) after 14 s
    to release the lock early, removed its partial directory, and restarted the queue; the
    run was made in full in the next hold.
  - **A wrong statement in the interim version of this file**: "248 hourly windows" for the
    σ_m statistics. They are 248 three-hourly windows (the script samples every third hour of
    the month's 744). Corrected here and in the docs.
  - **A wrong first reading, corrected before it was written anywhere but my notes**: I first
    ruled out lattice aliasing in the stable synthetic case from a by-eye look at the
    footprint per lattice node. The column-by-column comparison between runs
    (`cell_profile.py`) showed it clearly. The docs carry only the second reading.
  - **Shared scratchpad**: the session scratchpad directory is shared with the other running
    task. My draft `pr_body.md` there was overwritten by that task's file of the same name
    (12:01 UTC). PR #97's body had already been set from mine and was checked afterwards; I
    use prefixed file names since.
  - **A wrong reading of mine, corrected after the independent review (18 Dec, 17:10 UTC).**
    From one group of five members with an unusually small spread I wrote that members of
    one GPU run "can be more alike than separate runs" and "ten times too alike", and that
    the standard errors might be too small by an unmeasured factor; this went into
    VALIDATION.md, turbulence.md, this file, the PR body and my first final report. The
    review's six-run test shows members are independent. What went wrong: I compared one
    4-degree-of-freedom sample standard deviation, picked out of 40 comparisons, with pooled
    estimates, and did not compute how often chance gives it; I also misread my own CPU
    variance ratios. All five places are corrected (commit after b29eeef).
- review (independent, `outputs/agents/MEANDER/review/REVIEW.md`, 18 Dec 2026; what changed):
  - F1 (members of one GPU run): accepted in full; see verified and the incident above. I
    recomputed the reviewer's variance ratios from its records and my own CPU ratios, the
    probability 6 × 10⁻⁴, and my paired check (64 cells, 1.78 against 1.55 expected).
  - F2 (A5's member-based noise): the reviewer's finding, not mine to change; noted for A5.
  - F3 (the private start is correct; two test gaps): gaps listed under verified and
    follow-ups, and in VALIDATION.md §3.
  - F4 (synthetic test verifies the stationary start only to the no-meander residual):
    accepted; VALIDATION.md §3 gains a table of each row beside its no-meander residual, and
    "reproduces a forward run in every row" and option B's "closes in every row" are reworded.
  - F5 (one seed per date and grid, two dates; "an ordinary day" is one day; the largest
    cell is selected): accepted; said in VALIDATION.md, turbulence.md, physics.md and here.
  - F6: 0.8 km at the 99th percentile is 0.66 km at 10 m and 0.80–0.84 km at 185–700 m, now
    "0.7–0.8 km"; wind "2–5" now 1.8–4.9 m/s; the 8 km blocks are 0–0.36% beyond noise, not
    "0.2–0.4%"; "for the rest of the run" on real meteorology is now labelled argued.
  - I disagree with nothing in the review. One clarification, not a disagreement: the "64
    cells" of my paired check and the reviewer's 57 are different selections (mine: all-age
    ring sums of five rings plus hourly bins with at least 2% of their ring; the reviewer's:
    the hourly cells of `--summary`), and they give the same ratio to expectation (1.15, 1.19).
- question:
- handled:
  - in-session: 2026-12-18 coordinator (operator's instruction "go ahead with the meander
    check"): task MEANDER as specified in the session prompt.
  - in-session: 2026-12-18 coordinator, /home quota outage of 09:22–09:28 UTC: worker
    restarted, records of the window validated, noted under incidents.
  - in-session: 2026-12-18 coordinator, resume after the session was killed at 10:06 UTC:
    state checked, the partial run removed and rerun, records of 09:50–10:10 validated,
    noted under incidents.
  - in-session: 2026-12-18 coordinator, 16:05 UTC, wrap up and report by 16:45: GPU queue
    stopped at 16:06 before its next lock hold; what was not run is under "not done".
  - in-session: 2026-12-18 coordinator, about 17:05 UTC, apply the independent review's
    findings to the documents by 18:20, no new runs: done, see "review".
