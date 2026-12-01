# RERUN — the three reciprocity studies on the v0-physics candidate

- status: DONE (all runs finished; tables regenerated with the FREEZE2 tools; PR #93 ready for review)
- queue: A (coordinator's RERUN task, 1 Dec 2026)   model: claude-opus-5-5   branch: agent/RERUN
  (from agent/FREEZE 910e002, the head when the task started; merged agent/PULSE-followups 8928dfc,
  PR #92, and agent/A6-hx e292fff, PR #90)
- started: 2026-12-01   updated: 2026-12-01 (merged agent/FREEZE 43626b5, FREEZE2 tool fixes)
- code: `src/` identical to agent/FREEZE 910e002 (`git diff 910e002 HEAD -- src/` empty): decision
  0036 (release at the nearest step boundary), 0037 (random start), 32 sub-steps by default. The
  runs record the RERUN head (a73716b, with the harness options below) and assert `lpdm.__file__`
  is the worktree's `src/`. CPU only (`CUDA_VISIBLE_DEVICES=`), 8 threads, 3 workers.
- plan:
  1. PULSE at 16/32/64/128 sub-steps, seeds 0–5 matched across counts, 500,000 backward
     (25,000 × 20 members) and 500,000 forward per run: 3 M per count each way.
  2. A6 moving-h: surface, entrained and steady-surface cases at 16/32/64, seeds 0–2.
  3. HXREC near case at 32 and 64, both patches, production (random) start; seeds 1–2,
     1 M backward and 1 M forward per patch per run.
  Outputs: `outputs/agents/RERUN/` (pulse/, a6/, hx/, logs/, rr_queue.log; the job and worker
  scripts rr_job.sh, rr_worker.sh).
- harness checks (what each uses for release timing and start):
  - PULSE backward: the production run path (`lpdm.main._run`), so decision 0036's release node
    and 0037's start are production's. The forward tracer starts from the Eulerian Gaussian at
    emission (the theorem's start; kept). With 0036 the backward samples the 1-h receptor window
    at the 61 step boundaries with trapezoid weights in expectation (uniform release times, nearest
    node, the window's ends on the grid), so the matching forward is `forward_trap`, not
    `forward` (the at-or-before sampling of the old rule). `run_pulse.py --table --fwd trap|left`
    (default trap; superseded by FREEZE2, which always uses `a_trap`, on the merge). `--zero-start` no longer means u′ = 0 (initialize_state now draws ξ): help
    text says so. The paired change of the backward prediction does not involve the forward.
  - A6 moving-h: its own loop (`run_snapshot`), not `_run`. Releases are instantaneous at t_r,
    on a step boundary, so 0036 changes nothing (derived). Its start was the Eulerian draw with
    `sigma_last` = σ, which the first carry turns into g·σ(first step): the same law as 0037's
    ξ·σ(first step) (derived). Adapted anyway: `run_moving_h.py --production-start` keeps
    initialize_state's start for the backward runs (forward keeps the Eulerian draw); the RERUN
    runs use it.
  - HXREC backward: `_run`, so production timing and start; without `--eulerian-release` it is now
    the random start. Forward: Eulerian draw (unchanged).
  - Forward paths of PULSE and HXREC: the step and `main._advect_active_particles` are unchanged
    since those studies (only `initialize_state` changed, which they overwrite), so the old
    forward estimates stay valid in law (derived from the diff); the new forward runs are
    independent draws and are compared with the old ones as a check.
- done (08:45 UTC, measured): PULSE n32 seeds 0 and 1 (B 27.510 / 27.489 ppb; F trap 27.523 /
  27.399; F left 27.710 / 27.581: the left sampling is ~0.7% above trap, the size of the old
  rule's half-step bias). Remaining 35 jobs queued in `outputs/agents/RERUN/rr_jobs.txt`, run by
  three detached workers (`rr_worker.sh`, log `rr_queue.log`); ~4.5–5 h of wall time at 3 × 8
  threads. Tables when done:
  `run_pulse.py --table [--ref 64|128] --legacy-forward trap outputs/agents/RERUN/pulse`;
  `rerun_tables.py a6 outputs/agents/RERUN/a6/maps <old A6 v3_same/maps,v3_n32/maps>`;
  `rerun_tables.py hx outputs/agents/RERUN/hx --old <HXREC gpu> <HXREC eul>`.
- results (measured; all 37 jobs done; tables regenerated on the merged FREEZE2 tools,
  reproducing the coordinator-verified figures exactly; full tables in docs/VALIDATION.md §3,
  "Re-measured on the v0-physics candidate"):
  - PULSE (`run_pulse.py --table [--ref 128] --legacy-forward trap outputs/agents/RERUN/pulse`;
    the records predate provenance; the PR #89 archive reproduces with `--legacy-forward left
    outputs/agents/PULSE/cpu outputs/agents/PULSE/gpu`: +0.53/+0.37/+0.16/+0.08%). Backward, paired by seed, 6 seeds, 3 M per count:
    16 vs 64 −2.12% (95% −2.65 to −1.59); 32 vs 64 −0.64% (−1.23 to −0.05); 64 vs 128 −0.37%
    (−0.77 to +0.03); 32 vs 128 −1.00% (−1.40 to −0.61); 16 vs 128 −2.48% (−2.70 to −2.25).
    (B − F_trap)/F_trap +0.45, +0.54, +0.06, +0.32% (± 0.21%) at 16/32/64/128: within 0.6% at
    every count. Correction (coordinator's review of PR #93): the first regeneration pooled the
    legacy records' `forward` field, which is the left-rule sampling (pre-0036), and reported
    −0.22, −0.13, −0.60, −0.35%; `run_pulse.load_runs` now takes `forward_trap` from a record
    without provenance, labels it above the table, and refuses a legacy record without it
    (`test_legacy_pulse_record_takes_its_forward_from_forward_trap`). Backward numbers and paired
    changes were unaffected. `rerun_tables.py` checked: A6 reads sum ratios of instantaneous
    releases on step boundaries and HX reads steady-state forward means with no left/trap
    variant, so neither has the same mistake (derived from the record formats).
    Second correction (external review, PR-93-REVIEW.md): taking `forward_trap` for every legacy
    record broke the PR #89 archive, whose at-or-before release matches the left rule (+0.37% at
    32 became +1.04%). Legacy input now needs `--legacy-forward left|trap` (printed above the
    table); `left` uses `diagnostic_left_rule_forward`, or `forward` only when it differs from
    `forward_trap` (after 3421946 `forward` was already the trapezoid); both interpretations
    tested (`test_legacy_pulse_record_takes_the_declared_forward_sampling`). #89 → left,
    RERUN → trap. Wording: "converged" replaced by the 128-sub-step result (finest tested); the
    A6 plateau "did not reproduce" rather than "was noise".
  - A6 (`rerun_tables.py a6 outputs/agents/RERUN/a6/maps`): surface excess pooled over moving and
    steady +1.45% at 16 (3/9 runs failing), +0.68% at 32 (0/9), +0.78% at 64 (3/9), each ±0.39%.
    PR #88's 16→32 plateau (+1.78/+1.65/+0.24%, 5/4/1 fails, same tool) did not reproduce;
    sampling variability is a plausible explanation (paired by seed, 32 − 16 −0.78 points, 95%
    −4.73 to +3.18, review; the quadrature ± omits the moving/steady covariance from shared
    seeds). The 0/9 at 32 used `--production-start`; the slow test uses the default start.
  - HXREC near case (`rerun_tables.py hx outputs/agents/RERUN/hx --old <HXREC gpu> <HXREC eul>`).
    The HX JSONs predate the `backward_start` provenance field, so `rerun_tables.py` now reads
    them with its own `_legacy_load` (FREEZE2's `run_hx._load` refuses them) and labels the
    RERUN ones as the production random start (backward through `_run` at a73716b).
    Downwind (B − F)/F −2.69% at 32, −1.15% at 64 (zero start, old: −17.19 / −16.52%);
    upwind −1.92% / −1.64%. B 32 vs 64 paired over 2 seeds: downwind −1.07% ± 0.05%,
    upwind −0.42% ± 0.13% (1 d.o.f.). New forward against old: −0.06% to +0.53%.
  - Reading (derived): 32 sits about 1% below the 128-sub-step result, the finest count tested
    (−1.0% vs 128 on the pulse; about −1.1% vs 64 on the downwind patch, 2 seed pairs, 64 the
    reference); 64 vs 128 is another finite refinement; the 32-vs-64 interval crosses 1%; not
    shown inside ±1% under a strict
    whole-interval rule. Decision (Matt, 1 Dec 2026): keep 32 for v1 as a documented limitation;
    64 is the fallback; the turbulence-integrator study (post-v1) is the long-term fix.
- verified: smoke runs of all three harnesses (`outputs/agents/RERUN/smoke` in the main checkout);
  `rerun_tables.py` reproduces the old A6 table (+1.9/+2.0/+0.1% moving, 5/4/1 fails) and the old
  HXREC figures (−2.81/−16.52% zero start, −1.80/−1.36% Eulerian, 64 sub-steps) from the old JSONs.
- docs: decision 0027 ("Revised for v1": rerun pulse numbers, the about-1% statement, the
  strict-rule caveat, the acceptance, fallback 64, A6 rerun); docs/VALIDATION.md §3 (new
  subsection with the pulse, A6 and HX tables, code revision 910e002 / runs at a73716b);
  STATUS.md (Known follow-ups: the sub-step limitation).
- handoff: PR #93 ready for review. Branch merges agent/FREEZE 43626b5; conflicts in
  `run_pulse.py` and `docs/physics.md` resolved to FREEZE's versions (the RERUN `--fwd` option
  is dropped: FREEZE2 always uses `a_trap`). RERUN-specific changes kept: `rerun_tables.py`,
  `run_moving_h.py --production-start`, its test hook, this file.
- proposed follow-ups:
  - The A6 slow test's imperative xfail at 32 sub-steps (decision 0027) was motivated by
    PR #88's 4/9 fails at 32; on the candidate code 32 had 0/9. Whether to keep the xfail is
    for the A6 owner; not changed here.
  - (resolved by FREEZE2, merged here) `tests/test_reciprocity_pulse.py` now compares with
    `a_trap`.
- reference issues: none
- incidents:
- question:
- handled:
  - in-session: 2026-12-01 coordinator: RERUN task.
  - in-session: 2026-12-01 coordinator: finish PR #93: merge FREEZE 43626b5, regenerate tables,
    record 32-sub-step limitation (Matt's decision), docs, mark ready.
