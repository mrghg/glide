# RERUN — the three reciprocity studies on the v0-physics candidate

- status: IN PROGRESS (runs queued on CPU)
- queue: A (coordinator's RERUN task, 1 Dec 2026)   model: claude-opus-5-5   branch: agent/RERUN
  (from agent/FREEZE 910e002, the head when the task started; merged agent/PULSE-followups 8928dfc,
  PR #92, and agent/A6-hx e292fff, PR #90)
- started: 2026-12-01   updated: 2026-12-01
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
    (default trap). `--zero-start` no longer means u′ = 0 (initialize_state now draws ξ): help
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
  `run_pulse.py --table [--ref 64|128] [--fwd trap|left] outputs/agents/RERUN/pulse`;
  `rerun_tables.py a6 outputs/agents/RERUN/a6/maps <old A6 v3_same/maps,v3_n32/maps>`;
  `rerun_tables.py hx outputs/agents/RERUN/hx --old <HXREC gpu> <HXREC eul>`.
- verified: smoke runs of all three harnesses (`outputs/agents/RERUN/smoke` in the main checkout);
  `rerun_tables.py` reproduces the old A6 table (+1.9/+2.0/+0.1% moving, 5/4/1 fails) and the old
  HXREC figures (−2.81/−16.52% zero start, −1.80/−1.36% Eulerian, 64 sub-steps) from the old JSONs.
- docs:
- handoff:
- proposed follow-ups:
  - `tests/test_reciprocity_pulse.py`: `PulseComparison` (slow and quick tests) still compares
    with `forward.a_left`; after 0036 it should use `a_trap` (~0.7% difference), and the module
    docstring still says production starts at u′ = 0 and at the boundary at or before release.
- reference issues: none
- incidents:
- question:
- handled:
  - in-session: 2026-12-01 coordinator: RERUN task.
