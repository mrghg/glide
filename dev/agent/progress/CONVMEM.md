# CONVMEM — convection memory at scale (chunk the transition matrices if needed)

- status: PR OPEN #85
- queue: A (ad-hoc, approved by Matt 2026-11-29)   model: claude-opus-5-5   branch: agent/CONV-memory
- started: 2026-11-30   updated: 2026-11-30
- plan: measure peak device memory, convection time per event and the occupied firing
  columns per event on configs/ab_multisite_perf.yaml (40 levels) and an 80-level
  variant, with scripts/agent/convmem_probe.py; estimate the worst case analytically;
  chunk `transition_matrices` over columns only if memory > 20% of the device or
  convection > 10% of wall; benchmark against the A1 baseline (0.125 fp/s).
- done:
  - scripts/agent/convmem_probe.py (per-event U, firing columns, GPU-synchronised
    peak memory and time of transition_matrices / maybe_convect) and
    scripts/agent/convmem_micro.py (synthetic U x Z sweeps, chunked-vs-unchunked check).
  - Measured on main (124e9ad): ab_multisite_perf, 40 levels: U median 9,227, max 28,292
    per event; 50% of 150,974 columns fire (max 81,742); transition_matrices peak
    3.38 GiB = 10.0 float64 [U,Z,Z] units; run peak 4.22 GiB; convection 34.2 s (2.6%).
    The whole-event peaks (`mc_peak_bytes`) in ref40/lev80 events.jsonl are LOWER BOUNDS:
    that probe version reset the CUDA peak inside the event (Codex review of #85; fixed
    in the probe since). The matrix peaks (`tm_peak_bytes`) and the run peak are exact.
    80 levels (A01 model.yaml, one batch of 1.44M particles, vertical_levels 80;
    run stalled after 117 of 144 events, see incidents): U max 28,653, peak 13.68 GiB
    (14.3% of 95.6 GiB).
  - Derived worst case (all firing columns occupied, 10·U·Z²·8 B): 9.7 GiB at 40 levels,
    39 GiB at 80 (41% of device), 114 GiB at 137 (exceeds the device); every EUROPE
    column at 80 levels 72 GiB. Host memory on the CPU path scales the same way.
  - Implemented: `transition_matrices` builds in chunks of at most
    TRANSITION_CHUNK_ELEMENTS (2^25) // Z² columns, the last shorter (padding to a
    fixed shape dropped after review: not compiled, and up to 2x matrix time),
    `chunk_columns` < 1 raises; Courant diagnostics recorded once per event over the real columns only;
    `rate` released before the exponential (10 -> 9 units).
- verified:
  - CPU suite (6 threads, 22.8 min): 821 passed, 39 skipped, 0 failed
    (outputs/agents/CONVMEM/cpu-suite-ce28472.log). The 14 new tests all pass, so
    the skip count is main's.
  - Bit-identity: CPU test over 3 applications x 2 dtypes x both directions (tests);
    GPU micro chunked == unchunked exactly at U = 5k/20k/60k/151k, Z = 40 and 20k, Z = 80
    (outputs/agents/CONVMEM/micro_chunked*.jsonl); end to end on CPU, the smoke config
    (2,000 particles, 4 h) with chunks forced to 3 columns gives identical footprints
    and endpoints to main (outputs/agents/CONVMEM/e2e/).
  - GPU micro peak, main -> chunked: Z=40 U=150,974 18.05 -> 3.16 GiB; Z=80 U=60,000
    28.65 -> 3.68 GiB; Z=80 U=150,974 (main would be ~72 GiB) 5.85 GiB; time equal or less.
  - Benchmark ab_multisite_perf, GH200, GLIDE_COMPILE=1, synced timers: chunked
    1,238.4 s, 0.1163 fp/s, batch peak 3.27 GiB (outputs/agents/CONVMEM/chunk40.bench.md);
    main with probe 1,332.6 s, 0.1081 fp/s (ref40.bench.md; met_fetch +69 s, node I/O);
    WM n16 baseline at 0805be9 1,239.1 s, 0.1162; A1 0.1248 (before 16 sub-steps).
  - Golden fixtures not compared: they predate WM/A2 and are due to be regenerated
    (WM hand-off); bit-identity was checked against main directly instead.
  - Graph capture: not affected (convection runs outside the compiled step); the
    chunk40 log shows compiles=2 as before.
  - After dropping the padding (3c08666): GPU micro peak unchanged (Z=40 U=150,974
    3.16 GiB, bit-identical; Z=80 U=60,000 3.68 GiB, U=150,974 5.85 GiB;
    outputs/agents/CONVMEM/micro_nopad_3c08666.jsonl); convection tests 87 passed.
  - Codex review of #85 (script fixes): probe event peak now spans the inner reset
    (simulated-allocator tests: matrices +80, event +400, run 500 as the reviewer's
    case); CPU micro runs each case in a fresh process and samples current RSS (the
    old ru_maxrss growth read 0 for a repeated build: the `import torch` transient is
    above small builds); `--compare` exits 1 on a mismatch, max error computed in
    column chunks only on a mismatch (planted-mismatch test). CPU, U=60,000, Z=40,
    fresh process: build peak main 7.46 GiB, chunked 3.30 GiB
    (outputs/agents/CONVMEM/micro_cpu_freshproc.jsonl).
- docs: docs/convection.md §1 (memory at scale); STATUS.md performance bullet.
- handoff: Suggested PROGRESS.md line: convection transition matrices chunked over
  columns (bit-identical); convection 2.9% of wall on ab_multisite_perf.
- proposed follow-ups:
  - The float32 [U, Z, Z] result itself is the next limit (10.6 GiB for every EUROPE
    column at 137 levels): gather only the rows the particles use, or redistribute per chunk.
  - run_metadata.json's `peak_device_allocated_bytes` (and benchmark.py's "peak GPU
    allocated") is the max of sampled current allocations, not torch's peak: it reads
    0.74 GiB on runs whose real batch peak is 3.3 GiB. Use max_memory_allocated per batch.
- reference issues: none
- incidents:
  - run_metadata "peak GPU allocated" under-reports transient peaks (0.69-0.74 GiB
    reported vs 3.3-4.2 GiB real), so earlier benchmark tables (A1, WM) understate GPU
    memory; caught by this task's probe comparing torch.cuda.max_memory_allocated.
  - Own mistake: the first probe run failed after 6.5 min (wrapper took positional
    args; main passes keywords); caught by the run log, fixed, tested on CPU first.
  - Own mistake: a queued follow-on run keyed on a stale "end ref40" marker in
    runs.txt and would have run alongside ref40; caught before it took the lock, stopped.
  - The 80-level run stalled with no log output from 08:57 and its `timeout` (25 min)
    could not end it until 09:22, so the GPU lock was held 43 min instead of < 25;
    likely an uninterruptible I/O wait. Later runs use `timeout -k`.
- handled:
  - in-session: 2026-11-30 the first session died ~2 min in with nothing committed; resumed on a new node
  - in-session: 2026-11-30 Codex review of #85: fix the probe's nested resets, the CPU RSS metric, the compare exit status, and the PR text; done
  - in-session: 2026-11-30 review of #85: drop last-chunk padding, chunk_columns < 1 raises, merge origin/main (#82); done in 3c08666
  - in-session: 2026-11-30 coordinator asked for the state of the runs (queued behind NSUB/HTURB) and an armed until-Monitor; done
