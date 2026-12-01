# FX-MEM — run_metadata.json records the true device memory peak

- status: PR OPEN #94 (draft)
- queue: A (coordinator follow-up, 1 Dec 2026)   model: claude-opus-5-5   branch: agent/fix-peak-memory
- started: 2026-12-01   updated: 2026-12-01
- plan: `MemoryStats` took the max of `torch.cuda.memory_allocated()` sampled at the log and
  guard steps, so `peak_device_allocated_bytes` missed the transients inside a step (0.7-0.85
  GiB recorded on runs whose batch peaks were 3.3-4.2 GiB; FIXREGEN, CONVMEM). Record the
  allocator's high-water mark instead, max over batches, read before each per-batch reset; no
  host sync in the hot loop; null off CUDA. Test with a scripted allocator that fails on the old
  code; one CUDA smoke run under the GPU lock.
- done:
  - `src/lpdm/main.py`: `_device_peak_bytes` (`max_memory_allocated` / `max_memory_reserved`,
    host-side counters, CUDA only) and `_reset_device_peak`; `MemoryStats.record_device_peak`
    folds the high-water marks into the run peaks; called before each batch's reset, at each
    `observe` (log / guard steps, already off the hot path; so a guard abort records the batch's
    peak so far) and before the final metadata. `peak_device_allocated_bytes` /
    `peak_device_reserved_bytes` are now the high-water marks; null (not 0) on CPU and MPS.
    New `runtime.peak_device_memory_source` = `allocator_high_water_mark` (null off CUDA) marks
    the new semantics. The sampled max is dropped: nothing read it (the guards compare the
    current sample, which `observe` still returns).
  - `scripts/agent/benchmark.py`: carries the source key; metadata without it is labelled
    "GPU allocated / reserved, largest step sample (under-reports the peak)", not "peak".
    `make_golden.py` copies the source key into the manifest.
  - Tests: `test_main_runtime.py` (scripted allocator, 2-batch run, `log_every_steps` 0 and 1;
    guard abort records the batch peak; null on CPU); `test_golden_harness.py` (benchmark label).
  - Docs: architecture.md (what run_metadata.json records about memory); VALIDATION.md (the
    benchmark table's row relabelled, the device-memory paragraph says fixed and which earlier
    figures under-report).
- verified (measured):
  - The four new runtime tests fail on the old `main.py` (patches with `raising=False`): e.g. the
    guard test records 858993459 (the 0.8 GiB sample) instead of 3650722201 (3.4 GiB).
  - `tests/test_main_runtime.py tests/test_main_config.py tests/test_golden_harness.py
    tests/test_convmem_scripts.py`: 221 passed, 2 skipped (CPU). ruff clean.
  - CUDA smoke (`configs/smoke_mhd_single_release.yaml`, GH200, GLIDE_COMPILE=1, under
    gpu.lock; `outputs/agents/fx_mem/smoke_cuda.log`, `smoke_cuda/run_metadata.json`):
    `peak_device_allocated_bytes` 1.011 GiB, the log's batch `peak=1.01 GiB`; reserved 1.137 GiB
    (log, batch end: 1.14). The pre-fix CUDA smoke fixture run (FIXREGEN regen-cb6223f) recorded
    0.497 GiB against the same log `peak=1.01 GiB`. Wall 20:58 (shared node, cold compile).
    The zarr "Event loop is closed" tracebacks at interpreter exit are pre-existing (also in
    FIXREGEN's parity logs); exit status 0.
- review (independent review of #94, 1 Dec): the fake allocator returned a phase's whole peak as
  soon as the phase began, and the largest peak was in the first of two batches, so reading the
  mark after the batch reset (F1) or dropping the final read (F2) still passed. Fixed: the fake's
  high-water mark is set to the current 0.8 GiB at each reset and rises to the batch's peak only
  when the batch runs (its particles are generated, after the reset); cases with the first and
  with the last batch largest (`log_every_steps=0`), plus one logged. Measured, planted in
  `main.py` one at a time: F1 (read after the reset) fails `[first-batch-largest]`; F2 (no final
  read) fails `[last-batch-largest]`; F3 (`observe` not folding the mark) fails the guard-abort test.
  `tests/test_main_runtime.py tests/test_golden_harness.py`: 114 passed (CPU); ruff clean.
- handoff: earlier device "peaks" from run_metadata.json / benchmark.py (A1, WM, FIXREGEN,
  CONVMEM, benchmark tables) under-report; figures read from the log's `peak=` are fine.
- proposed follow-ups: `peak_rss_bytes` is also a sampled VmRSS; VmHWM (or ru_maxrss) would give
  the process high-water mark. Decision records 0029 (1.51 vs 1.42 GiB) and 0034 (1.01 vs 0.98
  GiB) quote device peaks whose source (log or metadata) was not checked here.
- reference issues: none
- incidents: own: the first version of the new tests could not catch two of the wiring faults
  they were written for (F1, F2 above), because the fake allocator's peak did not grow during the
  batch; caught by the independent review of #94, fixed in the same PR.
  run_metadata.json's `peak_device_allocated_bytes` under-reported the device peak ~4x
  since it was introduced (sampled current allocation, not the high-water mark); caught by
  CONVMEM's probe comparing `max_memory_allocated` and noted by FIXREGEN; fixed here.
