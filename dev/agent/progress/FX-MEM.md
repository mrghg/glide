# FX-MEM — run_metadata.json records the true device memory peak

- status: PR OPEN (draft; number in the PR)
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
- verified: see the PR (measured: new tests fail on the old code; CUDA smoke).
- handoff: earlier device "peaks" from run_metadata.json / benchmark.py (A1, WM, FIXREGEN,
  CONVMEM, benchmark tables) under-report; figures read from the log's `peak=` are fine.
- proposed follow-ups: `peak_rss_bytes` is also a sampled VmRSS; VmHWM (or ru_maxrss) would give
  the process high-water mark. Decision records 0029 (1.51 vs 1.42 GiB) and 0034 (1.01 vs 0.98
  GiB) quote device peaks whose source (log or metadata) was not checked here.
- reference issues: none
- incidents: run_metadata.json's `peak_device_allocated_bytes` under-reported the device peak ~4x
  since it was introduced (sampled current allocation, not the high-water mark); caught by
  CONVMEM's probe comparing `max_memory_allocated` and noted by FIXREGEN; fixed here.
