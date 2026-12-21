# COMBO — the four options with the current and the symmetric step order

A study (no default changed, no fixture regenerated, nothing under `src/` edited). Task from
the coordinator, 21 Dec 2026; the external review `PR-108-114-REVIEW.md`, first finding.
Branch `agent/COMBO` from `origin/agent/SPLITORDER` (3afd5d6) with `origin/main` (369e676)
merged in (merge commit 0229f44; no conflicts: SPLITORDER already contained 369e676).
Draft PR against `agent/SPLITORDER`.
Started 2026-12-21 15:33 UTC (`date -u`). **Final report due 2026-12-21 23:33 UTC.**
Limits: 16 CPU threads, 36 GiB host, one 240-level job at a time (none planned),
4 GPU-hours (holds < 25 min under `flock` + `timeout -k`, each job's own exit status logged).

Detail: docs/validation/options-and-step-order.md (§1 code reading, §2 expectations, §3
budget, written before any run). Runner `scripts/validation/combo/runner.py`.

## Expectations, committed before any GPU run (summary of the page's §2)

- Interaction I = (SYM/AV − 1)_on4 − (SYM/AV − 1)_off on jan17 (MHD, TACd, TACn) and jan25n
  (MHD, TACn), 24 h, seed 42, against SPLITORDER's post-fix records: |I| ≤ 0.15% on totals,
  ≤ 0.3 km on the first moment, all within 3 SE. Interaction = > 3 SE recurring (≥ 2 SE,
  same sign) in a second receptor-case or on3; or per-cell rms of I beyond noise > 0.5%.
- Part 3 (own seed per case, 48 h, all four on): SYM − AV 0–40 m ≤ 0.6% (TAC 185 m night,
  positive), ≤ 0.25% elsewhere; moment ≤ 0.3%; per-cell systematic rms 0.3–1.0%; localized
  source at the receptor 1–3% at TAC 185 m night, < 1% at surface receptors and upwind.
- Pairing r ≥ 0.9 unless the convection draw count differs (nights, non-convective day).
- Part 4: 32 within 0.3% of 128 under SYM; D = r_SYM − r_AF within 3 SE, |D| ≤ 0.2%.
- Part 2: failures only expects-default / old-reference; compiled SYM+all4 one graph,
  completes; compiled ≈ eager within seed noise; parity within ~2 SE; default CUDA golden
  bit for bit.
- Part 5: half alone in the harness; mirror and SYM:SYM agreement ≈ 0.92 at the surface,
  ~0.02 below the null 0.943; straddling stencil undetected under every ordering (cause to
  be tested: joint selection vs the fault being in both directions).

## Cases and seeds (each case its own seed, ≥ 48 apart; arms of a case share it)

| case | receptor, release | seed |
| --- | --- | --- |
| tacn17 | TAC 185 m, 06 UTC 17 Jan (stable night) | 3001 |
| tacn25 | TAC 185 m, 06 UTC 25 Jan (stable night) | 3101 |
| mhd19 | MHD 10 m, 13 UTC 19 Jan (convective day) | 3201 |
| mhd15 | MHD 10 m, 13 UTC 15 Jan (convective day, CONVDAYS S_M) | 3301 |
| tac10d18 | TAC 10 m, 13 UTC 18 Jan (day, CONVDAYS S_T) | 3401 |
| mhd25d | MHD 10 m, 13 UTC 25 Jan (CONVDAYS N, least convective) | 3501 |
| jan17, jan25n | SPLITORDER's cases (interaction replicas) | 42 (as the reused records) |
| sub17n, sub17d | TAC 185 m, TAC 10 m, MHD 10 m, 06 and 12 UTC 17 Jan, 12 h | 3601, 3701 |

## Status

- [x] branch, merge, links (the two permitted stores, individually), runner, expectations
- [ ] draft PR
- [ ] GPU holds (log: `outputs/agents/COMBO/gpu/gpu_holds.log`)

## Incidents

- 15:4x UTC: my first CPU met-cache prefetch launched ten cases into one output directory;
  `run_realmet --prefetch` names its run by hours and seed only, so they collided. I stopped
  them by PID and relaunched each into its own directory. No met data written in error.
