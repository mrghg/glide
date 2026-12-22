# OUTERSTEP — is the symmetric step converged at 60 s?

Study only: nothing under `src/` is edited; hooks live in `scripts/validation/combo/outerstep.py`
(inside the runner's process). Branch `agent/OUTERSTEP` from `origin/agent/NEARREC` (690adad);
draft PR against `agent/NEARREC`.

- Started 22 Dec 2026 06:56 UTC (`date -u`). **Final report due 12:56 UTC.** Draft PR due 08:26 UTC.
- Limits: 12 CPU threads, 30 GiB, 170 GPU-minutes (holds < 25 min, `gpu_hold.sh` only).
- Records: `outputs/agents/OUTERSTEP/` (main checkout); large files
  `/scratch/u6za/chxmr.u6za/OUTERSTEP/`.

## Committed before any run

Criterion, predictions, power and design: `docs/validation/outer-step-convergence.md` §1–3.
Two choices beyond the brief:
- Common random numbers across outer steps (the brief expects unpaired runs). Distribution
  unchanged; it is what makes 17 January decidable in the budget. Checked against
  production-stream records.
- The 10 m inlet is released with the 185 m one on 17 January (case `os17`).

## Log

- 07:07–07:20 H1 (`os17` seed 8001: SYM 60/30/15, AV 60/15): 15 s runs fit (12.6 min with five
  sharing the GPU), so 24 h for every case. Member correlation across steps with common random
  numbers 0.92 near the receptor at 185 m (0.0–0.2 with the production stream, COMBO).
- 07:22 Idealised case `interior_strong` added after `interior` showed a SYM error below its noise
  (< 0.02% at 120 s): post hoc, to make the order readable.
- 07:22–10:18 H2–H7; 10:34–10:46 COST; 10:47–10:57 H8 (AV at 30 and 15 s on `tacn29` 9001 and
  `mhd25d` 9501, added after the first results).
- 09:43 Column runs done; `interface` repeated with six times the particles (seed 9902, post hoc,
  the first was too noisy for an order).

## Result (page sections 4–9)

- SYM at 60 s meets the committed criterion in all six receptor-cases (54 of 54 core entries).
- AV at 60 s does not in three: Tacolneston 185 m on both nights, Mace Head by day.
- SYM's order is not measurable on real meteorology (its error is too small); it is 2 in the
  idealised column with neither boundary in play.

- Open: +1% in mean height at 60 s in the shallow idealised layer, shared by both orders (page §5, §9).

## Independent review (22 Dec, `outputs/agents/OUTERSTEP/review/REVIEW.md`)

Sound with corrections, wording and omissions only; all nine applied. Mine to own: the first version left
out the mean-height result above, quoted the 17 January bound with a factor of 2 instead of 2.57
(0.59%, now 0.75%), called two control-case departures real on member errors alone, and gave
"about 2" for the boundary-layer top without the moment's 1.36. No verdict on `symmetric` changed; with the
stricter factor one `advect_first` core entry goes from adequate to unresolved.

## GPU time (wrapper log, start to end)

| hold | runs | minutes |
| --- | --- | ---: |
| H1 | `os17` 8001: SYM 60/30/15, AV 60/15 | 12.8 |
| H2 | `os17` 8101: SYM 60/30/15, AV 60/30/15; 8001 AV 30 | 18.6 |
| H3 | `tacn29` 9001, `mhd25d` 9501: SYM 60/30/15, AV 60 | 20.7 |
| H4 | `os17` 8201, `tac10d18` 9701: the same four | 20.3 |
| H5 | `tacn29` 9101, `mhd25d` 9601: the same four | 20.1 |
| H6 | `os17` 8301, `tac10d18` 9801: the same four | 20.0 |
| H7 | `os17` 8401, 8501: the same four | 21.4 |
| COST | SYM 60/30/15 × 3, alone, phase timers, 3 h | 11.5 |
| H8 | `tacn29` 9001, `mhd25d` 9501: AV 30/15 | 10.3 |
| total | | 155.7 of 170 |

## Reused records (read only)

COMBO's on4 records: masks (seeds 3001, 3601, 3801, 3501, 3401) and the stream check (3001, 3051,
42, 3801, 3501, 3401). None enters an error against the reference. The met caches under
`/scratch/u6za/chxmr.u6za/` were read, never written.

## Incidents and own mistakes

- The idealised case `both` first used an h gradient of 3 m per km, which let h fall to about 20 m;
  a small trial (500 particles per member, output discarded) showed it before the criterion was
  committed and the gradient was changed to 1. That trial looked at the column set-up only.
- The met prefetch was started in the foreground and passed the shell's time limit; it finished in
  the background with no cache misses.
- The cost records have `phase_timers: null`; the timings come from the hold's log.
- The prediction of a +0.1 to +0.6% over-count at the surface inlets was wrong (page §8).

## Not run

TF, 240 levels, other months and sites, horizons beyond 24 h, the compiled path, other sub-step
lengths, SYM at 7.5 s on real meteorology. Commands: page §10 with another `--case`, `--seed` or `--split`;
a step below 15 s needs a change to the runner (whole seconds; the common numbers have 15 s ticks).
No test suite was run: nothing under `src/` or `tests/` changed.
