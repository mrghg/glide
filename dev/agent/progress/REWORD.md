# REWORD: bring the merged validation pages into line with the 20 December findings

Documentation only. Branch `agent/REWORD` from origin/main 369e676 (21 Dec 2026,
16:36 UTC). No `src/`, `tests/`, `scripts/` or fixture change; no GPU; no model run.

Findings to propagate (owning pages: docs/validation/standard-errors.md (SECHECK),
substep-error.md "The 64-sub-step offset" (HKLOOSE), docs/VALIDATION.md §3 A6TABLE
subsection, grid-sensitivity.md §7 (CONVDAYS), all-options-on.md (ALLON), decision 0043):
(a) pooled-over-nights SEs too small by 1.5–2.2; within-case member SEs sound (λ̂ 1.04,
0.78–1.30). (b) seed 42 at TAC 185 m +0.32% ± 0.12% high for 32/128. (c) the "185 m
residual" is not established as a sub-step error; "88–89%" is a point estimate.
(d) 64-sub-step offset = seed-42 realisation. (e) tolerance table is a noise bound; fewer
than 32 sub-steps not shown to suffice. (f) 12 within-case entries at z 2.0–2.6 are best
estimates. (g) reciprocity: 0.938→0.894 seed scatter; sums 16/40 → 1/40 with the half kick,
cell failures remain at surface receptors (mostly step order); `[straddling_stencil]` no
power; a perfect model fails 7.5–14% of single-seed runs. (h) convection option: grid
difference larger with it in 8 of 18 entries; creates −1.09% ± 0.08% at MHD 29 Jan; the
remainder is mostly the level-assignment rule (0.48–0.89, two days, one seed); footprint
correctness not shown; 240-level production not a converged reference. (i) the CUDA golden
fixture is compiled-path; an eager comparison fails by design.

One more conflict found in the inventory (not in the brief's list): CONVDAYS (§7), ALLON
and 0043 quote an interim SECHECK reading, "member SEs at TAC 185 m 1.5–2 times too small"
(λ̂ 2.0, two seeds per night). SECHECK's merged page (owner) withdraws it: with six new
seeds per night λ̂ 0.99 (0.63–1.67); the excess was seed 42 drawing high. Treated as (a').

## Inventory (before editing; C = correct in place, A = dated note beside it, L = leave)

| # | file:line (at 369e676) | statement | finding | treatment |
|---|---|---|---|---|
| 1 | substep-error.md:20-24 | Summary: +1% to +3.7% against 128 on six nights | b | C (summary) |
| 2 | substep-error.md:32-36 | Summary: reciprocity sum 0 of 27 vs 11 of 27 | g | C |
| 3 | substep-error.md:36-42 | Summary: pooled/single-case not resolved; 64 offset | a,c,d,e | C (add residual) |
| 4 | substep-error.md:49-53 | Summary: convective_above_h seed fluctuation | g | L (agrees) |
| 5 | substep-error.md:129-147 | real-night table, "+0.3–0.4% left at the 185 m inlet" | b,c | A |
| 6 | substep-error.md:183-184 | order over ten TAC rows 3.24 ± 0.19, 1.16 (1.04–1.28) | a | A |
| 7 | substep-error.md:314-319 | straddling stencil: no power because fault shared | g | A |
| 8 | substep-error.md:331-337 | sums 11/27 → 0/27; "6 of 27 close to chance" | g | A |
| 9 | substep-error.md:401-405 | pooled 8-case row, ±0.04–0.06 as independent | a | A |
| 10 | substep-error.md:411-418 | tolerance each count would meet | e | L (already "a noise bound") |
| 11 | substep-error.md:420-427 | pooled per-count table | a | A (with 9) |
| 12 | substep-error.md:459-464 | H0 refuted, 3.3 SE | a,c | A |
| 13 | substep-error.md:488-493 | "SECHECK does not exclude up to about 2.2" | a' | A |
| 14 | substep-error.md:770-772 | inflation up to 2.2; TAC 185 m optimistic 1.5–2 | a' | A |
| 15 | substep-error.md:793-797 | 10–18 cases if SE optimistic by 1.5–2 | a' | A (with 14) |
| 16 | substep-error.md:720 | SECHECK "on its branch, under review" | — | L (dated history) |
| 17 | VALIDATION.md:115-117 | §3 intro: every analytic test has teeth | g | C |
| 18 | VALIDATION.md:228 | companions fail incl. straddling stencil | g | C |
| 19 | VALIDATION.md:2196-2220 | §6 reciprocity at the defaults: the 16-sub-step state | g | C |
| 20 | VALIDATION.md:2387-2392 | §8 tolerances: CUDA static path | i | C |
| 21 | VALIDATION.md:2795-2808 | §11 A5A-GRID: no run with both corrections | h | A |
| 22 | VALIDATION.md:2836-2852 | §11 88–89%; +0.3–0.4% left; interface not excluded | b,c | A |
| 23 | VALIDATION.md:2857-2873 | §11 reciprocity 0/27 vs 11/27 | g | A |
| 24 | VALIDATION.md:2874-2878 | §11 grid +0.2% to +1.0% (one case) | h | A |
| 25 | VALIDATION.md:2911-2917 | §11 SECHECK summary: TAC 185 m undetermined, 1.5–2.1 | a,b | C (owner: standard-errors.md) |
| 26 | VALIDATION.md:2344-2350 | §8 banner "count may move to 32" | — | L (stale, outside a–i) |
| 27 | grid-sensitivity.md:10-12 | intro: §7 two more days of four | h | C |
| 28 | grid-sensitivity.md:34-37 | marginal entries | f | A (list the 9 of 12 on this page) |
| 29 | grid-sensitivity.md:39-74 | "In short": no run with both; cloud diagnosis | h | C (summary) |
| 30 | grid-sensitivity.md:186 | placement "Flagged, not fixed" | h | A |
| 31 | grid-sensitivity.md:242-243 | no particle run with both corrections | h | A |
| 32 | grid-sensitivity.md:285-300 | offline cloud diagnosis explains remainder | h | A |
| 33 | grid-sensitivity.md:353-407 | §5 options 3 and 4 | h | A (one note) |
| 34 | grid-sensitivity.md:480-489 | §6 cause argued; option 4 the remaining step | h | A |
| 35 | grid-sensitivity.md:565-569 | §7 SECHECK λ̂ 2.0 (1.1–5.7) at TAC | a' | A |
| 36 | grid-sensitivity.md:692-698 | second seed "factor of about 2" | a' | A |
| 37 | grid-sensitivity.md:768-771 | 18 Jan night "about 2 SE" with factor 2 | a' | A |
| 38 | grid-sensitivity.md:801-828 | four-day "worse in 6 of 12" | h | A (six days: 8 of 18) |
| 39 | grid-sensitivity.md:1102-1105 | "3.7 SE with SECHECK's factor of 2" | a' | A |
| 40 | grid-sensitivity.md:1153-1154 | "SECHECK's factor for pooling" | a' | A (with 39) |
| 41 | convergence.md (whole) | +3.41% ± 0.35% seed 42, TAC 185 m | b | L (generated, "do not edit by hand"; qualified in 0038, VALIDATION §11) |
| 42 | physics.md:1551 | §8 sub-step row: no dependence resolved 8–64 | a,c,e,g | C |
| 43 | physics.md:1555 | §8 convection row: one case | h | C |
| 44 | turbulence.md:713-715 | n_substeps "within about 1% of the converged limit" | — (0027) | C |
| 45 | turbulence.md:724-733 | drift_displacement | e | C |
| 46 | convection.md:476-487 | §6 option: operator-level evidence only | h | C |
| 47 | README.md:65 | mass_consistent_layers row | h | C |
| 48 | README.md:227-237 | drift_displacement | c,e | C |
| 49 | README.md:250-283 | rng_streams removes seed sharing | a | C |
| 50 | STATUS.md:8,19,21,217-235,293-382 | dated 18 Dec; A5/A5a/A5b, A6, convection, grid | all | C |
| 51 | 0027:93-95 | footprint converged between 8 and 16 | (A5) | A |
| 52 | 0038:236-259 | Qualified 19 Dec: 88–89%, residual, interface, one case | b,c,h | A |
| 53 | 0041:80-97,145-148 | remainder argued from diagnosis; two cases; −0.7% to −6% | h | A |
| 54 | 0042:14 | 88–89% on two real nights | c | A |
| 55 | 0042:43-45 | 10–18 cases if SE optimistic 1.5–2 | a' | A |
| 56 | 0042:69-73 | sums 11/27 → 0/27 | g | A |
| 57 | 0042:112-122 | the +0.2% residual | b,c | A |
| 58 | 0042:127-129 | straddling: fault shared | g | A |
| 59 | 0043:27,32,175,181,241-243,268-270 | within 0.3%; SECHECK caveat | a',b,e | A |
| 60 | all-options-on.md:44,48-51,57 | Summary: SECHECK caveat; within 0.3% | a',b | C (summary) |
| 61 | all-options-on.md:493,588,617,717 | body: SECHECK caveat | a' | A |
| 62 | all-options-on.md:725-732 | eager CUDA vs compiled fixture | i | L (agrees) |
| 63 | 0028–0037, 0039, 0040 | searched | — | L (nothing affected) |

Found while editing (added to the inventory):

| # | file:line (at 369e676) | statement | finding | treatment |
|---|---|---|---|---|
| 64 | substep-error.md:474-475 | replicates: distinct seeds "or `rng_streams: independent`" | a | A |
| 65 | substep-error.md:553-554 | the same, for future replicates | a | A |

## Outcome (21 Dec 2026)

65 entries: 20 corrected in place, 38 annotated ("Qualified, 21 Dec 2026"), 7 left.
Two short inline pointers added in 0038 (body lines 211 and 242) to the new note, and one
in substep-error.md (the "10–18" cases), so each superseded number sits near its note.
Checks: links 55 added, 0 bad (own script, GitHub slugs); `check_docs_math.py` problem
counts unchanged on every touched file (VALIDATION 49, physics 49, convection 7, 0027 5,
turbulence 2, others 0); no regenerate command touched; superseded-number greps: every
hit is next to a note, on the owning page, or a different quantity (list in the PR body).

## Incidents

- My own slips, caught before commit: (1) STATUS and 0038 first said convection carries
  the grid error "not at night"; grid-sensitivity §7 says mixed at night (all of it on
  19 Jan). Fixed. (2) The VALIDATION §8 note first named `compare_golden.py` as the
  source of the mismatch notes; the ALLON page does not name the script. Reworded to what
  the page says. (3) physics.md first rounded the 95% upper bounds to "+0.35–0.4%"; the
  page says +0.4% at 8 and +0.34% at 32. Fixed. (4) A §11 note in VALIDATION.md was first
  inserted mid-bullet; moved to the bullet's end. (5) A new STATUS line had `moving-$h$`,
  which the math checker flags; reworded.
- Fresh-context review of 51aa26c (an Opus agent, read-only, told to check every added
  number and claim against the owning pages) found no unsourced number. It did find
  ten claims that overstated their source, and three contradictions within a page;
  all are fixed in the next commit:
  - "most of the remainder is the assignment rule" (the page: that holds on 17 Jan only;
    0.48–0.89 is a share of the swap's change);
  - "remaining cell failures at the surface receptors" (3 of 7 are above h, chance);
  - physics "near-surface sum 1/40 vs 16/40" (that is the all-receptor sum);
  - "pooled seed-42 statements" (only the half-kick ones fall below 2.3σ);
  - the 64-sub-step offset stated as certain ("best read as");
  - STATUS "a first-order error" (the page says "most of it"); the closure test is one day;
  - the SECHECK marginal entries are "2σ as stated, not at λ 1.30";
  - an "every entry over six days" comparison derived by me, not stated by the page
    (removed);
  - "four small changes" (0043 §1 lists five; ALLON says four: now "(0043 §1)");
  - grid-sensitivity "In short (this case)" heading/Scope vs six-day bullets, and the
    superseded summary text not preserved (dated note added quoting it);
  - 0038 body still called the interface "not excluded" (inline pointer added).
