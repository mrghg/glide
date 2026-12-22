# REFRAME: state every comparison against its reference, not against today's defaults

Documentation only. Branch `agent/REFRAME` from `origin/agent/REWORD` (5a9be5a, draft PR
#116). Started 22 Dec 2026 07:00 UTC; draft PR due 08:30; final report due 12:00 UTC.
No `src/`, `tests/`, `scripts/` or fixture change; no GPU; no model run.

Principles: (1) name the reference; never production as the implied standard; (2) give every
configuration's distance from it, the default's included; (3) word a correction as a
correction; (4) "how far outputs move if adopted" is a separate, labelled statement, not
evidence about correctness. Nothing is announced as decided.

References used: **WM** a well-mixed ensemble stays well mixed (known answer); **OPT240** the
convection option's own 240-level run, the best available reference for convection, neither
converged nor independent; **HALF128** the half kick at 128 sub-steps; **NULL** the exact
reciprocity null or the mirror. "Own run": a variant against its own finer run, which hides an
error both runs share.

Recomputed from existing records (`outputs/agents/REFRAME/reference_ratios.py`, output
`reference_ratios.md`; the arms of a case share seed and members, checked; paired member
jackknife): every distance to OPT240 (18 entries, six days) and HALF128 (six nights, one day).

The word "production": kept where it labels the default arm in study bodies, tables and
decision evidence. Summaries and description pages (README, STATUS, physics, turbulence,
convection, "Summary" / "In short") say "the default", since "production" reads as approved.

## Inventory (before editing; lines at 5a9be5a)

R = reframe in place, A = dated note beside it, L = leave.

| # | file:line | statement | reference now -> should be | treatment |
|---|---|---|---|---|
| 1 | convection.md:489-499 | "For footprints it is not shown ... lowers ... 8 of 18 ... creates" | production, own run -> WM, OPT240 | R; owner of the reasoning (new subsection of §6) |
| 2 | convection.md:451-453 | default raises 0–40 m by 2.5–3.4% per event | WM | L (right form); add the 10–40 m numbers in #1 |
| 3 | convection.md:511-522 | "An initially well-mixed ensemble therefore stays well-mixed" | unstated: the scheme's own layer masses -> WM | R (untrue of the default placement) |
| 4 | convection.md:320 | the matrix preserves a well-mixed ensemble | own layer masses | R (say so) |
| 5 | STATUS.md:24 | 32 sub-steps +1% to +3.7% above 128 | default's own 128 -> HALF128 | R |
| 6 | STATUS.md:26 | "+3.0%" at Jungfraujoch; option "effect on footprints is not validated" | unstated -> name it; WM | R |
| 7 | STATUS.md:222-261 | sub-step entry | own 128 -> HALF128 | R |
| 8 | STATUS.md:359-383 | "lowers the default ... 8 of 18 ... creates" | production, own run -> WM, OPT240 | R |
| 9 | STATUS.md:399-411 | four options "move default footprints by −2% to −6%" leads | production -> per-option reference | R; movement last, labelled |
| 10 | STATUS.md:81-88, 286-290 | PR #69: +48% against the old code | previous code | L (dated change notice; its WM evidence is beside it) |
| 11 | STATUS.md:320-358 | reciprocity | NULL | L |
| 12 | README.md:65 | "not validated ... larger with it in 8 of 18" | own run -> WM | R |
| 13 | README.md:227-240 | drift_displacement | WM named, size absent | R (add distance from HALF128) |
| 14 | physics.md:1551 | "+1% to +2.7% for production at 32" | own 128 -> HALF128 | R |
| 15 | physics.md:1555 | "lowers ... falls 4.79% ... 8 of 18 ... creates" | production, own run -> WM, OPT240 | R |
| 16 | physics.md:1462-1472 | trapezoid adds +11.66% | `endpoint`; scored against fine-time residence beside it | L |
| 17 | turbulence.md:713-715 | +1% to +3.7% above 128 | own 128 -> HALF128 | R |
| 18 | turbulence.md:730-740 | half removes the leading term | WM | R (add the default's distance) |
| 19 | turbulence.md:558 | stationary start lowers/raises rows | zero start; forward run cited beside it | L |
| 20 | VALIDATION.md:2195 | convection matrix "well-mixed-preserving" | own layer masses -> WM | R (untrue of the default placement) |
| 21 | VALIDATION.md:2159 | matrix test row | own layer masses | R (say so) |
| 22 | VALIDATION.md:2829-2846 | "raises ... 5%"; "8 of 18 ... creates" | production, own run -> WM, OPT240 | A |
| 23 | VALIDATION.md:2867-2880 | sub-step count, 32 vs 128 | own 128 -> HALF128 | A |
| 24 | VALIDATION.md:2923-2932 | grid: +0.2% to +1.0% from 240 | default's own 240 -> OPT240 | A |
| 25 | VALIDATION.md §3 (A6TABLE) | off/on against the exact null | NULL | L |
| 26 | grid-sensitivity.md:1-15 | head: option "remainder" | own run | R (say what R compares) |
| 27 | grid-sensitivity.md:55-113 | "In short": "falls by 4.8%", "8 of 18", "creates" | own run -> WM, OPT240 | R, old text quoted in a dated note |
| 28 | grid-sensitivity.md:174-204 | §2, §3 tables, production 40 vs 240 | own 240 | L; #27 and #33 say what the default's own 240 hides |
| 29 | grid-sensitivity.md:206-210 | no convection against production | labelled | L (attribution, not correctness) |
| 30 | grid-sensitivity.md:317-324 | "raises the default ... by about 5%" | placement-only run | A |
| 31 | grid-sensitivity.md:418-459 | §5 options: "increases the magnitude", "falls 4.8%" listed as costs; "changes the golden fixtures" | own run | A (one note at the head of §5) |
| 32 | grid-sensitivity.md:511-518 | "The default footprint changes" | production | A (a movement, not a correctness, statement) |
| 33 | grid-sensitivity.md:520-550 | "larger in magnitude than production's" | own run | A |
| 34 | grid-sensitivity.md:559-577 | 19 January | own run | A (with 33) |
| 35 | grid-sensitivity.md:687-722 | §7 tables, abs(R on) − abs(R prod) | own run | A at the head of the tables, with the OPT240 table |
| 36 | grid-sensitivity.md:851-857 | option's own change "larger than the 40-vs-240 error" | production | A |
| 37 | grid-sensitivity.md:873-903 | "Does the option make the grid error materially worse", 11 of 12 further from 240 production | own run and default's 240 | A |
| 38 | grid-sensitivity.md:936 | "does not remove the error, and reverses its sign" | own run | A (with 37) |
| 39 | grid-sensitivity.md:1153 | "does not make the grid error larger on this day" | own run | L (same measure; #35's note covers §7) |
| 40 | grid-sensitivity.md:1239-1259 | 29 January: the option **creates** a grid error | own run -> OPT240 | A |
| 41 | grid-sensitivity.md:1271-1276 | "How often the option is worse: 8 of 18" | own run | A |
| 42 | grid-sensitivity.md:1295-1298 | "not a fix for the grid error ... creates" | own run | A |
| 43 | all-options-on.md:12-16 | "how far default footprints move" leads | production | R (head) |
| 44 | all-options-on.md:50-55 | +2.0% to +3.7% in production | own 128 -> HALF128 | R (summary) |
| 45 | all-options-on.md:63-68 | total change; "all on is −0.7% to −0.9%" against production at 128 | production | R; labelled, points to its section |
| 46 | all-options-on.md:77-79 | "half moves the daytime ... by +1.0%" | production | R (missed expectation kept; daytime reference added) |
| 47 | all-options-on.md:81-99 | per-option balance: shares of the change lead; "fixture churn"; "the largest change ... least established" | production | R |
| 48 | all-options-on.md:424-446 | additivity, relative to off | off | L (additivity needs one baseline) |
| 49 | all-options-on.md:580-582 | production's +2.0% to +3.7% is gone | own 128 | A |
| 50 | all-options-on.md:608-632 | grid table; "back at production's +0.23%" | own run | A |
| 51 | all-options-on.md:634-641 | "further from production at 240 levels ... in 5 of 6" | default's 240 | A |
| 52 | all-options-on.md:643-716 | "How far default footprints move" | production | A at its head (label), A on the 128-sub-step reading at 699-704 |
| 53 | substep-error.md:20-24 | +1% to +3.7% against 128 | own 128 -> HALF128 | R (summary) |
| 54 | substep-error.md:139-151 | real-night table, production 32 vs 128 | own 128 | A, with the HALF128 table (owner) |
| 55 | substep-error.md:252-266 | interface test: option "further from 1 than production" | exact answer 1 | L (the criterion is pre-stated; the outcome stands) |
| 56 | substep-error.md:453, 871 | production +1.0% to +2.7% at 32 | own 128 | L (labelled; #54's note covers it) |
| 57 | standard-errors.md:250-330 | entries with their SEs | labelled | L (the page is about SEs) |
| 58 | 0038:113-125, 201-212 | 32 against 128; grid +0.2% to +1.0% | own runs | A (one note in the status section) |
| 59 | 0038:250-255 | "needs evidence that they share a limit, which does not yet exist" | — | A (that evidence, derived) |
| 60 | 0041:55-108 | "What turning it on changes" leads with footprint change; "8 of 18", "creates" | production, own run | A |
| 61 | 0041:157-162 | "more than the 40-vs-240-level error of either variant" | production | A (with 60) |
| 62 | 0042:38-40 | production +1% to +2.7% | own 128 | A |
| 63 | 0042:107-116 | further from 1 than production | exact answer 1 | L (as 55) |
| 64 | 0043:46-50, 177-189, 209-258 | movement leads; "for holding conv: the largest single change" | production | A |
| 65 | 0043:190-201, 236-241 | half "moves daytime footprints by +1.0%" | production | A (with 64) |
| 66 | 0027:88-107 | 32 is +1% to +3.7% above 128 | own 128 | L (qualified in #116; links to the owner) |
| 67 | 0028–0037, 0039, 0040 | changes against the previous code, labelled as such, beside a WM or analytic test | previous code | L |
| 68 | convergence.md | 40 vs 240, 32 vs 128 | own runs | L (generated; note 24 and 0038's cover it) |

Done as planned; 68 entries: 23 reframed in place, 25 annotated, 20 left. Differences from the
plan: 51 and 52 carry their notes inside the sections named; 0041 has its note in the evidence
list and one line in Status; 58 became two notes. The review added three places the inventory had
missed: the emission-pulse "about 1% below 128" (STATUS, turbulence.md, physics.md §8) now says
"the default's own 128". No run was made.

## Review and own mistakes

A fresh-context reviewer (22 Dec) recomputed the main tables from the raw records and found no
wrong number. It found wording errors of mine, all corrected:

- "The placement error drops out" of the default's 40-against-240 ratio: only the part common to
  both grids does (40–75% of the 40-level error; checked).
- "Partly cancelled": in 12 of the 13 deficit entries the default's placement error outweighs it.
- A sentence saying the evidence for conv is less mature had been dropped from all-options-on.md,
  and its balance read as a case for conv; both restored.
- "Mostly" dropped from the sub-step error the half kick removes; "converged reference" without
  its caveat (128 is borderline on the pre-stated credibility test).

Before that: the first recomputation used a half-kick diagnostic record as the default arm of the
17 January night. The identical columns showed it, and it was fixed before any number was used.

## Final phrase search

Remaining hits of the inventory's phrases: a dated original with a note beside it, or quoted in a
note (0041, 0043, VALIDATION.md §11, grid-sensitivity.md §3, §5–§7, all-options-on.md "Grid" and
"How far"); a labelled difference between arms (grid-sensitivity.md §2, §3, appendix;
substep-error.md interface test, whose reference is the exact answer 1); a statement about fixtures
as work (README, STATUS, 0027, 0039, 0040, 0043 §1–§2).

## Left for others

Inventory of the six open branches with proposed text:
`outputs/agents/REFRAME/open-branches.md` (27 entries; nothing on them was edited).
