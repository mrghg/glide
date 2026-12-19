# A5A-SUB — A5a items 1-4: where the stable-night sub-step error comes from

- status: DONE (PR #103 merged); cut to a summary by task HALFKICK (19 Dec), which moved the
  mechanism, the evidence and the tables to
  [docs/validation/substep-error.md](../../../docs/validation/substep-error.md). The full
  earlier text is in git history (`git show ccf845e:dev/agent/progress/A5A-SUB.md`).
- queue: A   model: claude-opus-5-5   branch: agent/A5A-substep (stacked on agent/A5-convergence, PR #98)
- started: 2026-12-18   updated: 2026-12-19
- plan:
  - **Scope.** QUEUE.md A5a items 1-4 only (item 5, the vertical grid, was another task's). No
    change under `src/`, no default, not decision 0027. Switches are private subclasses in the
    harness, so the production path was untouched by construction.
  - **Harness.** One horizontally uniform column through the production `HannaScheme.step`
    (dynamic CPU path), backward and, with A6's forward mode, forward; Eulerian-Gaussian start
    velocities; **coupled noise** across sub-step counts (a coarse sub-step's normal is the sum of
    the fine ones over √m), which pairs the counts by particle (pilot: correlation 0.89, SE of the
    difference 3x smaller). The interface's uniform draw is not coupled.
  - **Item 1 case.** ERA5 at the Tacolneston grid point (52.50 N, 1.25 E), 16 Jan 18 UTC to
    17 Jan 06 UTC (`outputs/agents/A5A-SUB/met/surface_series.csv`; 06 UTC: h 168 m, u* 0.237,
    H −12.1 W m-2, stable); θ with N = 0.02 s-1; wind 2.5 m/s at the ground to 7 m/s at h.
    Receptor row 175-195 m at 06 UTC, source layer 0-40 m, 12 h back. Steady (06 UTC column
    held) and moving-h (hourly column) variants, each backward and forward.
  - **Item 2** switches on the case that reproduced (interface off, lid at h, decision 0030 off,
    density drift off, basal layer, clip off), receptor height, outer step at a fixed sub-step
    length, particle diagnostics. **Item 3** error against sub-step length, order, forward
    reference.
  - **Item 4 night rule (fixed before any run; `met/classify_nights.out`).** Release 06-07 UTC,
    12 h back, A5's `run_realmet.py`, 32/64/128, 16 x 20,000 per site, TAC 185 m, TAC 10 m,
    MHD 10 m in one batch. TAC stable at 06 UTC (h/L > 1), 15-17 Jan excluded, by ERA5 h against
    the 185 m inlet: (A) inlet above h: 25 Jan (h 103 m); (B) near h: 29 Jan (192 m), 19 Jan
    (214 m); (C) well inside: 4 Jan (430 m), 2 Jan (963 m).
- done:
  - **Summary, as revised after the independent review** (`outputs/agents/A5A-SUB/review/
    REVIEW.md`; numbers and tables in the docs page):
    1. The stable-night error at 32 sub-steps is mostly the sub-step's first-order well-mixed
       error inside the boundary layer, carried by the drift kick moving the particle within its
       own sub-step (derived by A5A-SUB and independently by the reviewer; measured in closed
       columns and on a synthetic night).
    2. The boundary-layer-top interface was not excluded: 9% (−0.16% ± 0.07% of +1.87%) on the
       synthetic night. With the half kick a +0.3-0.4% residual remained at the 185 m inlet on two
       real nights (not at 10 m, not on the synthetic night). Taken up by HALFKICK.
    3. Paired real nights: the half kick removed 89% ± 4% (17 Jan) and 88% ± 4% (19 Jan) of the
       TAC 185 m 32-vs-128 error; Mace Head on 19 Jan (convective) showed the convective sign.
    4. Half kick at 128 against production at 128: −1.16% ± 0.09% and −0.84% ± 0.04% (17 Jan,
       TAC 185 m and 10 m), −0.66% and −0.63% (19 Jan), read as production's error at 128 only if
       both converge to one limit.
    5. Steady-case reciprocity (receptor 17 m above a held stable h): backward/forward
       1.101 ± 0.021 at 128 in production, 1.029 ± 0.019 with the half kick. Taken up by HALFKICK.
    6. Order: p = 1.06 (1.02-1.10) on the synthetic night; real meteorology pooled only,
       p = 1.16 (1.04-1.28) over ten TAC rows.
    7. The half kick was a candidate, not yet a fix; HALFKICK implemented it as
       `turbulence.drift_displacement` (default `full`) and tested it.
    8. The steady case did not reproduce the effect at its precision and the study used the
       moving-h case; both were run in parallel from the start (a stated departure from the
       task's stop-rule wording).
  - Where each result now lives (all in
    [substep-error.md](../../../docs/validation/substep-error.md) unless noted): the moving-h
    night and its order; the switches; receptor height and outer step; the closed column and the
    derived profile; the share-of-kick table (stable, neutral, convective, moving h); the paired
    real nights; the gate caveat. The five-night production table is
    `outputs/agents/A5A-SUB/item4/nights_table.md`; decision 0038 and A5's page give the context.
- verified:
  - No change under `src/`. `ruff format`, `ruff check`, pre-commit on every commit. Every run
    asserted `lpdm` came from the worktree.
  - The analysis reproduced A5's +3.41% ± 0.35% and +0.94% ± 0.21% from A5's records; the
    closed-column numbers matched physics.md §8; the derived profile matched the measured one.
  - Gate values (near-surface harness, one seed; reviewer's `review/gates.jsonl`, rerun for one
    pair by A5A-SUB, identical): passing the gates is weak evidence (tolerances 4-10x the effect).
    The 41 selected gate tests passed with the half kick; it was active in 9 of them
    (`fixcheck/pytest_halfkick_counted.log`).
  - Chunk scatter: χ² 35.3 on 24 dof over eight families (p = 0.07; reviewer's `overdisp.out`).
- docs: docs/physics.md §8 (the sub-step row), docs/VALIDATION.md §11; since HALFKICK,
  docs/validation/substep-error.md.
- handoff:
  - Resources: GPU 11 holds, 94.5 min (00:20-01:55 UTC 19 Dec); CPU up to 26 single-thread
    workers, about 22 GB at most; particle arrays and the met cache (18 GB) on /scratch.
  - Not done by A5A-SUB: a ground-reflection switch; decision 0037's second start (equivalence
    argued, not run); half-kick runs of nights other than 17 and 19 Jan (HALFKICK ran them); a
    forward reference precise to 0.5% at 128; a chunk-based SE.
  - Records: `outputs/agents/A5A-SUB/<item>/` (JSON per run, spec inside; tables `*.md`);
    per-particle arrays `/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/particles/<item>/`; met
    cache `/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/met`.
  - **Regenerate** (HALFKICK consolidated the scripts; old → new commands are listed in the
    docstrings of `scripts/validation/substep/runner.py` and `analysis.py`; `O` this task's
    records, `P` its particle dir, `R=scripts/validation/substep/runner.py`,
    `A=scripts/validation/substep/analysis.py`, `PYTHONPATH=src`):
    - specs: `python $R specs <set> > $O/<set>/specs.jsonl` for `item1`, `item2`, `item2b`,
      `item2c`, `item2d`, `item2e`, `item2f`, `item2f_forward`, `more_forward`, `more_steady`,
      `rz010` (identical to the old spec scripts' output, checked);
    - runs: `python $R launch $O/<item>/specs.jsonl $O/<item> $P/<item> --jobs 26 --max-total 26`;
    - tables: `python $A analyse $O/item1 $P/item1 --prefix night_b --ref 256 --forward night_f
      --boot 200 --json ...`; `python $A analyse $O/item1 $P/item1 --prefix steady_b --ref 128
      --boot 0`; `python $A switches $O/item2 $P/item2`; `python $A wm $O/<item> $P/<item>
      <prefix>`; `python $A diagnose $O/item1 $P/item1 night_b 32 256`; `python $A mechanism
      --column fixed:376.6,0.515,-51.4`; `python $A steady-recip $O/item1 steady`;
      `python $A nights-table $O/item4 outputs/agents/A5/records/realmet`; `python $A paired-hk
      ...`; `python $A order-pool ...`;
    - item 4 (GPU, under the lock): `python $R gpu $O/item4 <day> 6 128`, then `... 64 32`;
    - the half kick against the gates: `PYTHONPATH=src:scripts/validation/substep pytest
      -p runner <tests>` (the retired `halfkick_plugin` is replaced by the production option,
      forced on by the plugin hooks in `runner.py`).
- incidents (A5A-SUB's own, condensed; full text in git history):
  - The item-2c launcher chain failed silently once; caught from the empty log, relaunched.
  - A first mechanism estimate with T_Lw = 30 s everywhere over-predicted the top layer about 2x;
    replaced by the scheme's own T_Lw, which matches.
  - The real-meteorology half-kick option was reverted on a wrong belief about the CUDA static
    path and restored after reading `hanna.py` (both paths call the same loop).
  - A forward-run figure computed from differences of pooled rows was replaced by the direct
    pooled value.
  - The first forward half-kick runs of the steady case ran without the half kick (`move_kick`
    lived only in the coupled engine); caught because they matched production to the last digit,
    set aside in `item2f/invalid_no_halfkick/`, relaunched. A `pgrep -f` loop killed its own
    shell (nothing else affected).
  - From the review: the interface was overstated as excluded and the gates as verification;
    an unpaired comparison was replaced by the paired one; all Mace Head rows are now listed.
  - GLIDE: the steady-case reciprocity mismatch (summary, point 5).
  - Pre-existing: `tests/test_near_surface_well_mixed.py` docstring "At the default 16
    sub-steps" reworded.
- question:
- handled:
  - in-session: 2026-12-18 task A5A-SUB assigned by the operator (Matt) through the coordinating
    session: A5a items 1-4, unattended overnight, report by 03:30 UTC 19 Dec.
  - 2026-12-19: cut to this summary by HALFKICK (task item 5), content moved to the docs page.
