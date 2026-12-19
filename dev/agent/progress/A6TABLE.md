# A6TABLE — the reciprocity tables at current physics, with and without the half kick

- status: IN PROGRESS. A study: no change to `src/`, to any test, tolerance, expected value or marker. A6 stays open.
- model: claude-opus-5-5   branch: agent/A6TABLE (from origin/main 4f1cfc9)
- started: 2026-12-19 19:43 UTC   **deadline (final report): 2026-12-20 00:43 UTC**; draft PR by 21:13 UTC
- limits: 24 CPU threads (6 lanes x 4), 30 GB, CPU only (no GPU used). Records: outputs/agents/A6TABLE/ (main checkout); detached checkouts under /scratch/u6za/chxmr.u6za/A6TABLE/co_<sha>.

## Plan (stated before running)

Seeds (stated before running):
- Step 1, main 4f1cfc9 at the default 32 sub-steps: all five `CASES` at seeds 0-5 (6 seeds). Four of the five
  were within 0.03 of the 0.90 line when last measured (convective surface 0.882, convective above h 0.894 today,
  stable below h 0.852/0.894, stable above h 0.922); stable surface (0.769) rides along in the stable lane at
  no extra forward cost. Companions (teeth): `no_backward_sign_flip` seeds 0-5 (shares the convective forward
  runs), `no_interface` and `straddling_stencil` seeds 0-2 (own forward runs). If time allows, seeds 6-9 for the
  cases whose 6-seed mean is within 0.03 of 0.90.
- Step 2 (convective_above_h): reproduce 0.938 at dfc4dae (the A6 branch head whose backward steps the 26 Nov
  table says are bit-identical to main d19755d; the reciprocity test did not exist at d19755d itself), 16
  sub-steps, seed 0; then 16 sub-steps at 50c97d7 and main, and 32 at 50c97d7; seeds 0-5 at dfc4dae@16 and
  main@16 for the scatter. Intermediate commits (7b6c5eb #75/0030, 9bdc35f #74, 8c5dc22 #80/0032, 62bceef
  #83/0035, 6d3e1f7 #84, 7637a60 #91/0036-0037-32 sub-steps) only if the code effect at 16 is resolved.
- Step 3: the same seeds with `drift_displacement=half` on a detached checkout of origin/agent/HALFKICK
  910d4ce (PROVISIONAL: under review tonight); first a bit-identity check of HALFKICK with the option off
  against main on one case and seed, which decides whether main's runs are the paired baseline.
- Moving-h: `run_moving_h.py --production-start` at 32, seeds 0-2 (surface, entrained; steady control), main and
  half kick, as time allows.

### What the first-order sub-step error predicts (step 3, written before any half-kick run)

Argued. With "full" the sub-step's own drift kick displaces a particle by a·Δ² instead of a·Δ²/2, a spurious
mean velocity (Δ/2)⟨a⟩ = (Δ/2)(1/ρ)∂(ρσ_w²)/∂z in the direction of integration. In steady state that biases the
occupancy towards large σ_w² (roughly p/ρ ∝ (σ_w²)^{Δ/2T_L}): a surplus near the ground in the stable column
(σ_w largest at the ground), a deficit near the ground in the convective one (σ_w grows with height there), a
deficit just below a stable h (σ_w → floor). In this steady column the backward run is the mirrored forward
process, the backward sum over the tested cells is (nearly) the conserved residence time, and the forward sum
is the receptor's occupancy relative to its well-mixed share, so sum ratio ≈ 1/occupancy. First order: the
error at 32 is about half that at 16. Predicted paired change (half − full) of the sum ratio at 32:
- convective surface: down, by about the full-kick excess at 32 (≈ −0.005 to −0.010; 16-sub-step excess 1.6%).
- stable surface: up, by about the full-kick deficit at 32 (≈ +0.008 to +0.012; 16-sub-step value 0.978).
- stable below h (h−40..h): down, ≈ −0.003 to −0.007 (16-sub-step value 1.011-1.013), less certain: the
  floor layer has no drift and no correction.
- convective above h and stable above h (receptor in the free troposphere): no change beyond noise
  (|Δ| < 0.005); their sums were already 0.998-1.004 at 16.
- Agreement fraction: up in the two surface cases and stable below h if their failing cells carry the
  first-order error; no change beyond the seed scatter for the two above-h cases. Per-cell ranges are ~12%,
  so a ~1% occupancy error mostly shows in the sum, not in the cells.
- Teeth: sign flip and interface removal still detected (gross faults). The straddling stencil's spurious
  drift near h is partly carried by the displacement, so its signature should not grow with the half kick;
  it may weaken.

What would count against "the option removes the reciprocity failures as a class": a case that still fails
the plan's criteria in most seeds (mean agreement below 0.90 by more than its seed s.e., or sum outside its
range in most seeds) with the option on; a paired sum change of the wrong sign or much smaller than the
full-kick error at 32 in the surface cases; a paired agreement change in the failing cases within the
seed scatter (that is not a fix); or a planted fault that is detected without the option and not with it.

## Course change (20:00 UTC, coordinator)

The independent review of PR #105 (outputs/agents/HALFKICK/review/REVIEW.md, `recip/`) had already run the
five steady cases at seeds 0-5 (stable above h 0-2) with the option off and on at HALFKICK 910d4ce (the
commit used here), and the moving-h surface receptor at seeds 0-2. Instruction: verify a sample bit for bit,
reuse them labelled as the reviewer's, and spend the time on what is missing. Done: the duplicate queue was
stopped; seeds 0-1 (off) and seed 0 (on) were left to finish as the verification sample. Added instead:
moving-h entrained and steady control (off/on), teeth off/on, stable above h seeds 3-5, an exact-null
calibration of the criterion as coded (`run_cases.py --null`), half-kick reruns of the failing seeds (for
their maps), seeds 6-9 off/on, moving-h seeds 3-5. hx and pulse have no slow test variants (study scripts at
millions of particles, GPU-scale): not run.

## Hypothesis for what remains (stated 21:58 UTC, before the test runs)

Measured so far (main and half kick, seeds 0-1/0-3, the maps): with the half kick the sums are right but the
surface cases still have more cells outside than the exact null, and they are not scattered: pooled over seeds,
backward/forward summed by column is +2% at the receptor's own and next column (k = 0-1) and 4-9% low 33-39 km
upwind (k = 11-13), in both surface receptors and with the option off and on; the exact nulls are flat.
Hypothesis: an along-wind error of the outer step, first order in Δt (operator splitting: each step advects with
the wind at the height before the vertical move, which in physical time is the start of the step forward and its
end backward; and the residence is counted at one end of the step), not a sub-step error. Test (run_cases.py
--dt 30 --n-substeps 16: half the outer step, the same 1.875 s sub-step; main, seeds 0-2, all receptors).
Prediction if true: the k = 0-1 excess and the far-upwind deficit roughly halve (about +1% and 2-4% low).
Refuted if they stay as at 60 s (within noise), since the sub-step length is unchanged.

## Done (22:45 UTC; all measured unless marked; records under outputs/agents/A6TABLE/)

- Steady, 32 sub-steps, seeds 0-7, off (main 4f1cfc9) and on (HALFKICK 910d4ce; d64c1aa reproduces seed 0):
  fails (sum / cells / verdict) off 16/16/23 of 40, on 1/7/7. Tables in docs/VALIDATION.md section 3.
  46 duplicated runs equal the review's records field for field (`tables_{off,on}.verify`).
- Predictions against results: every paired sum change has the predicted sign and size (conv surface
  -0.0071 +- 0.0001, stable surface +0.0114 +- 0.0003, below h -0.0051 +- 0.0003, above h |d| < 0.002).
  Agreement: predicted up in the surface cases; measured +0.004 +- 0.010 (convective, refuted) and +0.017
  +- 0.009 (stable, 1.8 s.e.); below h +0.021 +- 0.009. The option does not remove the cell failures at the
  surface as a class (my criterion above: refuted for the surface cases). Teeth: as predicted for sign flip
  and interface; the straddling stencil detects nothing either way (one-way valve at h, removed by the joint
  selection).
- Bisect of convective above h (0.938 -> 0.894): no resolved shift. dfc4dae at 16, 6 seeds, 0.958 +- 0.024;
  main at 16, 0.951 +- 0.030; main at 32, 8 seeds, 0.950 +- 0.028. Seed 0 changed with the sub-step count
  (16 -> 32, 30 Nov) and 50c97d7 = main at both counts. The intermediate commits were not run (not needed).
- Exact null (`--null fwd|bwd`, seeds 0-4 of 5 cases): agreement 0.93-0.96, 2 of 40 fail (cells). Derived:
  independent-cell fail probability 0.003-0.05 by cell count; about 5-10% per run with the sum. Production
  on vs null (Welch, 8 v 8): convective surface -0.050 (p 0.007), stable surface -0.029 (p 0.11), the rest
  within noise. So 7 of 40 is chance for above/below h, not for the surface receptors.
- Along-wind pattern (`--by-column`): b/f +2% near receptor, -3% (conv) / -13% (stable) far upwind; nulls
  flat. Hypothesis (outer-step error, first order) tested at dt 30: near excess unchanged, far deficit down
  about a quarter -> refuted as the main cause. Cause open.
- Moving h, seeds 0-2: all 12 moving runs pass off and on; surface sum excess off +0.68% -> on -0.04%, paired
  -0.72% +- 0.13%; controls 1 fail off, 2 on (cells, chance-sized).
- h end-vs-start asymmetry: zero in every case run (derived: h horizontally uniform; same time weight).

Not done: seeds 8-9 and moving seeds 3-5 (dropped for time), the hx/pulse cases (no slow variants), a 15 s
step and a longer or unsheared run for the along-wind pattern, intermediate bisect commits.

Regenerate (PYTHONPATH=src; O=outputs/agents/A6TABLE; R=outputs/agents/HALFKICK/review/recip):
`run_cases.py --table $O/main $O/null $R/steady_full_s*.jsonl --jsonl-substeps 32` (on: `$O/halfkick
$O/halfkick_d64c1aa $R/steady_half_s*.jsonl`); `--paired BASE OTHER` (comma lists); `--by-column $O/main
$O/halfkick $O/null $O/dt30`; `--table $O/bisect/dfc4dae`; `rerun_tables.py a6 $O/moving_main
$O/moving_halfkick`.

## Incidents

- I killed the bash wrapper (183789) instead of the xargs process (183793) when stopping the duplicate
  queue, so duplicates kept launching until I killed 183793; I then started two extra lanes and briefly
  exceeded 24 threads; I killed them and their two new jobs by PID and re-queued.
- My prediction that the surface cases' agreement would rise with the half kick was wrong (convective).
- `--table` failed on the 26 Nov records (no `verdict`/`excluded_fraction`); fixed to read them.
