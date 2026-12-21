# The four proposed options with the current and the symmetric step order (task COMBO)

A study. No default was changed, no golden fixture regenerated, and nothing under `src/`
was edited. It asks what turning on the four options of
[decision 0043](../../dev/decisions/0043-adopting-the-four-proposed-options.md)
(`simulation.rng_streams: independent`, `turbulence.meander.stationary_start: true`,
`convection.emanuel.mass_consistent_layers: true`, `turbulence.drift_displacement: half`;
*all four*, or *on4*) does together with the symmetric step order of
[decision 0044](../../dev/decisions/0044-step-splitting-order.md)
(`simulation.step_splitting: symmetric`, *SYM*), against all four with today's order
(`advect_first`, *AV*). The all-options study (task ALLON,
[all-options-on.md](all-options-on.md)) ran only AV; the step-order study (task
SPLITORDER, [step-splitting.md](step-splitting.md)) ran none of the four. *on3* is the
three options without the convection option, carried where the budget allowed, because the
human has not decided whether to hold it back. Labels: **measured** (run here, record
named), **derived** (working shown), **argued**. Records are under
`outputs/agents/COMBO/` of the main checkout, maps under `/scratch/u6za/chxmr.u6za/COMBO/`.

## 1. Where the step order can meet each option (read from the code before any run; argued)

Per outer step, backward from `t_cursor` to `t_cursor − Δt`, the static (CUDA) path runs
everything inside `HannaScheme._step_core`; under AV: RK2 advection over Δt with the wind
at the height the particle starts at, then the turbulence step T (the column read at the
advected position, the sub-step loop, the meander), then the gated write-back. Under SYM:
an RK2 half leg (the wind at `t_cursor − Δt/4`), T, an RK2 half leg (at `t_cursor − 3Δt/4`)
from the height T ends at, then the joint smooth-wall reflection of anything that leg took
below the ground. The runtime (`main._run`) then applies convection on the first step of
each met bracket, the `endpoint` deposit and the escape check, at the end-of-step position
in every arrangement. The dynamic (CPU) path is the same sequence with the legs in
`main._run`.

1. **Half kick** (`drift_displacement: half`). It changes only the vertical displacement
   inside the sub-step loop (`_integrate_vertical_substeps`: each sub-step moves by
   w′ − ½Δ·a instead of w′), which lies wholly inside T in every arrangement. It reaches the
   advection only through the height a leg starts from: under AV the next step's leg reads
   U at the post-T height for Δt; under SYM the trailing half leg reads it at once for
   Δt/2 and the next step's leading half leg for Δt/2. So the cross term is the product of
   the half kick's height change and the order term ½Δt·∂U/∂z, of second order in small
   changes. The state w′ is not changed by the kick (only the displacement), so the
   trailing reflection's map (z, w′) → (−z, −w′) is the same with half or full.
2. **Meander and its stationary start.** σ_m is interpolated at the position T starts at
   (`_step_core`: `x, y, z_eval` after the leading leg), the meander velocity is
   advanced by its OU step over Δt and displaces the particle horizontally before the
   trailing leg. Under SYM that read point is half a step's advection nearer the
   receptor than under AV, and the stationary start rescales the stored ξ by σ_m at that
   same point on the first active step (`_meander_started`). The difference is
   σ_m(x + ½UΔt) against σ_m(x + UΔt), a horizontal gradient over 300–600 m: negligible
   (argued). The start's normals come from their own PCG64 streams
   (`SeedSequence(seed, spawn_key=(101, release))`), not from torch's generators, so they
   do not depend on the order.
3. **Convection** (and its mass-consistent placement). Convection runs in the runtime after
   the whole step, so it uses the end-of-step position in both orders (after the trailing
   half leg and its reflection under SYM). The position fixes the column (nearest grid
   column) and the host level; the two orders differ there by the order term, about
   ½Δt·ΔU (0.3 km) horizontally, and by nothing systematic vertically. The option changes
   only where a mover lands in its destination cell. After a convective jump the next
   step's leading leg reads U at the new height for Δt (AV) or Δt/2 (SYM): part of the
   same order term, which still telescopes over a path with jumps, but a large jump makes
   the non-telescoping part (U changing along the path) larger. Expected interaction:
   small, of second order (argued).
4. **Ground after a final leg with the half kick.** Under SYM the trailing leg's resolved-w
   crossing of the ground is mirrored in z and w′ (`engine.reflect_surface` at the end of
   `_step_core`; `ground_after_advection` in the runtime). σ_last is taken at the end of the
   sub-steps, before that leg, in every arrangement (one advection leg between σ_last and
   the next carry). The half kick's displacement uses the drift at the reflected height in
   the next step's first sub-step, exactly as after an in-loop reflection. No special case
   (argued).
5. **Random draws and member pairing.** On the static path (CUDA) every turbulence draw is
   full-buffer and fixed in count: the OU normals (`torch.randn_like`, `gpu_engine.py`), the
   interface coin (`torch.rand_like(r_w)` over all N); the random start is one
   `torch.randn(3, N)` per batch; release times and heights with `rng_streams: independent`
   come from PCG64 streams keyed by seed and release; the meander start from its own
   streams. None depends on the order. The one draw whose count depends on positions is the
   convection's (`EmanuelReducedConvection._redistribute_particles`): `torch.rand(N)` only if
   some active particle is eligible in a firing column, and a second `torch.rand(N)` only
   if at least one moves. If one arrangement draws where the other does not, every later
   number of the run's default stream differs, for every member, and the arms stop being
   paired (the step-order study's seed 2042, r = 0.06). On the dynamic (CPU) path the
   turbulence draws are over the active particles only, so a domain exit that differs
   between arms also shifts the stream (not relevant to the CUDA real-meteorology runs; the
   reciprocity harness has no exits). This task's runner records every convection call
   (eligible, moved, uniforms drawn) in both arms, so a lost pairing is located, not
   guessed.

## 2. Expectations stated before running

Written in this page and in `dev/agent/progress/COMBO.md`, committed before any GPU run.
"SE" is the member jackknife (paired: the arms of a case share a seed and are paired by
member; a statistic of several runs uses one joint jackknife over the member index).

**Interaction (pre-registered test).** Reused records, configuration matched field by field
(the four option keys and the store path aside): the step-order study's post-fix runs
`outputs/agents/SPLITORDER/realmet/realmet_L40_dt060_n032_p20000x16_h24_cuda_s42_{jan17,jan25n}_AV.json`
and `…/realmet_fix1/…_s42_{jan17,jan25n}_SYM.json`, with their maps under
`/scratch/u6za/chxmr.u6za/SPLITORDER/realmet_fix1/maps/` (options off). This task reruns
those two cases (24 h, seed 42, the same receptors, members and runner) with all four on,
AV and SYM. The statistic, for each of the five receptor-cases (jan17 MHD, TACd, TACn;
jan25n MHD, TACn), is
I = [SYM/AV − 1]_on4 − [SYM/AV − 1]_off,
on the 0–40 m total, the 40–1,000 m and 1–5 km totals, the first moment, and the 0–40 m
total per age band; joint jackknife over the 16 members of the four runs.
- *Additivity predicts* I = 0, that is, the step-order change with all four on equals the
  step-order study's without them: 0–40 m SYM − AV of −0.05 ± 0.06% (jan17 MHD),
  +0.08 ± 0.05% (TACd), +0.53 ± 0.10% (TACn), +0.14 ± 0.02% (jan25n MHD),
  −0.21 ± 0.08% (jan25n TACn); first moment +0.32, −0.39, −0.19, +0.69, −0.09 km.
  Equivalently, all four + SYM − (off, AV) = (all four − off)_AV + (SYM − AV)_off.
- *Expected size*: |I| ≤ 0.15% on totals and ≤ 0.3 km on the first moment (a product of
  two changes of 0.5% and 2–5% is 0.03%; ALLON's one real interaction, half × conv, was
  three times its product), every entry within 3 SE.
- *Counts as an interaction*: |I| > 3 SE on a total or the first moment that recurs with
  the same sign at ≥ 2 SE in a second receptor-case or in the on3 arm; or a per-cell rms
  of I beyond noise above 0.5% over the cells holding 90% of the footprint.
- on3: the same statistic with on3 in place of on4 (if run); conv × order = I_on4 − I_on3,
  expected within 3 SE.

**Size of the step-order change with all four on (part 3; own seed per case, 48 h).**
SYM − AV, all four on: 0–40 m total ≤ 0.6% at Tacolneston 185 m at night (the sign of the
step-order study's +0.53%, toward more near-field residence), ≤ 0.25% elsewhere; first
moment ≤ 0.3%; per-cell systematic rms 0.3–1.0%; by age, the largest relative changes at
0–3 h at the elevated inlet at night (the step-order study: +3.8% at 0–3 h under
`turbulence_first`, so about +2% under SYM). Localized sources: the enhancement from a
source at the receptor (0–3 h dominated) changes by 1–3% at Tacolneston 185 m at night and
< 1% at the surface receptors; sources 50–100 km and 300–500 km upwind by < 1%, of either
sign (the along-wind shift). Against a 1% tolerance: totals and moments below it; some
near-receptor source entries above it at the elevated inlet at night. on3 the same as on4
within noise.

**Pairing.** Arms of a case pair well (member correlation of the 0–40 m total ≥ 0.9) unless
the convection draw sequence differs; a difference is most likely on nights and on the
non-convective day (few occupied firing columns). Where it is lost, the paired SE is still
valid but larger (the step-order study's seed 2042: ×3.5).

**Sub-steps (part 4).** With all four on, under SYM, 32 sub-steps within 0.3% of 128 at
every receptor (as under AV in task ALLON); D = (32/128 − 1)_SYM − (32/128 − 1)_AV within
3 SE and |D| ≤ 0.2% (the order acts on the outer step, the sub-step count inside T).

**Correctness (part 2).** Step-splitting, turbulence, meander, convection and fast
reciprocity tests with all four on and SYM as defaults: failures only where a test pins a
default or a reference built on the old behaviour (expects-default; old reference), none a
fault. Compiled CUDA, all four + SYM: one graph (`compiles=2`), no graph break or
recompile, the run completes; compiled and eager agree within seed noise (the known
eager/compiled CUDA difference, about 1e-3 in a total, endpoints diverging chaotically).
CPU/CUDA parity: every summary within about 2 SE (three seeds per device). The CUDA smoke
golden at defaults, compiled: bit for bit.

**Reciprocity (part 5, CPU).** In this harness all four on is half alone (it builds the
scheme directly; the plugin's counts must show half only). Backward AV against forward TF,
and SYM against SYM: as the step-order study (half), agreement 0.92 ± 0.02 at the surface
receptors, 0.02 below the exact-null level 0.943–0.944 (within about 1–2 SE), sums
unchanged, no along-wind gradient beyond noise; SYM:SYM within 0.01 of the mirror; the
stable receptor below h at the null level. *Planted straddling stencil*: not detected under
any ordering. The earlier review's cause (the joint cell selection and the coverage verdict
remove the cells where it shows) is to be checked against a second candidate: the test
applies the fault in both directions (`forward_variant` defaults to the backward variant),
so the run with the fault backward only against the correct forward is also scored.

## 3. Budget and what is dropped first (stated before running)

Four GPU-hours (holds under 25 minutes, the lock shared with other agents), 16 CPU
threads, 36 GiB. Planned holds: (1) six part-3 runs (three cases × AV, SYM), which also
measure the pairing; (2) the cold compile and compiled run of all four + SYM, with two
eager runs beside it; (3) the remaining part-3 cases and the interaction replicas; (4) the
sub-step runs (eight 12-h runs); (5) the cold compile of the default graph and the compiled
CUDA golden at defaults, with two eager runs beside it; (6) on3 pairs; (7) eager cost and
compiled-against-eager runs, the GPU otherwise idle; (8) the cold compile of all four + AV;
(9) compiled cost, interleaved. Dropped first, in this order: the on3 pairs of the later
part-3 cases; the on3 interaction replicas; the compiled cost (holds 8–9); the second
sub-step case.

## 4. Results

Records: `outputs/agents/COMBO/` (`real/`, `tests/`, `recip/`, `parity/`, `cost/`, `gpu/`);
maps and run directories under `/scratch/u6za/chxmr.u6za/COMBO/`. Tables come from
`scripts/validation/combo/analysis.py` (one command per table, §6). ± is the paired member
jackknife unless stated; "z" is the entry over its SE.

### 4.1 Correctness of the combination (part 2)

**Unit tests with all four on and `symmetric` as defaults** (measured;
`ALLON_OPTIONS=all ALLON_STEP_SPLITTING=symmetric`, the plugin extended by this task;
19 files: step splitting (2), Hanna (2), horizontal frame and gradient, near-surface and
boundary-layer-top well-mixed, meander start, convection (4), reciprocity (5);
`outputs/agents/COMBO/tests/all_sym.log`). 337 passed, 29 failed, 18 skipped. Both
switches were in force: `HannaScheme` was built with `symmetric` in 181 tests, the
runtime's symmetric legs ran in 38, the static path's half-leg weights in 43; the options
were used in 32 (rng), 31 (meander), 31 (conv) and 128 (half) tests. A test used both an
option and the symmetric order in 20 (rng), 17 (meander), 53 (half) and **0 (conv)**
tests: no unit test steps particles with the convection option on (none did in ALLON's
whole-suite run either). The four together with the symmetric order are exercised only
by the runs of §4.1 (compiled smoke) and §4.3 (real meteorology), where the runner
asserts every setting in the resolved configuration and records each convection call.

Classification (`tests/failure_classification.json`):
- 19 failures are ALLON's, with ALLON's causes: 8 expects-default, 7 reference built on
  the old behaviour, 3 test-harness signatures, 1 adoption issue (the trigger fixture
  lacks `sp`).
- 2 new, expects-default: `test_step_splitting` asserts the `advect_first` default.
- 8 new, reference built on the old behaviour: the six parametrizations of
  `test_horizontal_frame::test_static_and_dynamic_paths_agree_in_the_wind_frame` and
  `test_reciprocity::test_forward_step_static_and_dynamic_paths_agree` give the dynamic
  path one full leading leg by hand (the `advect_first` runtime);
  `test_meander_start::test_the_start_reads_sigma_m_where_the_update_does_after_advection`
  takes σ_m at the position after the whole advection, where `symmetric` reads it after
  the leading half leg. Evidence: the same 10 tests pass with all four on and
  `advect_first`, and fail with `symmetric` alone; scratch copies with the references
  rewritten for `symmetric` (`tests/scratch/test_scratch_sym_refs.py`, not added to the
  suite) pass: static and dynamic paths bit-identical (largest difference 0.0 in every
  column, six parametrizations), and u_m/σ_m at the half-leg position has variance 0.998,
  1.031, 0.999, 1.013 by band (at the fully advected position 1.59–1.24). The forward
  static/dynamic comparison under `symmetric` is
  `test_step_splitting::test_static_and_dynamic_paths_agree_for_every_arrangement[forward]`,
  which passed (to 1e-4, not bit identity).
- Real faults: none.

**Compiled CUDA, all four + `symmetric`, to completion** (measured; hold H1, seed 42,
smoke configuration, own inductor and triton caches, `GLIDE_COMPILE=1`,
`OMP_NUM_THREADS=8`, `TORCH_LOGS=graph_breaks,recompiles`;
`gpu/logs/H1_compiled_on4_SYM_s42.log`). Cold compile 15:48:14–16:04:09 (15.9 min, beside
four eager runs); then all 1,500 steps in 2.3 min; `LPDM run complete`, exit 0;
`compiles=2` at the end of the batch (as ALLON's compiled smoke), no graph-break or
recompile line logged. `run_metadata.json` confirms `symmetric`, `independent`, `half`,
`stationary_start: true`, `mass_consistent_layers: true`.

(Compiled against eager, CPU/CUDA parity and the default golden: §4.1b, below.)
