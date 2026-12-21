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

**Follow-up on the near-receptor change at Tacolneston 185 m (stated 21 Dec, 20:45 UTC,
before its runs).** The one result above 1% (§4.3–4.4) rests on one night (17 January)
at two seeds (3001 and 42). Quantities: SYM/AV − 1 (and SYM/TF − 1) of the 0–40 m
footprint within 50 km of the receptor at 0–3 h and at all ages ("near-receptor"), and of
the 0–40 m total, each order paired by member within one outer step.
- *(a) Outer step, 17 January night, all four on, 24 h, seed 3001 (and a second seed,
  3051, if the budget allows):* 30 s with 16 sub-steps (sub-step length 1.875 s, as 32 at
  60 s) against 60 s with 32. If the difference is the one-sided orders' first-order
  splitting error and `symmetric` is second order, D(30 s) ≈ ½ D(60 s) (near-receptor
  D(60 s) +3.75%, so about +1.9%; 0–3 h total +2.0%, so about +1.0%), `turbulence_first`
  mirrors `advect_first` at 60 s (SYM/TF − 1 ≈ −D), `advect_first` moves toward
  `symmetric` by about ½ D from 60 to 30 s, and `symmetric` moves by less than its
  errors. If instead D(30 s) ≈ D(60 s), the difference is not an outer-step error and
  convergence in Δt does not say which order is nearer. Members at 30 and 60 s are
  expected to pair weakly (r < 0.5, as 32 against 128 sub-steps), so cross-step
  comparisons will have nearly unpaired errors (about 1% on the near-receptor value);
  the within-step differences D stay paired.
- *(b) Two more stable nights at Tacolneston 185 m*, chosen by a meteorology-only rule
  fixed before looking at any footprint (stated with the runs in §4.9): same sign as
  17 January (SYM above AV near the receptor), 1–4% within 50 km; TAC 10 m released in
  the same runs: below 1%.
- *(c) Theory* (`docs/validation/step-splitting.md` §2): `advect_first` advects each step
  with the height at its start, so a particle that has come down from the inlet into
  slower near-surface wind has used the faster inlet wind half a step too long and sits
  ½Δt [U(z_inlet) − U(z_sfc)] further upwind than the trapezoid path (`turbulence_first`
  the same distance downwind; a horizontal shift of order 100–300 m at 60 s). That moves
  near-receptor sensitivity outward under `advect_first`: SYM/AV − 1 positive within
  50 km, of size about δ·S′(R)/S(R) for a disc of radius R; but a horizontal shift leaves
  the whole-domain 0–3 h total unchanged, so the +2.0% there is not this term (expected:
  the theory matches the sign within 50 km and explains only part of the size).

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

**The compiled CUDA smoke golden at defaults** (measured; hold H4, cold compile of the
default graph in this task's caches, `GLIDE_COMPILE=1`, `OMP_NUM_THREADS=8`, then
`scripts/agent/compare_golden.py tests/golden/smoke_mhd_single_release/cuda --output …`
at dc7a3ab, `src/` clean): **PASS, bit for bit** (largest cell difference 0.0, release
total difference 0.0, endpoint particles identical); `compiles=2`, no graph break or
recompile logged.

**Cold compile times on the GPU node** (measured; each beside four eager real-meteorology
runs in its hold, so not exclusive; from the compile message to step 100): all four +
`symmetric` 16.0 min (H1), defaults 17.5 min (H4), all four + `advect_first` 16.9 min
(H5). (The 15.9 min above ends at the end of compilation; these end at step 100.) One
contended run each: the options and the order did not lengthen the compile in these
runs; this answers 0043's open point on the default graph's cold compile at that
precision. The all four + `advect_first` compiled
run also completed with `compiles=2` and no graph break or recompile.

**CPU/CUDA parity, all four + `symmetric`** (measured; CPU eager at 2 threads against
CUDA compiled, smoke configuration, seeds 42, 1042, 2042 on each;
`scripts/validation/cpu_gpu_parity.py`, `outputs/agents/COMBO/parity/parity_on4_sym.md`):

| summary | CUDA − CPU | SE of difference | z |
| --- | ---: | ---: | ---: |
| total | −0.004% | 0.023% | −0.2 |
| lowest layer | −0.393% | 0.219% | −1.8 |
| 40–1,000 m layer | +0.200% | 0.148% | +1.4 |
| upper layer | −0.196% | 0.188% | −1.0 |
| receptor cell | +0.153% | 0.421% | +0.4 |
| ring around it | −1.411% | 1.066% | −1.3 |

Cell-wise, the lowest layer differs between a CPU and a CUDA run by 0.0422 of its total
(L1, 9 pairs), as between two seeds on one device (0.0413, 6 pairs). Every summary is
within 1.8 SE; as in ALLON, the SEs have 2 degrees of freedom per device, so only
layer-sum differences above about 1% would show.

**Compiled against eager on CUDA** (measured; seed 42, all four + `symmetric`, the eager
run in H6; `analysis.py runs`, `parity/compiled_vs_eager.txt`): eager/compiled − 1 is
+0.53%, +0.72%, −0.91% in the three layers and −0.06% in the total; the lowest layer's
cell-wise L1 is 0.044, the same as between two compiled seeds (0.039 and 0.043). The two
paths decorrelate completely (as expected: the known last-bit differences grow
chaotically). The layer differences are 1.9–2.4 times the seed s.d. of a
difference of two runs on CUDA (derived from the three compiled seeds), with one eager
seed, so a compiled/eager layer difference is not resolved rather than excluded. The
three-seed CPU-eager against CUDA-compiled comparison above gives |difference| + 2 SE of
0.83%, 0.50% and 0.57% in the three layers; it mixes device and compile effects, which
could cancel, so it is not a clean bound on the compile effect alone (derived).

### 4.2 Interaction of the step order with the four options (the pre-registered test)

**Configuration matched field by field** (measured; `analysis.py confighash`): each
replica's and each reused record's resolved configuration was rebuilt with
`run_realmet.build_config` and reproduces its record's `config_hash`
(`outputs/agents/COMBO/confighash.txt`, regenerated at 20:21 UTC after the first copy was
found truncated); they differ only in
the four option keys and the two paths (`io.output_uri`, `io.zarr_store`, the same store
through this worktree's link). The options-off arms reproduce the step-order study's
numbers exactly (−0.05 ± 0.06%, +0.08 ± 0.04%, +0.53 ± 0.10%, +0.14 ± 0.02%,
−0.21 ± 0.08%). Pairing: member correlation of the 0–40 m totals 0.71–0.97, no
convection draw count differs between the orders, here or in any part-3 or sub-step
pair (`analysis.py pairing`, `tables_pairing.txt`).

I = [SYM/AV − 1]_on4 − [SYM/AV − 1]_off (measured; `analysis.py interaction`,
`outputs/agents/COMBO/tables_interaction_on4.txt`; joint jackknife over the four runs):

| receptor-case | (SYM/AV − 1) on4 | off | I, 0–40 m | I, 40–1,000 m | I, 1–5 km | I, first moment | per-cell I beyond noise (z² mean, cells) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| jan17 MHD | +0.16 ± 0.05% | −0.05 ± 0.06% | +0.21 ± 0.10% | −0.06 ± 0.04% | +0.28 ± 0.19% | −0.41 ± 0.23 km | 0.54% (1.59, 59) |
| jan17 TACd | +0.20 ± 0.03% | +0.08 ± 0.04% | +0.12 ± 0.06% | +0.02 ± 0.03% | −0.15 ± 0.22% | +0.31 ± 0.19 km | 0.24% (0.97, 47) |
| jan17 TACn | +0.69 ± 0.10% | +0.53 ± 0.10% | +0.16 ± 0.14% | −0.02 ± 0.03% | +0.13 ± 0.30% | −0.10 ± 0.05 km | 0.00% (1.19, 25) |
| jan25n MHD | +0.12 ± 0.03% | +0.14 ± 0.02% | −0.01 ± 0.03% | −0.00 ± 0.01% | +0.03 ± 0.17% | −0.05 ± 0.21 km | 0.00% (1.13, 367) |
| jan25n TACn | −0.14 ± 0.05% | −0.21 ± 0.08% | +0.07 ± 0.10% | +0.00 ± 0.01% | −0.39 ± 0.40% | −0.11 ± 0.14 km | 0.00% (1.09, 71) |

- No entry is beyond 3 SE (largest |z| 2.2: jan17 MHD 0–40 m and its 3–6 h and 6–12 h
  bands); every age band within 2.2 SE (bands holding under 2% of the 0–40 m total
  omitted). By the pre-stated rule (> 3 SE and recurring), **no interaction** in any single
  receptor-case.
- *Post hoc, not pre-registered:* the mean of I on the 0–40 m total over the five
  receptor-cases is **+0.11 ± 0.03%** (3.7 SE; one joint jackknife over the member index,
  as the receptor-cases share seed 42 and two days). Four of the five are positive. Read
  as: with all four on, `symmetric` raises the 0–40 m total by about 0.1% more than
  without them; an order of magnitude below 1%, with its point estimate inside the
  pre-stated ±0.15% (its 2-SE upper end is 0.17%).
- Against the pre-stated per-entry bounds (|I| ≤ 0.15% on totals, ≤ 0.3 km on the first
  moment): some single entries exceed them as point estimates, all unresolved: 1–5 km
  +0.28 ± 0.19% and −0.39 ± 0.40%, first moment −0.41 ± 0.23 km and +0.31 ± 0.19 km,
  and the jan17 MHD 3–6 h band (+0.99 ± 0.46%). The interaction is not shown to be
  below those bounds in every entry; it is not resolved in any.
- Per-cell: the rms of I beyond member noise is 0.54% at jan17 MHD (the pre-stated
  threshold is 0.5%), zero elsewhere. Its bootstrap SD is 0.19%; the replicates are biased
  upwards (resampled members repeat, which shrinks the noise term), so 0.54% is not
  distinguishable from the threshold. The mean of (I/SE)² over its 59 cells is 1.59
  against about 1.15 expected from a 16-member jackknife: at most a marginal excess, in
  one receptor-case of five.
- Localized sources (`analysis.py isources`, `tables_isources_on4.txt`): I within 2.1 SE
  for every source position, kind and receptor-case; the near-receptor change at
  Tacolneston 185 m on the 17 January night is large with and without the options
  (patch +4.11 ± 0.41% on4, +3.56 ± 0.44% off; I +0.55 ± 0.71%), as is Mace Head's on
  the 25 January night (−0.70 ± 0.04%, −0.71 ± 0.04%).

### 4.3 Size of the step-order change with all four on (part 3)

SYM − AV, all four on, 48 h, 16 × 20,000, own seed per case (measured;
`analysis.py change`, `tables_change_on4.txt`; `**` beyond 3 SE; errors are member SEs,
which `docs/validation/standard-errors.md` §2 found to predict the seed scatter, also at
Tacolneston 185 m with new seeds: λ̂ 0.99, 95% 0.63–1.67):

| case (seed) | r | 0–40 m | 40–1,000 m | 1–5 km | 0–3 h (share of 0–40 m) | along-axis moment, km (% of AV) | per-cell systematic (cells) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TAC 185 m, 17 Jan night (3001) | 0.82 | +0.33 ± 0.11% ** | −0.04 ± 0.05% | +0.02 ± 0.11% | +2.04 ± 0.35% ** (0.02) | −0.22 ± 0.09 (−0.10%) | 0.93 ± 0.34% (38) |
| TAC 185 m, 25 Jan night (3101) | 0.76 | −0.10 ± 0.08% | +0.04 ± 0.02% | −0.11 ± 0.07% | — (0.00) | +0.39 ± 0.37 (+0.05%) | 0.24 ± 0.26% (324) |
| MHD 10 m, 19 Jan day (3201) | 0.60 | +0.15 ± 0.12% | +0.14 ± 0.15% | −0.08 ± 0.07% | +0.17 ± 0.05% ** (0.30) | −0.16 ± 0.21 (−0.06%) | 0.00 ± 0.45% (66) |
| MHD 10 m, 15 Jan day (3301) | 0.89 | −0.05 ± 0.04% | −0.08 ± 0.07% | +0.07 ± 0.10% | −0.12 ± 0.04% ** (0.24) | −0.38 ± 0.57 (−0.07%) | 0.50 ± 0.14% (128) |
| TAC 10 m, 18 Jan day (3401) | 0.54 | +0.05 ± 0.11% | +0.08 ± 0.07% | −0.11 ± 0.10% | −0.01 ± 0.05% (0.16) | +0.85 ± 0.65 (+0.16%) | 0.25 ± 0.40% (211) |
| MHD 10 m, 25 Jan, least convective (3501) | 0.93 | −0.08 ± 0.03% | −0.04 ± 0.01% ** | +0.24 ± 0.06% ** | −0.68 ± 0.03% ** (0.15) | +1.22 ± 0.24 ** (+0.11%) | 0.55 ± 0.33% (803) |

Other age bands (0–40 m): beyond 3 SE only at TAC 185 m on 17 January (3–6 h
+0.43 ± 0.12%, 6–12 h +0.54 ± 0.14%), MHD 15 January (6–12 h +0.21 ± 0.06%) and TAC 10 m
(6–12 h −0.11 ± 0.03%); none above 0.6% except the 25 January TAC 185 m 3–6 h band
(+10.1 ± 7.6%, unresolved, holding 0.03% of the total; omitted from the table, as
bands under 2% are in §4.2). The 25 January TAC 185 m night never reaches
0–40 m in its first 3 h. "per-cell systematic" is the rms relative change of the member
means over the cells holding 90% of the AV footprint, less the rms expected from member
noise, ± its bootstrap SD (biased upward as in §4.2).

- Totals: every 0–40 m change within ±0.33%, and every layer within ±0.24% (measured).
  Against the expectation: TAC 185 m night +0.33% (expected ≤ 0.6%, positive; the
  25 January night −0.10 ± 0.08% is not positive); elsewhere ≤ 0.15% (expected ≤ 0.25%).
- First moment: ≤ 0.16% of its AV value everywhere (expected ≤ 0.3%). The one shift beyond
  3 SE, +1.22 ± 0.24 km at Mace Head on 25 January (released by day, seed 3501), has the
  same sign as the step-order study's 25 January Mace Head shift (+0.69 km under
  `symmetric`, options off, released at night) and about 1.8 times its size; this
  study's own replica of that night gives +0.60 ± 0.19 km with all four on.
- Pairing: r = 0.54–0.93, below the expected ≥ 0.9 in five of six cases although no
  convection draw count differed (§4.2): the orders move particles differently, so the
  same draws act on different particles and positions after the first day (by age, r is
  0.90–0.98 at 0–3 h and 0.26–0.93 at 24–48 h). The paired SEs remain valid.

### 4.4 Localized synthetic sources (part 3)

A 3 × 3-cell Gaussian patch of unit emission (weights exp(−r²/2) in cells; cells of
0.35° × 0.23°, about 23 × 26 km, so the patch spans about 70 km) and the single centre
cell, placed at the receptor's cell and at the cells nearest the points 75 km and 400 km
upwind along the footprint's main axis (the AV footprint-weighted mean direction over
50–500 km). The enhancement is Σ footprint × emission over the 0–40 m layer per member;
the change is SYM/AV − 1 of member sums with its paired jackknife error (measured;
`analysis.py sources`, `tables_sources_on4.txt`). Entries are omitted where a member has
no residence at the source, and age bands holding under 10% of a source's enhancement.

| source (all ages) | TAC185 17 Jan | TAC185 25 Jan | MHD 19 Jan | MHD 15 Jan | TAC10 18 Jan | MHD 25 Jan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| receptor, patch | **+3.97 ± 0.47%** | — | −0.02 ± 0.04% | −0.08 ± 0.03% | −0.06 ± 0.01% | **−1.34 ± 0.03%** |
| receptor, cell | **+5.62 ± 0.76%** | — | −0.02 ± 0.03% | −0.10 ± 0.01% | −0.10 ± 0.01% | **−1.54 ± 0.03%** |
| 75 km, patch | +0.60 ± 0.19% | −6.95 ± 9.80% | +0.58 ± 0.12% | −0.22 ± 0.20% | −0.30 ± 0.11% | −0.27 ± 0.06% |
| 75 km, cell | **+5.87 ± 0.87%** | — | — | −0.23 ± 0.36% | — | +0.01 ± 0.09% |
| 400 km, patch | +0.46 ± 0.56% | +0.19 ± 0.28% | −10.8 ± 12.7% | +0.51 ± 0.33% | −0.53 ± 0.22% | +0.31 ± 0.15% |
| 400 km, cell | +6.3 ± 5.7% | +0.79 ± 0.79% | — | — | **−1.80 ± 0.82%** | **+3.13 ± 1.52%** |

(Bold: above 1% and beyond 2 SE.) By age, the near-receptor changes are 0–3 h changes
(TAC185 17 January: patch +3.74 ± 0.48% at 0–3 h; MHD 25 January −1.34 ± 0.03%).
Distribution over the six cases: the receptor-cell change has median −0.10%, and two of
five resolved cases above 1% (TAC 185 m at night, +5.6%; Mace Head on the least
convective day, −1.5%); the 75 km patch has median −0.24% and none above 1% beyond 2 SE;
the 400 km patch median +0.25%, none above 1% beyond 2 SE. Single cells 75–400 km away
are resolved in only some cases and have errors of 0.1–6%. One is above 1% beyond 3 SE:
the cell 75 km upwind of TAC 185 m on the 17 January night, +5.87 ± 0.87% (6.7 member
SE), almost all of it at 3–6 h (+5.83 ± 0.87%),
while the 3 × 3 patch around it changes by +0.60 ± 0.19%: the change moves the
enhancement between neighbouring cells, not into the area (derived from the patch
entry). Two more exceed 1% at just over 2 SE (TAC 10 m −1.8 ± 0.8% and MHD 25 January
+3.1 ± 1.5%, both at 400 km), single entries under 3 SE.

- Against the expectations: at the elevated inlet at night the receptor source changes by
  +4.0% (patch) and +5.6% (cell), above the 1–3% expected. **This is one night (17
  January) at two seeds** (3001 here; 42 in the replica, §4.2): the other part-3 night
  at the inlet (25 January) has no near-receptor footprint at all (the release stays above
  a boundary layer of about 100 m). Two more nights follow in §4.9. Mace Head on 25 January changes
  by −1.3% to −1.5%, above the < 1% expected for surface receptors (the same receptor and
  date as the step-order study's 25 January shift, which was released at night).
  Upwind patches are below 1% wherever resolved (two are unresolved: −7.0 ± 9.8% and
  −10.8 ± 12.7%); one upwind single cell (75 km, TAC 185 m at night) is above 1%.
- At TAC 185 m on the 17 January night the near-receptor change is the step order's own:
  the options-off replica (same night, seed 42) gives +3.56 ± 0.44% (patch) against
  +4.11 ± 0.41% with all four on (§4.2; measured). For Mace Head on 25 January this is an
  inference, not a measurement: the part-3 case (by day, seed 3501) has no options-off
  arm, and the off replica of the 25 January *night* gives −0.71 ± 0.04%, about half the
  size (with all four on, −0.70 ± 0.04%).

### 4.5 Sub-steps with all four on (part 4)

32 against 128 sub-steps under each order, all four on, 12 h, three receptors released
together: TAC 185 m, TAC 10 m and MHD 10 m at 06 UTC (stable night, seed 3601) and at
12 UTC (day, seed 3701) on 17 January (measured; `analysis.py substeps`,
`tables_substeps.txt`; joint jackknife over the four runs; members of 32 and 128 are not
paired, r −0.36 to +0.79):

| case, receptor | 32/128 − 1, AV | 32/128 − 1, SYM | D = r_SYM − r_AV | SYM − AV at 128 |
| --- | ---: | ---: | ---: | ---: |
| night, TAC 185 m | +0.20 ± 0.29% | +0.09 ± 0.30% | −0.11 ± 0.17% | +0.67 ± 0.09% |
| night, TAC 10 m | −0.02 ± 0.06% | −0.01 ± 0.08% | +0.02 ± 0.07% | +0.06 ± 0.04% |
| night, MHD 10 m | −0.06 ± 0.17% | +0.09 ± 0.19% | +0.14 ± 0.17% | −0.30 ± 0.12% |
| day, TAC 185 m | −0.04 ± 0.14% | +0.01 ± 0.13% | +0.05 ± 0.04% | +0.22 ± 0.03% |
| day, TAC 10 m | −0.08 ± 0.08% | −0.13 ± 0.09% | −0.04 ± 0.02% | +0.18 ± 0.02% |
| day, MHD 10 m | −0.04 ± 0.19% | −0.08 ± 0.21% | −0.04 ± 0.13% | −0.15 ± 0.11% |

- 32 sub-steps are within 0.3% of 128 under both orders at every receptor as point
  estimates (largest 0.20%). The 2-SE intervals extend beyond 0.3% at TAC 185 m at
  night (errors 0.29–0.30%) and at MHD 10 m
  (errors 0.17–0.21%), so there it is "no difference resolved at 0.3%" rather than
  "within 0.3%".
- D is within 2.0 SE at every receptor and |D| ≤ 0.14% as point estimates (expected
  within 3 SE and ≤ 0.2%); with SEs of 0.13–0.17% at three receptors the comparison with
  0.2% is underpowered there: no change of the sub-step dependence by the order is
  resolved. SYM − AV at 32 and at 128 differ by D, so the same applies to the step-order
  change's dependence on the sub-step count.
- These two cases have their own seeds (ALLON's sub-step result shared seed 42).


### 4.6 Reciprocity with all four on, and the planted straddling stencil (part 5, CPU)

`ALLON_OPTIONS=all python scripts/validation/allon/allon_plugin.py run
scripts/validation/combo/runner.py recip …`, seeds 1, 4, 7 and 10, one process per regime
and seed (forward runs cached within it), 2 threads each; records `outputs/agents/COMBO/recip/`.

**In this harness all four on is half alone** (measured): the harness builds the scheme
directly with the meander off and no convection or release streams, so only
`drift_displacement` acts. Every record this task shares with the step-order study (same
case, seed and pair; ten of them, `recip/reproduction_vs_splitorder.txt`) is identical
to its `half` record in agreement, sum ratio and cells tested. The reciprocity part
therefore adds no information about rng, meander or conv in combination with the order.

| case | pair | agreement (mean ± SE, 4 seeds) | exact null | sum ratio | cells | verdicts |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| convective surface | AV:TF | 0.927 ± 0.013 | 0.949 ± 0.011 | 1.0015 ± 0.0018 | 144 | 3 pass, 1 fail |
| | SYM:SYM | 0.922 ± 0.009 | | 1.0015 ± 0.0018 | 144 | 4 pass |
| stable surface | AV:TF | 0.930 ± 0.023 | 0.943 ± 0.007 | 1.0006 ± 0.0014 | 107 | 3 pass, 1 fail |
| | SYM:SYM | 0.935 ± 0.022 | | 1.0006 ± 0.0014 | 108 | 3 pass, 1 fail |
| stable below h | AV:TF | 0.951 ± 0.012 | 0.926 ± 0.012 | 0.9992 ± 0.0019 | 142 | 4 pass |
| | SYM:SYM | 0.951 ± 0.009 | | 0.9992 ± 0.0019 | 142 | 4 pass |
| convective above h | AV:TF | 0.911 ± 0.028 | 0.945 ± 0.011 | 1.0011 ± 0.0027 | 160 | 3 pass, 1 fail |
| | SYM:SYM | 0.916 ± 0.028 | | 1.0011 ± 0.0027 | 160 | 3 pass, 1 fail |

The exact null is A6TABLE's (`outputs/agents/A6TABLE/null`, `tables_null.md`: the
backward and forward runs of one model against a perfect reference, 8 per case; 0.942 ±
0.005 over all 40). Agreement is within 2 SE of the null in every row (largest: convective surface
SYM:SYM, 0.027 below, 1.9 SE; the SE is over 4 seeds and the null's over 8; derived), sums agree to 0.2%, and `symmetric` against
itself is within 0.01 of the mirror everywhere. Along-wind pattern (`analysis.py recip`:
backward/forward − 1 over the near columns 0–1 and the far columns 10–12, all rows and by
row group): near and far within ±0.9% and 2 SE in every case; the largest row-group
entry is rows 0–2, far columns, stable surface: −5.8 ± 2.8% (AV:TF) and −5.9 ± 2.8%
(SYM:SYM), 2.1 SE, the same under both orderings. No ordering is distinguishable from
the other, or from the null, at four seeds.

**The planted straddling stencil** (`StraddlingStencil`: the drift's ±1 m stencil allowed
to straddle h; the `[straddling_stencil]` case is `convective_above_h`). Each seed ran the
fault in both directions (the test's setting: `forward_variant` defaults to the backward
variant), and backward only against the correct forward (measured; `analysis.py straddle`,
`recip/tables_straddle.json`):

| seed | ordering | correct (agreement, sum, cells, verdict) | fault both ways | fault backward only |
| --- | --- | --- | --- | --- |
| 1 | AV:TF | 0.944, 1.007, 161, pass | 1.000, 1.004, 32, pass | 0.500, 1.138, 32, fail |
| 4 | AV:TF | 0.831, 0.998, 160, fail | 1.000, 0.998, 32, pass | 0.500, 1.123, 32, fail |
| 7 | AV:TF | 0.913, 0.995, 161, pass | 1.000, 0.999, 32, pass | 0.500, 1.128, 32, fail |
| 10 | AV:TF | 0.956, 1.004, 159, pass | 1.000, 1.001, 32, pass | 0.531, 1.134, 32, fail |
| 1 | SYM:SYM | 0.950, 1.007, 161, pass | 1.000, 1.004, 32, pass | 0.500, 1.138, 32, fail |
| 4 | SYM:SYM | 0.837, 0.998, 159, fail | 1.000, 0.998, 32, pass | 0.500, 1.123, 32, fail |
| 7 | SYM:SYM | 0.919, 0.995, 161, pass | 1.000, 0.999, 32, pass | 0.500, 1.128, 32, fail |
| 10 | SYM:SYM | 0.956, 1.004, 159, pass | 1.000, 1.001, 32, pass | 0.531, 1.134, 32, fail |

**Can the comparison distinguish faulty from correct? Not in the test's setting.** With
the fault in both directions every seed and both orderings *pass*, with agreement 1.000
on 32 cells, while the correct model passes or fails on seed noise (agreement 0.83–0.96
on about 160 cells). Why, exactly (measured at every seed):

1. *The fault confines the backward particles above h.* Released in row 10 (just above
   h), they almost never reach rows 0–9: the faulty backward map there is 0.2% of the
   correct one (which held 10.5–10.8% of the correct backward map). The forward run with
   the same fault sends 43–47% more sensitivity from rows 0–9 to the receptor than the
   correct forward run.
   This is a gross violation of reciprocity, in rows 0–9.
2. *The joint cell selection removes those cells.* A cell is scored only if at least 50
   backward and 50 forward particles reach it; rows 0–9 have no backward particles, so
   only rows 10–11 (32 cells) are scored.
3. *The coverage check cannot see them.* Its excluded fraction is computed on the
   backward-selected cells with the backward sensitivity, and is 0.0 here. The same
   fraction computed on the forward side (forward-selected cells left unscored) is
   13.1–13.7% of the faulty forward map, above the 10% limit; the test does not compute it.
4. *In the scored cells the fault changes both directions alike.* Rows 10–11: backward
   +12.7% to +13.0%, forward +12.6% to +13.4%, so backward and forward agree (sum ratio
   0.998–1.004).

With the fault backward only, the same 32 cells are scored and every seed *fails*
(agreement 0.50–0.53, sum ratio 1.12–1.14). So the earlier review's explanation, "the joint
cell selection and the coverage verdict remove the cells where it shows", is
**confirmed** for where the violation is (points 1–3), and it is not the whole cause:
in the cells that remain, the fault's being applied in both directions is what makes
them agree (point 4). Either change alone would stop the pass: a coverage check on the
forward side would make the result "insufficient"; the fault backward only makes it
"fail". (Argued from the measured numbers; neither change was made to the test.)

**The direct unit test of the fault** is
`tests/test_hanna.py::test_drift_stencil_stays_on_the_particles_side_of_h` (it checks
that the drift gradient within 1 m of h is one-sided, and that a straddling stencil there
would be dominated by the jump, by more than ten times). It passed in this task's runs
with all four and `symmetric` (§4.1). Not changed.

### 4.7 Cost of `symmetric` with all four on (part 6c)

Step-phase time with synchronised phase timers (`GLIDE_PHASE_TIMERS=1`,
`GLIDE_PHASE_TIMERS_SYNC=1`, `scripts/agent/benchmark.py --json`), all four on, AV and SYM
interleaved (AV, SYM, SYM, AV, AV, SYM over seeds 42, 1042, 2042), each mode in one hold
with the GPU otherwise idle (measured; `analysis.py cost`, `outputs/agents/COMBO/cost/`).
Eager: 4 releases × 20,000 particles, 420 steps. Compiled: 1 release × 20,000 particles,
420 steps, warm compile cache (the compiled step phase includes the first step's cache
load).

| mode | step phase, AV (s) | step phase, SYM (s) | SYM/AV − 1 per seed | mean ± SE (3 seeds) |
| --- | --- | --- | --- | ---: |
| eager | 123.6, 131.3, 134.3 | 139.4, 127.0, 132.3 | +12.7%, −3.3%, −1.5% | +2.6 ± 5.1% |
| compiled | 16.9, 16.8, 17.4 | 17.9, 16.8, 17.3 | +5.7%, −0.3%, −0.5% | +1.6 ± 2.0% |

- No cost difference is resolved: on the step phase, SYM against AV is +2.6 ± 5.1% eager
  and +1.6 ± 2.0% compiled; a difference above about 13% eager or 6% compiled (mean + 2 SE)
  is unlikely at this power. Each mode has one high SYM run at seed 42 (eager +12.7%,
  larger than the 8.7% span of the three eager AV runs); with three runs per arm one such
  run cannot be told from a real difference, hence the wide SE.
- Wall per step between steps 100 and 400 (from the log timestamps) gives −4.0 ± 0.6%
  compiled and +2.2 ± 4.6% eager. In compiled runs this wall is dominated by the met
  fetch and the gridder (31 s and 12 s against 17 s for the step phase over the run), which
  do not depend on the order, so the −4% is not a step cost (not explained here; it is
  not used).
- Argued, from the code (`HannaScheme._step_core`): `symmetric` runs two half-length RK2
  advection legs where `advect_first` runs one full one, so it adds one RK2 leg (two wind
  interpolations) and one smooth-wall reflection per particle per outer step, against
  the turbulence sub-steps (32 per step, each interpolating the turbulence fields). A few
  per cent of the step at most is the expectation, consistent with the measurement.


### 4.8 The three-option arm (convection option off), two cases

on3 (all four but `emanuel.mass_consistent_layers`) under both orders, same seeds as the
part-3 runs, for TAC 185 m on the 17 January night (3001) and Mace Head on 19 January
(3201), hold H8 (measured; `analysis.py change --arm on3`, `tables_change_on3.txt`;
`analysis.py convorder`, `tables_convorder.txt`; conv × order =
(SYM/AV − 1)_on4 − (SYM/AV − 1)_on3, joint jackknife over the four runs):

| case | on3 SYM − AV, 0–40 m | on4 SYM − AV, 0–40 m | conv × order, 0–40 m | 40–1,000 m | 1–5 km | first moment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TAC 185 m, 17 Jan night | +0.30 ± 0.13% | +0.33 ± 0.11% | +0.03 ± 0.05% | −0.01 ± 0.05% | +0.01 ± 0.10% | +0.04 ± 0.06 km |
| MHD 10 m, 19 Jan day | +0.01 ± 0.16% | +0.15 ± 0.12% | +0.13 ± 0.17% | +0.21 ± 0.21% | −0.10 ± 0.10% | +0.09 ± 0.28 km |

- conv × order within 1.6 SE in every total, age band and moment of both cases (expected
  within 3 SE): no interaction of the convection option with the order is resolved. At
  TAC 185 m at night on3 and on4 give the same order change in the first 12 h (the 0–3 h
  change is +2.04 ± 0.35% in both; I in the 3–6 h and 6–12 h bands is 0.00), as expected
  where the column does not fire near the receptor at night (argued).
- Dropped, in the stated order (§3): the on3 pairs of the other four part-3 cases and the
  on3 interaction replicas, so the "recurs in the on3 arm" clause of the interaction rule
  (§2) could not be applied; no entry needed it (none beyond 3 SE).

### 4.9 Follow-up: the near-receptor change at Tacolneston 185 m (outer step, two more nights, theory)

Near-receptor = the 0–40 m footprint in the cells whose centres lie within 50 km of the
receptor; "0–3 h" and "all ages" are age bands of it (24 h runs); totals are whole-domain
0–40 m (measured; `analysis.py nearrec`, records `tables_nearrec_*.txt`). Within one
outer step the orders share the seed and pair by member; across outer steps the joint
jackknife over the member index is used whatever the pairing (r is reported).

**(a) Outer step, 17 January night, all four on, seed 3001, 24 h** (hold P1; measured;
`tables_nearrec_tacn17_s3001.txt`). 30 s with 16 sub-steps (sub-step 1.875 s, as 32 at
60 s) and 60 s with 32; `turbulence_first` at 60 s only. Member means (s m³ kg⁻¹):

| quantity | AV 60 s | TF 60 s | SYM 60 s | AV 30 s | SYM 30 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| near-receptor, 0–3 h | 75.64 | 80.39 | 78.15 | 77.53 | 79.18 |
| near-receptor, all ages | 88.18 | 94.41 | 91.49 | 90.62 | 92.57 |
| total 0–40 m, 0–3 h | 104.4 | 108.3 | 106.6 | 105.7 | 107.2 |
| total 0–40 m, 0–24 h | 5375 | 5419 | 5395 | 5377 | 5391 |

| comparison (paired within a step; r) | near, 0–3 h | near, all ages | total, 0–3 h | total, 0–24 h |
| --- | ---: | ---: | ---: | ---: |
| D60 = SYM/AV − 1 at 60 s (0.87–0.92) | +3.33 ± 0.45% | +3.75 ± 0.46% | +2.04 ± 0.35% | +0.37 ± 0.11% |
| SYM/TF − 1 at 60 s (0.93–0.96) | −2.79 ± 0.25% | −3.10 ± 0.27% | −1.59 ± 0.24% | −0.43 ± 0.08% |
| D30 = SYM/AV − 1 at 30 s (0.92–0.97) | +2.13 ± 0.25% | +2.15 ± 0.27% | +1.42 ± 0.29% | +0.26 ± 0.08% |
| D30/D60 (first order: 0.5) | 0.64 ± 0.11 | 0.57 ± 0.09 | 0.70 ± 0.17 | 0.69 ± 0.28 |
| D60 − D30 | +1.20 ± 0.47% | +1.60 ± 0.46% | +0.62 ± 0.40% | +0.11 ± 0.13% |
| AV 30 s / AV 60 s − 1 (r 0.21) | +2.50 ± 1.32% | +2.77 ± 1.45% | +1.20 ± 1.00% | +0.04 ± 0.26% |
| SYM 30 s / SYM 60 s − 1 (r 0.01) | +1.31 ± 1.44% | +1.19 ± 1.57% | +0.59 ± 1.11% | −0.07 ± 0.26% |
| AV 60 s / (2 AV30 − AV60) − 1 | −4.76 ± 2.41% | −5.24 ± 2.62% | −2.35 ± 1.91% | −0.08 ± 0.52% |
| SYM 30 s / (2 AV30 − AV60) − 1 | −0.30 ± 1.18% | −0.53 ± 1.31% | +0.23 ± 0.95% | +0.22 ± 0.29% |

- *Against the predictions (§2, follow-up):* D30/D60 near ½, `turbulence_first`
  mirroring, `advect_first` moving toward `symmetric` by about ½ D60 and `symmetric`
  moving by less than its error were all predicted, and all are what was measured, at the
  precision stated below.
- *Mirror:* at 60 s `turbulence_first` lies on the other side of `symmetric` from
  `advect_first`, by a similar amount (near-receptor 0–3 h: AV −3.2%, TF +2.9% from SYM;
  the whole-domain 0–3 h total likewise, −2.0% and +1.6%), with `symmetric` near the
  midpoint of the two one-sided orders (measured). The near-receptor difference is the
  one-sided orders' splitting error, of opposite sign for the two.
- *Outer step:* halving the step shrinks the SYM−AV difference to 0.57–0.64 of its 60 s
  value near the receptor (D60 − D30 = +1.2 ± 0.5% at 0–3 h, +1.6 ± 0.5% at all ages:
  2.6 and 3.5 SE), within about 1.5 SE of the 0.5 a first-order error of `advect_first`
  against a converged `symmetric` gives (measured). D30 ≈ D60, the outcome that would have
  left the order undecided, is excluded at 2.6–3.5 SE.
- *Each order across steps* (members do not pair across steps: r 0.0–0.2, as predicted,
  so these errors are nearly unpaired, 1.3–1.6%): `advect_first` rises by +2.5 ± 1.3%
  near the receptor at 0–3 h from 60 to 30 s (expected +1.7% from ½ D60), `symmetric` by
  +1.3 ± 1.4% (expected about 0). Neither is resolved on its own, and the difference
  between them is not resolved either; the paired D ratio carries the result.
- *Which order the evidence favours:* `symmetric` (measured, one night; two seeds for the
  D ratio, one for the cross-step comparisons):
  the one-sided orders mirror each other about it, their difference from it shrinks
  roughly in proportion to Δt, and `symmetric` at 30 s agrees with the first-order
  (Richardson) extrapolation of `advect_first` to Δt → 0 (−0.3 ± 1.2% near the receptor
  at 0–3 h, −0.5 ± 1.3% at all ages).
- *How far production (`advect_first`, 60 s) is off near the receptor* on this night
  (measured, three estimates of the converged value): against `symmetric` at 60 s
  (paired) **−3.2 ± 0.4%** at 0–3 h and −3.6 ± 0.4% at all ages; against `symmetric` at
  30 s (unpaired) −4.5 ± 1.3% and −4.7 ± 1.4%; against the Richardson value of
  `advect_first` alone −4.8 ± 2.4% and −5.2 ± 2.6%. The paired estimate assumes
  `symmetric` at 60 s converged, which is supported to its error only (SYM 30/60 − 1 =
  +1.3 ± 1.4%), so production's near-receptor sensitivity on this night is low by about
  3–5%: the 60 s value is 3.2 ± 0.4% below `symmetric` and not distinguishable from
  4.5% below the 30 s estimates. The whole-domain 0–24 h total is low by 0.4 ± 0.1%.
- *Second seed at 30 s* (hold P3, seed 3051, AV and SYM at 30 s only; measured,
  `tables_nearrec_tacn17_s3051.txt`): D30 = +1.61 ± 0.30% near the receptor at 0–3 h
  (+1.78 ± 0.31% at all ages; whole-domain 0–3 h +1.04 ± 0.23%). Over two independent
  seeds at each step (D30: 3001, 3051; D60: 3001 and the replica's 42; independent runs,
  so their errors combine in quadrature; seed 3001 is in both, with members unpaired
  across steps), D30/D60 = **0.55 ± 0.08** near the receptor at 0–3 h, 0.52 ± 0.07 at
  all ages and 0.56 ± 0.10 for the whole-domain 0–3 h total (D60 − D30 = +1.5 ± 0.4%,
  +1.8 ± 0.4%, +1.0 ± 0.3%): consistent with the 0.5 of a first-order error of
  `advect_first` against a converged `symmetric`, and the difference from no change is
  4–5 SE (derived from the measured entries).


**(b) Two more stable nights at Tacolneston 185 m** (hold P2; measured;
`tables_nearrec_tacn29_s3801.txt`, `tables_nearrec_tacn31_s3901.txt`). Rule, fixed before
any footprint was looked at (meteorology only, ERA5 at the receptor, 03–06 UTC, release at
06 UTC as on 17 and 25 January): the surface sensible heat flux downward at every hour
(stable), and the mean boundary-layer height between the inlet's 185 m and 400 m, so the
inlet lies inside a shallow stable boundary layer and near-surface footprint in the first
3 h is possible; of the qualifying January nights other than 17 and 25 January (ten:
5, 11, 14, 16, 18, 19, 27, 28, 29, 31), the two whose mean is nearest 17 January's 217 m.
17 January passes the rule; 25 January (mean 95 m) fails it, as its missing near-receptor
footprint requires. Chosen: 29 January (mean 212 m; 245 → 192 m from 03 to 06 UTC) and
31 January (194 m; 112 → 264 m). Seeds 3801 and 3901, 60 s, all four on, 24 h, TAC 10 m
released in the same runs.

| night (seed) | BLH 03→06 UTC | near, 0–3 h | near, all ages | total, 0–3 h | total, 0–24 h | horizontal term, 0–3 h / all ages (c) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 17 Jan (3001), TAC 185 m | 277 → 168 m | +3.33 ± 0.45% | +3.75 ± 0.46% | +2.04 ± 0.35% | +0.37 ± 0.11% | +0.3% / +0.8–0.9% |
| 17 Jan (42), TAC 185 m | | +3.47 ± 0.40% | +3.76 ± 0.42% | +2.32 ± 0.28% | +0.70 ± 0.10% | |
| 29 Jan (3801), TAC 185 m | 245 → 192 m | +0.92 ± 0.06% | +1.04 ± 0.06% | +0.70 ± 0.06% | +0.18 ± 0.07% | +0.24% / +0.43% |
| 31 Jan (3901), TAC 185 m | 112 → 264 m | +0.21 ± 0.04% | +0.34 ± 0.05% | −0.03 ± 0.03% | −0.04 ± 0.11% | +0.25% / +0.79–0.82% |
| 29 Jan (3801), TAC 10 m | | −0.11 ± 0.01% | −0.13 ± 0.01% | −0.10 ± 0.01% | −0.01 ± 0.06% | |
| 31 Jan (3901), TAC 10 m | | −0.07 ± 0.02% | −0.11 ± 0.03% | −0.05 ± 0.02% | +0.01 ± 0.07% | |

(SYM/AV − 1 at 60 s, paired by member, r 0.97–0.99 near the receptor; the 17 January
rows are 24 h runs, the seed-42 row the replica's TACn release, §4.2.)
- *Sign:* the same on all three nights at the 185 m inlet (SYM above AV near the
  receptor), beyond 5 SE on each (measured).
- *Size:* not the same. On 29 and 31 January the near-receptor change is +0.9% and +0.2%
  at 0–3 h (+1.0% and +0.3% at all ages), a quarter to a sixteenth of 17 January's
  +3.3–3.5%; only 29 January reaches 1%, at all ages. 17 January is the largest of three
  nights, not typical of them (measured; three nights, so no distribution). Against the
  prediction (same sign, 1–4%): the sign holds, the size is below the predicted range on
  both nights.
- The split into the two parts of (c) follows the nights: on 31 January the whole-domain
  0–3 h residence does not change (−0.03 ± 0.03%) and the near-receptor change (+0.2–0.3%)
  is about the horizontal term's size (+0.25% at 0–3 h); on 29 January the residence part
  is +0.7% and on 17 January +2.0–2.3%. The residence part is largest on the night whose
  boundary layer falls through the inlet height towards the release (17 January, 168 m at
  06 UTC with the inlet at 185 m) (measured sizes; the association with the boundary-layer
  height is an observation from three nights, argued, not tested).
- TAC 10 m on the same nights: −0.07% to −0.13%, resolved but far below 1%, as expected
  for a surface receptor (measured).


**(c) Theory** (derived from `docs/validation/step-splitting.md` §2 and the code).
`advect_first` advects each outer step with the height at its start
(`HannaScheme._step_core`), so a particle that has come down from the inlet into slower
near-surface air has used the faster inlet wind for half a step too long: by the
document's own formula, x_n^AV − x_n = +½Δt [U(z_n) − U(z_0)], which with x decreasing
upwind and U(z_n) < U(z_0) puts the `advect_first` node ½Δt [U(z_0) − U(z_n)] *further
upwind* than the trapezoid path, and `turbulence_first` the same distance downwind.
(The prose under the formula says "toward the receptor for `advect_first`"; that does not
follow from the formula with these signs, and the measured along-axis moment agrees with
the formula: SYM − AV = −0.22 ± 0.09 km at 17 January, §4.3.) On the 17 January night the
ERA5 wind at the receptor is 6.9–10.3 m s⁻¹ at 185 m and 2.4–4.4 m s⁻¹ at 20 m between 03
and 07 UTC (difference 3.5–5.9, mean about 4.5 m s⁻¹), so the shift is about
½ × 60 s × 4.5 m s⁻¹ ≈ 135 m at 60 s (68 m at 30 s). Moving the `advect_first` mean map
135 m toward the receptor along its axis changes the near-receptor sum by **+0.3%** at
0–3 h and **+0.8–0.9%** at all ages (the two axis choices; `analysis.py shiftpred`),
against the measured SYM/AV − 1 of +3.3 ± 0.5% and +3.75 ± 0.46% (seed 3001). A horizontal
shift moves sensitivity between cells and does not change the whole-domain 0–3 h total,
which changes by +2.0 ± 0.4% (seed 3001) and +2.3 ± 0.3% (seed 42).
- The formula predicts the sign of the near-receptor change (SYM above AV) and about a
  tenth (0–3 h) to a quarter (all ages) of its size; it predicts no change of the
  whole-domain 0–3 h near-surface residence, which is what carries most of the
  near-receptor change. So most of the measured change is a change in how long particles
  from the elevated inlet spend in the 0–40 m layer in their first hours, not the
  horizontal boundary term (derived). That residence change behaves like a splitting
  error too: `turbulence_first` mirrors it about `symmetric` and it shrinks with the outer
  step (whole-domain 0–3 h: SYM/TF − 1 = −1.6 ± 0.2% against SYM/AV − 1 = +2.0 ± 0.4% at
  60 s; +1.4 ± 0.3% at 30 s; (a), measured). The step-splitting document's formula covers
  horizontal positions only; which first-order term in the step moves the vertical
  residence (for example where in the step the turbulence reads its column relative to
  the advection, with the inlet close to the boundary-layer top on this night) is not
  identified here.

## 5. Conclusions

**(a) Interaction.** No interaction by the pre-stated rule: on the five reused
receptor-cases no entry of I = (SYM/AV − 1)_on4 − (SYM/AV − 1)_off is beyond 3 SE, on any
layer total, age band, first moment or localized source (measured, §4.2). Post hoc, their
mean on the 0–40 m total is +0.11 ± 0.03% (3.7 SE, joint jackknife): with all four on,
`symmetric` raises the near-surface total by about 0.1% more than without them. One
receptor-case (Mace Head, 17 January) has a per-cell rms of I beyond noise of 0.54%, at
the pre-stated 0.5% threshold and not distinguishable from it. Single entries on the
1–5 km total, the first moment, one age band and some localized sources exceed the
pre-stated per-entry bounds as point estimates, all unresolved (§4.2), so the absence of
interaction is established at 3 SE, not at those bounds everywhere. In combination, the
earlier studies' conclusions are not contradicted: on the 0–40 m total the options-off
step-order changes are reproduced within 0.21% with all four on (measured); the
near-receptor change at the elevated inlet at night is the step order's own (measured,
with and without the options); at Mace Head on 25 January that is inferred from the
night replica, not measured (§4.4); 32 sub-steps remain within 0.3% of 128 as point
estimates, with no order dependence resolved (§4.5); and the reciprocity harness, which
exercises only `half` of the four, gives the same agreement as with `half` alone (§4.6).
The three-option arm (convection option off) was run for two cases: conv × order within
1.6 SE in both (§4.8); its other pairs and replicas were dropped.

**(b) Size against a 1% tolerance.** With all four on, `symmetric` against
`advect_first` changes every layer total by at most 0.33% and every first moment by at
most 0.16% of its value, in six cases with their own seeds (measured, §4.3). Above 1%
are near-receptor quantities and one upwind single cell: the 0–3 h near-surface residence at Tacolneston 185 m
on one stable night (17 January, two seeds: +2.0 ± 0.4% and +2.3 ± 0.3%), and the
enhancement from a compact source at the receptor, +4.0% (patch) to +5.6% (single cell)
there and −1.3% to −1.5% at Mace Head on the least convective day (§4.4). Patch
sources 75 km and 400 km upwind change by less than 1% wherever resolved. A single cell
75 km upwind of Tacolneston 185 m at night changes by +5.9 ± 0.9% (member SE) while the
patch around it changes by +0.6%, so cell-scale sources near an elevated receptor at
night can change by several per cent; two other single-cell entries exceed 1% at just
over 2 SE.
The Tacolneston 185 m near-receptor change is of the same sign on two more stable
nights chosen by a meteorology-only rule, but much smaller: +0.9% and +0.2% within 50 km
at 0–3 h (+1.0% and +0.3% at all ages) against +3.3–3.5% on 17 January; TAC 10 m on those
nights changes by −0.1% (measured, §4.9b). So above 1% near the receptor is 17 January
(two seeds) and, marginally, 29 January at all ages; three nights give no distribution.
On 17 January the outer-step test (§4.9a) puts production's near-receptor sensitivity
(`advect_first`, 60 s) 3.2 ± 0.4% below `symmetric` at the same step and 4.5 ± 1.3% below
`symmetric` at 30 s.

**(c) For and against adopting `symmetric` in the same regeneration as the four options.**
- *For:* it is second order in the outer step where `advect_first` is first order
  (decision 0044); with all four on its effect is as without them within 3 SE in every
  entry (mean interaction on the 0–40 m total +0.11 ± 0.03%, post hoc); it compiles as one graph with all four (`compiles=2`, no graph break
  or recompile, run to completion), and its cold compile was not longer than the
  default's (one run each, on a shared node); the unit tests that fail
  with it as default are default-pinned or hand-code the `advect_first` leg (no fault);
  the default golden still passes bit for bit; adopting both in one regeneration costs
  one fixture regeneration instead of two.
  Its step-phase cost is not distinguishable from `advect_first` (+2.6 ± 5.1% eager,
  +1.6 ± 2.0% compiled, §4.7). On the 17 January night the near-receptor difference
  behaves as the one-sided orders' first-order splitting error: `turbulence_first`
  mirrors `advect_first` about `symmetric`, the difference shrinks to 0.57–0.64 of its
  60 s value at 30 s, and `symmetric` at 30 s agrees with the Δt → 0 extrapolation of
  `advect_first` (§4.9a; one night; D30/D60 = 0.55 ± 0.08 over two seeds at each step).
- *Against:* it changes near-receptor quantities by more than 1% at the elevated inlet at
  night (+4–6% for a source at the receptor on 17 January, two seeds; 0.2–1.0% within
  50 km on the two other nights tested, §4.9b) and at Mace Head on 25 January (−1.5%), so
  any comparison with earlier runs needs both changes accounted for; ten tests would need
  their references or default assertions rewritten for `symmetric` (eight encode the
  `advect_first` leg, two pin the default; §4.1); no unit test exercises conv with
  `symmetric`; the outer-step evidence that `symmetric` is nearer the Δt → 0 limit is
  one night (two seeds at 30 s; the cross-step comparisons, one seed), and the mechanism of most of the change (the 0–40 m
  residence in the first hours, §4.9c) is not identified in the code; and nearer the
  Δt → 0 limit of the model is not nearer the atmosphere: no tracer or observation
  comparison exists.
- No recommendation of a default is made here.

**(d) What this study does not cover.**
- The outer-step test (§4.9a) is one night; 30 s ran at two seeds (3001 with `symmetric` and `advect_first`; 3051 with the same two), with
  `turbulence_first` at 60 s only and no 15 s step; the near-receptor result is three
  nights at one inlet, chosen by one rule.
- One month (January 2024), one domain (EUROPE), 40 levels, 60 s steps, 32 sub-steps
  (128 on one night and one day); no 240-level or 30 s runs with all four on.
- Six part-3 cases and two replica days; each case is one seed, so the case-to-case
  spread mixes meteorology and seed.
- The interaction is measured on the two reused days only (seed 42); the part-3 cases have
  no options-off arm.
- The reciprocity harness exercises only `half` among the four options (§4.6), so it says
  nothing about rng, meander or conv in combination with the order.
- No unit test exercises conv together with the symmetric order (§4.1); that combination
  is covered only by the compiled smoke and the real-meteorology runs.
- Eager CUDA for every real-meteorology record (as the earlier studies); compiled runs
  only for the smoke configuration.
- Truth: no comparison with observations or a tracer experiment.

## 6. Reproducing

From a checkout of this branch (`PYTHONPATH=src`, `CUDA_VISIBLE_DEVICES=""` for CPU work):

```bash
# part 2: tests with all four on and symmetric as defaults (per-test counts in COUNTS)
ALLON_OPTIONS=all ALLON_STEP_SPLITTING=symmetric ALLON_COUNTS=COUNTS \
PYTHONPATH=src:scripts/validation/allon python -m pytest -p allon_plugin -p no:cacheprovider \
    $(cat outputs/agents/COMBO/tests/test_files.txt)   # the 19 files listed there
# a real-meteorology run (one case, arm and order; the GPU through the shared hold wrapper)
python scripts/validation/combo/runner.py realmet OUT/real --case tacn17 --arm on4 \
    --split symmetric --seed 3001
python scripts/validation/combo/runner.py hold OUT/gpu H1 JOBFILE --timeout 1440
# smoke configurations (compiled, parity, cost)
python scripts/validation/combo/runner.py smoke-config OUT.yaml --arm on4 --split symmetric \
    --seed 42 --output RUN_DIR
# reciprocity, one seed and regime, with the planted fault (about 60 min on 2 threads)
ALLON_OPTIONS=all python scripts/validation/allon/allon_plugin.py run \
    scripts/validation/combo/runner.py recip OUT/recip --seed 1 --threads 2 --cases \
    convective_surface=AV:TF,SYM:SYM \
    convective_above_h=AV:TF,SYM:SYM,xAV:xTF,xSYM:xSYM,xAV:TF,xSYM:SYM
# tables (one command per table)
python scripts/validation/combo/analysis.py {pairing,change,sources,interaction,isources,
    convorder,substeps} OUT/real            # change and sources also with --arm on3
python scripts/validation/combo/analysis.py {recip,straddle} OUT/recip
python scripts/validation/combo/analysis.py cost OUT/cost/*.json
python scripts/validation/combo/analysis.py confighash OUT/real
python scripts/validation/combo/analysis.py runs RUN_COMPILED RUN_EAGER   # compiled vs eager
python scripts/validation/cpu_gpu_parity.py --receptor -9.9046 53.3267 \
    --cpu CPU_RUN_1 CPU_RUN_2 CPU_RUN_3 --cuda CUDA_RUN_1 CUDA_RUN_2 CUDA_RUN_3 --json OUT.json
```

The job files of every GPU hold (exact commands) are in `outputs/agents/COMBO/jobs/`
(`H1.tsv`–`H8.tsv`, `H7b.tsv`), run by `runner.py hold`: H4 onwards through the shared
queue `outputs/agents/gpu_hold.sh`, H1–H3 under the node lock taken directly, before the
shared queue was introduced.
