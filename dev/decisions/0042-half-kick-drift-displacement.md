# 0042 — Hanna turbulence: the drift kick in the displacement of its own sub-step (proposed; option added, default unchanged)

**Context.** Each vertical sub-step of `HannaScheme` adds the drift kick
$A\Delta$ to $w'$ and then moves the particle with the new $w'$, so the drift
displaces the particle by $A\Delta^2$ where a constant acceleration moves it
$A\Delta^2/2$. Task A5A-SUB (PR #103) and its review derived that this leaves a
first-order stationary error,
$\partial \ln p/\partial z = (1 - 2k)(\Delta/2T_{Lw})(\partial \ln\sigma_w^2 + \partial \ln\rho)$
with $k$ the share of the kick taken out of the displacement, and measured that
it carries most of the stable-night sub-step error that
[0038](0038-v1-numerical-defaults.md) found at the shipped 32 sub-steps
(+1% to +3.7% in the 0–40 m footprint of a stable night-time receptor against
128). A harness diagnostic with $k = 1/2$ removed it in closed columns and on a
synthetic night and 88–89% of it on two real nights. Task HALFKICK put it in the
model as an option and tested it
([docs/validation/substep-error.md](../../docs/validation/substep-error.md)).
*Qualified, 21 Dec 2026:* the 88–89% is a point estimate from seed-42 runs; at the
185 m inlet seed 42 sits +0.32% ± 0.12% above independent seeds in the
32-against-128 ratio
([docs/validation/standard-errors.md](../../docs/validation/standard-errors.md) §2).
*Reframed, 22 Dec 2026:* "+1% to +3.7%", and "+1% to +2.7%" below, compare production with its
own 128-sub-step run, which carries about a quarter of the same error. Against the half kick at
128, the best converged reference here, production at 32 is +1.3% to +5.0% at Tacolneston on six
nights and `half` at 32 within 0.5%, one noisy entry apart
([substep-error.md](../../docs/validation/substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)).

**Decision (proposed, for Matt's review).**

- Add `turbulence.drift_displacement: full | half`, default `full` (unchanged
  behaviour, bit-identical outputs). `half` displaces each sub-step with
  $w' - A\Delta/2$; the stored $w'$, the interface rule, the ground reflection
  and $u'$, $v'$ are unchanged. Done in this task.
- Whether `half` becomes the v1 default is left open here: see Status.

**Rationale** (the derivation is in [physics.md §6](../../docs/physics.md),
"The drift in the displacement"; the numbers in the validation page).

- It removes the leading term of the stationary error, in every regime
  (closed columns within 0.006 of well mixed from 8 to 64 sub-steps, against
  up to 0.122 off), and makes the transient error 20–50 times smaller in a
  stable release (measured). It is not a second-order scheme: the transient
  error falls by 2.3–3.6 per halving, not a clean 4.
- On real meteorology (six stable nights, two weakly convective days) no
  pooled sub-step dependence is resolved between 8 and 64 sub-steps with the
  option, where production at 32 is +1% to +2.7% at Tacolneston (measured).
  The pooled point estimates against 128 are within 0.2% at every inlet and
  count, but all cases share seed 42: with the joint jackknife over members the
  95% intervals reach about +0.35–0.4% at the 185 m inlet (8 and 32 sub-steps;
  measured, task HKLOOSE, 20 Dec 2026). The data do not show that fewer than
  32 sub-steps suffice: single cases reach +0.96% ± 0.24% at 8 and +0.73% ±
  0.27% at 16 (17 Jan, 185 m), and the coupled convective column +0.3% at 8
  and +0.2% at 16 (0–40 m; measured). Resolving 0.2% would take about 5 cases
  per count, each with its own seed and 128 run, or 10–18 if the 185 m
  within-case SE is optimistic by 1.5–2: 1–2 GPU-hours or more (derived).
  *(Qualified, 21 Dec 2026: SECHECK's merged page withdraws that factor; the
  within-case SE is sound, λ̂ 1.04, 95% 0.78–1.30, so about 5 cases per count is
  the estimate.)*
  The 64-sub-step runs sit about 0.1–0.15% low at Tacolneston 10 m against
  both 32 and 128 in 9 of 9 cases (reviewer's finding, rechecked). Task
  HKLOOSE accounts for this by the noise: at one seed and count the cases
  share much of the draw sequence particle for particle, so the seed-42 cases
  share much of one realisation per count. Member values correlate across
  nights at 0.45, and the option and production runs at 0.94. At independent
  seeds the offset is not seen (−0.03% ± 0.035%), which excludes −0.15% but
  not about −0.08% (measured; the validation page, "The 64-sub-step offset").
- Its cost is not resolved, eager or compiled (measured). On the eager GPU path,
  the step phase differs by −1.2% ± 1.9%. On the compiled path (20 Dec 2026, task
  HKLOOSE), the step phase differs by −0.7% ± 1.3% (half − full). That figure is
  from three runs per arm of `bench_full.yaml`/`bench_half.yaml` (12 h, 960
  steps, 12 × 20,000 particles), run one at a time and interleaved on one GPU with
  a warm inductor cache. Those timed runs (05:03–05:11 UTC) were run by the
  coordinating session with HKLOOSE's script. A cost above about 2% is excluded at
  roughly 2 SE (about 3% with a t interval on three runs). The cold
  `GLIDE_COMPILE=1` compile with the Isambard toolchain completes with the option
  on and off alike, in about 16–17.5 min (one concurrent run each). Every
  compiled run logged `compiles=2` and no graph break or recompile (the
  validation page).
- Its gate values sit closer to their limits (near-surface within 0.013 of 1
  at 8–32 sub-steps; σ-floor exchange ratio 1.16 → 1.07 at 16), and the
  existing gates pass with it forced on at their own seeds (measured).
- It removes the near-surface reciprocity sum error: in the reviewer's runs of
  the steady reciprocity cases at seeds 0–5 (27 runs per option) the sum
  criterion fails in 11 of 27 runs off and 0 of 27 on, the verdict in 16 and 6;
  on the moving-h surface receptor (seeds 0–2) the mean sum goes from 1.0065 to
  1.0001 (reviewer's runs; counts recomputed from its records).
  *Qualified, 21 Dec 2026* (task A6TABLE, PR #109, 8 seeds per case;
  [docs/VALIDATION.md §3](../../docs/VALIDATION.md)): the sum fails in 16 of 40
  runs off and 1 of 40 on, the verdict in 23 and 7. Systematic cell failures remain at the
  two surface receptors with the option on, mostly from the order of advection and
  turbulence within a step (draft PR #114), not from the sub-step; a perfect model
  fails a single-seed run 7.5–14% of the time there (that task's review).
- The choices inside it follow from the derivation: the boundary rules see the
  end-of-sub-step velocity (the reflection is the mirror of the
  constant-acceleration path; crossings are decided from positions); the 4σ clip
  acts first (it bounds the velocity that feeds back; the displacement velocity
  feeds nothing back); the floor layer needs nothing (zero gradient); the free
  troposphere gets the same correction (same drift form); $u'$, $v'$ and the
  meander have no drift kick to move.

**Rejected alternatives.**

- *More sub-steps instead.* The error is first order, so halving it costs twice
  the sub-step work; 128 sub-steps still leave about 0.5–1.2% on real nights
  (A5A-SUB, paired).
- *A second-order splitting or the exact joint OU update* (queue A5b's other
  candidates): larger changes to the most validated code; not evaluated here.
- *Moving the whole kick out of the displacement* ($k = 1$): flips the sign of
  the error (measured by A5A-SUB).

**Against, or not settled** (measured unless marked):

- The pre-stated interface test failed in 2 of 24 entries: at 16 sub-steps the
  option is further from 1 than production by more than 2 paired SE in one
  50 m band beside $h$ (stable above, neutral below; +0.009 and +0.013). The
  independent review attributes the paired change beside $h$ to removing
  production's bulk tilt (it matches the diffusion-limit prediction, which has
  no interface term, at every count), notes that the absolute band values carry
  seed noise 3–6 times the paired SE the criterion used, and finds that with 20
  seeds the stable entry reverses. Splitting the sub-step at the crossing time
  would treat the interface properly; it is not shown to be needed at the
  0.005 level.
- The correction is not the right one where the sub-step approaches $T_L$: in
  the A5A-SUB reviewer's steep column ($\Delta/T_L$ up to 3.75 at 8 sub-steps)
  it leaves +0.12, against +1.07 in production (measured by that reviewer).
- The spread of a convective release at 3 minutes has an error of about the
  same size as production's, of opposite sign (8·10⁻⁴ of the spread, first
  order in both).
- Steady reciprocity at 128 is 1.026 ± 0.011 with the option (1.10 without);
  the remaining dependence is in the forward run and is not explained.
- A +0.2% residual at the 185 m inlet at 32 sub-steps on real nights is
  significant pooled but not monotone in the count, does not reproduce with
  another seed on 19 Jan (+0.30% ± 0.10% with seed 42, −0.26% ± 0.15% with
  seed 43), and is of the size the 64-sub-step offset shows to be unresolved;
  it is not established as a sub-step error. (The member-jackknife SEs are
  sound against seed-to-seed spread: the reviewer's 24 comparisons give
  $\chi^2$/dof 28.0/24. They are not sound for a pool over cases that share
  a seed. HKLOOSE reads this residual as the same shared realisation, at seed 42
  and 32 sub-steps: against 128, +0.18% ± 0.081%, z +2.2 with the joint
  jackknife over members, as on SECHECK's page; against the line through 8 and
  128, z +1.9.) *Qualified, 21 Dec 2026:* every seed-42 entry at 185 m carries
  a shared high draw (seed 42 sits +0.32% ± 0.12% above six independent seeds per
  night in the production ratio; argued to apply to the half kick too), and
  HALFKICK's own noise test (H0) is, by its own pre-stated rule, confirmed as
  noise once the members are kept as the unit (1.8σ;
  [docs/validation/standard-errors.md](../../docs/validation/standard-errors.md) §4).
- Found on the way, not caused by the option: the slow gate
  `test_backward_footprint_equals_forward_concentration[convective_above_h]`
  fails on `main` at its own seed (agreement 0.894 against 0.90). That is a
  seed fluctuation, which the option does not fix (0.906 with it at that seed,
  but the reviewer's seeds 0–5 fail once each way). Its planted-fault companion
  `[straddling_stencil]` has no power: the fault is applied to the forward runs
  too, which preserves reciprocity. *(Qualified, 21 Dec 2026: task A6TABLE found
  a different reason. The fault breaks reciprocity grossly, a one-way valve at
  $h$, but the joint cell selection removes every cell where it shows; the
  0.938 → 0.894 change of `[convective_above_h]` is one seed's scatter,
  docs/VALIDATION.md §3.)*
- Adding the key changes `resolved_config_sha256` with the option off
  (footprints and endpoints bit-identical); provenance keyed on that hash will
  see a change.

**Status.** Proposed. Option implemented, default `full`. Open for the human:
the default (`half` or `full`) for v1, in view of the points above; and what to
do about the slow reciprocity gate that fails on `main` at its seed and its
companion that has no power.
