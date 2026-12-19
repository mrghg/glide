# 0039 — Hanna turbulence: the drift kick in the displacement of its own sub-step (proposed; option added, default unchanged)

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
- On real meteorology (six stable nights, two convective days) the option
  leaves no sub-step dependence above a few tenths of a percent between 8 and
  64 sub-steps (pooled Tacolneston 185 m +0.15%, +0.06%, +0.18% ± 0.04%,
  −0.00%; 10 m and Mace Head within 0.07%), where production at 32 is +1% to
  +2.7% at Tacolneston (measured).
- Its cost is not measurable (step phase −1.2% ± 1.9%, eager GPU; measured);
  the compiled path was not benchmarked.
- The existing gates pass with it forced on, and its gate values sit closer to
  their limits (near-surface within 0.013 of 1 at 8–32 sub-steps; σ-floor
  exchange ratio 1.16 → 1.07 at 16) (measured).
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

- The pre-stated interface test fails in 2 of 24 entries: at 16 sub-steps the
  option is further from 1 than production by more than 2 paired SE in one
  50 m band beside $h$ (stable above, neutral below; +0.009 and +0.013). The
  option changes the crossing by a first-order amount, as derived; the change
  falls with the sub-step.
- The spread of a convective release at 3 minutes has an error of about the
  same size as production's, of opposite sign.
- Steady reciprocity at 128 is 1.026 ± 0.011 with the option (1.10 without);
  the remaining dependence is in the forward run and is not explained.
- A +0.2% residual at the 185 m inlet at 32 sub-steps on real nights is
  significant pooled but not monotone in the count; the interface rule and the
  inlet's position against $h$ were tested and refuted as its explanation, and
  a seed replicate of its largest entry (19 Jan) did not reproduce it
  (+0.30% ± 0.10% with seed 42, −0.26% ± 0.15% with seed 43), which also
  questions the member-jackknife SEs of these comparisons.
- Found on the way, not caused by the option: the slow gate
  `test_backward_footprint_equals_forward_concentration[convective_above_h]`
  fails on `main` (agreement 0.894 against 0.90); it passes with the option.

**Status.** Proposed. Option implemented, default `full`. Open for the human:
the default (`half` or `full`) for v1, in view of the points above; and what to
do about the slow reciprocity gate failing on `main`.
