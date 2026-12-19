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

**Status.** Proposed. Option implemented, default `full`. Open for the human:
the default (`half` or `full`) for v1, given the interface test's result and the
remaining points listed in the validation page.
