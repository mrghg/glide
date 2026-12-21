# Why the step order changes the near-receptor footprint on some stable nights (task NEARREC)

A diagnosis. No model behaviour was changed: nothing under `src/` was edited, no default,
fixture, tolerance or marker; the hooks are monkeypatched inside
`scripts/validation/combo/runner.py` (module `scripts/validation/combo/nearrec.py`).
Labels: **measured** (run here, record named), **derived** (working shown), **argued**.
Records under `outputs/agents/NEARREC/` of the main checkout, large files under
`/scratch/u6za/chxmr.u6za/NEARREC/`.

The observation (task COMBO, [options-and-step-order.md](options-and-step-order.md)
§4.9): at Tacolneston, release at 185 m at 06 UTC, all four options on, 60 s, 32
sub-steps, 16 × 20,000, the 0–40 m footprint within 50 km of the receptor at ages 0–3 h
changes by SYM/AV − 1 = +3.33 ± 0.45% on the 17 January night (seed 3001),
+0.92 ± 0.06% on 29 January and +0.21 ± 0.04% on 31 January; `turbulence_first`
mirrors it; it roughly halves at 30 s; most of it is a change of the whole-domain 0–40 m
residence at 0–3 h (+2.0%), which the horizontal splitting term of
[step-splitting.md](step-splitting.md) §2 cannot produce.

## 1. What the code does in one outer step (read before any run; argued)

Static (CUDA) path, `HannaScheme._step_core`, backward from `t_cursor` to `t_cursor − Δt`:

1. *Leading leg.* `advect_first` (AV): one RK2 leg over Δt; `symmetric` (SYM): an RK2
   half leg; `turbulence_first` (TF): none. The leg moves x, y by the resolved wind and
   z (height above ground) by the resolved w only.
2. *Column read, once per outer step,* at the horizontal position after the leading leg
   (AV: the end-of-step position; SYM: half way; TF: the start), at the step's midpoint
   time weight t_α in every order (`_gather_static_inputs` lerps the surface fields with
   t_α; `_step_core` samples them with `_bilinear_at` at `particles[:, 0:2]` after the
   leg): h (`blh`), u*, the heat flux, surface pressure and temperature, hence L and w*,
   the boundary-layer σ/T_L profiles, the interface σ's at h, the free-troposphere
   closure, the density, the wind axes and σ_m. h is constant through the sub-steps.
3. *Sub-steps* (32) from the height after the leading leg; σ, T_L and the drift
   re-evaluated at each sub-step's height in that one column; the Thomson–Physick–Maryon
   rule at h acts only on a sub-step displacement that crosses the step's h; the ground
   reflection inside the loop.
4. *Trailing leg* (TF: Δt; SYM: Δt/2) from the height the sub-steps end at, then the
   smooth-wall reflection of a ground crossing.
5. The runtime (`main._run`) deposits the trapezoid node *before* the step moves
   anything, at the node position, in every order; convection after the step.

So, relative to `symmetric`, `advect_first` runs the turbulence of a step in the column
half a step's advection further along the backward path, and from a height half a
step's vertical advection further along it; `turbulence_first` the same distance the
other way. Time is not shifted (t_α is the same in every order).

## 2. Hypotheses and their predictions (committed before any run)

D = SYM/AV − 1 of the near-receptor 0–40 m footprint at 0–3 h (185 m inlet); R3 = the
whole-domain 0–40 m residence at 0–3 h; g = h − z, a particle's distance below the h
it is given; s = distance along the backward path.

- **H1, the vertical part of the advection leg.** The sub-steps start at
  z − wΔt (AV), z − ½wΔt (SYM), z (TF) (backward), so g_AV − g_SYM = +½wΔt. With
  subsidence (w < 0) AV's turbulence acts closer to h, where σ_w is small and the
  interface reflects, so fewer particles from 185 m reach the surface layer: D > 0.
  *Predicts:* sign of D = sign of −w near the inlet; linear in Δt; independent of the
  sub-step count; nothing at the 10 m inlet (w → 0 at the ground, and a surface release
  hardly feels h); largest for small positive g at the inlet (h just above 185 m).
  *Decisive:* (i) a horizontally uniform column with constant h and w ≠ 0 shows D with
  the sign of −w, and with w = 0 the orders give bitwise the same heights; (ii) on the
  real night, AV with the leg's vertical displacement applied after the sub-steps
  instead of before (`AVz0`) moves R3 and D to SYM's by the H1 share.
- **H2, where the column is read.** AV reads h (and the rest of the column) at the
  end-of-step position, SYM half way, TF at the start, at the same time. Relative to
  SYM, AV sees h(s + ½UΔt): with h falling going upwind along the backward path
  (U·∇h > 0 forward in time) AV sees a lower h, a smaller g, less mixing down: D > 0.
  *Predicts:* sign of D = sign of U·∇h at the inlet height along the near path; linear
  in Δt; independent of the sub-step count; nothing at 10 m; largest for small
  positive g; zero in a horizontally uniform column. *Decisive:* (i) a uniform column
  with h(x) and a wind along x shows D ∝ U ∂h/∂x Δt, reversing with the gradient; (ii)
  on the real night, AV with the whole column read at the half-advected position
  (`AVc½`) gives SYM's R3 and D, with it read at the start (`AVc0`) TF's, and with only
  h moved (`AVh½`) shows how much of it is h.
- **H3, counting offset.** Argued absent from the code: every order deposits at the
  same nodes, at the complete position. *Predicts:* the 0–40 m particle count at the
  node and after the sub-steps (mid-step, before a trailing leg) differ between orders by
  much less than D. *Decisive:* the per-step diagnostic counts both.
- **H4, ground reflection after a leg.** Only a particle within |w|Δt (about 1 m) of
  the ground with the resolved w taking it down can cross; near the ground w → 0.
  *Predicts:* such crossings are under 0.1% of 0–40 m particle-steps and do not follow
  D. *Decisive:* count them per step.
- **H5, the time of the met.** t_α is the step's midpoint in every order (the half legs
  of SYM use their own weights for the wind only). *Predicts:* zero. *Decisive:* a
  uniform column with h(t) only gives bitwise the same heights in every order.

**Combined (derived).** The leading leg changes the gap by Δg_leg = −Δt(U·∇h − w)
(backward), so AV acts at g + Δg_leg and SYM at g + ½Δg_leg, and to first order

D ≈ ½Δt (U·∇h − w) · ∂ln R/∂g,

mirrored for TF, halved at Δt/2, independent of the sub-step count. ∂ln R/∂g is
measured with AV runs whose h is offset by ±10 m. Expected (argued): H2 carries most
of it (U about 8 m s⁻¹ at 185 m against |w| of order 1 cm s⁻¹: a gradient of h of 1 m
per km already matches the w term).

**What counts against.** `AVc½` (with `AVz0`) does not move AV's R3 at least two-thirds
of the way to SYM (paired; short by more than 3 SE); or the ±10 m sensitivity times
the measured ½Δt(U·∇h − w) misses D by more than a factor of 2.

**Predictor (form fixed here; the values for each night are committed before the night
runs, §5).** P = ½Δt (U·∇h − w) at 185 m, averaged over the 3 h backward mean-wind path
from the receptor (ERA5 only), times 17 January's measured ∂ln R/∂g; and the
condition h − 185 m > 0 at the receptor, without which there is no near-receptor
footprint to change.
