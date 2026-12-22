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

**In short** (details and labels below). On the eleven January 2024 nights run here,
SYM/AV − 1 near the receptor at 0–3 h is positive every time (+0.18% to +3.3%, median
+0.55%; §5). Three first-order splitting terms of the one-sided orders make it up:
(1) the turbulence column, h above all, is read at the position after the advection leg,
half a step further along the backward path under `advect_first` than under
`symmetric`; (2) the resolved vertical motion is applied before the turbulence under
`advect_first` and after it under `turbulence_first`; (3) the horizontal boundary term
of [step-splitting.md](step-splitting.md) §2. (1) carries the 17 January night, where
the inlet is just above h and the 0–40 m residence changes by 10% per metre of h; (2)
carries 29 January (subsidence) and 5 January (ascent); (3) carries the other ordinary
nights (11, 16, 18 January; most of +0.4% to +0.6%). Where (1) or (2) is large the
variants that remove them overshoot `symmetric` by 0.1–0.5%, which is not understood
(§4.6). No defect was found. A one-line change inside `advect_first` removes (1) but not (2) or
(3) (§6). A met-only predictor committed before eight of the nights failed (§5).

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

## 3. Tests (how)

- **The wrapper** (`scripts/validation/combo/nearrec.py`, measured): it runs the
  production `_step_core` with its leg replaced by the identity and applies the legs
  itself, so a variant changes exactly one thing (module docstring). For the three
  orders it is bit-identical to the unwrapped core (idealised column, 30 steps,
  largest difference 0.0 for AV, SYM and TF; `runner.py column --check`,
  `outputs/agents/NEARREC/column/check.json`). On the real night the wrapped 4-h runs
  reproduce COMBO's 24-h unwrapped runs of the same seed: SYM/AV − 1 = +3.33 ± 0.45% and
  SYM/TF − 1 = −2.79 ± 0.25% (near, 0–3 h), as in COMBO §4.9a; single members agree
  within 0.15% (the shorter run is not bit-identical to the 0–3 h band of the longer one;
  the wrapped and an unwrapped scratch-copy run of `symmetric` over the same 4 h give identical member sums).
- **Variants** (one change each; `nearrec.VARIANTS`): `AVc0`, `AVcm` (the whole column
  read at the start or half way along the AV leg), `AVhm` (only h half way), `AVz0` (the
  leg's vertical displacement after the sub-steps), `AVz0cm` (both), `TFce` (TF with the
  column read at the end of the full leg), `AVhp10`/`AVhn10`/`AVhp2`/`AVhn2` (AV with h
  offset by ±10 m, ±2 m: the sensitivity ∂ln R/∂h).
- **Real night**: 17 January, Tacolneston 185 m, 06 UTC, all four options on, 60 s, 32
  sub-steps, 16 × 20,000, 4 h (the 0–3 h age band complete), seed 3001 (COMBO's, so the
  wrapped orders are checked against its records) and seed 4001 (own); 29 January,
  seed 3801 (COMBO's). Per-step diagnostics on all particles (counts and sums per
  member, `nearrec.DIAG_KEYS`) and heights of 2,000 particles of member 0.
- **Idealised column** (CPU static path, the production `_step_core`): a horizontally
  uniform window (`tests/test_reciprocity.reciprocity_met`) with h constant, h(x), h(t)
  or a resolved w; release at 185 m; 16 × 5,000.
- Statistic: near = 0–40 m footprint within 50 km at 0–3 h; total = whole-domain 0–40 m
  at 0–3 h; ± is the paired member jackknife (same seed), "share" = (variant − AV) /
  (SYM − AV), its jackknife over the three runs jointly.

## 4. Results

### 4.1 17 January: what closes the gap (measured)

Seed 3001, 60 s, 4 h (`analysis.py nrvariants`, `outputs/agents/NEARREC/tables_variants_tacn17_s3001.json`):

| variant (one change from AV) | near, /AV − 1 | near, /SYM − 1 | near, share of SYM − AV | total 0–3 h, share |
| --- | ---: | ---: | ---: | ---: |
| SYM (the order) | +3.33 ± 0.45% | — | 1 | 1 |
| TF (the order) | +6.30 ± 0.43% | +2.87 ± 0.27% | 1.89 ± 0.17 | 1.81 ± 0.22 |
| `AVcm`: column read half way along the leg | +3.08 ± 0.43% | −0.24 ± 0.25% | **0.93 ± 0.07** | 1.10 ± 0.09 |
| `AVhm`: only h read half way | +2.97 ± 0.41% | −0.35 ± 0.22% | **0.89 ± 0.06** | 1.05 ± 0.07 |
| `AVc0`: column read at the step's start | +5.92 ± 0.43% | +2.50 ± 0.30% | 1.78 ± 0.16 (TF: 1.89) | 2.21 ± 0.26 |
| `TFce`: TF, column read at the end | +0.91 ± 0.31% | −2.34 ± 0.37% | 0.27 ± 0.08 (AV: 0) | −0.19 ± 0.15 |
| `AVz0`: leg's vertical move after the sub-steps | +0.65 ± 0.26% | −2.60 ± 0.31% | 0.19 ± 0.06 | 0.17 ± 0.10 |
| `AVz0cm`: both | +3.79 ± 0.50% | +0.45 ± 0.26% | 1.14 ± 0.09 | 1.34 ± 0.13 |

- Moving where the column is read, with nothing else changed, carries the order's
  effect: reading it half way along the AV leg gives SYM's near-receptor footprint
  within 0.24 ± 0.25%, reading it at the start gives TF's within 0.35 ± 0.25% (AVc0/TF − 1),
  and TF with the column read at the end gives nearly AV's. h alone does almost all of
  it (AVhm against AVcm: 0.89 against 0.93). The vertical part of the leg (H1) is a
  small addition on this night (0.19 ± 0.06, 3 SE), roughly additive (0.93 + 0.19 against
  1.14 ± 0.09 for both).
- *Second seed* (4001, own; `tables_variants_tacn17_s4001.json`): SYM/AV − 1 =
  +3.70 ± 0.33% near, +2.32 ± 0.22% total; AVcm share 0.87 ± 0.06 near, 1.09 ± 0.11 total;
  AVhm 0.86 ± 0.07 and 1.03 ± 0.12.
- *At 30 s, 16 sub-steps* (seed 3001): SYM/AV − 1 = +2.13 ± 0.25% near (COMBO's value),
  +1.42 ± 0.29% total; AVcm share 0.81 ± 0.07 near, 1.00 ± 0.15 total; AVcm/SYM − 1 =
  −0.39 ± 0.16% near, 0.00 ± 0.21% total.

### 4.2 17 January: the per-step diagnostics (measured)

All particles, summed over the 16 members (`analysis.py nrdiag`,
`tables_diag_tacn17_s3001.json`; E = particles at 100–600 m at the node):

| age | h used − h half way (E), AV / SYM / TF | E above the h used at the start of the sub-steps | full-leg Δh / Δz (E) | 0–40 m particle-steps at the node, AV / SYM / TF |
| --- | --- | ---: | --- | --- |
| 0–1 h | −0.242 / +0.001 / +0.242 m | 98.8% | −0.485 / +0.078 m | 33,295 / 34,431 / 35,441 |
| 1–2 h | −0.242 / 0.000 / +0.245 m | 97.3% | −0.487 / −0.095 m | 193,727 / 200,494 / 206,822 |
| 2–3 h | −0.221 / 0.000 / +0.221 m | 79.4% | −0.442 / −0.260 m | 465,151 / 471,455 / 475,542 |

- On this night the release at 185 m is **above** the boundary layer: h at the receptor
  is 168 m at 06 UTC (ERA5; 277 m at 03 UTC), and 97–99% of the elevated particles sit
  above the h they are given through the first two hours. They can reach 0–40 m only
  once the h at their column rises above them (h is higher earlier, going backward in
  time, and lower upwind). Under AV that h is the one half a step's advection (about
  240 m at 8 m s⁻¹) further upwind than SYM's, 0.24 m lower; under TF 0.24 m higher.
- The 0–40 m particle-steps at the nodes reproduce the footprint ratio: SYM/AV − 1 over
  0–3 h is +2.05% (the gridded total +2.04%). The count after the sub-steps (before a
  trailing leg) and at the node differ by 0.4–8% within each order and by nearly the same factor
  in every order: no half-step counting offset (H3 eliminated).
- Leg crossings of the ground (H4): 27–2,380 per hour of age, 0.1–0.5% of the 0–40 m
  particle-steps, more under SYM than AV, and most under `AVz0`, whose footprint is
  nearly AV's: not the cause (H4 eliminated; my expectation of < 0.1% was low).

### 4.3 The sensitivity to h and the closure (measured, derived)

AV with h offset by a constant (seed 3001): +2 m → near +23.2 ± 0.6%, total +18.1 ± 0.4%;
−2 m → −18.2 ± 0.6%, −14.0 ± 0.4%; ±10 m → +185% / −62% near. So d ln R/dh ≈ ln(93.20 /
61.87)/4 m = **0.102 per m** near and 0.079 per m for the total (measured, central
difference over ±2 m). With the measured offset of the h AV uses, 0.242 m below SYM's
(§4.2, hours 0–2), the h part predicts 0.102 × 0.242 = **+2.5%** near and +1.9% total,
against AVhm/AV − 1 = +2.97 ± 0.41% and +2.15 ± 0.38% (derived; within about 1 SE).
The whole order effect is that plus the small vertical part: the closure of §2,
D ≈ ½Δt (U·∇h − w) ∂ln R/∂g, holds on this night with ∂ln R/∂g = ∂ln R/∂h measured
directly.

### 4.4 29 January: the same mechanism through w (measured; prediction stated before the run)

ERA5 along the 185 m mean-wind path within 50 km gives a gap change per full leg of
−0.23 m, of which −0.29 m is the resolved w (subsidence, −4.8 mm s⁻¹) and +0.06 m the h
gradient, so the prediction (progress file, before hold G2) was that `AVz0` closes most
of SYM − AV and `AVcm` little. Seed 3801, 4 h (`tables_variants_tacn29_s3801.json`):
SYM/AV − 1 = +0.92 ± 0.06% near, +0.70 ± 0.06% total; **`AVz0` share 0.98 ± 0.05** near
(1.28 ± 0.08 total), `AVcm` share 0.15 ± 0.04 (0.18 ± 0.05). The vertical part of the
leading leg (H1) carries this night, the column read (H2) the 17 January night.

*What `AVz0` is, and a correction to the picture of §2* (derived from the code, measured
in the column). `AVz0` applies the leg's vertical displacement w(z_n)Δt after the
sub-steps, so its sub-steps start from z_n, as TF's do. The "gap" picture of §2 (only the
height at which the turbulence starts matters) therefore predicts `AVz0` ≈ TF, about
twice SYM's change. It is not: on 29 January `AVz0` gives SYM's footprint (share 0.98),
and in the idealised column with subsidence `AVz0`/SYM − 1 = +0.02 ± 0.09% while
TF/SYM − 1 = +0.33 ± 0.11% (§4.5). `AVz0` is the unsplit update of the vertical motion
(drift and turbulence both from the step's starting height), which, like SYM, has no
first-order splitting term between the two; AV (drift first, then turbulence from the
moved height) and TF (turbulence first, then the drift evaluated at the moved height)
carry opposite first-order terms. So for the w part the mechanism is the
non-commutation of the resolved vertical drift with the turbulence (H1 as posed), but not
only through the height at which the turbulence starts; the gap formula of §2 is verified
here for the h part only (§4.3).

### 4.5 The idealised column (measured; partly inconclusive)

(`analysis.py column`, records `outputs/agents/NEARREC/column/`.)
- *Uniform window, h constant, w = 0* (h 217 m, release 185 m): SYM/AV − 1 and TF/AV − 1
  within 0.01% at 60 s and 30 s. Not bitwise identical as stated in §2: the bilinear
  weights at different positions round differently in the last bit, and individual
  trajectories then diverge. The purely 1-D candidates without w give nothing, as
  predicted.
- *Inlet inside the boundary layer* (h 217 m, θ inversion at h, release 185 m; the
  residence is large, 610–1,100 s per particle in 3 h): with subsidence (`w_down`,
  w = −1 cm s⁻¹ above h, falling linearly to 0 at the ground) SYM/AV − 1 = +0.23 ± 0.10%,
  TF/AV − 1 = +0.56 ± 0.08% (the one-sided orders on either side of SYM, D > 0 for w < 0
  as H1 predicts) and `AVz0`/AV − 1 = +0.25 ± 0.08% (SYM's value, `AVz0`/SYM − 1 =
  +0.02 ± 0.09%, not TF's, `AVz0`/TF − 1 = −0.31 ± 0.09%; §4.4), `AVcm` 0.00% (h
  uniform). With h rising 1 m per km downwind
  (`grad_up`, w = 0): SYM/AV − 1 = +0.04 ± 0.04%, TF/AV − 1 = +0.13 ± 0.05%, `AVcm`
  +0.03 ± 0.04%: the sign of H2, barely resolved, because a well-mixed boundary layer
  with the inlet 32 m below h hardly depends on h. These are H1 and H2 in a uniform
  column, small because the inlet is well inside the layer. With ascent instead
  (`w_up`, w = +1 cm s⁻¹; run after hold G6): SYM/AV − 1 = +0.03 ± 0.04%,
  TF/AV − 1 = +0.03 ± 0.05%, `AVz0`/AV − 1 = +0.06 ± 0.05%, nothing resolved: in this
  column the w part has the sign of −w with subsidence and vanishes with ascent.
- *17 January's regime with neutral air above h* (`jan17like`: θ constant up to 277 m,
  h 168 m at the release rising backward to 250 m, h rising 1.3 m per km downwind): the
  residence is small (23 s per particle in 3 h) and very sensitive: AVcm/AV − 1 =
  −26.5 ± 3.5%, with the *opposite* sign to the real night (there a higher h means less
  residence: the neutral air above h is more turbulent than the top of the stable
  boundary layer). SYM/AV − 1 = −9.3 ± 4.6% (2 SE), not resolved, and not equal to AVcm's
  change, which in so sensitive a setup the horizontal term (100–200 m of node position)
  may explain; not pursued. With the air above h stably stratified (`jan17s`) almost
  nothing reaches 0–40 m in 3 h (0.2 s per particle): no signal. The idealised column
  shows that the column-read position can matter a great deal near h, with a sign set by
  the turbulence on either side of h, but it did not reproduce the real night
  quantitatively; the real-night variants are the evidence.
- *The same with h(t) only* (`jan17like_nograd`: no gradient, w = 0; H5): SYM/AV − 1 =
  −1.1 ± 0.7%, TF/AV − 1 = 0.0 ± 0.8%, AVcm/AV − 1 = −0.8 ± 0.5%: nothing resolved. In
  this sensitive setup the members stop pairing within about 15 steps (rounding-level
  differences of the column values at different positions grow to 60–90 m in single
  trajectories), so the paired errors are near the unpaired ones. With subsidence
  instead (`jan17like_w_down`, w = −5 mm s⁻¹): `AVz0`/AV − 1 = −12.2 ± 1.6% but SYM/AV − 1 =
  +0.3 ± 1.3%. In this neutral-above-h setup the one-change variants (`AVcm` in
  `jan17like`, `AVz0` here) move the residence much further than SYM does, which on the
  real nights they do not (§4.1, §4.4: within 0.5% of SYM). Not explained; one candidate
  is that SYM also moves the nodes horizontally (the boundary term), which in a setup this
  sensitive is not negligible, and that its members decorrelate from AV's within a few
  steps while the variants' keep AV's horizontal path.

### 4.6 The ordinary nights: the horizontal boundary term (measured, derived; after the night runs)

The same variants on 11, 19 and 31 January (hold G5) and 5, 16 and 18 January (hold
G6), 4 h, the nights' own seeds (`tables_variants_tacn*_s*.json`); shares of SYM − AV
near the receptor at 0–3 h:

| night | SYM/AV − 1 | `AVcm` | `AVz0` | `AVz0cm` | SYM/`AVz0cm` − 1 (remainder) | B (derived, below) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 Jan (6101) | +0.47 ± 0.04% | 0.04 ± 0.09 | −0.09 ± 0.07 | 0.01 ± 0.07 | +0.46 ± 0.03% | +0.38% |
| 19 Jan (6501) | +1.05 ± 0.05% | 0.12 ± 0.05 | 0.34 ± 0.04 | 0.44 ± 0.05 | +0.58 ± 0.06% | +0.56% |
| 31 Jan (3901) | +0.21 ± 0.04% | −0.08 ± 0.21 | 0.18 ± 0.16 | — | — | +0.24% |
| 16 Jan (6301) | +0.59 ± 0.05% | — | — | 0.10 ± 0.15 | +0.53 ± 0.08% | +0.35% |
| 18 Jan (6401) | +0.55 ± 0.04% | — | — | 0.23 ± 0.07 | +0.42 ± 0.03% | +0.32% |
| 5 Jan (6001) | +0.50 ± 0.05% | 0.14 ± 0.09 | 1.38 ± 0.08 | 1.47 ± 0.11 | −0.24 ± 0.04% | +0.19% |
| 17 Jan (3001) | +3.33 ± 0.45% | 0.93 ± 0.07 | 0.19 ± 0.06 | 1.14 ± 0.09 | −0.45 ± 0.26% | +0.38% |
| 29 Jan (3801) | +0.92 ± 0.06% | 0.15 ± 0.04 | 0.98 ± 0.05 | 1.14 ± 0.05 | −0.13 ± 0.04% | +0.25% |

On 11 January the column read and the vertical leg together carry *nothing* of the
+0.47%; on 19 January less than half. The rest is the term step-splitting.md §2 already
describes: an `advect_first` node of a particle that came down from 185 m into slower
wind lies δ = ½Δt [U(185 m) − U(z_node)] further upwind than under `symmetric`
(about 90–200 m at 60 s on these nights, from ERA5 at the receptor with z_node = 20 m),
which moves footprint out across the edge of the 50-km region without changing the
whole-domain total. COMBO's `analysis.py shiftpred` turns δ into the change of the sum
within 50 km by the edge flux of the member-mean SYM map (derived): B = +0.38% on
11 January and +0.56% on 19 January, against remainders of +0.46 ± 0.03% and
+0.58 ± 0.06% (measured). On the 0.35° × 0.23° output grid the 50-km region is 12 cells
and the receptor cell alone 1 cell; in the receptor cell SYM/AV − 1 is +0.7% to +5.0% on
the eight new nights (11 January: +4.0 ± 0.1%), more than the edge flux of that one cell
predicts (+0.8 to +1.0% on 11 January): the grid is too coarse to test the term there.

On 16 and 18 January (expectation stated before G6: remainder within a factor 2 of B)
the picture is the same as on 11 and 19 January: remainders +0.53 ± 0.08% and
+0.42 ± 0.03% against B = +0.35% and +0.32%. **On 5 January it is not**: the vertical
part alone (`AVz0`) closes 1.38 ± 0.08, and `AVz0cm` overshoots SYM by 0.24 ± 0.04%
where B says it should fall 0.19% short. The resolved w on that night's near path is
*upward* (+23 mm s⁻¹ from ERA5), so the gap picture of §2 predicted the opposite sign;
the w part is positive with subsidence (29 January) and with ascent (5 January). The
idealised column with ascent (`w_up`, §4.5) gives no resolved order effect at all, so it
does not reproduce 5 January either; the ERA5 w at 185 m on a mean-wind path is probably
not the w the 0–40 m particles saw (argued, not tested).

On 17, 29 and 5 January, the three nights where the column read or the vertical part
alone closes ≥ 0.93 of SYM − AV, `AVz0cm` overshoots SYM (−0.45 ± 0.26%,
−0.13 ± 0.04%, −0.24 ± 0.04% left, where the boundary term would leave +0.38%, +0.25%,
+0.19%): on those nights the variants' effects do not add to the boundary term, by
0.4–0.8%. Where terms 1 and 2 are small (11, 16, 18 January) or moderate (19 January)
they do. Not resolved.

## 5. A predictor from the meteorology, and the other nights

**The predictor (committed before the eight new nights ran, commit f392de0; its form was
revised after holds G1 and G2 and after seeing 17, 29 and 31 January, so those three are
not a test of it).** From ERA5 alone (`analysis.py predictor`): a mean-wind path at
185 m backward 3 h from Tacolneston at 06 UTC; along it, within 50 km of the receptor,
the leading leg's gap change dg_leg = −Δt(U·∇h − w) (60 s). Sign of D = sign of −dg_leg;
size D_mix = −½ dg_leg · ∂ln K/∂h, with K ∝ z^0.8 h^0.2 (1 − z/h) the Hanna stable
eddy diffusivity at 185 m, for an inlet inside the boundary layer. On the calibration
nights D_mix gave +1.3% (29 January, measured +0.92%) and +1.8% (31 January, measured
+0.21%); 17 January (inlet above h) is outside its range. Expected for the eight: none
above 1%, the sign right on at least 6 where resolved, sizes within a factor 3 where
|D| > 0.2%; counts against: any resolved |D| > 1%, or the sign wrong on 3 or more.

**The nights** (measured; AV and SYM, 60 s, 32 sub-steps, 24 h, 16 × 20,000 particles,
06 UTC release, each night its own seed; paired member jackknife;
`tables_nights.json`). D = SYM/AV − 1, so production's (`advect_first`) error relative to
SYM is about −D. Member errors at Tacolneston 185 m at night were once suspected low
(COMBO); the errors here are member errors as computed.

| night (seed) | g at 06 UTC | predicted D_mix | D near 0–3 h | D near, all ages | D total 0–3 h | D total, all ages | TAC 10 m, D near 0–3 h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 Jan (6001) | +345 m | −0.12% | **+0.50 ± 0.05%** | +0.50 ± 0.05% | +0.38 ± 0.04% | +0.31 ± 0.07% | +0.11 ± 0.02% |
| 11 Jan (6101) | +198 m | −0.32% | **+0.47 ± 0.04%** | +0.47 ± 0.04% | +0.33 ± 0.03% | −0.01 ± 0.09% | +0.10 ± 0.01% |
| 14 Jan (6201) | +90 m | +0.41% | +0.18 ± 0.08% | +0.27 ± 0.08% | +0.07 ± 0.08% | −0.05 ± 0.07% | −0.00 ± 0.02% |
| 16 Jan (6301) | +70 m | +0.46% | +0.58 ± 0.05% | +0.62 ± 0.05% | +0.18 ± 0.06% | −0.09 ± 0.10% | −0.04 ± 0.03% |
| 17 Jan (3001) | −18 m | (capture) | +3.33 ± 0.45% | +3.75 ± 0.46% | +2.04 ± 0.35% | +0.37 ± 0.11% | — |
| 18 Jan (6401) | +81 m | −0.34% | **+0.55 ± 0.04%** | +0.58 ± 0.04% | +0.27 ± 0.04% | −0.13 ± 0.13% | +0.01 ± 0.02% |
| 19 Jan (6501) | +24 m | +0.62% | +1.05 ± 0.04% | +1.06 ± 0.04% | +0.36 ± 0.04% | +0.06 ± 0.03% | −0.26 ± 0.02% |
| 27 Jan (6601) | +63 m | +0.28% | +0.64 ± 0.04% | +0.68 ± 0.04% | +0.07 ± 0.03% | −0.02 ± 0.04% | −0.07 ± 0.02% |
| 28 Jan (6701) | +139 m | +0.02% | +0.33 ± 0.03% | +0.33 ± 0.03% | +0.13 ± 0.03% | +0.05 ± 0.10% | −0.04 ± 0.02% |
| 29 Jan (3801) | +10 m (calibration) | +1.32% | +0.92 ± 0.06% | +1.04 ± 0.06% | +0.70 ± 0.06% | +0.18 ± 0.07% | −0.11 ± 0.01% |
| 31 Jan (3901) | +85 m (calibration) | +1.81% | +0.21 ± 0.04% | +0.34 ± 0.05% | −0.03 ± 0.03% | −0.04 ± 0.11% | −0.07 ± 0.02% |

(17, 29 and 31 January are COMBO's records, re-analysed; bold: sign opposite to the
prediction.)

**Distribution over the 11 nights** (measured). D near the receptor at 0–3 h is
positive on every night, beyond 3 SE on 10 of the 11 (14 January: +0.18 ± 0.08%);
median +0.55%, range +0.18% to +3.33%. It exceeds 1% on 2 of the 11 (17 January +3.3%,
19 January +1.05 ± 0.04%; 29 January +0.92 ± 0.06%). It is never of the opposite sign:
on none of these nights does `advect_first` put more near-receptor footprint at 0–3 h
than `symmetric`. The whole-domain 0–3 h change has the same sign and is smaller
(−0.03% to +0.70%, and +2.0% on 17 January); integrated over all ages the whole-domain
change is within 2 SE of zero on 8 of the 11. At 10 m |D| < 0.3% on every night
(both signs), as expected.

**The predictor fails** (measured against a committed prediction). The sign is wrong on
3 resolved nights (5, 11, 18 January: predicted negative from a positive gap change,
measured +0.47% to +0.55%), which is the stated criterion against it; one resolved night
exceeds 1% (19 January); where the sign is right the size is off by factors 0.4–16.
What the nights show instead is a positive D of 0.2–0.65% on every night whatever the
ERA5 path terms, and larger values on the three nights with the inlet closest to h at
the receptor: g = h − 185 m at 06 UTC is −18, +10 and +24 m on 17, 29 and 19 January
(D +3.3%, +0.92%, +1.05%) and 63–345 m on the other eight (D +0.18% to +0.64%). This
ordering was found *after* the runs (post hoc, not a test), but it is what the
mechanism implies: the order effect is an offset in g times the sensitivity of the
0–40 m residence to h, and that sensitivity is largest when the inlet is within a few
tens of metres of h (§4.3: 10% per metre at g ≈ −18 m).
The single mean-wind path at 185 m is a poor proxy for where the particles that reach
0–40 m are and what h and w they see (it ignores their spread, and the near-receptor
footprint comes from particles that have already left 185 m), and the gap picture is
wrong for the w part (§4.4). Hold G5 (below) decomposes 11, 19 and 31 January with the
same variants as 17 and 29 January to see which term carries the positive D there.
*After the runs (post hoc, derived; not a test).* Adding the boundary term of §4.6
accounts for the floor. B, from δ = ½Δt [U(185 m) − U(20 m)] at the receptor (ERA5,
03–05 UTC) and the edge flux of each night's SYM map within 50 km:

| night | 5 | 11 | 14 | 16 | 17 | 18 | 19 | 27 | 28 | 29 | 31 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| δ (m) | 87 | 141 | 107 | 133 | 157 | 151 | 170 | 189 | 195 | 149 | 128 |
| B | +0.19% | +0.38% | +0.16% | +0.35% | +0.38% | +0.32% | +0.56% | +0.53% | +0.28% | +0.25% | +0.24% |
| D measured | +0.50% | +0.47% | +0.18% | +0.58% | +3.33% | +0.55% | +1.05% | +0.64% | +0.33% | +0.92% | +0.21% |

On the eight nights with h more than 60 m above the inlet, D/B is 0.9–2.6 (median 1.2);
on the three with h within 25 m of it, 1.9, 3.7 and 8.8. B needs the footprint map, so
it is not met-only, but its size is roughly δ/R times the slope d ln F/d ln R ≈ 1.3–1.8
of the near footprint (derived), about 0.3% per 100 m of δ at R = 50 km.

A usable met-only predictor is therefore *not* delivered: the measured statement is the
distribution above (sign always the same, size 0.2–0.65% on nights with h more than
60 m above the inlet, about 1% to several per cent with h within 25 m of it, on the
evidence of three such nights).

## 6. Splitting error or defect? (Question 4)

**The mechanism (measured on two nights, two seeds on one).** The one-sided orders let
the advection leg move the particle before (AV) or after (TF) the turbulence acts, and
the turbulence depends on where the particle is in two ways that the leg changes.
(1) *Horizontally*: h, read once per step at the post-leg position, is the h of a column
half a step's advection further along the backward path than SYM's (0.24 m lower on
17 January, where h rises 1.3 m per km downwind near the receptor); reading it half way
gives SYM's footprint, at the start TF's (17 January). (2) *Vertically*: the resolved w
moves the particle before the turbulence under AV, after it under TF; an unsplit
vertical update gives SYM's footprint (29 January, subsidence; §4.4 for why this is not
simply the starting height). Both terms are first order in Δt and opposite for the two
one-sided orders, as COMBO measured; the first, the size of the offset in h times the
sensitivity of the 0–40 m residence to h, accounts for the 17 January change (§4.3).
That sensitivity is enormous when the inlet sits just above h (17 January: 10% per
metre near the receptor). (3) On most ordinary nights, with h well above the inlet, neither
matters much and the change, +0.4% to +0.6% within 50 km on 11, 16 and 18 January, is
mostly the horizontal boundary term of step-splitting.md §2: AV's nodes of particles
that came down lie 90–200 m further upwind, which moves footprint out of the 50-km
region (§4.6). On 5 January (h 345 m above the inlet) the vertical part carries it. All three
are first-order splitting terms of the one-sided orders.

**Is it the declared splitting error?** Yes, as designed: `advect_first` is a Lie
(sequential) splitting, and a sequential splitting evaluates the second operator (T) in
the state the first (A) leaves, so T reading its column after A is what A-then-T
means. `docs/physics.md` §6 and `docs/validation/step-splitting.md` §2 already state
that the column read is first order under the one-sided orders "where h varies along
the wind" (argued there, not quantified); this study measures it, and finds it, not the
horizontal boundary term, to be the main first-order term near an elevated receptor on
such nights. Nothing is evaluated at a time or place the scheme does not intend, and
nothing is counted in the wrong half step (H3, H4, H5 eliminated, §4.2, §4.5): **no
defect was found**.

**But part of it can be removed without changing the order** (argued, and measured in a
scratch copy). The column is read at the post-leg *position* but at the step's
*midpoint time* (`t_α`): a mixed choice, centred in time and not in space. Reading it
half way along the leg makes it centred in both. The one-line change, in
`HannaScheme._step_core` after the leading leg (`outputs/agents/NEARREC/srcfix.diff`,
applied only in a scratch copy of `src/` under `/scratch/u6za/chxmr.u6za/NEARREC/srcfix`,
never committed):

```python
# was: x = particles[:, 0]; y = particles[:, 1]
col_xy = 0.5 * (orig_particles[:, :2] + particles[:, :2]) if split == "advect_first" else particles[:, :2]
x, y = col_xy[:, 0], col_xy[:, 1]
```

On 17 January (seed 3001, 4 h; records `outputs/agents/NEARREC/real_srcfix/`):
SYM/AV_fix − 1 = **+0.23 ± 0.25%** near and −0.21 ± 0.17% total, against +3.33 ± 0.45%
and +2.04 ± 0.35% for production AV; AV_fix agrees with the wrapper's `AVcm` to
0.01 ± 0.01% (measured). It leaves the vertical part (the leg's w, H1) and the
horizontal boundary term of step-splitting.md §2 in place: on 29 January, where w
carries the effect, the equivalent `AVcm` closes only 0.15 ± 0.04 of it (§4.4). Removing
the vertical part as well within `advect_first` would mean moving the leg's vertical
displacement after the sub-steps (`AVz0`, an unsplit vertical update), a different
treatment of the vertical motion rather than a change of where something is read; `AVz0cm` (both) gives
1.14 ± 0.09 of SYM − AV on 17 January (measured). Whether such a hybrid is preferable to
`symmetric` is not examined here: it would change every output of the default path.

## 7. The sign in step-splitting.md §2 (Question 5)

The formula $x_n^{\rm AV} - x_n = +\tfrac12\Delta t\ [U(z_n) - U(z_0)]$, with $x$
downwind and the backward path $x_0 - \Delta t\sum U$, puts an `advect_first` node that
has come down into slower wind *upwind* of the trapezoid path, away from the receptor
(it used the faster inlet wind for half a step too long), and a `turbulence_first` node
toward it. `docs/physics.md` §6 says the same ("over-travels when it has come down"),
and the measured along-wind moments agree (COMBO §4.3: SYM − AV = −0.22 ± 0.09 km on
17 January; SPLITORDER: TF − AV = −0.38 ± 0.04 km at Tacolneston 185 m on 17 January).
The prose under the formula said "toward the receptor for `advect_first`": the formula
is right and the prose was wrong. Corrected in this PR (documentation only).

## 8. Against the predictions of §2

| hypothesis | prediction | outcome |
| --- | --- | --- |
| H2, column read position | AVcm → SYM, AVc0 → TF; ∝ Δt; independent of sub-steps; nothing at 10 m | **carries 17 January** (0.93 ± 0.07, second seed 0.87 ± 0.06; AVc0/TF − 1 = −0.35 ± 0.25%; at 30 s D +2.1%, the AVcm share 0.81 ± 0.07); h is the field (AVhm 0.89 ± 0.06). Sub-steps: COMBO §4.5 found SYM − AV unchanged from 32 to 128 sub-steps (D = −0.11 ± 0.17% at TAC 185 m, 17 January night), as predicted. TAC 10 m: \|D\| < 0.3% on all 10 nights with a 10 m record (both signs; §5) |
| H1, vertical part of the leg | AVz0 closes the w share; sign of −w (the "gap" picture would put AVz0 at TF) | 0.19 ± 0.06 of 17 January; **carries 29 January** (0.98 ± 0.05), where the near-path w is subsidence, as predicted before the run |
| combined, D ≈ ½Δt(U·∇h − w) ∂ln R/∂g | within a factor 2 | 17 January: the h part 0.102 per m × 0.242 m = +2.5% against +3.0 ± 0.4% measured (AVhm) |
| H3, counting offset | ≪ D | eliminated: node and post-sub-step counts differ by the same factor in every order |
| H4, leg ground reflection | < 0.1% of 0–40 m particle-steps, not following D | 0.1–0.5%, not following D: eliminated as the cause |
| H5, time of the met | zero | argued from the code (t_α identical in every order); idealised h(t) case: SYM/AV − 1 = −1.1 ± 0.7%, TF/AV − 1 = 0.0 ± 0.8% (§4.5), nothing resolved |
| "Counts against" | AVcm (+ AVz0) short of two-thirds of SYM − AV by > 3 SE, or closure off by > 2× | neither on 17 and 29 January. On the ordinary nights (11 January: `AVz0cm` share 0.01 ± 0.07) it is met, because there the change is mostly the horizontal boundary term, which §2 set aside (§4.6) |


## 9. What remains unexplained or untested

- Why the sensitivity of the residence to h is as large as 10% per metre on 17 January
  is argued (the inlet just above h, the particles waiting for the h of their column to
  pass them, which on that night rises backward in time about as fast as it falls going
  upwind, so a particle's h changes little over the first hours) and not measured
  particle by particle.
- The idealised column did not reproduce the real night quantitatively (§4.5): with
  neutral air above h the sensitivity has the opposite sign and SYM/AV − 1 is not
  resolved; with stable air above h no particle comes down in 3 h.
- The horizontal boundary term is tested only through its derived size B (§4.6), not by
  a variant that removes it (that variant would be `symmetric` itself). On 17 and 29
  January the variants overshoot SYM by 0.4–0.8% where B says they should fall short:
  the terms do not add there, and why is not known.
- In the receptor cell (one 0.35° × 0.23° cell) SYM/AV − 1 is 1–5% on ordinary nights,
  more than the boundary term's edge flux predicts; the output grid is too coarse to say
  whether that is the same term.
- On 11 January the whole-domain 0–3 h residence still differs by 0.17 ± 0.02% between
  `AVz0cm` and SYM, which no tested term explains (a horizontal shift cannot change it).
- Only Tacolneston at 185 m, January 2024, 60 s and 30 s, 32 and 16 sub-steps, all four
  options on; the mechanism variants on 17 January (two seeds), 29, 11, 19 and 31
  January (one seed each) and 5, 16, 18 January (hold G6).

## 10. Reproducing

From a checkout of this branch, `PYTHONPATH=src`, the January 2024 store linked at
`data/era5-arco/` (the runner asserts `lpdm` comes from this checkout's `src`):

```bash
O=outputs/agents/NEARREC   # in the main checkout
# the wrapper against the unwrapped core (bit for bit), and the idealised column (CPU;
# w_up was run with --variants AV,SYM,TF,AVz0)
CUDA_VISIBLE_DEVICES="" python scripts/validation/combo/runner.py column $O/column --check
CUDA_VISIBLE_DEVICES="" python scripts/validation/combo/runner.py column $O/column \
    --cases uniform --n-per 5000 --threads 4        # AV, SYM, TF at 60 s/32 and 30 s/16
CUDA_VISIBLE_DEVICES="" python scripts/validation/combo/runner.py column $O/column \
    --cases jan17like jan17like_nograd jan17like_w_down w_down grad_up w_up \
    --variants AV,SYM,TF,AVcm,AVz0 --steps 60:32 --n-per 5000 --threads 4
# real meteorology through the shared GPU queue: the job files of every hold
python scripts/validation/combo/runner.py hold $O/gpu G1 $O/jobs/G1.tsv --task NEARREC  # also G2 ... G6
# one run: a variant of the step core with per-step diagnostics
python scripts/validation/combo/runner.py nearrec $O/real --case tacn17 --seed 3001 \
    --hours 4 --variant AVcm --diag
# the predictor (ERA5 only) and the tables
python scripts/validation/combo/analysis.py predictor 17 29 31 5 11 14 16 18 19 27 28 \
    --json $O/predictor.json
python scripts/validation/combo/analysis.py nrvariants $O/real --case tacn17 --seed 3001 \
    --json $O/tables_variants_tacn17_s3001.json      # also --seed 4001; --dt 30; tacn29 3801;
                                                     # tacn11 6101, tacn19 6501, tacn31 3901 (G5);
                                                     # tacn05 6001, tacn16 6301, tacn18 6401 (G6)
python scripts/validation/combo/analysis.py nrdiag /scratch/u6za/chxmr.u6za/NEARREC/diag/*.npz
python scripts/validation/combo/analysis.py column $O/column/column_*.json
python scripts/validation/combo/analysis.py nrnights $O/real --predictor $O/predictor.json \
    --json $O/tables_nights.json
# the boundary term B (COMBO's subcommand) on each night's 24-h SYM map, δ in km from §5
python scripts/validation/combo/analysis.py shiftpred \
    $O/real/realmet_L40_dt060_n032_p20000x16_h24_cuda_s6101_combo_tacn11_on4_SYM_nrw.json \
    --site TACn --delta-km 0.141 --radius-km 50     # line "0-3 h, axis 0-3 h, 10-100 km"
# SYM/AV - 1 by radius: nrvariants --radius-km 10|25|100
```

The one-line change of §6 is in `outputs/agents/NEARREC/srcfix.diff`; its runs used a
scratch copy of the tree with that change (`runner.py realmet ... --tag-suffix _srcfix`).
