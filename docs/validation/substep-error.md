# The sub-step error of the turbulence step (tasks A5A-SUB, HALFKICK, HKLOOSE and SUBCOUNT)

Where the vertical turbulence sub-step's error comes from, the evidence for it,
and the option that removes its leading term
(`turbulence.drift_displacement: half`, off by default;
[decision 0042](../../dev/decisions/0042-half-kick-drift-displacement.md),
proposed). The derivation is in
[physics.md §6, "The drift in the displacement"](../physics.md). Each number is
labelled **measured**, **derived** or **argued**; ± is one standard error;
"paired" means differences taken particle by particle (columns, through the
coupled noise below) or member by member (real meteorology, same seed and batch
layout), with the SE of the paired differences. Records are under
`outputs/agents/A5A-SUB/`, `outputs/agents/HALFKICK/` and `outputs/agents/HKLOOSE/`
of the main checkout;
per-particle arrays under `/scratch/u6za/chxmr.u6za/`. Commands to regenerate
every table are under "Reproducing" at the end.

## Summary

- At the shipped 32 sub-steps the 0–40 m footprint of a stable night-time
  receptor is too high by +1% to +3.7% against 128 sub-steps (measured on six
  real nights); a convective one is low by up to −0.5%
  ([decision 0038](../../dev/decisions/0038-v1-numerical-defaults.md), task A5,
  and A5A-SUB).
- Most of it is the sub-step's first-order *stationary* (well-mixed) error inside
  the boundary layer, carried by the drift kick moving the particle within its
  own sub-step: the scheme displaces the particle by the kick's $A\Delta^2$ where
  a constant acceleration moves it $A\Delta^2/2$ (derived; measured in closed
  columns, on a synthetic night and on real nights).
- Displacing with the velocity less half the kick (`half`) removes that term. It
  is not a second-order scheme; what is left is set out below.
- With the option (task HALFKICK, measured): closed columns are within 0.006 of
  well mixed from 8 to 64 sub-steps; transient errors are 20–50 times smaller;
  in the reviewer's reciprocity runs over six seeds the near-surface sum
  criterion fails in 0 of 27 runs against 11 of 27 without it; on real nights
  and days no pooled sub-step dependence is resolved between 8 and 64 sub-steps
  (pooled differences of about 0.15% or less, and single-case differences of
  0.2–0.3%, are not resolved when every case uses one seed; single cases and
  the convective column leave open whether fewer than 32 sub-steps suffice:
  see "The 64-sub-step offset", which accounts for that offset as one
  realisation of seed 42's noise, shared by every case run with that seed, and
  not seen at independent seeds); its cost is not
  resolved, eager (−1.2% ± 1.9%) or compiled (−0.7% ± 1.3%, warm cache). The
  pre-stated interface test failed in 2 of 24 entries; the reviewer's analysis
  attributes the change beside $h$ to the bulk correction, not to the
  interface. The correction is not the right one where the sub-step approaches
  $T_L$ (steep column: +0.12 left at $\Delta/T_L$ up to 3.75). Steady
  reciprocity is 1.026 ± 0.011 at 128, the rest unexplained.
- With every case at its own seed (task SUBCOUNT, eight real cases, three receptors;
  measured):
  - With the option, 8, 16 and 32 sub-steps agree with 128 to within 0.15% in the case
    means. The worst resolved single entry is +0.70% ± 0.22% at 8; a second seed gave
    +0.10% ± 0.27% (compatible; combined +0.46% ± 0.17%). 8 leaves a resolved deficit of
    about 0.2% in young air near the receptor at TAC 10 m.
  - Without the option, 32 is +1.2% to +2.8% above its own 128 on nights at Tacolneston
    185 m. That 128 is itself 0.4–1.1% high, and the error is first order.
  - See "How few sub-steps suffice with the half kick", which also gives the status of each
    earlier sub-step estimate.
- Found on the way: the slow gate
  `test_backward_footprint_equals_forward_concentration[convective_above_h]`
  fails on `main`'s code at its own seed (agreement fraction 0.894 against
  0.90), a seed fluctuation: the reviewer's seeds 1–5 pass it off, and with
  the option it fails at one of six seeds too.

## Mechanism (derived)

Write $\Delta$ for the sub-step, $T_{Lw}$ for the Lagrangian time scale and
$A = (1 + w'^2/\sigma_w^2) \tfrac12\partial_z\sigma_w^2 + \sigma_w^2\partial_z\ln\rho$
for the drift. With a share $k$ of the kick removed from the displacement
($k = 0$ is production, $k = 1/2$ the option), the stationary height density of
the scheme satisfies, to leading order in $\Delta$ and in
$\sigma_w T_{Lw}/H$ (the diffusion limit),

$$
\frac{\partial \ln p}{\partial z} = (1 - 2k) \frac{\Delta}{2T_{Lw}}
\left(\frac{\partial \ln \sigma_w^2}{\partial z} + \frac{\partial \ln \rho}{\partial z}\right),
$$

derived by A5A-SUB (the drift part) and independently by its review (the full
term, and the cancellation of the other $O(\Delta^2)$ local errors in the height
marginal). Where $\sigma_w$ falls with height (stable) the scheme holds too much
near the ground; where it rises (convective) too little; it grows where $T_{Lw}$
is short. With the scheme's own $\sigma_w$ and $T_{Lw}$ profiles the formula
predicts the measured stable closed column layer by layer (below). Outside the
diffusion limit its coefficient is off (about 30% in a column with
$\sigma_w T_{Lw}/h \approx 0.36$), while the dependence on $k$ holds.

## Evidence before the option (task A5A-SUB, 18–19 Dec 2026)

Harness: one horizontally uniform column through the production
`HannaScheme.step`, backward and forward, with *coupled noise*: runs at
different sub-step counts share one Brownian path (a coarse sub-step's normal is
the sum of the fine ones over $\sqrt m$, so each run keeps the production law),
which pairs the counts particle by particle. The column is ERA5 at the
Tacolneston grid point, 16 Jan 18 UTC to 17 Jan 06 UTC (06 UTC: $h$ 168 m,
u\* 0.237, $H$ −12.1 W m⁻², stable). Records `outputs/agents/A5A-SUB/item1`
to `item2f`.

**The moving-h night** (hourly column, receptor row 175–195 m at 06 UTC, 12 h
back, 0–40 m residence, 4 × 25,000, coupled to 256; measured): against 256,
paired, 16: +4.70% ± 0.07%, 32: +2.13% ± 0.06%, 64: +0.86% ± 0.06%, 128:
+0.25% ± 0.06%; order $p = 1.06$ (1.02–1.10). 32 vs 128 is +1.88% (real
meteorology that night, A5: +3.41% ± 0.35%). By layer (32 vs 256) mass moves
from the upper half of the boundary layer to the lower half smoothly with height,
not at $h$; the excess grows with age as a stationary bias would. The receptor
height barely matters (10 m +1.73%, 50 m +1.74%, 185 m +1.87%, 400 m +1.66%);
the outer step does not matter at a fixed sub-step length (30/60/120 s: +1.90%,
+1.87%, +1.83%).

**Switches on the moving-h night** (32 vs 128, change in the error, paired;
measured): interface rule off −0.16% ± 0.07%, lid at $h$ −0.05% ± 0.05%,
decision 0030 off +0.00% ± 0.06%, density drift off +0.05% ± 0.08%, 4σ clip off
+0.04% ± 0.04%, zero basal gradient +0.08% ± 0.06%, $z_\mathrm{ubl}$ 10 m
+0.10% ± 0.07%, against +1.87% ± 0.06%. No boundary term carries it; the
interface carries about 9% in this case.

**The closed column** (00 UTC column, $h$ 377 m, u\* 0.515, $H$ −51 W m⁻²;
lid at $h$, well-mixed start, 6 h; 0–40 m residence per metre over the column
mean; measured): 1.031 ± 0.003 at 32 and 1.009 ± 0.003 at 128; 32 − 128
+0.0219 ± 0.0008, needing no interface. Derived from the formula with the
scheme's profiles, layer by layer: 0–10 m +0.0246, 20–40 +0.0214, 80–120
+0.0105, 160–200 −0.0014, 300–377 −0.0157, against measured +0.026, +0.020,
+0.010, −0.001, −0.0158. Holding $T_{Lw}$ at 30 s raises it to +0.0305, and
switching the $T_L$ floors off to +0.0356 (it grows where $T_{Lw}$ is short).

**The share of the kick** (A5A-SUB's harness diagnostic, which became the
option; 32 − 128, 0–40 m, paired; measured):

| column | production ($k = 0$) | half ($k = 1/2$) | none ($k = 1$) |
|---|---|---|---|
| stable closed | +0.0219 ± 0.0008 | −0.0003 ± 0.0007 | −0.0220 ± 0.0008 |
| neutral closed ($h$ 800 m, u\* 0.4) | +0.0030 ± 0.0011 | −0.0009 ± 0.0011 | — |
| convective closed ($h$ 1000 m, u\* 0.3, $H$ +100) | −0.0100 ± 0.0008 | +0.0010 ± 0.0008 | — |
| moving-h night (receptor row) | +1.87% ± 0.06% | −0.01% ± 0.06% | — |

Linear in $k$, as derived. A small residual remained in 0–10 m of the
convective column with $k = 1/2$ (+0.0042 ± 0.0018 at 32).

**Real nights, paired** (A5's `run_realmet.py`, 12 h back, 16 × 20,000, seed 42,
same three-site batch; jackknife SEs over members; measured; production at 32
vs 128 on the other nights is in A5A-SUB's `item4/nights_table.md`: TAC 185 m
+1.4% to +2.5%, TAC 10 m +1.0% to +2.7%):

| night, site | production 32 vs 128 | half 32 vs 128 | production − half | half 128 / production 128 − 1 |
|---|---|---|---|---|
| 17 Jan TAC 185 m | +3.74% ± 0.25% | +0.42% ± 0.18% | +3.32% ± 0.14% | −1.16% ± 0.09% |
| 17 Jan TAC 10 m | +2.55% ± 0.10% | +0.13% ± 0.09% | +2.42% ± 0.05% | −0.84% ± 0.04% |
| 17 Jan MHD 10 m (convective) | −0.04% ± 0.14% | +0.04% ± 0.14% | −0.08% ± 0.18% | +0.13% ± 0.10% |
| 19 Jan TAC 185 m | +2.49% ± 0.12% | +0.30% ± 0.10% | +2.19% ± 0.05% | −0.66% ± 0.03% |
| 19 Jan TAC 10 m | +1.95% ± 0.10% | +0.02% ± 0.09% | +1.93% ± 0.03% | −0.63% ± 0.02% |
| 19 Jan MHD 10 m (convective) | −0.52% ± 0.14% | +0.18% ± 0.17% | −0.70% ± 0.08% | +0.16% ± 0.05% |

Two points were left open: the +0.3–0.4% left at the 185 m inlet (absent at
10 m and on the synthetic night, −0.01% ± 0.06%), and the steady-column
reciprocity (backward/forward 12-h residence, receptor 17 m above a held stable
$h$: 1.215 ± 0.023 at 32 and 1.101 ± 0.021 at 128 in production; 1.059 ± 0.020
and 1.029 ± 0.019 with $k = 1/2$). Both are taken up below.

**Further detail from A5A-SUB** (measured unless marked):

- *The steady case* (06 UTC column held 12 h, receptor 17 m above $h$ = 168 m):
  backward 0–40 m residence 16 vs 128 +2.6% ± 1.6%, 32 vs 128 +0.8% ± 1.6%
  (2 × 25,000; coupling buys little, r 0.2, because the uncoupled interface draw
  drives this case: only 19% of backward particles reach the boundary layer in
  12 h, through the floor-set transmission). It did not resolve the effect; the
  moving-h case did.
- *Is 128 converged?* On the moving-h night 128 vs 256 is +0.25% ± 0.06%; the
  order fit puts 128 at +0.52% above $\Delta \to 0$ (derived); the $k = 1/2$
  run, flat from 32 to 128, puts production's 128 at +0.67% ± 0.05% above it
  (assuming one limit).
- *Forward reference* (forward from 0–40 m to the receptor row at 128 and 256,
  snapshots at 3, 6, 9, 12 h back, inverse-variance pooled; independent seeds):
  backward 128 −0.08% ± 0.86%, 256 −0.29% ± 0.85%, 32 +1.86% ± 0.87%, 16
  +4.08% ± 0.89% against forward 256; forward 128 against forward 256
  +0.09% ± 1.22%. It confirms the sign and size at 32 at about 2σ and cannot see
  0.5%.
- *Particle diagnostics*: the excess grows from +1.5% of the band at 1–2 h back
  to +2.3–2.7% at 3–8 h. Splits by first boundary-layer age show groups of
  opposite sign, but the $k = 1/2$ run has a similar split with a zero total, so
  they are not evidence for an interface mechanism (argued).
- *Production on five more nights* (rule fixed before any run; 0–40 m
  footprint, 32 vs 128, 64 vs 128 in brackets; ± one SE over the 16 members,
  95% intervals in `outputs/agents/A5A-SUB/item4/nights_table.md`):

  | night (rule) | ERA5 $h$ at TAC 06 UTC | TAC 185 m | TAC 10 m | MHD 10 m (MHD $h/L$) |
  |---|---|---|---|---|
  | 25 Jan (A: inlet above $h$) | 103 m | +1.57% ± 0.84% (+0.28%) | +2.65% ± 0.25% (+1.02%) | +1.19% ± 0.12% (stable, 2.3) |
  | 29 Jan (B: near $h$) | 192 m | +2.37% ± 0.11% (+0.77%) | +1.99% ± 0.07% (+0.59%) | +0.27% ± 0.20% (convective, −22) |
  | 19 Jan (B) | 214 m | +2.49% ± 0.12% (+0.79%) | +1.95% ± 0.10% (+0.52%) | −0.52% ± 0.14% (convective, −9.2) |
  | 4 Jan (C: well inside) | 430 m | +1.52% ± 0.10% (+0.39%) | +1.34% ± 0.09% (+0.30%) | −0.46% ± 0.13% (convective, −3.3) |
  | 2 Jan (C) | 963 m | +1.43% ± 0.12% (+0.42%) | +0.97% ± 0.11% (+0.21%) | +0.26% ± 0.12% (stable, 2.3) |

  Real meteorology pooled over ten TAC rows: (e32 − e128)/(e64 − e128) =
  3.24 ± 0.19, order 1.16 (1.04–1.28).
- *Gate values*, near-surface harness, one seed, lowest 5% / 0–40 m occupancy
  (reviewer's runs; tolerance ±0.09):

  | regime | variant | 4 | 8 | 32 |
  |---|---|---|---|---|
  | stable | production | 1.153 / 1.143 | 1.075 / 1.068 | 1.031 / 1.022 |
  | stable | $k = 1/2$ | 0.997 / 0.994 | 0.997 / 0.994 | 1.012 / 1.001 |
  | convective | production | 0.856 / 0.789 | 0.946 / 0.935 | 0.992 / 0.996 |
  | convective | $k = 1/2$ | 0.983 / 0.980 | 1.001 / 1.019 | 1.003 / 1.015 |

The existing gates are weak evidence either way: their tolerances (±0.09
near-surface, ±0.08 to ±0.20 at the boundary-layer top) are 4–10 times the
effect at 32 sub-steps, and production passes the near-surface gate even at 8.

## The option in the model (task HALFKICK, 19 Dec 2026)

`turbulence.drift_displacement: half` implements the diagnostic above in
`HannaScheme._integrate_vertical_substeps` (the kick passed explicitly, all
four paths: dynamic, static, compiled CUDA graph, forward). With the option off
the CPU smoke golden fixture is reproduced bit for bit (only
`resolved_config_sha256` changes, because the key is new); with it on, the
17 Jan real-night runs at 32 and 128 sub-steps reproduce A5A-SUB's diagnostic
records bit for bit (measured). Tolerances and hypotheses below were written in
`dev/agent/progress/HALFKICK.md` before the runs they judge.

**Closed columns** (stable: the 00 UTC TAC profile with $h$ 376.6 m; neutral:
$h$ 800 m, u\* 0.4; convective: $h$ 1000 m, u\* 0.3, $H$ +100 W m⁻²; lid at $h$,
well-mixed start, 6 h, 4 × 25,000, coupled to 128; 0–40 m residence per metre
over the column mean, SE about 0.002; measured):

| column | option | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| stable | off | 1.249 | 1.122 | 1.060 | 1.030 | 1.015 | 1.008 |
| stable | on | 1.002 | 1.000 | 1.000 | 1.001 | 1.001 | 1.001 |
| neutral | off | 1.035 | 1.017 | 1.008 | 1.003 | 1.001 | 1.000 |
| neutral | on | 0.998 | 0.999 | 0.998 | 0.998 | 0.998 | 0.999 |
| convective | off | 0.862 | 0.937 | 0.967 | 0.981 | 0.987 | 0.991 |
| convective | on | 0.984 | 0.997 | 0.996 | 0.995 | 0.995 | 0.994 |

All three pre-stated tests pass: with the option every count from 8 to 64 is
within 0.010 of 1 (worst 0.0055); paired against 128 within 0.005 at 16–64
(worst +0.0023 ± 0.0006); at 32 the option's error against 128 is 0.0001
(stable) and 0.0013 (convective) against 0.0217 and 0.0097 off. The convective
column's lowest 10 m tends to about 0.988 at 128 from both sides, so that
deficit is not a sub-step error.

**The interface** (decision 0028's open column: uniform in $[0, 2h]$, the
interface at $h$, a lid at $2h$, exact answer 1 in every band; 5 seeds ×
20,000, paired by seed; measured). With the option every band is within 0.05 of
1 at 8, 16 and 32 sub-steps, and it removes production's stable deficit just
below $h$ (h−50…h at 16: 0.975 → 0.998; at 8: 0.967 → 1.008). **The pre-stated
test fails** in 2 of 24 entries: it also required the option not to be further
from 1 than production by more than 2 SE of the paired difference, and at 16
sub-steps it is, in the stable h…h+50 band (production 1.002 ± 0.013, option
1.011 ± 0.013, paired +0.009 ± 0.002) and the neutral h−50…h band (1.000 ±
0.015 against 1.013 ± 0.013, paired +0.013 ± 0.003). The option's change at
$h$ falls with the sub-step (stable h…h+50: +0.019, +0.009, +0.003 at 8, 16,
32): a first-order change at the interface, as derived (the crossing moves by
$O(A\Delta^2)$). Post hoc, 15 more seeds at 16 sub-steps put the stable band at
0.982 ± 0.006 (production) and 0.992 ± 0.007 (option), and the neutral band at
1.000 ± 0.005 and 1.007 ± 0.004.

The failure of the pre-stated criterion stands as recorded. The independent
review (its runs and derivation, `outputs/agents/HALFKICK/review/REVIEW.md`,
finding 2; seeds 1–10 at 8, 32 and 64 sub-steps and 1–20 at 16, pooled with
mine) reads it differently from my "change at the interface" above, and I
agree with it. The paired change (option − production) in each band beside
$h$ matches the diffusion-limit prediction of removing production's *bulk*
first-order tilt, $\partial\ln p/\partial z = (\Delta/2T_{Lw}) \partial\ln\sigma_w^2/\partial z$
integrated over the boundary layer with the production profiles, which has no
interface term (reviewer's runs and derivation):

| regime | band | option − production, paired, 8 / 16 / 32 / 64 | predicted, 8 / 16 / 32 / 64 |
|---|---|---|---|
| stable | 0–5% h | −0.079 / −0.039 / −0.021 / −0.008 | −0.084 / −0.042 / −0.021 / −0.010 |
| stable | h−200…h−50 | +0.021 / +0.011 / +0.006 / +0.002 | +0.026 / +0.013 / +0.007 / +0.003 |
| stable | h−50…h | +0.042 / +0.020 / +0.009 / +0.004 | +0.044 / +0.022 / +0.011 / +0.006 |
| stable | h…h+50 | +0.016 / +0.010 / +0.002 / +0.004 | (free-troposphere side; not predicted) |
| neutral | 0–5% h | −0.017 / −0.009 / −0.003 / −0.003 | −0.019 / −0.009 / −0.005 / −0.002 |
| neutral | h−200…h−50 | +0.011 / +0.004 / +0.005 / −0.003 | +0.009 / +0.004 / +0.002 / +0.001 |
| neutral | h−50…h | +0.016 / +0.008 / +0.002 / −0.001 | +0.010 / +0.005 / +0.002 / +0.001 |

Paired SEs are 0.0004–0.005 (h…h+50 up to 0.01). The criterion compared
$|x - 1|$ for the two variants using the paired SE (0.001–0.003), but the
absolute band values carry seed noise of 0.004–0.013, 3–6 times that, and the
harness has its own residual (both variants tend to 0.984–0.993 beside $h$ at
64); with 20 seeds the stable entry reverses (option 0.992 ± 0.007 against
production 0.982 ± 0.006). In the reviewer's own two-layer column the option's
change below $h$ comes from the correction in the upper boundary layer, and
production's deficit there is present with a closed lid instead of the
interface; no crossing had a displacement and a stored velocity of opposite
sign in 10⁵ (neutral, stable) and 5–16 of 4.4·10⁵ (convective). No first-order
interface error from the option above about 0.005 in a 50 m band was found.

A principled interface treatment exists (described by the reviewer, not
implemented): split the sub-step at the crossing time $t^{\ast}$ of the
constant-acceleration path, apply the transmit-or-reflect rule to the velocity
there, and integrate the remaining $\Delta - t^{\ast}$ with the coefficients of the
side the particle ends on. It removes an $O(A\Delta)$ velocity and
$O(A\Delta^2)$ position error at a crossing that both options carry where the
drift just below $h$ is non-zero. It is a possible follow-up, not shown to be
needed at the 0.005 level. A unit test now pins what the option does at a
crossing (`test_half_kick_at_the_boundary_layer_top_moves_the_crossing_position`:
transmitted, the half-kick difference beyond $h$ is scaled by the σ_w ratio;
reflected, it is mirrored; the stored $w'$ is the same as production's).

**The existing gates with the option forced on** (`runner.py pytest`, every
`HannaScheme` built with `half`, loops counted per test; measured): 79 passed
of the fast selection, the option active in 42 of them (near-surface 3/3,
boundary-layer top 6/6, σ-floor 3/33, the reciprocity families 30/46); the other
37 never run a turbulence loop. Gate values (the gates' own harnesses, three
seeds, off → on):

| gate (limit) | count | off | on |
|---|---|---|---|
| near-surface, stable, lowest 5% / 0–40 m (±0.09) | 8 | 1.081 / 1.071 | 1.000 / 0.997 |
| | 16 | 1.038 / 1.035 | 0.999 / 0.998 |
| | 32 | 1.032 / 1.026 | 1.013 / 1.007 |
| near-surface, convective | 8 | 0.943 / 0.917 | 1.000 / 1.005 |
| | 16 | 0.977 / 0.968 | 1.006 / 1.008 |
| | 32 | 0.989 / 0.990 | 1.003 / 1.012 |
| near-surface, neutral | 8 | 1.014 / 1.017 | 0.997 / 0.995 |
| σ-floor exchange ratio across a stable top (0.98–1.32; 1 in the limit) | 16 | 1.161 ± 0.022 | 1.068 ± 0.018 |
| | 32 | 1.096 ± 0.025 | 1.055 ± 0.020 |
| | 64 | 1.072 ± 0.012 | 1.030 ± 0.011 |

The fast selection excludes the slow release checks (`GLIDE_SLOW_TESTS=1`).
With the option forced on, 16 of the 17 pass at the tests' own seeds, the
option active in all; "the gates pass with it on" holds at those seeds only.
`test_reciprocity_fails_when_the_physics_is_broken[straddling_stencil]` fails
with the option on and off: it has no power for its fault, because
`reciprocity()` applies the planted fault to the forward runs too
(`tests/test_reciprocity.py`, `forward_variant` defaults to the backward
variant), and a fault shared by both directions preserves reciprocity
(reviewer's finding, checked in the code). With the option off, on code
bit-identical to `main`, the gate
`test_backward_footprint_equals_forward_concentration[convective_above_h]`
fails at its seed (agreement fraction 0.894 against 0.90, at 4 and 8 threads;
0.906 with the option). That difference is seed noise, not a fix: in the
reviewer's runs (seeds 0–5, option off and on) the agreement is identical on
and off at seeds 1 and 2, varies by 0.03–0.05 between seeds, and fails at 1 of
6 seeds either way (off seed 0, on seed 4, 0.837).

What the option does do for reciprocity (the reviewer's runs: the five steady
cases at seeds 0–5, `stable_above_h` at 0–2, 27 runs per option, the test's own
`reciprocity()` with the seed replaced; I recomputed the counts from its
records, `outputs/agents/HALFKICK/review/recip/steady_*.jsonl`): the sum
criterion fails in 11 of 27 runs off and 0 of 27 on (`convective_surface` sum
1.003–1.011 off, 0.995–1.003 on; `stable_surface` 0.987–0.992 off,
0.997–1.004 on), the cell criterion in 11 and 6, and the verdict in 16 and 6;
6 of 27 is close to the 10–14% a correct model fails by chance. On the moving-h
surface receptor at seeds 0–2 the mean sum ratio goes from 1.0065 to 1.0001
(all pass either way; each run's 95% range ±1.8%).

**Transient** (backward releases, 3 h, interface open, 2 × 25,000 coupled to
256; paired differences from 256 of the same option; measured). Release row
175–195 m in the stable TAC 06 UTC column (h 168 m held), mean height error:

| age | 8 off | 8 on | 32 off | 32 on |
|---|---|---|---|---|
| 3 min | −0.84 m | −0.056 m | −0.18 m | −0.006 m |
| 15 min | −3.5 m | −0.14 m | −0.77 m | −0.03 m |
| 1 h | −6.9 m | −0.27 m | −1.6 m | −0.06 ± 0.05 m |
| 3 h | −8.6 m | −0.42 m | −2.0 m | −0.04 ± 0.08 m |

and the fraction below 40 m at 1 h: +0.0129 (8 off), +0.0002 (8 on),
+0.0035 (32 off), +0.0005 ± 0.0009 (32 on), of 0.114. The 0–10 m stable
release and the 175–195 m convective one behave alike, with one exception: the
convective release's spread at 3 min changes sign and is about as large with the
option (sd error +0.092 ± 0.020 m at 8 against −0.076 ± 0.021 m off; spread
115 m). At short ages the option's mean-height error falls by 3.6, 2.7 and 2.3
per halving of the sub-step (8 → 64), production's by 2.1–2.3: the option's
transient error is smaller but not uniformly second order.

**Steady reciprocity** (A5A-SUB's steady column: receptor row 17 m above a held
stable $h$; backward $V_R b$ against forward $V_S f$, 12 h; new seeds; measured):
with the option 1.048 ± 0.014 at 32, 1.025 ± 0.013 at 128 and 1.015 ± 0.019
at 256; pooled with A5A-SUB's option runs, 1.026 ± 0.011 at 128 (production
1.101 ± 0.021). What is left is 2.4 SE from 1 and sits in the forward run,
which still moves +3.2% ± 1.2% from 32 to 128 (backward +0.7% ± 1.0%).

**Cost** (`benchmark.py` on `configs/ab_multisite_perf.yaml` cut to 12 h back
and four release hours: 12 releases × 20,000, 960 steps; GH200, eager,
synchronised phase timers; full, half, full, half in one GPU hold; measured):
the step phase took 324.7 and 328.3 ms per step with the option off and 329.5
and 315.8 ms with it on, process wall 349.7, 351.1, 350.3 and 340.6 s. The
difference, −1.2% ± 1.9%, is not measurable against run-to-run spread. The two
option-off runs' endpoints are identical; the option-on endpoints differ from
them. The compiled path (`GLIDE_COMPILE=1`) was not benchmarked: its cold
compile had not finished after 13 minutes and was stopped. The option adds one
multiply-subtract per particle and sub-step inside the compiled body (argued:
negligible there too). Task HKLOOSE has since benchmarked the compiled path:
−0.7% ± 1.3% with a warm cache ("The option's cost on the compiled CUDA path"
below).

**Real meteorology** (A5's real-met harness: Tacolneston 185 m and 10 m, Mace
Head 10 m; one-hour release, 12 h back, 16 members × 20,000, seed 42, the
option on at every count; 0–40 m footprint against the option at 128,
member-paired, jackknife SE; GH200, the five counts of a case run together in
one GPU hold; measured). The nights are A5A-SUB's six (rule A: inlet above
$h$; B: near $h$; C: well inside). The two convective days were chosen before
any daytime field was looked at: the two January 2024 days with the most
negative $h/L$ at Tacolneston at 12 UTC, classified as A5A-SUB classified the
nights (27 Jan, $h/L$ −2.5; 17 Jan, −2.3), released at 12 UTC. Tacolneston
185 m:

| case | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| 25 Jan (A) | +1.09% ± 0.60% | +0.59% ± 0.68% | −0.86% ± 0.77% | −0.72% ± 0.80% |
| 29 Jan (B) | +0.01% ± 0.14% | −0.08% ± 0.15% | +0.27% ± 0.11% | +0.03% ± 0.10% |
| 19 Jan (B) | +0.27% ± 0.16% | +0.03% ± 0.13% | +0.30% ± 0.10% | +0.08% ± 0.12% |
| 17 Jan (B) | +0.97% ± 0.24% | +0.73% ± 0.27% | +0.42% ± 0.18% | +0.32% ± 0.24% |
| 4 Jan (C) | +0.03% ± 0.14% | −0.02% ± 0.13% | +0.07% ± 0.10% | −0.07% ± 0.10% |
| 2 Jan (C) | +0.11% ± 0.13% | +0.06% ± 0.16% | +0.21% ± 0.11% | +0.05% ± 0.14% |
| 27 Jan, 12 UTC | +0.22% ± 0.63% | −0.53% ± 0.61% | −0.23% ± 0.59% | −0.17% ± 0.48% |
| 17 Jan, 12 UTC | +0.04% ± 0.14% | +0.10% ± 0.12% | +0.04% ± 0.10% | −0.17% ± 0.14% |
| pooled, 8 cases | +0.15% ± 0.06% | +0.06% ± 0.06% | +0.18% ± 0.04% | −0.00% ± 0.05% |

Tacolneston 10 m and Mace Head pool to within 0.07% of zero at 8, 16 and 32
(largest entries with an SE under 0.3%: +0.35% ± 0.11% at 8 on 17 Jan, TAC
10 m; −0.25% ± 0.12% at 32 on 2 Jan, MHD); at 64 TAC 10 m pools to −0.13% ± 0.04%. The full
table, with every site, the 185 − 10 m differences and the 95% bounds, is
`outputs/agents/HALFKICK/item4/realmet_table.md`. For comparison, production at 32
against production at 128 was +1.0% to +2.7% at the Tacolneston inlets on the
five nights in the table above.

The "tolerance each count would meet", as the largest |error| + 2 SE over all
24 entries (8 cases × 3 sites), is 2.3%, 2.0%, 2.4% and 2.3% at 8, 16, 32 and
64. It is flat in the count and set at every count by one entry, 25 Jan
185 m, whose footprint is small (186 against 1,600–3,700) and whose SE
(0.6–0.8%) is five times the others'; without it, 1.5%, 1.3%, 1.0% and 1.5%,
set by the next noisiest entry. It is a noise bound, not evidence that 8 or 16
sub-steps meet a tolerance. The evidence is the pooled per-count difference
against 128 (eight cases, inverse-variance):

| site | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| TAC 185 m | +0.15% ± 0.06% | +0.06% ± 0.06% | +0.18% ± 0.04% | −0.00% ± 0.05% |
| TAC 10 m | +0.03% ± 0.05% | −0.03% ± 0.05% | +0.02% ± 0.04% | −0.13% ± 0.04% |
| MHD 10 m | −0.04% ± 0.05% | −0.07% ± 0.05% | −0.01% ± 0.05% | +0.06% ± 0.04% |

None is above 0.2%, none rises from 64 to 8 as a first-order error would, and
by the next paragraph differences this small are not resolved at one seed.
Choosing a count would need a dependence that rises above that: several
independent seeds per case (widely separated, or `simulation.rng_streams:
independent`), more cases with large footprints at each inlet, and the
64-sub-step offset explained. They do not tell whether 128 is itself converged: the closed columns
say it is (the option's error changes by at most 0.003 from 8 to 128 there), but on 17 Jan 64
against 128 at 185 m is +0.32% ± 0.24%, as large as 32's. So the reference
passes the pre-stated credibility condition (a) and is borderline on (b).
Wall times (five counts at once on one GPU, so contended; they include the met
reads) were 133–139, 206–211, 318–325, 491–503 and 770–863 s at 8, 16, 32,
64 and 128. The two "convective days" are only weakly unstable January days
($h$ 490–640 m).

**A count-specific offset at 64 sub-steps** (found by the reviewer; I
rechecked it from the records). At Tacolneston 10 m the 64-sub-step run is low
against both its neighbours: $F(32)/F(64) - 1$ is positive in 9 of 9
option-on cases (the eight above and the seed-43 replicate), and
$F(64)/F(128) - 1$ is negative in 8 of 9 (the reviewer counted 7 by its own
measure), by about −0.1% to −0.15%. The reviewer derives the same in 4 of 5
production nights (a first-order error plus a 64-run offset fits). Its cause
was not known here (argued candidates: something count-specific in how one seed's
noise stream is consumed, or a numerical path specific to the 0.9375 s
sub-step). So differences of about 0.2% or less between counts at one seed are
not resolved by these runs (0.2–0.3% for a single case), and the pooled TAC 10 m −0.13% at 64 is not a
sub-step error. Task HKLOOSE accounts for it by the first of those candidates
("The 64-sub-step offset" below; its direct cross-over test was not run): every
case here used seed 42, so all the cases share much of one realisation of the
noise at each count.

**The 185 m residual (item 3)**, hypotheses stated before the GPU runs
(`dev/agent/progress/HALFKICK.md`):

- *Noise* (H0) is refuted by the pre-stated rule: over the six nights,
  185 m − 10 m at 32 pools to +0.23% ± 0.07% (3.3 SE; 185 m alone +0.22% ±
  0.05%). But the residual does not behave like a sub-step error. A first-order
  error against 128 would give 8 : 16 : 32 in the ratio 15 : 7 : 3; the pooled
  185 m values are +0.17%, +0.05% and +0.22% (six nights), and on three of
  the four nights where 32 shows +0.27–0.42%, 16 shows less.
- *The interface rule* (H1) is refuted: with the rule switched off on 19 Jan
  (the `free_interface` diagnostic set on the production class in the run's
  process; 32 and 128, member-paired with the rule-on runs), the 185 m
  32-vs-128 residual is +0.35% ± 0.08% against +0.30% ± 0.10% with it, a
  change of +0.05% ± 0.07%. The switch acts (it moves the 128 footprint by
  +8.7% at 185 m and −21.7% at Mace Head), but not on the residual.
- *Inlet position against $h$* (H2) is refuted: 185 m − 10 m at 32 is +0.24%
  ± 0.09% on the A/B nights and +0.21% ± 0.12% on the C nights.
- *The seed* (H0b, stated after the table above and before its run): rerun
  19 Jan, the most significant entry, with seed 43 at all five counts. The 185 m
  32-vs-128 residual becomes −0.26% ± 0.15% (seed 42: +0.30% ± 0.10%; the
  difference, −0.56% ± 0.16%, is 3.5 times its SE), while the two seeds' 128
  footprints agree (+0.18% ± 0.18%). So the residual does not reproduce. Either
  the seed-42 entry was a fluctuation picked out by its size, or the
  member-jackknife SE understates the run-to-run spread of these paired
  differences; one comparison cannot tell which (argued). Either way, H0's
  refutation above rests on that SE and is not secure.
- *Horizontal inhomogeneity* (H3) is what the pre-statement left if H0, H1 and
  H2 were refuted; it was not tested (argued only).

The 185 m residual is therefore not established as a sub-step error: it is
non-monotone in the count, it does not reproduce with another seed, and it is
of the size the 64-sub-step offset shows is unresolved. On the standard
errors, the reviewer pooled 24 seed-to-seed comparisons (the 15 entries of
19 Jan, seeds 42 and 43, and 9 from the A5 review, seeds 42, 1042, 2042):
$\chi^2$/dof = 28.0/24, so the member jackknife is a valid estimate of
seed-to-seed spread (95% upper bound on an inflation about 1.5; SECHECK, with
more comparisons, does not exclude up to about 2.2), and the 3.5 SE
above is mainly one 2.9σ entry picked out for its size. The seed-43 replicate
was not fully independent in its releases: release seeds are `seed + index`
over the 48 release samples, so seed 43 reused 47 of seed 42's 48 release-time
streams shifted by one (SECHECK's review measured the correlation that release
times alone induce at r ≈ 0; the 0.13 across counts in "The 64-sub-step offset"
has another source). Future replicates need widely separated seeds
(as A5 used, 1042 and 2042) or `simulation.rng_streams: independent`
(decision 0039, now on `main`).

**Minor points** (from the review, checked against the code or records):

- The displacement velocity $w' - \Delta a/2$ can exceed the 4σ_w clip by
  $|a|\Delta/2$: in the reviewer's column at 8 sub-steps in about 2.4·10⁻⁵ of
  particle-sub-steps (stable and neutral), never with `full`. Harmless: the
  clipped velocity is the one that feeds back (physics.md §6).
- Non-Hanna schemes take no keyword arguments, so the option would be ignored
  there; `_scheme_kwargs` now logs a warning when it is set to `half` under
  another scheme (nothing at the default).
- The convective transient at 3 minutes is real and immaterial: the spread
  error is 8·10⁻⁴ of the 115 m spread and first order in both options (with the
  option 0.092, 0.039, 0.022 and 0.005 m at 8–64). The option removes only the
  drift's $O(\Delta^2)$ term; the others remain, and for the spread of a fresh
  release they have the opposite sign (argued, reviewer).
- The new key changes `resolved_config_sha256` with the option off (footprints
  and endpoints bit-identical); provenance keyed on that hash will see it.

**A5A-SUB prose not carried into the cut progress file** (from
`git show 0d98143:dev/agent/progress/A5A-SUB.md`; measured by A5A-SUB):

- Steady case: the forward run carries most of the production mismatch (−8.7%
  from 32 to 128 against −0.8% backward).
- Closed-column switches (32 − 128, 0–40 m, paired, 2 × 25,000): production
  +0.0219 ± 0.0008; decision 0030 off +0.0219 ± 0.0008; density drift off
  +0.0222 ± 0.0008; zero basal gradient +0.0225 ± 0.0008; 4σ clip off +0.0213 ±
  0.0011 (1 chunk); $T_{Lw}$ held at 30 s in the whole boundary layer +0.0305 ±
  0.0008; $T_L$ floors off +0.0356 ± 0.0002 (mostly in 0–10 m, +0.051). None of
  the boundary terms carries it; it grows where $T_L$ is shorter.
- Steady column with the receptor inside the boundary layer (00 UTC column
  held, $h$ 377 m, `steady00`): +2.41% ± 0.04%; moving $h$ is not needed.
- The 25 Jan TAC 185 m footprint is small (186 against 1,600–3,700) and its
  interval includes 0.
- The 19 Jan half-kick reference runs: production runs A5A-SUB's, half-kick runs
  the reviewer's (02:14–02:25 UTC); 17 Jan the other way round (reviewer's
  production runs 02:01–02:13 UTC). Every paired value was recomputed by
  A5A-SUB from the four records of each night.
- The gate-plugin counts (old plugin, which counted adjusted calls): 41 selected
  gate tests, 41 passed, 3 skipped, 57,920 adjusted calls, active in 9 of the
  41. The new plugin counts loops, so these figures cannot be regenerated in
  that form.
- Commands as A5A-SUB ran them: `switches $O/item2d $P/item2d`;
  `steady-recip $O/item2f steadyhk`; wm prefixes `wm_<regime>_<opt>`.

## The 64-sub-step offset (task HKLOOSE, 19–20 Dec 2026)

**Conclusion.** The offset is best read as a property of one realisation of the
turbulence noise at seed 42 and 64 sub-steps, shared by every case run with that
seed, not of 64 sub-steps. Every case of the real-meteorology studies used seed 42.
At one seed and one count, cases share much of the draw sequence particle for
particle, so their member values are correlated across cases. "9 of 9 cases" is
then about two independent pieces of evidence, not nine. At independent seeds the
offset is not seen (−0.03% ± 0.035% at TAC 10 m, measured), which excludes −0.15%
but not about −0.08%. The direct test of the mechanism (a cross-over of seeds
between nights) was not run. Records are under `outputs/agents/HKLOOSE/` (the
tables below with the joint jackknife: `fix/`). The hypotheses and refutation
tests in `dev/agent/progress/HKLOOSE.md` were committed at 21:01 UTC (64aea42),
after the first GPU hold had started its runs (20:55) and before any of them
wrote a result (21:06). Percentages in this section are 100 × ln-ratios unless
stated (at these sizes they differ from F-ratios − 1 by at most 0.02%).

**The offset, recomputed from the records** (measured; HALFKICK `item4`, A5A-SUB
`item4`). Per case and site, δ is the 64-run's offset from the line in $1/n$
through the 32 and 128 runs, $\delta = \ln F_{64} - [\ln F_{128} + (\ln F_{32} - \ln F_{128})/3]$.
It is zero for any error linear in the sub-step, so it applies with or without the
option. The member-jackknife SE is per case. The corrected SE is the joint
jackknife over the member index (member *k* deleted from every case at once,
weights fixed), the estimator task SECHECK uses; a model with one mean correlation
between cases gives SEs 0–17% smaller (in brackets).

| runs (all seed 42) | site | cases | δ < 0 | pooled δ, cases taken as independent | joint-jackknife SE (correlation model) |
|---|---|---|---|---|---|
| option on (HALFKICK) | TAC 10 m | 8 | 8 | −0.14% ± 0.03% (z −4.5) | ± 0.061%, z −2.2 (± 0.054%, z −2.5) |
| | TAC 185 m | 8 | 7 | −0.06% ± 0.05% | ± 0.102%, z −0.6 |
| | MHD 10 m | 8 | 1 | +0.06% ± 0.04% | ± 0.081%, z +0.7 |
| production (A5A-SUB) | TAC 10 m | 5 | 4 | −0.10% ± 0.04% (z −2.6) | ± 0.060%, z −1.6 (± 0.053%, z −1.8) |
| | TAC 185 m | 5 | 5 | −0.06% ± 0.06% | ± 0.113%, z −0.5 |
| | MHD 10 m | 5 | 1 | +0.09% ± 0.05% | ± 0.092%, z +1.0 |

Treated as independent, 8 negative signs out of 8 have a two-sided chance of 0.008,
and z = −4.5 has a chance of about 10⁻⁵. The cases are not independent, and the
production nights do not add a separate confirmation (below). Measured as 64
against 128 (`count-offset --lo 128 --mid 64 --hi 0`), the TAC 10 m entry is
−0.13% ± 0.071%, z −1.8, the value on SECHECK's page.

**Why cases sharing a seed are not independent** (derived from the code, measured in
the records). `release.seed` seeds torch's default generators once per run
(`_seed_global_generators`, decision 0021). The draws from them, in a fixed order,
are:

- once per batch, `torch.randn(3, N)` for the start velocities, before the count
  matters;
- per sub-step, three full-buffer `randn_like` (u′, v′, w′) and one full-buffer
  `rand_like`, the transmission coin of the boundary-layer-top rule
  (`_cross_interface`; drawn whenever $h$ and the interface sigmas are passed, as
  in production);
- per hourly convection call, one `rand(n)`, and a second only if some particle
  moved (Emanuel also returns early when no column fires).

The study's 48 releases (3 sites × 16 members) are one batch with the same buffer
layout on every night. So particle *j* of member *k* receives the same normals on
two nights at a given seed and count only until the first hour in which their
convective draws differ; after that the two streams are offset. Changing the count
changes how fast the stream is consumed, so each (seed, count) pair is largely its
own realisation. Member correlation of the footprint (option on, seed 42, eight
cases; pairs of cases, mean over counts):

| site | same count, different cases | different counts, different cases | same case, different counts |
|---|---|---|---|
| TAC 10 m | +0.45 | +0.13 | +0.14 |
| TAC 185 m | +0.38 | +0.06 | +0.09 |
| MHD 10 m | +0.51 | +0.11 | +0.15 |

(Production: +0.59, +0.60 and +0.54 at the same count, and +0.39, +0.16 and +0.09 at
different counts; why production's TAC 10 m value is three times the option's is
not established.) The extra 0.3 at the same count comes from the shared turbulence
draws (argued). The 0.13 at different counts is not from the release draws: SECHECK's
review measured release times alone at r ≈ 0. Counts at one seed share the start
velocities and the first sub-step's draws, and count 2n consumes count n's stream at
twice the pace, so shared values coincide in time only at the start (argued).
Production and the option, run on the same night at the same seed and count,
correlate member by member at 0.94. A production night and its option-on run are
therefore nearly the same realisation, and the "4 of 5 production nights" are not a
second sample. The member correlation of δ itself between cases sharing the seed is
0.37 (TAC 10 m, option on). With it, eight cases count as about 2.2 independent
ones (derived); the review's bootstrap over the member index gives 1.9–3.4 (90%,
`review/review_checks.md`). The pooled SE grows by 1.5–2.2 (this page and SECHECK).

What is left at seed 42, a −2.2 SE shared offset of TAC 10 m at 64, is the most
extreme of fifteen such numbers. With the option on (no first-order trend to
remove), take each count's shared offset at seed 42 as the pooled deviation of
$\ln F(n)$ from the case's mean over its five counts (measured; joint jackknife):

| site | 8 | 16 | 32 | 64 | 128 | Σz² |
|---|---|---|---|---|---|---|
| TAC 10 m | +0.05% (+0.6) | −0.02% (−0.3) | +0.06% (+1.1) | −0.10% (−2.2) | +0.02% (+0.5) | 6.6 |
| TAC 185 m | +0.06% (+0.7) | −0.00% (−0.1) | +0.10% (+1.6) | −0.08% (−1.0) | −0.08% (−1.4) | 6.1 |
| MHD 10 m | −0.02% (−0.3) | −0.05% (−0.7) | −0.00% (−0.0) | +0.06% (+0.9) | +0.01% (+0.3) | 1.5 |

(z in brackets; SEs 0.05–0.09%.) Σz² is not χ² on 4 degrees of freedom per site:
each z is standardised by its own SE, which already carries the constraint that the
five deviations sum to zero, so with no offset its mean is 5 per site, and with equal
SEs it is χ²₄ × 5/4 (derived). Over the three sites Σz² = 14.2 against an expected
15, chance about 0.5 (derived). With the correlation-model SEs it was 17.4, which an
earlier version of this page referred to χ² on 12 dof (chance 0.14); the review's
Monte Carlo of the right reference gives 0.31. The largest |z| of the fifteen, 2.4 with the
correlation model, has a chance of about 0.21 (the review's Monte Carlo); 2.2 with
the joint jackknife is commoner still.

Three different statistics have been called "the 185 m residual" (TAC 185 m at 32
sub-steps, option on, seed 42; measured):

- 32 against 128: +0.18% ± 0.081%, z +2.2 (joint jackknife; SECHECK's value; the
  correlation model gives ± 0.070%, z 2.6);
- 32 against the line through 8 and 128: +0.15% ± 0.078%, z +1.9 (joint
  jackknife; ± 0.04% and z 3.6 if the cases are taken as independent; HALFKICK's
  decision text quotes z +2.2, the correlation model);
- 32 against 128 on 19 Jan alone (HALFKICK, H0b above): +0.30% ± 0.10%, which did
  not reproduce at seed 43.

The same shared-realisation reading accounts for the first two.

**Hypotheses and tests** (pre-stated as above; outcome):

- *H1, a shared realisation of the seed's noise*: not refuted. The member correlations
  above and the independent seeds below support it. Its direct test, the cross-over,
  was not run.
- *H2, a count-specific code path* (a loop, chunking, loop bound, draw order or
  dtype path that differs at 64): refuted.
  - In the code, the count enters only as the trip count of one Python loop
    (`_integrate_vertical_substeps`, `for i in range(n)`), as the sub-step
    length, and in diagnostic counters that are never fed back. There is no branch,
    chunking or dtype choice on it, on the static or the dynamic path, and the
    real-meteorology runs are eager. The number and pace of the draws do depend on
    it (above).
  - At independent seeds the offset is not seen (below).
  - The coupled CPU column, the informative design, shows nothing at 64 (below).
    The column with each count's own noise has SEs of 0.0015–0.003 and cannot see
    an offset of 0.0013.
- *H3, the batch layout*: refuted (measured). At every count the runs have the
  same 780 steps, the same 691,200,000 active particle-steps and the same device
  memory to 10⁻³; the config forces one batch of 48 releases.
- *H4, the deposition cadence*: refuted by the code and by the seeds. Residence is
  deposited per 60 s outer step, at its ends (trapezoid), and never sees the
  sub-steps.
- *H5, the meteorology interpolation times*: refuted by the code and by the seeds.
  The meteorology is interpolated to the outer step, and the sub-steps re-evaluate
  only the coefficients at the particle's height within it.
- *H6, something numerical about the 0.9375 s sub-step*: refuted by the seeds and by
  the column. 60/32, 60/64 and 60/128 are all exact in binary.

**Independent seeds** (measured; option on, 12 h, 16 × 20,000, as HALFKICK;
widely separated seeds, distinct per night, at least 48 apart; δ = ln F64 − ln F32,
because the option leaves 32 against 128 flat, pooled +0.02% ± 0.06% at TAC 10 m):

| seed | night | TAC 10 m | TAC 185 m | MHD 10 m |
|---|---|---|---|---|
| 42, eight cases pooled (joint jackknife) | all | −0.15% ± 0.060% | −0.18% ± 0.12% | +0.05% ± 0.11% |
| 43 (HALFKICK) | 19 Jan | −0.07% ± 0.05% | +0.24% ± 0.12% | +0.12% ± 0.12% |
| 100042 | 19 Jan | +0.05% ± 0.10% | −0.22% ± 0.12% | −0.07% ± 0.14% |
| 200042 | 19 Jan | −0.00% ± 0.08% | +0.04% ± 0.13% | +0.17% ± 0.13% |
| 300042 | 29 Jan | −0.02% ± 0.11% | −0.16% ± 0.13% | −0.09% ± 0.15% |
| 400042 | 29 Jan | +0.15% ± 0.15% | −0.04% ± 0.18% | +0.15% ± 0.14% |
| seeds other than 42, pooled (taken as independent) | | −0.03% ± 0.035% | −0.02% ± 0.06% | +0.06% ± 0.06% |

The pre-stated test (`dev/agent/progress/HKLOOSE.md`) was this: H1 is refuted if
the pooled TAC 10 m δ at the new seeds is −0.08% or below at |z| > 2. It is not
refuted. What the independent seeds show (derived): their 95% interval at TAC 10 m,
−0.10% to +0.04%, excludes a persistent −0.15% (3.4 SE; SECHECK's 3.6 takes seed
42's unrounded −0.153%) but not about −0.08%, the pre-stated threshold itself. Both
figures treat seed 42's value as exact. Compared as two samples, seed 42 and the
other seeds differ by −0.12% ± 0.064–0.069%, 1.8–1.9σ: the seeds do not show that
seed 42 is an outlier, only that its offset is not general. Seed 43 shares 47 of its
48 release streams with seed 42, shifted by one, but not the turbulence draws (a
different generator seed).

A planned cross-over of the new seeds between the two nights (a direct test of
the shared realisation at seeds other than 42) was not run. The GPU lock was not
free for 2.5 hours, and the coordinator advised closing A. Task SECHECK reached
the same reading independently (PR #110, `docs/validation/standard-errors.md` on
its branch, under review). It finds member correlations across seed-42 nights of
0.3–0.6, production against the option at 0.8–0.97, and pooled errors over nights
too small by 1.5–2.2. The two pages' shared numbers agree with the joint jackknife.

*Production at independent seeds* comes from task SECHECK's replicates (PR #110,
`outputs/agents/SECHECK/records`; not duplicated here). By this report's time
only 29 Jan had all three counts there. With δ against the line through 32 and
128, TAC 10 m gives +0.05% ± 0.07% (seed 129100) and +0.17% ± 0.07% (seed
129200), pooled +0.11% ± 0.05% (z +2.1; joint jackknife ± 0.045%, z +2.4); seed 42
on that night gave −0.06% ± 0.07%. TAC 185 m gives −0.04% and +0.01%
(± 0.12–0.15%), and MHD 10 m pools to −0.13% ± 0.07% (z −1.9). The pre-stated
rule for this test was "no offset beyond 2 SE once the first-order trend is
fitted". By that rule the result is **inconclusive**: a 2.1σ offset of the
opposite sign to seed 42's, from two seeds on one night (measured). It is
consistent with H1 in substance, since single-seed offsets of ±0.1–0.15% appear at
independent seeds too, but it is not "no offset". The production error itself
reproduces at those seeds: 32 against 128 at TAC 10 m is +1.75% to +1.92% (as
F32/F128 − 1: +1.77% to +1.94%) at seeds 119100–129200 (19 and 29 Jan), against
+1.93% and +1.97% (+1.95% and +1.99%) at seed 42.

**CPU closed column** (the dynamic path; known answer 1; measured). Two designs
were used.

- *Coupled noise*: HALFKICK's `wm` records, option on, 4 × 25,000, the counts
  sharing one Brownian path. 64 against 128 in the 0–40 m residence, paired:
  - stable: +0.0005 ± 0.0005;
  - neutral: −0.0005 ± 0.0008;
  - convective: +0.0005 ± 0.0005.

  The real-meteorology offset, −0.0013 relative, would sit 3.6 SE below the
  stable value. This design uses the coupled engine's shared path, not the
  production draw order, so it cannot test a count-specific use of the generator;
  the seeds cover that. At 8 and 16 the convective column is not flat (below).
- *Each count with its own noise*: set `wm_counts`, the stable 00 UTC column,
  option on, 2 × 25,000 per count, 6 h. These runs are coarser: their SE is
  0.0015–0.003 against 128 and about 0.003 against 1, too large to see 0.0013.

| | 32 | 48 | 56 | 64 | 72 | 80 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|
| 0–40 m over the column mean | 1.0031 | 1.0058 | 1.0055 | 1.0041 | 1.0045 | 1.0035 | 1.0027 | 1.0036 |
| against 128 | −0.0005 | +0.0022 | +0.0018 | +0.0004 | +0.0009 | −0.0001 | −0.0010 | — |

Nothing departs at 64 or at the counts beside it, at that resolution. The column
cannot see a CUDA-only path; the independent seeds above can, and they do not show
the offset either.

**What it means for choosing a sub-step count** (derived from the above, except
where marked):

- *A difference between counts at one seed has two parts.* One is member noise,
  which each case's jackknife SE measures (SECHECK: an inflation up to about 2.2 is
  not excluded, and at TAC 185 m it may be optimistic by 1.5–2). The other is the
  offset of that (seed, count) realisation, which the cases run with the seed
  largely share. Pooling cases at one seed averages the first part and not the
  second.
- *Corrected pooled SEs.* With the joint jackknife, the pooled per-count SEs of
  HALFKICK's real-meteorology table, ±0.04–0.06%, become ±0.06–0.13% (measured with
  `count-offset --lo 128 --mid n --hi 0`). The largest entries become TAC 185 m at
  32, +0.18% ± 0.081% (z 2.2), and TAC 10 m at 64, −0.13% ± 0.071% (z −1.8), as on
  SECHECK's page. No pooled seed-42 entry is resolved from 128.
- *What that does and does not show.* Pooled over eight seed-42 cases, no count
  from 8 to 64 differs from 128 by more than chance allows once the shared seed is
  allowed for; the 95% upper bounds at TAC 185 m are about +0.4% at 8 and +0.34% at
  32. It does not show that fewer than 32 sub-steps suffice (measured):
  - single cases: 17 Jan night, TAC 185 m, +0.96% ± 0.24% at 8 and +0.73% ± 0.27%
    at 16 (+0.42% ± 0.18% at 32); TAC 10 m +0.35% ± 0.10% at 8. These are
    within-case, member-paired, one seed, against one shared 128 run;
  - the coupled convective column, against 128 with the option: +0.0032 ± 0.0006 at
    8 and +0.0023 ± 0.0006 at 16 in 0–40 m (+0.0013 ± 0.0005 at 32), and +0.012 at
    8 in 0–10 m. The stable and neutral columns are flat at 8–32.
- *What resolving 0.2% would cost* (derived, from the review). Per-case SEs of
  ln F(n)/F(128) at an independent seed are about 0.10% (TAC 10 m) and 0.13–0.15%
  (TAC 185 m, MHD 10 m). A two-sided 5% test with 80% power against 0.2% needs a
  pooled SE of 0.071% or less: about 5 cases per count, each with its own seed and
  its own 128 run, or 10–18 if the within-case SE at TAC 185 m is optimistic by
  SECHECK's factor of 1.5–2. One case at 8, 16, 32 and 128 takes about 1,500
  GPU-seconds, so five cases are 1–2 GPU-hours (four runs per hold, or serial).
  If the error depends on the regime (17 Jan suggests a stable night may differ),
  a pooled mean is the wrong target.
- *Not a reason to avoid 64, nor to prefer any other count from 32 up.* The offset
  belongs to the noise. With the option the pooled sub-step dependence on real
  meteorology is below what one seed can resolve: about 0.15% for a pooled mean
  (2–3 times the shared component's SD of about 0.05% per count) however many cases
  share the seed, and 0.2–0.3% for a single case.
- *Production is unaffected.* Its sub-step error at 32 (+1% to +2.7% against 128
  at TAC) is ten times that floor and reproduces across independent seeds (A5
  review; SECHECK).
- *A5A-SUB's pooled order.* Its order fit over ten TAC rows of seed-42 nights
  treats the rows as independent. SECHECK recomputed it with the members as the
  unit: p = 1.16 ± 0.18 (was ± 0.12).
- *How to compare counts in future.* Use a different seed for every case, at least
  48 apart, and pool across the seeds; or, at one seed, use the joint jackknife over
  the member index (SECHECK). Replicate a 2–4σ entry at a second seed before relying
  on it. Using the same seed at different counts within one case buys little pairing
  (member r 0.14). Comparisons that need pairing belong in the column harness, whose
  coupled noise pairs the counts particle by particle. The model has no such
  coupling.

**The option's cost on the compiled CUDA path** (task HKLOOSE, 20 Dec 2026;
measured): **no cost is resolved. With a warm cache, the step phase with the
option differs from the step phase without it by −0.7% ± 1.3% (three interleaved
runs per arm); a cost above about 2% is excluded at roughly 2 SE, or above about
3% with a t interval on three runs.** Both options compile without a graph break
or recompile. Two holds were used. Hold B1 (HKLOOSE) did the cold compile. Hold B2
(05:03:23–05:10:43 UTC), which did the timed runs, was run by the coordinating
session with the script HKLOOSE left, unchanged.

- *Timed runs (hold B2; measured).* Configurations `bench/bench_full.yaml` and
  `bench/bench_half.yaml`: HALFKICK's benchmark, 12 h (960 steps), 12 releases ×
  20,000 particles in one batch, 32 sub-steps. The two files differ only in
  `turbulence.drift_displacement` and the output path. The runs used one GPU,
  `GLIDE_COMPILE=1`, `GLIDE_PHASE_TIMERS=1` with GPU synchronisation, and the warm
  inductor and triton caches from B1. They ran one at a time, interleaved full,
  half, full, half, full, half, and all exited with rc 0. Records:
  `outputs/agents/HKLOOSE/bench/b2_t{1..6}_{full,half}.{json,md}` and
  `gpu_holds.log`.

  | run | 1 full | 2 half | 3 full | 4 half | 5 full | 6 half |
  |---|---|---|---|---|---|---|
  | `step` phase (s, 960 calls) | 19.60 | 19.02 | 19.05 | 19.47 | 19.68 | 19.44 |
  | process wall (s) | 62.6 | 64.4 | 64.1 | 64.0 | 64.1 | 65.1 |

  Mean step phase: full 19.44 s (20.3 ms per step), half 19.31 s. The difference,
  half − full, is −0.13 s ± 0.25 s (Welch; derived from the table), or −0.7% ±
  1.3%. Adjacent pairs give the same, −0.13 s ± 0.29 s. The process wall
  (setup, gridder and meteorology included) differs by +0.9 s ± 0.6 s
  (+1.4% ± 0.9%), also unresolved. Every run's log shows `compiles=2` and no
  graph-break or recompile line (`TORCH_LOGS=graph_breaks,recompiles`).
- *Against eager.* HALFKICK's eager benchmark used the same configuration and
  the same synchronised `step` timer: 303–316 s over 960 steps (316–330 ms per
  step; `outputs/agents/HALFKICK/bench/eager_*`). The compiled step phase is about
  16 times faster (measured, on a different day and in a different hold).
- *Warm start (hold B2's first phase; measured).* The 2-h runs, started
  concurrently with the warm cache, took 51.5 s (full) and 51.7 s (half) of
  process wall, against 1020–1104 s cold.
- *The cold compile (hold B1, 00:19:20–00:37:45 UTC; HKLOOSE's hold).* Records:
  `gpu_holds.log`, `bench/b1_monitor.log`, `bench/b1_cold_{full,half}.md`. Two
  processes ran at once, `GLIDE_COMPILE=1`, on the benchmark cut to 2 h. The
  toolchain came from `scripts/gpu_env.sh` (GCC 14, cudatoolkit 12.6), with the
  caches under `/scratch/u6za/chxmr.u6za/HKLOOSE/`.
  - Both reached `torch.compile ... enabled for the whole per-step core` at
    00:20:03.
  - For about 15 min the cache did not grow. The main threads were in pure Python
    frames at 94–98% of a core, and the GPU was at 0%.
  - Inductor and triton output came at 00:35–00:37.
  - Both completed in about 16–17.5 min: one concurrent run each, so the two times
    show no difference between the options. Both logged `compiles=2`, and neither
    logged a graph break or recompile.
  - The 19 Dec attempt stopped at 13 min, before that point.

## How few sub-steps suffice with the half kick (task SUBCOUNT, 21 Dec 2026)

**Question.** The earlier studies ran every night at seed 42, so their pooled errors were
1.5–2.2 times too small. With the option on, could fewer than 32 sub-steps per 60 s step
match 128? This study gives every case its own seed and treats cases as the unit. It
changes nothing under `src/`. The design, the power calculation, the expectations and the
criteria were committed before any run (`dev/agent/progress/SUBCOUNT.md`, commit 9566040,
16:45 UTC; the first hold started at 17:00). Records are in `outputs/agents/SUBCOUNT/` and
per-particle and per-cell arrays in `/scratch/u6za/chxmr.u6za/SUBCOUNT/`.

**Design.**
- *Cases.* Each case is chosen by a meteorology-only rule that earlier tasks fixed before
  their runs:
  - A5A-SUB's six nights, released at 06 UTC: 25 Jan (inlet above $h$, $h$ 103 m); 17, 29
    and 19 Jan (inlet near $h$); 4 and 2 Jan (well inside).
  - HALFKICK's two weakly convective days, released at 12 UTC: 27 and 17 Jan.
- *Receptors.* Every run releases Tacolneston 185 m and 10 m and Mace Head 10 m together:
  16 members × 20,000 particles each, 12 h back, 40 levels, CUDA eager. Mace Head is
  convective at 06 UTC on 29, 19 and 4 Jan and on both days.
- *Seeds.* Each case has its own seed, $600000 + 1000\cdot$day, plus 500 for a 12 UTC
  release, so any two cases are at least 500 apart. Within a case every count and both kicks
  share the seed and are paired by member.
- *The statistic.* For case $c$ and count $n$,
  $e_c(n) = 100 \ln[\bar F(n)/\bar F(128)]$ in percent, member-paired, with a jackknife SE
  over the 16 members.
- *Pooling, cases as the unit.* The primary estimate is the equal-weight mean over cases,
  with SE equal to the between-case sd over $\sqrt K$ and a t interval on $K-1$ dof. Entries
  with a member SE above 0.4% are left out of it. The inverse-variance mean with the member
  SEs, and its heterogeneity $\chi^2$, are given beside it.

### Real meteorology with the half kick (measured)

The table gives the 0–40 m footprint, $e(n)$ against 128, as case means over all eight
cases, with cases as the unit:
- TAC 185 m has $K = 6$, because 25 Jan and 27 Jan are left out (member SE 0.8% and 0.5%:
  the footprint is small when the inlet is above $h$ or the day is deep). Both are shown in
  the per-case table, and neither is resolved there.
- TAC 10 m at 16 has $K = 7$, because 27 Jan is left out.
- The worst case is the entry largest in magnitude, with its member SE.

| receptor | n | case mean ± SE | 95% (t) | worst case | heterogeneity $\chi^2$ (dof) |
|---|---|---|---|---|---|
| TAC 185 m | 8 | +0.06% ± 0.14% | −0.30 to +0.41% | +0.70% ± 0.22% (17 Jan, z 3.2) | 14.5 (5) |
| TAC 185 m | 16 | −0.14% ± 0.05% | −0.28 to −0.00% | −0.31% ± 0.24% | 4.3 (5) |
| TAC 185 m | 32 | −0.09% ± 0.06% | −0.26 to +0.07% | −0.37% ± 0.31% | 2.6 (5) |
| TAC 10 m | 8 | −0.01% ± 0.06% | −0.16 to +0.14% | +0.24% ± 0.34% | 9.2 (7) |
| TAC 10 m | 16 | +0.03% ± 0.07% | −0.13 to +0.19% | +0.29% ± 0.15% | 11.3 (6) |
| TAC 10 m | 32 | −0.00% ± 0.05% | −0.13 to +0.12% | +0.27% ± 0.11% | 9.2 (7) |
| MHD 10 m | 8 | −0.15% ± 0.06% | −0.28 to −0.01% | −0.34% ± 0.17% | 8.5 (7) |
| MHD 10 m | 16 | +0.01% ± 0.05% | −0.10 to +0.12% | −0.25% ± 0.19% | 3.6 (7) |
| MHD 10 m | 32 | +0.01% ± 0.04% | −0.08 to +0.10% | −0.18% ± 0.18% | 3.8 (7) |

- **No count from 8 to 32 has a case mean beyond 0.15%** at any receptor (three case means
  per count, from 21–22 entries with member SE ≤ 0.4%). Two are resolved from zero, both
  small and negative: TAC 185 m at 16 (−0.14% ± 0.05%) and MHD at 8 (−0.15% ± 0.06%). By regime it is the same:
  - TAC nights at 185 m: +0.08% ± 0.17% at 8, −0.17% ± 0.05% at 16 and −0.11% ± 0.07% at 32
    ($K = 5$);
  - TAC 10 m at night: −0.03%, +0.02% and −0.01%, each ± 0.06–0.08%.
  The heterogeneity $\chi^2$ is near its dof except at TAC 185 m at 8, where it comes from
  17 Jan alone.
- **Within a case the counts share the 128 reference.** A fluctuation of $\bar F(128)$
  therefore shifts $e(8)$, $e(16)$ and $e(32)$ together. TAC 185 m at 16 and 32 (−0.14% and
  −0.09%, both negative, with 8 at +0.06%) is what a 128 reference high by about 0.1% would
  give (argued). The member correlation between counts at one seed is −0.02 to +0.20, so
  each count is nearly an independent sample.
- **17 Jan, TAC 185 m, at 8 sub-steps: +0.70% ± 0.22%** (z 3.2). It is the one entry beyond
  0.5% at ≥ 3 SE. In the same case 16 and 32 are −0.31% and −0.37%, and TAC 10 m is +0.20%.
  A replicate of 17 Jan at a second seed (690000, all counts) was run for this reason.
  The replicate is shown per case and never pooled. It gives:
  - TAC 185 m: +0.10% ± 0.27% at 8, +0.17% ± 0.29% at 16 and −0.24% ± 0.22% at 32. The
    replicate is lower but compatible (difference 0.60% ± 0.35%, 1.7σ). Their
    inverse-variance mean is +0.46% ± 0.17% (95% upper bound 0.79%): not beyond 0.5% at
    3 SE, but not shown to be inside it either.
  - TAC 10 m: +0.35% ± 0.12% at 8 (z 2.9), +0.15% ± 0.10% and +0.02% ± 0.15%. Combined with
    the first seed, 17 Jan at TAC 10 m is +0.27% ± 0.08% at 8, +0.19% ± 0.08% at 16 and
    +0.18% ± 0.09% at 32 (derived). That is a small positive error on this one night which
    does not fall with the count from 8 to 32. It is inside 0.5%, and no other case shows
    it.
- **Two more replicates** (19 Jan at 693000, 29 Jan at 694000; 128, 16 and 8; not
  pre-stated, run in the last hold): every entry is within 0.26% of 128. 29 Jan TAC 10 m
  at 16 is −0.26% ± 0.12%; all others are under 2 SE. Over the three replicated cases, the
  21 between-seed differences of $e(n)$ have $\sum z^2 = 25.8$, which gives
  $\lambda \approx 1.1$ (derived). Entries of one seed share a 128, so they are not
  independent. Even so, the member SEs are not shown to be low at these counts.
- **Other observables** (case means, all eight cases):
  - The 40–1000 m layer is within 0.02% at every count and receptor.
  - The concentration proxy ($K$ = 6–7 at TAC, 8 at MHD) is close to the 0–40 m total,
    with more case-to-case scatter at TAC 10 m ($\chi^2$ 15–18 on 6 dof). At TAC 185 m at
    16 it is −0.28% ± 0.09%, from the same shared-reference pattern.
  - The 1–5 km layer is mostly left out at TAC: its member SEs exceed 0.4%.
- **Near the receptor and young air, at 8 only** (resolved, small):
  - The 0–40 m footprint within 50 km is −0.22% ± 0.06% at TAC 10 m and −0.19% ± 0.07% at
    MHD.
  - Particles 0–3 h old in the 0–40 m layer are −0.19% ± 0.06% at TAC 10 m; at MHD
    −0.13% ± 0.06% (t interval −0.26 to +0.00, not resolved).
  - At TAC 10 m both fall to −0.09% ± 0.04% (near) and −0.05% ± 0.04% (young) at 16, and to
    within 0.05% at 32; MHD's are −0.03% and −0.01% at 16. Older ages (3–12 h) at 8 are
    +0.01% (TAC 10 m) and −0.15% ± 0.08% (MHD).
- **Per cell** (cells holding 50% or 90% of the 128 footprint, footprint-weighted rms
  of the relative difference, case mean of the squares, less the paired member noise):
  - At TAC 185 m and MHD the rms at 8 to 32 is at the noise level (0.34–1.12%); the
    systematic part is zero after subtraction except MHD at 8 in the 90% cells (0.21%).
  - TAC 10 m at 8 leaves 0.24% (50% cells) and 0.50% (90% cells). This falls to 0.26% and
    0.18% at 16 and 32 in the 90% cells.
  - These residuals (derived) carry no SE of their own, and they are of the size the noise
    subtraction leaves by chance (argued).
- **Sub-step exceedance** (`runtime.substep_exceedance`, fraction of active particle
  sub-steps with $\Delta > 0.5 T_{Lw}$):
  - In the boundary layer it is zero in every run at every count. The worst $\Delta/T_{Lw}$
    is 0.25 at 8, 0.12 at 16 and 0.06 at 32, which is the floor $T_{Lw} \ge 30$ s.
  - In the free troposphere at 8 it is 3.0% on 25 Jan (inlet above $h$, worst 0.58), 0.15%
    on 27 Jan (0.54), and $2.6 \times 10^{-7}$ and $7.3 \times 10^{-8}$ on 17 Jan at its two
    seeds (0.51). It is zero in every other run and at 16 and above.
  - It does not mark where the error is. 25 Jan and 27 Jan show nothing at 8 (TAC 10 m
    +0.14% ± 0.14% and +0.24% ± 0.34%). The resolved effects (17 Jan TAC 185 m, the young-air
    deficit) are in the boundary layer, where the counter is zero (measured; argued that
    this rules it out as a predictor).

### The full kick on the same cases and seeds (measured)

Full kick (today's default) at 16 and 32, on the same cases, seeds and members as the half
kick. The table compares it with the half-kick 128 of the same case, which stands in for
the limit (its own error is bounded below). The last column gives the full kick against its
own 128 where that run exists.

| case | receptor | full 16 vs half 128 | full 32 vs half 128 | full 128 vs half 128 | full 32 vs full 128 |
|---|---|---|---|---|---|
| 2 Jan night | TAC 185 m | +3.11% ± 0.22% | +1.60% ± 0.19% | +0.40% ± 0.04% | +1.20% ± 0.17% |
| 2 Jan night | TAC 10 m | +2.78% ± 0.13% | +1.47% ± 0.14% | +0.42% ± 0.04% | +1.06% ± 0.15% |
| 2 Jan night | MHD 10 m | +1.36% ± 0.14% | +0.62% ± 0.12% | +0.20% ± 0.02% | +0.42% ± 0.12% |
| 4 Jan night | TAC 185 m | +3.75% ± 0.14% | +1.88% ± 0.14% | +0.45% ± 0.03% | +1.43% ± 0.14% |
| 4 Jan night | TAC 10 m | +3.65% ± 0.12% | +1.64% ± 0.11% | +0.42% ± 0.03% | +1.23% ± 0.12% |
| 4 Jan night | MHD 10 m | −1.11% ± 0.15% | −0.62% ± 0.12% | −0.16% ± 0.02% | −0.46% ± 0.12% |
| 17 Jan night | TAC 185 m | +8.34% ± 0.25% | +3.89% ± 0.27% | +1.11% ± 0.10% | +2.78% ± 0.26% |
| 17 Jan night | TAC 10 m | +6.68% ± 0.14% | +3.51% ± 0.12% | +0.77% ± 0.04% | +2.74% ± 0.12% |
| 17 Jan night | MHD 10 m | −0.40% ± 0.21% | −0.34% ± 0.17% | −0.07% ± 0.14% | −0.27% ± 0.22% |
| 19 Jan night | TAC 185 m | +5.41% ± 0.17% | +2.65% ± 0.14% | +0.64% ± 0.03% | +2.01% ± 0.14% |
| 19 Jan night | TAC 10 m | +4.82% ± 0.10% | +2.49% ± 0.12% | +0.66% ± 0.01% | +1.83% ± 0.11% |
| 19 Jan night | MHD 10 m | −1.76% ± 0.21% | −0.96% ± 0.15% | −0.17% ± 0.04% | −0.79% ± 0.15% |
| 25 Jan night | TAC 185 m | +6.93% ± 0.80% | +3.10% ± 0.73% | +0.87% ± 0.22% | +2.23% ± 0.76% |
| 25 Jan night | TAC 10 m | +6.35% ± 0.24% | +3.19% ± 0.20% | +0.82% ± 0.09% | +2.37% ± 0.21% |
| 25 Jan night | MHD 10 m | +2.90% ± 0.16% | +1.49% ± 0.21% | +0.39% ± 0.03% | +1.10% ± 0.21% |
| 29 Jan night | TAC 185 m | +5.71% ± 0.18% | +2.81% ± 0.13% | +0.71% ± 0.03% | +2.10% ± 0.13% |
| 29 Jan night | TAC 10 m | +5.21% ± 0.13% | +2.50% ± 0.14% | +0.60% ± 0.02% | +1.90% ± 0.15% |
| 29 Jan night | MHD 10 m | +1.08% ± 0.13% | +0.60% ± 0.12% | +0.12% ± 0.03% | +0.48% ± 0.12% |
| 17 Jan day | TAC 185 m | −1.71% ± 0.08% | −0.83% ± 0.13% | −0.23% ± 0.03% | −0.60% ± 0.12% |
| 17 Jan day | TAC 10 m | −1.45% ± 0.14% | −0.93% ± 0.10% | −0.20% ± 0.03% | −0.73% ± 0.10% |
| 17 Jan day | MHD 10 m | −0.89% ± 0.19% | −0.35% ± 0.17% | −0.11% ± 0.09% | −0.25% ± 0.17% |
| 27 Jan day | TAC 185 m | +5.94% ± 0.58% | +3.32% ± 0.39% | +0.65% ± 0.44% | +2.67% ± 0.37% |
| 27 Jan day | TAC 10 m | +6.37% ± 0.44% | +3.80% ± 0.40% | +1.12% ± 0.36% | +2.67% ± 0.41% |
| 27 Jan day | MHD 10 m | +1.17% ± 0.16% | +0.47% ± 0.17% | +0.12% ± 0.04% | +0.35% ± 0.17% |

- **Case means, TAC nights** (cases as the unit; 25 Jan at 185 m left out by its member SE):
  - against the half-kick 128: +2.57% ± 0.40% at 32 and +5.27% ± 0.91% at 16 at 185 m
    ($K = 5$); +2.47% ± 0.33% and +4.92% ± 0.62% at 10 m ($K = 6$);
  - against its own 128: +1.90% ± 0.28% at 32 at 185 m ($K = 5$, 1.20% to 2.78%) and
    +1.86% ± 0.26% at 10 m ($K = 6$); at 16, +4.60% ± 0.79% and +4.30% ± 0.55%.
- **The two days differ in sign.** 17 Jan (day) is low at 32 (−0.83%, −0.93%). 27 Jan
  (day) is high (+3.32% ± 0.39% at 185 m, +3.80% ± 0.40% at 10 m), as on the nights; against
  its own 128 it is +2.67% at both heights.
- **First order.**
  - Against its own 128, $e(16)/e(32)$ is 2.26, 2.31, 2.60, 2.37 and 2.38 at TAC 185 m on 2,
    4, 17, 19 and 29 Jan. First order predicts $(1/16 - 1/128)/(1/32 - 1/128) = 2.33$
    (derived).
  - Against the half-kick 128, the ratio is 1.94–2.24 at 185 m on the nights (2.03–2.14 on
    17, 19 and 29 Jan). That
    is $p \approx 1.05$, where first order gives 2 (derived).
  - The GLS fit over the six cases with a full-kick 128 and member SE ≤ 0.4% (five nights and
    the 17 Jan day) accepts $p = 1$ ($\chi^2$ 0.8 on 1 dof) and rejects $p = 2$ (110)
    (derived from the measured values).
- **The full kick's 128 is itself biased.** On the six nights at TAC 185 m it is +0.40% to
  +1.11% above the half-kick 128, case mean +0.70% ± 0.11%. At 10 m the mean is
  +0.61% ± 0.07%. On the 17 Jan day it is −0.23% ± 0.03% (measured).
  - First order predicts it as $e(32)/3$ against its own 128: about +0.63% for the five-night
    mean, and per night about +1.02% (17 Jan) and +0.68% (19 Jan) against +1.11% and +0.64%
    measured (derived against measured). The nights differ from each other ($\chi^2$ 95 on
    5 dof).
  - So at 32 a full-kick error quoted against 128 is about three quarters of its error
    against the limit (five nights: 1.90/2.57 = 0.74; at 16, 4.60/5.27 = 0.87).
- **Agreement with the earlier single-seed values** for full 32 against full 128 at TAC 185 m:
  - 17 Jan: +2.78% ± 0.26% at seed 617000, against A5's +3.41% ± 0.35% (seed 42) and
    +2.94% ± 0.31% (seed 1042).
  - 19 Jan: +2.01% ± 0.14%, against SECHECK's independent-seed +2.18% ± 0.06%.
  - 29 Jan: +2.10% ± 0.13%, against SECHECK's +2.04% ± 0.06%.
  - The 17 Jan day: −0.60% ± 0.12% at 185 m, 0.8 SE beyond the summary's "low by up to
    −0.5%" for convective receptors.
- **Mace Head** against the half-kick 128 ranges from −0.96% to +1.49% at 32 and from
  −1.76% to +2.90% at 16 (case mean +0.11% ± 0.29% at 32).
- **The same cases with the half kick at 32**: TAC nights at 185 m −0.11% ± 0.07% ($K = 5$),
  against the full kick's +2.57% ± 0.40% on the same five nights.

### Cost (eager, measured)

The setup:
- one GPU, solo, half kick, 17 Jan;
- 48 releases × 20,000 particles, 3 h;
- `GLIDE_PHASE_TIMERS=1` with CUDA sync;
- run order 8, 16, 32 at seed 691000, then 8, 16, 32 at seed 692000.

The step phase per 60 s step:

| n | ms per step (two runs) | against 32 | timed wall per run (s) |
|---|---|---|---|
| 8 | 61.6, 56.9 | −71% | 22, 21 |
| 16 | 104.4, 109.7 | −48% | 32, 33 |
| 32 | 209.7, 198.1 | — | 58, 55 |

- The step phase is close to linear in the count: about 6.0 ms per sub-step plus about 11 ms
  per step (derived, least squares).
- At 12 h with three runs sharing the GPU, the contended walls follow the same pattern:
  74 s at 8, 142 s at 16, 261 s at 32 and 925 s at 128, over the 8 design cases (measured;
  the analysis table, which also counts the 17 Jan replicate, gives 75/140/255/926 s).
- Compiled timing was not run (see "Not done").

### Closed columns with the half kick (CPU; measured)

These are HALFKICK's coupled closed columns, with the option on:
- the stable TAC column at 00 UTC ($h$ 376.6 m), a neutral one ($h$ 800 m) and a convective
  one ($h$ 1000 m);
- extended from 4 to 12 chunks, so 300,000 particles per count, paired by particle with the
  128 run;
- 6 h, $e(n) - e(128)$ in the weighted residence per metre over the column mean, as a
  percentage of the well-mixed value.

| column, layer | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| stable, 0–10 m | −0.07 ± 0.07 | −0.07 ± 0.07 | −0.06 ± 0.06 | −0.01 ± 0.06 | +0.07 ± 0.06 |
| stable, 0–40 m | +0.09 ± 0.03 | +0.00 ± 0.03 | −0.01 ± 0.03 | +0.02 ± 0.03 | +0.01 ± 0.03 |
| stable, 300–377 m (top) | −0.54 ± 0.02 | −0.20 ± 0.01 | −0.07 ± 0.01 | −0.03 ± 0.01 | +0.00 ± 0.01 |
| neutral, 0–10 m | −0.10 ± 0.10 | −0.07 ± 0.09 | −0.12 ± 0.09 | +0.03 ± 0.09 | −0.05 ± 0.09 |
| neutral, 0–40 m | −0.05 ± 0.05 | −0.08 ± 0.05 | −0.04 ± 0.05 | −0.00 ± 0.05 | −0.04 ± 0.04 |
| convective, 0–10 m | −0.41 ± 0.09 | +1.10 ± 0.08 | +0.57 ± 0.08 | +0.29 ± 0.07 | +0.09 ± 0.07 |
| convective, 0–40 m | −0.98 ± 0.04 | +0.24 ± 0.04 | +0.23 ± 0.03 | +0.12 ± 0.03 | +0.04 ± 0.03 |
| convective, 600–1000 m (top) | +0.18 ± 0.01 | +0.06 ± 0.01 | +0.02 ± 0.01 | +0.02 ± 0.01 | +0.01 ± 0.01 |

- The stable and neutral columns show no error near the ground from 8 up. At 4 the stable
  column has small resolved errors (0–40 m +0.09% ± 0.03%, 20–40 m +0.19% ± 0.05%,
  160–200 m +0.18% ± 0.03%). The resolved errors at 8–32 are in the upper stable column:
  the top layer below $h$ (falling 2.7, 2.9 and 2.3 times per doubling from 4 to 32) and
  200–300 m (+0.24%, +0.12%, +0.07%, +0.03% at 4, 8, 16, 32, each ± 0.01–0.02%).
- The convective column's 0–10 m error at 8 to 64 halves with each doubling, which is first
  order (derived: $e(n) - e(128) \propto 1/n - 1/128$ predicts ratios of 2.1, 2.3 and 3.0,
  against measured ratios of 1.9, 2.0 and 3.2). Extrapolated to the limit with $p = 1$, 128
  itself is high by about 0.07–0.10% at 0–10 m (weighted fit 0.08%) and 0.02–0.04% at
  0–40 m, depending on the count used (derived). At 4 sub-steps the
  sign reverses, so 4 is outside the asymptotic range.
- **With each count's own seed and noise** (`wm_indep`, unpaired). There are 200,000
  particles per count at 8–32 and 100,000 at 64 and 128; three layers are computed (0–10 m,
  0–40 m, the top). Each is within 0.6% of well mixed at every count, the noise level (SE
  0.07–0.35%).
  - The one difference the paired design resolves at this size, the convective 0–10 m at 8,
    is +0.90% ± 0.36% against 128 here, against +1.10% ± 0.08% paired: consistent with the
    paired result, so no sign of a coupling artefact.
  - The stable top layer at 8 is −0.31% ± 0.29% here, against −0.20% ± 0.01% paired.
- **Steep columns.** The T_L floors are switched off (`no_tl_floor`), the only way to reach
  $\Delta/T_{Lw} > 1$ in the boundary layer. Derived from the profiles before the runs,
  $\Delta/T_{Lw}$ reaches 8.8 at 8 sub-steps in the stable TAC column and 2.6 in a 30 m
  shallow column. Each has 2 chunks, paired, and the target is the lowest 10% of $h$.
  - With the half kick, the error at 8 to 64 is within 0.25% everywhere (largest at 8:
    shallow 0–10 m −0.12%, TAC top −0.24%). At 4 it reaches −0.56% (TAC top), −0.25% and
    +0.28% (shallow 0–10 m and 20–30 m) and +0.27% (TAC 200–300 m).
  - With the full kick, the same columns are off by +23.9% (TAC 0–10 m) and +12.2% (shallow
    0–10 m) at 8. That error halves with each doubling.
  - So the +0.12 (12% of well mixed) that the reviewer's own column (A5A-SUB) left with the
    half kick at 8 is not
    seen with production profiles, even with the floors off. Under the default floors,
    $\Delta/T_{Lw} \le 0.25$ in the boundary layer at 8 (measured, exceedance counter above).

### Against the pre-stated criteria and expectations

The criteria are for the half kick, the 0–40 m footprint and each receptor:
- *supported* if the 95% interval of the case mean, widened by the error of 128, lies within
  the tolerance and no single case is beyond it at ≥ 3 member SE;
- *refuted* if a case mean is beyond it at ≥ 2 SE, or a single case is beyond it at ≥ 3 SE;
- *inconclusive* otherwise.

**The error of the half-kick 128 against the limit** (derived):
- From the TAC 185 m case mean at 8 with first order, it is $e(8)/15$, at most 0.02% at 2 SE.
  This assumes monotone convergence from 8 (argued, not shown).
- A higher order would make it smaller still.
- The convective column's 0–10 m layer, the largest first-order residual found, gives
  0.07–0.10%.

| tolerance | n = 8 | n = 16 | n = 32 |
|---|---|---|---|
| 1% | supported at all three receptors | supported | supported |
| 0.5% | TAC 185 m: refuted or supported depending on the reading (below); supported at TAC 10 m and MHD | supported | supported |

- **Two readings of "a single case beyond 0.5% at ≥ 3 SE".** The pre-stated text does not say
  whether the 3 SE is counted from zero or from the tolerance.
  - From zero (the point estimate past 0.5% and z ≥ 3): 17 Jan at TAC 185 m at 8
    (+0.70% ± 0.22%, z 3.2) meets it, and 8 is refuted there by one entry.
  - From the tolerance (as the case-mean rule beside it, "beyond ±0.5% at ≥ 2 SE", reads):
    that entry is only (0.70 − 0.50)/0.22 = 0.9 SE beyond 0.5%. The criterion is not met, and
    8 is supported (interval −0.30 to +0.41%, plus at most 0.02% for 128).
  - The replicate of 17 Jan (not in the pre-stated plan) gives +0.10% ± 0.27%; the case with
    both seeds is +0.46% ± 0.17%, not beyond 0.5% at 3 SE on either reading, but not shown
    to be inside it. Which reading applies is for the human.
- **25 Jan at TAC 185 m** (inlet above $h$) is left out of every mean by its member SE: its
  +1.08% ± 0.82% at 8 is not resolved, and this study does not assess that receptor-night
  against 1%.
- **Order test.**
  - With the half kick, the case means at 8, 16 and 32 are within 0.15% of 128 and not
    monotone in the count (two are resolved, both negative, at 16 at TAC 185 m and at 8 at
    MHD). The fit runs to its bound ($p = 3$), and neither $p = 1$ nor $p = 2$ fits TAC 185 m
    well ($\chi^2$ 8.5 and 6.2 on 2 dof, driven by 17 Jan), so the test is inconclusive.
  - With the full kick, $p = 2$ is rejected and $p = 1$ is not: it is first order, as
    expected.
- **Expectations** (committed before the runs):
  - The half kick at TAC nights was expected at +0.2 to +0.5% (8), +0.1 to +0.3% (16) and 0
    to +0.15% (32). It measured +0.08% ± 0.17%, −0.17% ± 0.05% and −0.11% ± 0.07%. So the
    convective column's positive residual did not carry over to real nights; the
    expectation was too pessimistic.
  - The full kick's $e(32)$ at TAC nights was expected at +1.7 to +2.5% against its own 128.
    It measured +2.01% (19 Jan) and +2.10% (29 Jan), inside; +1.20% (2 Jan) and +1.43%
    (4 Jan), below; +2.78% (17 Jan), above. The case mean, +1.90%, is inside.
  - $e(16)/e(32)$ was expected at 2.1–2.3 (2.33 for exact first order). It measured 2.26 to
    2.60; four of five are above 2.3.
  - The full kick's 128 against the limit was expected at about 0.6–0.8%. It measured +0.64%,
    +0.71% and +0.87% (inside or near), +0.40% and +0.45% (2 and 4 Jan, below) and +1.11%
    (17 Jan, above). The full kick's error on 17 Jan was larger than expected on all three
    counts.
  - The closed columns were expected flat (stable and neutral) and, for the convective
    column at 0–40 m, at +0.32%, +0.23% and +0.13% at 8, 16 and 32. They measured flat, and
    +0.24%, +0.23% and +0.12%.
  - Boundary-layer exceedance was expected to be zero, and it was.
  - Free-troposphere exceedance at 8 was expected at $10^{-5}$ to $10^{-4}$. It was zero in most
    runs but 3.0% on 25 Jan, higher than expected; it marks no error.

### Conclusions (plain; no default is recommended here)

- **With the half kick**, on eight real cases at independent seeds, 8, 16 and 32 sub-steps
  agree with 128 to within 0.15% in the case means at all three receptors (measured). The
  half-kick 128 is within about 0.1% of the limit (derived). Against the human's 1%
  tolerance, every count from 8 up is inside with margin, for every receptor-case with
  member SE ≤ 0.4% (25 Jan at TAC 185 m is too noisy to assess). The worst such entry is
  +0.70% ± 0.22% at 8; a second seed gave +0.10% ± 0.27% (compatible; combined
  +0.46% ± 0.17%).
- **At 0.5%**, 16 and 32 pass. 8 passes in the case means; whether 17 Jan's single entry
  fails it depends on how the criterion is read (see above).
- **What 8 sub-steps leaves**:
  - a resolved deficit of about 0.2% within 50 km of the receptor (TAC 10 m and Mace Head)
    and in young air (0–3 h; TAC 10 m), gone by 16 (measured);
  - per-cell differences at TAC 10 m that may hold a systematic part of 0.2–0.5% in the
    cells carrying 90% of the footprint (derived, without an SE);
  - in the convective closed column, +1.1% at 0–10 m, falling as first order (measured).
- **With the full kick** (today's default), 32 sub-steps on the TAC nights are +1.2% to +2.8%
  above the full kick's 128 at 185 m (mean +1.90%, five nights) and +1.6% to +3.9% above
  the half-kick 128 (mean +2.57%, the same five). That 128 is itself 0.4–1.1% high on the
  nights (measured).
  On 27 Jan (day) 32 is +3.3% to +3.8% high; on 17 Jan (day) it is −0.8% to −0.9%. The
  error is first order (derived from the measured values).
- **Cost**: the eager step phase at 8 and 16 is 29% and 52% of that at 32 (measured, solo,
  two runs each).

### What this means for the earlier sub-step estimates

| earlier headline | where | status | why |
|---|---|---|---|
| Decision 0027's basis: 32 within about 1% of 128 in the closed-column pulse (−1.00%, −1.40 to −0.61%; 32 vs 64 −0.64%), fallback 64 | decision 0027 | **revised** (as A5A-SUB already found, now at independent seeds) | That closed-column number stands for what it measured. On real nights the full kick's 32 is +1.2% to +2.8% above its own 128 at TAC 185 m (five nights), and the full 128 is itself 0.4–1.1% high, so 32 is +1.6% to +3.9% above the limit (five nights; +3.3% on 27 Jan, a day). With the half kick, 32 is within 0.15% of 128 in every case mean. |
| A5's stable night: +3.41% ± 0.35% (seed 42), +2.94% ± 0.31% (seed 1042), 17 Jan TAC 185 m, full 32 vs 128 | A5; this page | **stands**, as one seed's value | At seed 617000 it is +2.78% ± 0.26%. The three seeds agree within their errors, mean about +3.0%. Against the limit it is +3.89% ± 0.27%. |
| The half kick removes 88–89% of the 32-sub-step error (two nights, seed 42) | decision 0042; this page | **revised: all of it, within noise** | On the five TAC nights in the mean, the full kick's 32 averages +2.57% above the half-kick 128 at 185 m and the half kick's 32 averages −0.11% (SE 0.07%). That removes 104% ± 3% (derived). The earlier 11% left was mostly seed 42's shared realisation, the 185 m residual below (argued). |
| The 185 m residual: half kick at 32 against 128, +0.18% ± 0.081%, z 2.2 (joint jackknife, seed-42 nights) | HALFKICK, SECHECK; decision 0042 | **withdrawn** | At independent seeds, TAC 185 m at 32 is −0.09% ± 0.06% over six cases and −0.11% ± 0.07% over five nights. There is no positive residual; +0.18% lies outside both 95% intervals. |
| The 64-sub-step offset (−0.14% at seed 42) | HKLOOSE | **stands as HKLOOSE withdrew it** (−0.03% ± 0.035% at independent seeds) | Not remeasured: half 64 was dropped here to make room for the 17 Jan replicate. |
| All options on: 32 within 0.3% of 128 (seed 42; two nights and one day; MHD day interaction −0.44% ± 0.09%) | all-options-on | **not retested** | These runs have the half kick alone. Its independent-seed values (case means within 0.15% at 32) are consistent with the claim but do not test the interaction, which is still a seed-42, single-day result. |

- Two earlier summary lines read differently now:
  - The summary's "+1% to +3.7% against 128" for the full kick is against a 128 that is
    itself 0.4–1.1% high on TAC nights (measured on six). Against the limit the night
    errors at 32 are larger by about a third.
  - The convective column's first-order residual (+1.1% at 0–10 m at 8) is what the half
    kick leaves near the ground. It does not show at the 0–40 m footprints of real
    receptors, in the case means at any count.

### Not done

- **Compiled timing** at 16 and 32 (warm cache only). It would take a hold of about 40 min
  with two compile warm-ups. Command:
  `GLIDE_COMPILE=1 OMP_NUM_THREADS=8 GLIDE_PHASE_TIMERS=1 runner.py gpu-runs $O/compiled 2024-01-17:6:16:691000 2024-01-17:6:32:691000 2024-01-17:6:16:692000 2024-01-17:6:32:692000 --slots 1 --in-order --hours 3 --drift-displacement half --timeout 1500 --label L --met-cache $P/met`,
  after a warm-up run at each count.
- **Half 64** on real meteorology. Command: `runner.py gpu-runs $O/gpu` with
  `<DAY>:<HOUR>:64:<case seed>` for the eight cases, `--slots 3 --drift-displacement half`.
- **48 h runs**: impossible within a 1,500 s hold at 128.

## Reproducing

All from a worktree with `PYTHONPATH=src`, CPU work with
`CUDA_VISIBLE_DEVICES=""`. `O` is the records directory, `P` the per-particle
directory. The runner and the analysis module each document every subcommand
and the old commands they replace (`scripts/validation/substep/runner.py`,
`scripts/validation/substep/analysis.py`).

- Column runs: `python scripts/validation/substep/runner.py specs SET > $O/SET/specs.jsonl`,
  then `python scripts/validation/substep/runner.py launch $O/SET/specs.jsonl $O/SET $P/SET --jobs N`.
  Sets: A5A-SUB's `item1`, `item2`, `item2b`–`item2f`, `item2f_forward`,
  `more_forward`, `more_steady`, `rz010` (regenerated identical to the old spec
  scripts); HALFKICK's `wm`, `wm_pilot`, `transient`, `recip`, `recip_coupled`.
- Real meteorology (GPU, under the shared lock):
  `python scripts/validation/substep/runner.py gpu $O DAY HOUR COUNT ... [--drift-displacement half] [--switch NAME] [--seed S]`;
  tables: `python scripts/validation/substep/analysis.py realmet $O TAG ...` (HALFKICK's tags
  `night<YYYYMMDD>hk`, `day<YYYYMMDD>h12hk`) and
  `python scripts/validation/substep/analysis.py realmet-switch $O TAG TAG_SWITCH`.
- Steady reciprocity, coupled: `python scripts/validation/substep/analysis.py recip-coupled $O/recip_coupled $P/recip_coupled`.
- The 64-sub-step offset (HKLOOSE): offsets, signs, pooled values with and without the
  same-seed correlation, member correlations and every count's shared offset:
  `python scripts/validation/substep/analysis.py count-offset DIR [DIR ...] [--lo 32 --mid 64 --hi 128 | --hi 0]`
  over `HALFKICK/item4`, `A5A-SUB/item4`, `SECHECK/records`, `HKLOOSE/a1`
  (`HKLOOSE/a2` holds no records: A2 was not run). The outputs quoted are in
  `HKLOOSE/fix/` (`co_default`, `co_newseeds_hi0` with `--hi 0`, `co_e{8,16,32,64}`
  with `--lo 128 --mid n --hi 0`, `co_32_line8_128` with `--lo 8 --mid 32 --hi 128`).
  New-seed runs: `python scripts/validation/substep/runner.py gpu-runs $O DAY:HOUR:COUNT:SEED ... --slots 4 --drift-displacement half`.
  CPU column at 32–128 with each count's own noise: set `wm_counts`, read with
  `analysis.py wm $O/wm_counts $P/wm_counts wmn_stable_on`.
- Gate values: `python scripts/validation/substep/runner.py gate-values OUT.jsonl GATE REGIME N off|on SEED`;
  the existing gates with the option forced on, counted per test:
  `python scripts/validation/substep/runner.py pytest <tests>`.
- SUBCOUNT (`O=outputs/agents/SUBCOUNT`, `P=/scratch/u6za/chxmr.u6za/SUBCOUNT`):
  - Closed columns: sets `wm_more` (HALFKICK's `wm` records c0–c3 linked into `$O/wm`
    and `$P/wm`), `steep` and `wm_indep`, run with `runner.py specs SET` and
    `runner.py launch ... --jobs 5`. Tables:
    - `analysis.py wm $O/wm $P/wm wm_{stable,neutral,convective}_on`;
    - `analysis.py wm $O/steep $P/steep stp_{tac,shallow}_{on,off}`;
    - `analysis.py wm-indep $O/wm_indep $P/wm_indep wmi_{stable,neutral,convective}_on`.
  - Real meteorology, half kick, one hold per two cases, for example:
    `runner.py gpu-runs $O/gpu 2024-01-17:6:128:617000 2024-01-17:6:32:617000 ... --slots 3 --drift-displacement half --timeout 1500 --label L --met-cache $P/met --cells-dir $P/cells`.
    - Case seeds come from `runner.subcount_seed(day, hour)`.
    - Appending `:full` to a run gives it the full kick.
    - The exact hold lists are in `$O/queue.sh` (v4), `$O/queue_h9.sh` and `$O/queue_v{1,2,3}.sh`, and each
      hold's start and end are in `$O/gpu/gpu_holds.log`.
  - Eager cost: the same command at `--slots 1 --in-order --hours 3`, with
    `GLIDE_PHASE_TIMERS=1 GLIDE_PHASE_TIMERS_SYNC=1`.
  - Tables: `analysis.py subcount $O/gpu --timing $O/gpu --json $O/subcount.json`.
    Output is in `$O/subcount.md`, and in `$O/subcount_H{1,2,3,4,6,7,8}.md` after each hold; the eager table is `$O/timing_H5.md`.
