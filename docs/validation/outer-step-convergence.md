# Is the symmetric step converged at 60 s? (task OUTERSTEP)

A study of the outer time step under `simulation.step_splitting: symmetric`. No model
behaviour was changed: nothing under `src/` was edited, no default, fixture, test, tolerance
or marker. Labels: **measured** (run here, record named), **derived** (working shown),
**argued**. Records are under `outputs/agents/OUTERSTEP/` of the main checkout, maps under
`/scratch/u6za/chxmr.u6za/OUTERSTEP/`.

**The reference is the converged solution**: the same model with a small outer step. Each
configuration, today's default included (`advect_first`, 60 s), is reported by its departure
from that reference. The configuration studied is the one proposed for v1:
`simulation.rng_streams: independent`, `turbulence.meander.stationary_start: true`,
`convection.emanuel.mass_consistent_layers: true`, `turbulence.drift_displacement: half`,
`simulation.step_splitting: symmetric` (SYM); AV is the same with `advect_first`. The
sub-step length is 1.875 s everywhere (32, 16, 8 sub-steps at 60, 30, 15 s), so only the
outer step changes.

Earlier work compared the step *orders* at 60 s
([options-and-step-order.md](options-and-step-order.md) §4.9,
[near-receptor-step-order.md](near-receptor-step-order.md)). It showed that the one-sided
orders carry a first-order error; it did not show that SYM at 60 s is converged.

Sections 1–3 were committed before any run of this task.

## 1. Design (committed before any run)

**Cases** (24 h back, 16 members × 20,000 particles, 40 levels, eager CUDA):

| case | receptor and release | why | seeds |
| --- | --- | --- | --- |
| `os17` | Tacolneston 185 m and 10 m, 17 January, 06 UTC | the largest difference between orders known | 8001, 8101, then 8201, 8301, … |
| `tacn29` | Tacolneston 185 m and 10 m, 29 January, 06 UTC | the w term dominates the difference between orders | 9001, 9101 |
| `mhd25d` | Mace Head 10 m, 25 January, 13 UTC | a receptor-cell source differed by 1.5% between orders | 9501, 9601 |
| `tac10d18` | Tacolneston 10 m, 18 January, 13 UTC | the insensitive control | 9701, 9801 |

The control was chosen before running, from task COMBO's records: of its six cases it has the
smallest differences between orders near the receptor among those with a near-receptor
footprint and a member error small enough to show it (receptor cell −0.10 ± 0.01%, 0–40 m
total +0.05 ± 0.11%, 0–3 h −0.01 ± 0.05%), and the reason is physical: a surface inlet by day,
far below the boundary-layer top. Seeds are new (no earlier task used them), 100 apart, chosen
as round numbers in blocks per case, not by result; extra seeds continue each block.

**Runs per case and seed:** SYM at 60, 30, 15 s and AV at 60 s; on `os17` also AV at 30 and
15 s at the first two seeds. Extra budget goes to more seeds of `os17` first (the least precise case),
then `tacn29`. The horizon is 24 h for every case: COMBO's 24-h runs took about 2 minutes of
GPU each when five shared it, at 60 and at 30 s, so a 15 s run fits a 25-minute hold; the
first hold measures it.

**Common random numbers.** With the default generator, runs at different outer steps do not
pair by member (COMBO: r = 0.0–0.2), because the meander draws two normals per outer step. A
difference between outer steps then has an unpaired error, which on 17 January is too large
for a 1% test: 2 SE of the near-receptor 0–3 h difference is 2.9% per seed (below), so about
35 seeds would be needed to bring 2 SE to 0.5%. The runner therefore feeds the step core from
generators aligned in *time* (`scripts/validation/combo/outerstep.py`): sub-step j of the run
gets the same numbers at every outer step, the meander's normal over a long step is the
Ornstein–Uhlenbeck combination of the normals of its 15 s ticks, and the convection has its
own stream per met bracket. Every number is still an independent standard normal or uniform,
so no expected value changes; only the correlation between runs does. Checks: the
combination has variance 1 and gives the same meander velocity at every step (measured before
the runs, `column/check_meander.json`: largest difference 1e-15); the runs at 60 s are compared
with production-stream records of the same configuration (COMBO, seeds 3001, 3801, 3501, 3401),
which must agree within unpaired errors. The member correlation across steps is measured and
reported; the errors use whatever pairing there is.

**Errors.** Within a case the unit is a member of a seed: one jackknife over the 16 S units
of S independent seeds, deleting a unit from every run of its seed at once. With four or more
seeds the scatter between seeds gives a second error and the larger of the two is used. Cases
are never pooled: the cases are the units of any statement over cases.

**Masks and age windows are fixed.** For each receptor-case the along-wind axis, the source
cells (3 × 3 Gaussian patch and single cell, at the receptor, 75 km and 400 km upwind), and the cells holding
90% of the 0–40 m footprint are computed once, from one named record of task COMBO (AV, 60 s:
seed 3001 for `os17` 185 m, 3601 for its 10 m inlet, 3801 for `tacn29`, 3501 for `mhd25d`,
3401 for `tac10d18`), stored in `outputs/agents/OUTERSTEP/masks.json`, and used for every
step, order and seed. The age windows are 0–3, 3–12 and 12–24 h of age.

**What can be resolved.** 2 SE and 3 SE of an *unpaired* relative difference of two runs, one
seed (derived from the member scatter of the mask records, `analysis.py ospower`); with S
seeds divide by √S, and with a member correlation r multiply by √(1 − r):

| quantity (2 SE / 3 SE, %) | os17 185 m | os17 10 m | tacn29 185 m | tacn29 10 m | mhd25d | tac10d18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–40 m total | 0.47 / 0.71 | 0.22 / 0.34 | 0.23 / 0.35 | 0.18 / 0.26 | 0.24 / 0.36 | 0.29 / 0.44 |
| within 50 km, 0–3 h | 2.88 / 4.32 | 0.34 / 0.51 | 0.88 / 1.31 | 0.29 / 0.44 | 0.39 / 0.59 | 0.40 / 0.60 |
| 0–40 m, 0–3 h | 2.22 / 3.34 | 0.34 / 0.51 | 0.74 / 1.10 | 0.28 / 0.42 | 0.42 / 0.63 | 0.38 / 0.58 |
| along-wind moment | 0.13 / 0.19 | 0.24 / 0.36 | 0.17 / 0.25 | 0.16 / 0.23 | 0.18 / 0.27 | 0.34 / 0.51 |
| source, receptor patch | 3.02 / 4.53 | 0.38 / 0.57 | 0.94 / 1.41 | 0.29 / 0.44 | 0.36 / 0.54 | 0.38 / 0.57 |
| source, receptor cell | 3.95 / 5.92 | 0.42 / 0.64 | 2.53 / 3.80 | 0.30 / 0.44 | 0.41 / 0.61 | 0.43 / 0.64 |
| source, 75 km patch | 1.13 / 1.69 | 0.30 / 0.45 | 0.44 / 0.66 | 0.59 / 0.89 | 0.66 / 0.99 | 0.60 / 0.89 |
| source, 75 km cell | 3.53 / 5.30 | 0.75 / 1.12 | 0.91 / 1.37 | 1.21 / 1.82 | 0.82 / 1.23 | not reached by all members |
| source, 400 km patch | 2.28 / 3.42 | not reached | 0.93 / 1.40 | 0.95 / 1.42 | 1.35 / 2.02 | 1.36 / 2.04 |
| source, 400 km cell | 25.6 / 38.4 | not reached | 1.37 / 2.05 | 1.49 / 2.24 | 6.56 / 9.85 | 4.86 / 7.29 |

So at two seeds the surface-inlet cases are decidable even without pairing; 17 January at
185 m is decidable only with pairing (r ≥ 0.9 and four to six seeds give 2 SE of about 0.4%),
and the single cell 400 km upwind on that night is expected to stay unresolved.

## 2. The accuracy criterion (committed before any run)

The owner's tolerance for a systematic numerical error is 1%. For each receptor-case and
quantity, with Q(Δt) the SYM value:

- E60 = Q(60)/Q(15) − 1; ref = Q(30)/Q(15) − 1; cons = Q(60)/[2 Q(15) − Q(30)] − 1, the departure
  from the *first-order* extrapolation to Δt → 0, the pessimistic reading of the 15 s run's
  own remaining error.
- **Reference usable:** |ref| + 2 SE < 1%: 30 and 15 s agree well enough that 15 s stands for
  the converged value to within the tolerance.
- **Adequate:** the reference is usable, |E60| + 2 SE < 1%, and |cons| < 1%.
- **Not adequate:** |E60| − 2 SE > 1% and |E60| > 3 SE.
- **Unresolved:** anything else, that is, the data do not say.
- For the per-cell comparison (systematic rms of Q(60)/Q(15) − 1 over the fixed cells, member
  noise removed): adequate if the rms with 2 bootstrap SD added in variance is below 1%, not
  adequate if with 2 SD subtracted it is above 1%, else unresolved.
- The same rules score AV at 60 s against the same reference (SYM at 15 s).

*Core quantities* (the ones the statement about 60 s rests on): the 0–40 m total, the 0–3 h
footprint within 50 km, the along-wind first moment, the 0–40 m footprint at 0–3, 3–12 and
12–24 h, and the sources at the receptor (patch and cell) and 75 km (patch). *Supplementary:* the
layers above, the 75 km cell, the 400 km sources, the per-cell rms.

- **60 s is adequate** if every core quantity is adequate in every receptor-case and no
  supplementary one is "not adequate".
- **Counts against adequacy:** any quantity "not adequate"; or a departure of the same sign
  beyond 3 SE and above 0.5% in two or more receptor-cases (reported even if each is below 1%).
- If some core quantities are unresolved, the statement is limited to those that are resolved,
  and the unresolved ones are listed with the bound they do give (|E60| + 2 SE).

## 3. What is expected (committed before any run)

**Order.** If SYM is second order, Q(60) − Q(30) is four times Q(30) − Q(15); if first order,
twice. In terms of E60, second order leaves 1/16 of E60 in the 15 s run, first order 1/4.

**The three terms NEARREC identified** (argued from `HannaScheme._step_core`):

| term | AV | what SYM does |
| --- | --- | --- |
| where the column (h above all) is read | half a step's advection too far along the path: first order | reads it half way along the leg at the step's midpoint time: the first-order part cancels *to leading order*; what remains is the curvature of h along the path and h held constant over the step, O(Δt²) |
| order of resolved w and turbulence | first order | half before, half after: the leading commutator cancels; the double commutators remain, O(Δt²) |
| horizontal offset, ½Δt[U(z_n) − U(z_0)] | first order | *exactly* removed for a wind that depends on height only (the trapezoid sum telescopes); to leading order otherwise |

**What symmetric splitting does not treat**, so what could spoil second order (argued):
1. *The first minutes after release.* Residence is counted with the trapezoid rule at the step
   nodes. For a 10 m inlet the chance of being below 40 m falls from 1 within a minute or so,
   convex in time, so the rule over-counts by about Δt²|f′|/12: a few seconds of residence at
   60 s, against 500 to 2,500 s in 0–3 h. Expected: E60 *positive*, 0.1–0.6% near the receptor
   at the surface inlets, larger by day; formally second order but not yet in its asymptotic range
   at 60 s (the fall time is of the order of the step). It is common to both orders.
2. *Convection* acts at the end of the first step of each met hour, so it acts Δt after the
   hour in every order: first order in Δt, but 45 s out of an hour times a convective effect of a few
   per cent, so below 0.05%.
3. *h moving past a particle between steps*, which the interface rule does not see, and
   the ground reflection of a leg's crossing: they depend on the sub-step length or on w near
   the ground, small and not separately predicted.

**Per case** (E60 of SYM; then AV at 60 s against the same reference, from the measured
differences between orders):

| case | SYM 60 s, near receptor 0–3 h | SYM 60 s, 0–40 m total | AV 60 s, near receptor 0–3 h | AV 60 s, other |
| --- | --- | --- | --- | --- |
| `os17` 185 m | within ±0.5% (COMBO's 30/60 − 1 = +1.3 ± 1.4% would allow −1 to −2%; if E60 is below −1% the prediction has failed) | within ±0.1% | −3 to −4% | total −0.4%; receptor cell about −5% |
| `tacn29` 185 m | within ±0.2% | within ±0.1% | −0.9% | receptor patch about −1% |
| both nights, 10 m | +0.1 to +0.3% (item 1) | below +0.1% | the same plus 0.1% | |
| `mhd25d` | +0.1 to +0.5% (item 1) | below 0.2% | about +0.7% plus the SYM value | receptor cell about +1.5% plus the SYM value |
| `tac10d18` | +0.1 to +0.6% (item 1) | below 0.2% | as SYM within 0.1% | |

AV on `os17`: 60→30 about twice 30→15 (first order), tending to the same limit as SYM.
Along-wind moments of SYM within 0.1%. Expected verdict: SYM at 60 s adequate on the core
quantities, AV at 60 s not adequate near the receptor on 17 January.

**What would show the predictions wrong:** SYM's 60→30 change near 185 m on 17 January beyond
3 SE and above 1%; a ratio of successive changes consistent with 2 and not with 4 where resolved; AV
and SYM tending to different limits (AV at 15 s against SYM at 15 s, expected within a quarter of the
60 s difference).

**Idealised column** (CPU, the production step core, sub-steps of 1.875 s, common random
numbers, outer steps 120 to 3.75 s; `runner.py oscolumn`): a deep stable layer (h = 1,500 m
at the release, rising 10 m per km downwind, resolved w −2 cm/s at h, sheared wind) with
releases placed so that neither boundary, only the ground, or only h is in play; the
shallow layer of NEARREC with both; and its 17 January-like column. Expected: SYM of order 2
(1.7–2.3) with neither boundary in play, AV of order 1; with the ground in play SYM still
near 2 for a deep layer (200 m) and lower or irregular at 60–120 s for 0–40 m from a 10 m release (item 1); with h in play
SYM between 1 and 2, because h jumps from step to step past the particles near it.
