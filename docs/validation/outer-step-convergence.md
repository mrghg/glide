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

**In short** (details and labels in sections 4–9).

- SYM at 60 s meets the committed criterion in every receptor-case: all 54 core
  entries (6 receptor-cases × 9 quantities) are within 1% of the 15 s solution with 2 SE added.
  The least tight is 17 January at 185 m, within 50 km at 0–3 h: +0.02 ± 0.29%, a 95% bound of
  0.75% with the factor for six seeds. In the other five the largest bound is 0.33% (measured; §7).
- AV at 60 s, today's default order, is further from the same solution near the receptor in three
  cases: −3.28 ± 0.28% (17 January, 185 m), −1.02 ± 0.06% (29 January, 185 m) and +1.07 ± 0.05%
  (Mace Head by day) within 50 km at 0–3 h; for a source in the receptor's own cell −5.6%, −4.5% and
  +1.4%. It does not meet the criterion. In the other three receptor-cases it does (measured).
  Mace Head is a 10 m inlet by day, so inlet height is not what separates the two groups.
- The observed order of SYM could not be measured on real meteorology: its error is too small. In an
  idealised column with exaggerated forcing it is 2 (1.91 [1.54, 2.31] and 2.12 [1.46, 3.01]) with
  neither boundary in play. With every particle near the boundary-layer top the residence below it
  gives about 2 from 120 to 30 s, with a larger error (−0.6% at 60 s), but its along-wind moment
  gives 1.36 [0.81, 2.06] (measured).
- One idealised result is above 1% and not explained: in a shallow layer with both boundaries in play
  the mean height after 3 h is +1.05 ± 0.07% off at 60 s with SYM and +0.94 ± 0.06% with AV. The
  symmetric order does not reduce that error (measured; §5, §9).
- AV is first order near the receptor: in the six near-receptor rows of §4.4 its departure at 30 s is
  0.49–0.56 of that at 60 s, where second order would give 0.25. In those rows its own limit
  agrees with SYM at 15 s within about 1.5 SE, so the reference does not rest on SYM alone (measured).
- This holds for two sites in one month at 24 h, for cases chosen mostly because the orders differ
  there, and for the outer step only: the sub-step length was the same in every run, and
  "converged" says nothing about the chosen sub-step count.
- An independent review recomputed the tables and ran new seeds on 17 January; they agree (§4.5).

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

## 4. Results on real meteorology (measured)

Seeds run, all at SYM 60, 30, 15 s and AV 60 s: `os17` 8001, 8101, 8201, 8301, 8401, 8501;
`tacn29` 9001, 9101; `mhd25d` 9501, 9601; `tac10d18` 9701, 9801. AV at 30 and 15 s: `os17` 8001 and
8101, and (added after the first results, to place AV's order where the errors are smallest)
`tacn29` 9001 and `mhd25d` 9501. The later holds were queued after the first
`os17` seed had been seen, with the allocation §1 had set (two seeds per case, the rest to `os17`);
no run was dropped and none was added in response to a verdict.

**The common random numbers do what they should.** The member correlation between the 60 s and
15 s runs is 0.81–0.98 for the near-receptor quantities and the 0–40 m total (0.0–0.2 without them,
COMBO). Against production-stream runs of the same configuration, order and outer step (task
COMBO, other seeds), the common-stream runs agree: 72 comparisons (six
quantities; correlated), mean z −0.06, rms 0.69, largest |z| 1.8.

**What E60 contains.** Two things differ between a 60 s and a 15 s run besides the splitting error,
and both belong to the outer step, so both are inside E60:
- *The start.* A particle starts at the step boundary nearest its release time (decision 0036), so
  its start can differ by up to half a minute between the two runs, and with it the
  sub-step numbers it meets. That lowers the member correlation; it does not bias the
  difference (argued).
- *The column.* The meteorology and h are read once per outer step and held through its sub-steps.

### 4.1 SYM at 60 s against SYM at 15 s

E60 ± SE in per cent; A adequate, U unresolved, **N** not adequate, by §2.

| quantity | 17 Jan 185 m | 29 Jan 185 m | Mace Head 25 Jan | 17 Jan 10 m | 29 Jan 10 m | 18 Jan 10 m, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–40 m total | +0.12 ± 0.04 A | +0.00 ± 0.04 A | -0.02 ± 0.02 A | +0.01 ± 0.02 A | +0.03 ± 0.02 A | -0.08 ± 0.02 A |
| within 50 km, 0–3 h | +0.02 ± 0.29 A | +0.03 ± 0.07 A | -0.13 ± 0.05 A | +0.00 ± 0.02 A | -0.00 ± 0.02 A | -0.09 ± 0.04 A |
| 0–40 m, 0–3 h | +0.10 ± 0.21 A | +0.03 ± 0.06 A | -0.06 ± 0.04 A | +0.01 ± 0.02 A | -0.00 ± 0.02 A | -0.07 ± 0.04 A |
| 0–40 m, 3–12 h | +0.10 ± 0.06 A | -0.02 ± 0.03 A | -0.00 ± 0.02 A | -0.00 ± 0.02 A | +0.02 ± 0.02 A | -0.12 ± 0.03 A |
| 0–40 m, 12–24 h | +0.15 ± 0.05 A | +0.01 ± 0.06 A | -0.01 ± 0.04 A | +0.02 ± 0.04 A | +0.05 ± 0.04 A | -0.05 ± 0.05 A |
| along-wind moment | -0.00 ± 0.01 A | +0.00 ± 0.03 A | +0.01 ± 0.02 A | +0.00 ± 0.01 A | +0.02 ± 0.03 A | +0.01 ± 0.03 A |
| source, receptor patch | +0.09 ± 0.24 A | +0.03 ± 0.07 A | -0.14 ± 0.05 A | +0.00 ± 0.02 A | +0.01 ± 0.02 A | -0.11 ± 0.04 A |
| source, receptor cell | +0.02 ± 0.28 A | -0.01 ± 0.16 A | -0.17 ± 0.06 A | +0.01 ± 0.02 A | +0.05 ± 0.03 A | -0.14 ± 0.04 A |
| source, 75 km patch | +0.12 ± 0.08 A | -0.02 ± 0.05 A | +0.04 ± 0.06 A | +0.01 ± 0.02 A | +0.07 ± 0.03 A | -0.08 ± 0.08 A |

The change left between 30 and 15 s (ref ± SE, per cent), which supports 15 s as the reference:

| quantity | 17 Jan 185 m | 29 Jan 185 m | Mace Head 25 Jan | 17 Jan 10 m | 29 Jan 10 m | 18 Jan 10 m, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–40 m total | +0.03 ± 0.06 | -0.00 ± 0.03 | +0.02 ± 0.02 | -0.01 ± 0.02 | -0.00 ± 0.02 | -0.02 ± 0.02 |
| within 50 km, 0–3 h | -0.23 ± 0.17 | +0.02 ± 0.06 | -0.05 ± 0.04 | +0.00 ± 0.02 | -0.00 ± 0.02 | -0.00 ± 0.03 |
| 0–40 m, 0–3 h | -0.16 ± 0.15 | +0.04 ± 0.05 | -0.01 ± 0.03 | +0.00 ± 0.02 | -0.00 ± 0.01 | +0.01 ± 0.03 |
| 0–40 m, 3–12 h | -0.02 ± 0.06 | -0.01 ± 0.02 | +0.02 ± 0.02 | -0.01 ± 0.02 | +0.01 ± 0.02 | -0.04 ± 0.03 |
| 0–40 m, 12–24 h | +0.12 ± 0.08 | -0.00 ± 0.06 | +0.04 ± 0.04 | -0.00 ± 0.04 | -0.00 ± 0.04 | -0.02 ± 0.04 |
| along-wind moment | +0.01 ± 0.01 | -0.00 ± 0.03 | +0.01 ± 0.02 | -0.00 ± 0.01 | -0.01 ± 0.02 | -0.01 ± 0.03 |
| source, receptor patch | -0.19 ± 0.16 | +0.02 ± 0.07 | -0.05 ± 0.04 | +0.00 ± 0.02 | +0.01 ± 0.01 | -0.02 ± 0.03 |
| source, receptor cell | -0.01 ± 0.28 | -0.03 ± 0.15 | -0.06 ± 0.04 | -0.01 ± 0.02 | +0.03 ± 0.02 | -0.05 ± 0.03 |
| source, 75 km patch | +0.05 ± 0.07 | +0.02 ± 0.03 | +0.05 ± 0.05 | -0.02 ± 0.02 | +0.02 ± 0.02 | +0.02 ± 0.09 |

- No SYM entry, core or supplementary, is "not adequate", and none is beyond 3 SE *and* above
  0.5%, so nothing counts against 60 s under §2.
- The control case shows small negative departures: −0.08 ± 0.02% in the 0–40 m total, −0.12 ± 0.03%
  at 3–12 h and −0.14 ± 0.04% in the receptor cell. The first two are 4 to 5 member SE but only
  about 2 SE on the scatter of the two seeds (−0.13 and −0.04%; −0.18 and −0.06%), so they are
  indications, not established. All are far below the tolerance.
- 17 January at 185 m is the least tight. Its six seeds scatter more than the members suggest
  (E60 near the receptor: −0.07, −0.61, +1.22, −0.64, +0.39, −0.16%), so the seed-based error,
  the larger of the two, is the one quoted. AV's departure there is −2.4 to −4.1% in every seed.

### 4.2 AV at 60 s against the same reference

| quantity | 17 Jan 185 m | 29 Jan 185 m | Mace Head 25 Jan | 17 Jan 10 m | 29 Jan 10 m | 18 Jan 10 m, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–40 m total | -0.35 ± 0.06 A | -0.24 ± 0.03 A | +0.10 ± 0.02 A | +0.03 ± 0.03 A | -0.03 ± 0.02 A | +0.04 ± 0.02 A |
| within 50 km, 0–3 h | -3.28 ± 0.28 **N** | -1.02 ± 0.06 U | +1.07 ± 0.05 U | +0.01 ± 0.02 A | +0.10 ± 0.02 A | -0.02 ± 0.04 A |
| 0–40 m, 0–3 h | -2.06 ± 0.20 **N** | -0.78 ± 0.05 A | +0.60 ± 0.03 A | +0.01 ± 0.02 A | +0.08 ± 0.02 A | -0.06 ± 0.04 A |
| 0–40 m, 3–12 h | -0.43 ± 0.05 A | -0.23 ± 0.02 A | -0.05 ± 0.03 A | +0.00 ± 0.02 A | -0.06 ± 0.02 A | +0.04 ± 0.03 A |
| 0–40 m, 12–24 h | -0.17 ± 0.08 A | -0.16 ± 0.05 A | -0.08 ± 0.03 A | +0.09 ± 0.06 A | -0.07 ± 0.04 A | +0.12 ± 0.05 A |
| along-wind moment | +0.11 ± 0.01 A | +0.17 ± 0.02 A | -0.21 ± 0.01 A | -0.01 ± 0.02 A | -0.04 ± 0.02 A | +0.03 ± 0.03 A |
| source, receptor patch | -3.81 ± 0.25 **N** | -1.44 ± 0.06 **N** | +1.21 ± 0.05 **N** | +0.04 ± 0.02 A | +0.12 ± 0.02 A | -0.03 ± 0.04 A |
| source, receptor cell | -5.64 ± 0.28 **N** | -4.51 ± 0.16 **N** | +1.37 ± 0.06 **N** | +0.08 ± 0.02 A | +0.23 ± 0.03 A | -0.03 ± 0.04 A |
| source, 75 km patch | -0.81 ± 0.08 A | -0.26 ± 0.05 A | +0.21 ± 0.05 A | +0.09 ± 0.02 A | +0.07 ± 0.03 A | +0.17 ± 0.09 A |

- **17 January, 185 m:** −3.28 ± 0.28% within 50 km at 0–3 h, −5.64 ± 0.28% in the receptor cell:
  not adequate. SYM at the same step is at +0.02 ± 0.29% and +0.02 ± 0.28%.
- **29 January, 185 m:** −1.02 ± 0.06% (unresolved against 1%, but 16 SE from zero), receptor
  patch −1.44 ± 0.06% and receptor cell −4.51 ± 0.16% (not adequate). SYM: +0.03 ± 0.07% and
  −0.01 ± 0.16% in the first and last.
- **Mace Head, 25 January:** +1.07 ± 0.05% (unresolved against 1%, 21 SE from zero), receptor
  patch +1.21 ± 0.05%, receptor cell +1.37 ± 0.06% (not adequate). SYM: −0.13 ± 0.05% and
  −0.17 ± 0.06% in the first and last.
- **The three Tacolneston 10 m cases:** adequate, within 0.4% with 2 SE added, like SYM.
- The same-sign rule of §2 also counts against AV: the 0–3 h footprint and the receptor sources
  are low beyond 3 SE and by more than 0.5% on both 185 m nights.
- Whole-domain totals and ages beyond 3 h are within 0.6% (2 SE added) in every case for AV too: its
  first-order error is mainly in the footprint near the receptor.

### 4.3 Supplementary quantities

SYM at 60 s:

| quantity | 17 Jan 185 m | 29 Jan 185 m | Mace Head 25 Jan | 17 Jan 10 m | 29 Jan 10 m | 18 Jan 10 m, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40–1000 m | -0.02 ± 0.01 A | +0.00 ± 0.00 A | +0.01 ± 0.01 A | -0.00 ± 0.01 A | -0.00 ± 0.00 A | -0.04 ± 0.01 A |
| 1–5 km | +0.03 ± 0.07 A | not reached | -0.09 ± 0.08 A | +0.03 ± 0.06 A | not reached | +0.17 ± 0.05 A |
| source, 75 km cell | +0.09 ± 0.54 U | -0.01 ± 0.12 A | +0.15 ± 0.08 A | +0.01 ± 0.04 A | +0.19 ± 0.09 A | not reached |
| source, 400 km patch | +0.20 ± 0.58 U | -0.07 ± 0.09 A | -0.07 ± 0.09 A | not reached | +0.08 ± 0.08 A | -0.07 ± 0.19 A |
| source, 400 km cell | +2.84 ± 3.12 U | +0.14 ± 0.28 A | -1.06 ± 1.09 U | not reached | +0.19 ± 0.21 A | +0.01 ± 0.76 U |
| per-cell rms, systematic | 0.09, below 0.22 A | 0.00, below 0.52 A | 0.21, below 0.59 A | 0.00, below 0.05 A | 0.39, below 0.70 A | 0.26, below 0.54 A |

AV at 60 s:

| quantity | 17 Jan 185 m | 29 Jan 185 m | Mace Head 25 Jan | 17 Jan 10 m | 29 Jan 10 m | 18 Jan 10 m, control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40–1000 m | +0.01 ± 0.01 A | +0.03 ± 0.00 A | +0.00 ± 0.01 A | +0.00 ± 0.01 A | +0.01 ± 0.00 A | -0.05 ± 0.01 A |
| 1–5 km | +0.26 ± 0.08 A | not reached | -0.12 ± 0.09 A | -0.10 ± 0.06 A | not reached | +0.20 ± 0.06 A |
| source, 75 km cell | -4.35 ± 0.43 **N** | +0.27 ± 0.10 A | +0.03 ± 0.08 A | +0.43 ± 0.04 A | +0.50 ± 0.10 A | not reached |
| source, 400 km patch | +0.17 ± 0.48 U | -0.05 ± 0.06 A | -0.40 ± 0.11 A | not reached | -0.07 ± 0.08 A | +0.16 ± 0.19 A |
| source, 400 km cell | +0.86 ± 2.20 U | +0.32 ± 0.30 A | -3.08 ± 0.93 **N** | not reached | -0.19 ± 0.23 A | +1.41 ± 0.79 U |
| per-cell rms, systematic | 0.38, below 0.50 A | 0.83, below 1.09 U | 0.31, below 0.60 A | 0.43, below 0.50 A | 0.27, below 0.58 A | 0.30, below 0.54 A |

"Not reached": the source cell is not reached by every member, so no ratio is formed. Single
cells far upwind stay unresolved for both orders, as §1 expected; they say
nothing either way. AV at Mace Head for a cell 400 km upwind (−3.08 ± 0.93%) is "not adequate" by the
rule but is one entry of many at 3.3 SE; no conclusion is drawn from it. The per-cell row gives the
systematic rms and its upper bound at 2 bootstrap SD. Age-split source entries and values
per seed: `tables_outerstep.txt`, `tables_report.md`.

### 4.4 Observed order

**SYM: not resolved** for any quantity in any case. Its changes from 60 to 30 s and from 30 to 15 s are
both too small against their errors. These runs show that the error is small; they do not show that
it falls as Δt². The idealised column (§5) is where the order can be read.

**AV: first order near the receptor**, and it tends to the same solution. AV at 60, 30 and 15 s against SYM at 15 s,
AV's own first-order limit 2 Q(15) − Q(30) against the same, and the order from AV's three steps (per cent;
same seeds in a row, so the 60 s values differ from §4.2, which uses all seeds):

| case, quantity | AV 60 s | AV 30 s | AV 15 s | AV limit | order [95%] |
| --- | ---: | ---: | ---: | ---: | --- |
| 17 Jan 185 m (2 seeds), within 50 km, 0–3 h | -3.39 ± 0.29 | -1.90 ± 0.30 | -0.93 ± 0.19 | +0.05 ± 0.38 | 0.6 [-0.5, 2.1] |
| 17 Jan 185 m (2 seeds), source, receptor cell | -6.15 ± 0.53 | -3.37 ± 0.43 | -1.59 ± 0.31 | +0.20 ± 0.53 | 0.6 [-0.3, 1.6] |
| 29 Jan 185 m (1 seed), within 50 km, 0–3 h | -0.96 ± 0.07 | -0.49 ± 0.10 | -0.26 ± 0.03 | -0.04 ± 0.11 | 1.1 [-0.3, 4.2] |
| 29 Jan 185 m (1 seed), source, receptor cell | -4.35 ± 0.21 | -2.14 ± 0.17 | -1.14 ± 0.05 | -0.15 ± 0.19 | 1.2 [0.6, 1.9] |
| Mace Head (1 seed), within 50 km, 0–3 h | +1.07 ± 0.07 | +0.55 ± 0.06 | +0.33 ± 0.03 | +0.10 ± 0.06 | 1.2 [0.4, 2.3] |
| Mace Head (1 seed), source, receptor cell | +1.34 ± 0.10 | +0.71 ± 0.07 | +0.38 ± 0.02 | +0.05 ± 0.05 | 0.9 [0.3, 1.6] |

- The fitted intervals alone do not settle it: three of the six include 2. The departures
  from the reference do: at 30 s AV's is 0.56 ± 0.07, 0.55 ± 0.07, 0.50 ± 0.09, 0.49 ± 0.03,
  0.52 ± 0.04 and 0.53 ± 0.04 of its 60 s one, in the order of the rows. First order gives 0.5,
  second order 0.25.
- In these six rows AV's limit agrees with SYM at 15 s within about 1.5 SE, to about 0.1–0.2% in the
  last four. Two schemes with different errors tend to the same values, which is evidence for the
  reference that does not rest on SYM alone.
- Over all 27 core entries of the three cases two limits are further out: the 75 km patch on
  17 January, +0.41 ± 0.19% (2.2 SE), and the 0–40 m total at Mace Head, +0.08 ± 0.03% (2.7 SE).
  That many is not remarkable among 27.
- AV at 15 s is still further from the reference in these rows (0.3–1.6%) than SYM at 60 s
  is (§4.1, at most 0.2%).

### 4.5 Independent review (measured by the reviewer, 22 December)

The review recomputed the tables of §4.1 and §4.2 from the maps with separate code (no
mismatch) and ran new seeds of `os17` with the same hooks. These results are the reviewer's. They are
not part of the committed design and do not enter the tables or verdicts of this page.

| 17 January, 185 m, within 50 km | SYM 60 s | AV 60 s |
| --- | ---: | ---: |
| this study, six seeds, 24 h | +0.02 ± 0.29 | −3.28 ± 0.28 |
| review, seed 8651, 24 h | +0.43 ± 0.48 | −3.43 ± 0.40 |
| review, 12 seeds (13001 to 14101), 3 h runs | +0.19 ± 0.13 | −3.21 ± 0.18 |

- In the receptor cell seed 8651 gives −0.22 ± 0.62% (SYM) and −6.10 ± 0.52% (AV). All 54 of its
  comparisons with the six-seed values are within 2 SE. The 3 h runs count travel up to 3 h
  in one bin, which is not exactly the 0–3 h window.
- The random numbers: the generators are in the same state at every whole minute at every step
  length, and nothing draws outside them. Twelve hooked against 20 production-stream seeds (SYM, 60 s,
  3 h) differ by −0.16 ± 0.45% at 185 m and +0.005 ± 0.044% at 10 m near the receptor, a sharper check
  than the one above.
- Holding the meteorology for 60 s inside a 15 s column run changes the occupancy of some layers
  by 0.3–0.6% (2 to 3.4 SE).

Report, scripts and records: `outputs/agents/OUTERSTEP/review/` (`REVIEW.md`, `newruns.txt`, `metread.txt`,
`real/`).

## 5. The idealised column (measured, CPU)

The production step core with prescribed fields, 16 × 5,000 particles (`interior_strong` 16 × 10,000,
`interface` repeated at 16 × 30,000), sub-steps of 1.875 s, common random numbers, one seed each.
Departures in per cent from SYM at 3.75 s; the order comes from three successive halvings of the step
with a 95% Fieller interval (n.r.: the changes are not separated from noise).

| case, quantity | SYM 120 s | SYM 60 s | SYM 30 s | SYM order | AV 60 s | AV order |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| neither boundary, real-night forcing: residence below 650 m | −0.013 ± 0.014 | +0.003 ± 0.008 | +0.001 ± 0.003 | n.r. | −0.097 ± 0.008 | 1.03 [0.29, 1.69] |
| the same: along-wind moment | +0.020 ± 0.009 | +0.008 ± 0.004 | +0.003 ± 0.002 | n.r. | +0.274 ± 0.004 | 0.97 [0.88, 1.05] |
| neither boundary, exaggerated forcing: residence below 1,200 m | +0.036 ± 0.015 | +0.005 ± 0.006 | −0.002 ± 0.003 | n.r. | +0.119 ± 0.008 | 1.12 [0.53, 1.69] |
| the same: along-wind moment | +0.104 ± 0.005 | +0.027 ± 0.002 | +0.006 ± 0.001 | 1.91 [1.54, 2.31], then 2.12 [1.46, 3.01] | +0.287 ± 0.003 | 1.11 [1.04, 1.18] |
| ground, release at 10 m: residence 0–40 m | −0.046 ± 0.026 | −0.005 ± 0.014 | −0.001 ± 0.008 | n.r. | +0.046 ± 0.014 | n.r. |
| ground: along-wind moment 0–200 m | −0.003 ± 0.004 | −0.003 ± 0.002 | +0.001 ± 0.002 | n.r. | −0.073 ± 0.002 | 1.04 [0.71, 1.38] |
| boundary-layer top, release 50 m below h: residence below 1,350 m | −2.29 ± 0.12 | −0.58 ± 0.14 | −0.16 ± 0.10 | 2.05 [1.34, 3.18], then n.r. | +3.47 ± 0.12 | 1.09 [0.56, 1.74] |
| both boundaries, h 32 m above the release: residence 0–40 m | −0.18 ± 0.11 | −0.16 ± 0.10 | −0.01 ± 0.07 | n.r. | −0.97 ± 0.14 | 0.94 [−0.57, 3.06] |
| the same: mean height after 3 h | **+3.89 ± 0.09** | **+1.05 ± 0.07** | +0.18 ± 0.08 | 1.70 [1.32, 2.15], then n.r. | **+0.94 ± 0.06** | 2.02 [1.44, 2.81] |
| 17 January-like: residence 0–40 m | +2.7 ± 4.7 | +0.1 ± 3.8 | +1.7 ± 4.8 | n.r. | +2.7 ± 6.4 | n.r. |

SYM's first interval is from 120/60/30 s, its second from 60/30/15 s; AV's is from 60/30/15 s.

- With neither boundary in play SYM is second order and AV first order. Under forcing like a real
  night's, SYM's error at 120 s is already below 0.05%, so its order cannot be read; the
  exaggerated case was added for that reason after seeing the first (post hoc).
- The ground alone does not spoil it: no SYM error above 0.05% is seen even at 120 s for 0–40 m
  from a 10 m release.
- **The largest SYM error is one the symmetric order does not reduce.** In the shallow layer with both boundaries in
  play, the mean height after 3 h is too large by 1.05 ± 0.07% at 60 s (157.9 m against 156.3 m), and by
  about as much with AV (0.94 ± 0.06%); the spread of heights is too large as well (standard deviation
  55 m against 53 m, both orders). It falls to +0.18 ± 0.08% at 30 s and is inside the noise at 15 s, so
  15 s is still a usable reference there.
  - *What it is an error of is not known.* The records hold only the mean and variance of height at the end.
    They show that the two orders share it and that no such error appears with neither
    boundary, only the ground or only h in play (at most 0.03% at 60 s for SYM). It is unexplained,
    and listed as open in §9.
  - The 0–40 m residence of the same runs is not affected at that size (−0.16 ± 0.10%).
- The boundary-layer top gives the largest SYM error in a residence. With every particle released just below an h
  that rises 10 m per km, SYM is 0.6% off at 60 s and AV 3.5%. SYM falls about as Δt² from 120 to
  30 s; below that the changes are inside the noise, so the order between 30 and 15 s is not known.
  Not every quantity is second order there: the along-wind moment gives 1.36 [0.81, 2.06].
- The 17 January-like column is too noisy to say anything: few particles reach 40 m in 3 h.
- These cases order the mechanisms; their sizes are those of the prescribed fields, not of a
  real night.

## 6. Cost (measured)

SYM alone on the GPU, eager, 17 January at 185 m, 3 h back (240 minutes of model time with the release hour),
16 × 20,000 particles, phase timers with CUDA synchronisation, three interleaved runs per step
(hold COST; the tables are in `gpu/logs/COST_L1.log`):

| outer step / sub-steps | step phase, s (mean ± SE of 3) | per outer step, ms | relative to 60 s | whole run, s |
| --- | ---: | ---: | ---: | ---: |
| 60 s / 32 | 51.5 ± 1.4 | 215 | 1 | 60 |
| 30 s / 16 | 56.1 ± 0.7 | 117 | 1.09 ± 0.03 | 66 |
| 15 s / 8 | 62.8 ± 1.0 | 65 | 1.22 ± 0.04 | 75 |

The criterion is met at 60 s, so 30 s is not needed for these cases. If it were used, it
would cost about 9 ± 3% more in the step phase, and 10% more in the whole of this short run,
*at the same sub-step length* (30 s with 16 sub-steps). The work is almost all in the sub-steps
(derived from the table: about 6 ms per sub-step and 16 ms per outer step), so 30 s with 32 sub-steps
would cost about twice as much (derived, not run). The compiled path was not timed.

## 7. Verdict against the committed criterion

| receptor-case | SYM at 60 s | largest core bound, SYM | AV at 60 s | largest core bound, AV |
| --- | --- | ---: | --- | ---: |
| 17 January, 185 m | adequate (9 of 9) | 0.75% | **not adequate** (4 of 9) | 6.37% |
| 29 January, 185 m | adequate (9 of 9) | 0.33% | **not adequate** (2 of 9; 1 unresolved) | 4.84% |
| Mace Head, 25 January | adequate (9 of 9) | 0.29% | **not adequate** (2 of 9; 1 unresolved) | 1.49% |
| 17 January, 10 m | adequate (9 of 9) | 0.13% | adequate (9 of 9) | 0.24% |
| 29 January, 10 m | adequate (9 of 9) | 0.13% | adequate (9 of 9) | 0.28% |
| 18 January, 10 m (control) | adequate (9 of 9) | 0.26% | adequate (9 of 9) | 0.36% |

The verdicts use the committed factor of 2. The bound is stricter: the largest |E60| + t SE over the
core quantities, with the two-sided 95% factor t = 2.57 for the six seeds of 17 January (5 degrees of freedom) and 2.04 for
the 32 members of the two-seed cases. (With the factor 2 it was 0.59% for SYM on 17 January; corrected after
the review.)
- With the stricter factors no SYM verdict changes. One core AV entry does: the 75 km patch on 17 January
  (−0.81 ± 0.08%, bound 1.01%) goes from adequate to unresolved; its 3–12 h part (supplementary) does too.
- In the two-seed cases the bound rests on the member error. The scatter of two seeds is no useful
  bound (the factor would be 12.7). The largest single-seed core departure of SYM there is 0.23%, and
  the review finds the member errors of the paired differences right overall (χ²/dof 1.01).

By §2, **SYM at 60 s is adequate
for these cases**: every core quantity is adequate, no supplementary one is "not adequate", and
the same-sign rule finds nothing. Seven supplementary entries are unresolved, all single or
distant source cells. AV at 60 s is not adequate near the receptor in three of the six.

## 8. Predictions that held and that failed

| prediction (§3) | outcome |
| --- | --- |
| `os17` 185 m, SYM near the receptor within ±0.5% | consistent: +0.02 ± 0.29% |
| the same, AV −3 to −4%, total −0.4%, receptor cell about −5% | held: −3.28 ± 0.28%, −0.35 ± 0.06%, −5.64 ± 0.28% |
| `tacn29` 185 m, SYM within ±0.2%, AV −0.9% | held: +0.03 ± 0.07%, −1.02 ± 0.06%. The receptor *cell* at −4.5% was not foreseen |
| surface inlets, SYM **+0.1 to +0.6%** near the receptor, from the trapezoid count just after release | **failed**: +0.00 ± 0.02% and −0.00 ± 0.02% on the two nights, and slightly *negative* by day (−0.13 ± 0.05% at Mace Head, −0.09 ± 0.04% on 18 January). The idealised ground case shows no over-count either (−0.005 ± 0.014% at 60 s) |
| `mhd25d`, AV near the receptor about +0.7% plus SYM's value, receptor cell about +1.5% | roughly: +1.07 ± 0.05% (0.5 points above what was expected, with SYM at −0.13%) and +1.37 ± 0.06% |
| `tac10d18`, AV as SYM within 0.1% | held near the receptor (−0.02 against −0.09%) |
| moments of SYM within 0.1% | held |
| column: SYM order 1.7–2.3 with neither boundary, AV 1 | held, where the order could be read (the exaggerated case, added later) |
| column: order lower or irregular for 0–40 m from 10 m | not shown: the error is below 0.05% |
| column: SYM between 1 and 2 with h in play | not decided: 2.05 [1.34, 3.18] for the residence, 1.36 [0.81, 2.06] for the moment |

Why the trapezoid estimate failed was not studied.

## 9. What this covers, and what it does not

- Two sites, four release times, January 2024, 24 h back, 40 levels, 0.25° ERA5 over Europe, the
  proposed option set. Not run: other months (summer convection in particular), other sites and
  inlets, longer horizons, 240 levels, TF, `bl_top_transition: none`.
- The four cases were chosen: three because the orders differ there, one as a control. They are not a
  sample, so no rate over nights or sites follows. AV fails on two nights at 185 m and also by
  day at a 10 m inlet (the receptor sources at Mace Head), so inlet height is not the dividing line. The eleven January nights of
  [near-receptor-step-order.md](near-receptor-step-order.md) were compared between orders at
  60 s only.
- The sub-step *length* is 1.875 s in every run, so its own error is common to all of them and is
  not measured here. "Converged" means converged in the outer step only; it says nothing about
  whether the chosen sub-step count is enough.
- Common to every step length, and so invisible to this test: the hourly meteorology and its
  linear interpolation in time.
- The reference is SYM at 15 s, not zero step. What supports it is the 30–15 s change (§4.1),
  the first-order extrapolation *cons* in the criterion, and AV tending to the same limit (§4.4).
  *cons* enters the criterion by its value only, without its error, as committed.
- Common random numbers were used. They leave every expected value unchanged (derived) and the
  check against the production stream passes, but that check resolves only near the receptor, at 2 SE,
  about 0.3% (surface inlets), 0.7% (29 January, 185 m) and 1.7% (17 January, 185 m).
- The runs are eager, through hooks inside the runner; the compiled path was not run.
- **Open:** the +1% error in mean height at 60 s in the shallow idealised layer, which both orders
  share (§5). Its cause is not known, and whether anything like it occurs on real meteorology was not
  measured: mean height is not among the recorded quantities. What was measured there, the
  0–40 m, 40–1000 m and 1–5 km footprints, shows no SYM departure above 0.2%.

## 10. Regenerate

From the root of a checkout of this branch with the January 2024 EUROPE store linked, `O` a records directory:

```bash
export PYTHONPATH=$PWD/src
C=scripts/validation/combo
python $C/analysis.py osmasks $O/masks.json                      # needs COMBO's records
python $C/analysis.py ospower $O/masks.json
# one run (GPU, inside a hold); cases and seeds as in section 4
python $C/runner.py outerstep $O/real --case os17 --split symmetric --dt 60 --seed 8001
python $C/runner.py outerstep $O/real --case os17 --split advect_first --dt 15 --seed 8001
python $C/analysis.py outerstep $O/real --masks $O/masks.json --json $O/tables_outerstep.json
python $C/analysis.py osreport $O/tables_outerstep.json          # the tables of section 4
python $C/analysis.py osstreams $O/real --masks $O/masks.json    # stream check
# idealised column (CPU)
python $C/runner.py oscolumn $O/column --check
python $C/runner.py oscolumn $O/column --threads 6 \
  --cases interior ground interface both jan17like
python $C/runner.py oscolumn $O/column --cases interior_strong --n-per 10000 --threads 6
python $C/runner.py oscolumn $O/column --cases interface --n-per 30000 --seed 9902 --threads 6
python $C/analysis.py oscolumn $O/column --json $O/tables_oscolumn.json
# cost (GPU, alone): repeat at 30 and 15 s
GLIDE_PHASE_TIMERS=1 GLIDE_PHASE_TIMERS_SYNC=1 python $C/runner.py outerstep $O/cost \
  --case tacn17 --split symmetric --dt 60 --seed 8901 --hours 3 --stream production \
  --tag-suffix _t1
```
