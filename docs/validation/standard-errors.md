# Are the member-based standard errors sound? (task SECHECK)

This week's real-meteorology studies (PRs #98, #102, #103, #105, #107) quote standard errors
from the spread of 16 members run in one GPU batch, paired between the two settings compared.
This page asks whether those errors predict the scatter between independent seeds, and what
they cannot see. It changes no code under `src/`. Development data only: the January 2024
EUROPE ERA5 store. Records: `outputs/agents/SECHECK/` in the main checkout. Revised after an
independent review (`outputs/agents/SECHECK/review/REVIEW.md`); the changes are listed in the
progress file.

**In short.**
- Within one case the member-based SE is the right estimator given the code (derived): the 16
  members are independent and identically distributed, with nothing random shared per batch.
  Measured: for run means it predicts the seed scatter (inflation λ̂ 0.98, 95% 0.79–1.15). For
  the 32-vs-128 ratio the pre-stated test (19 and 29 Jan, three new seeds each) gives λ̂ 1.16
  (95% 0.81–1.67, P 0.24): no inflation is shown, and more than about 1.7 is excluded.
- Tacolneston 185 m: the excess there (all seeds λ̂ 1.71, 1.01–3.68, P 0.023) comes from the
  seed-42 entries. The seed-42 128-sub-step record reproduces bit for bit at its own source
  tree, so it is not a code difference. The new seeds alone show no inflation (λ̂ 1.26,
  0.70–3.54), and seed 42 sits +0.33% ± 0.13% (z 2.6) above the new-seed mean on both nights:
  by the reading stated before these runs, seed 42 drew high (one draw shared by the two
  nights, about a 1-in-35 event), not an inflated member SE. Not settled: the new-seed test has
  4 dof.
- Between cases the studies' pooled errors are too small (measured): every night was run at
  seed 42, and the same device random numbers drive member k on every night (member
  correlation 0.3–0.6). Pooled SEs grow by 1.5–2.2 when the members are kept as the unit. The
  pooled "185 m residual" with the half kick falls to 2.2σ (range 1.4–3.0 allowing for the SE's
  own uncertainty), the TAC 10 m "64-run offset" to 1.8σ, and HALFKICK's H0 test to 1.8σ,
  which meets that study's own "noise" criterion.
- The 64-run offset is not a property of the count: independent seeds (task HKLOOSE's and this
  task's) do not show it. This task's own test alone is inconclusive.
- Recommendation: a seed of its own for every case (or the joint jackknife over the member
  index when cases share a seed), replicate seeds at least 48 apart, and a second seed before
  relying on any single entry near 2–4 SE.

## 1. What a member is (derived from the code)

A run of `scripts/validation/substep/run_nights.py` (or `convergence/run_realmet.py`) is one
`kind: samples` batch of 48 releases: 16 at each of three receptors, each of 20,000 particles,
release `i` listed in site order (TAC 185 m: 0–15, TAC 10 m: 16–31, MHD 10 m: 32–47).

- **Release times.** Release `i` draws its particles' times within the hour from a CPU
  generator seeded with `seed + i` (`src/lpdm/config.py` near line 962,
  `src/lpdm/release_generator.py` near line 391; the `legacy` value of
  `simulation.rng_streams`, which every record here used).
- **Everything else random** (the random start velocities, every sub-step's Langevin normal,
  the boundary-layer-top transmission coin, the convective redistribution uniforms) is drawn
  per particle, as elements of tensors drawn from torch's default CUDA generator, which is
  seeded once per run with `seed` (`_seed_global_generators`, `src/lpdm/main.py` near line
  1829), whatever `simulation.rng_streams` says. Each particle gets its own elements; nothing
  random is drawn once per batch and applied to many particles.
- The meteorology, its interpolation and the release geometry are deterministic.

So, given the code, the 16 members of one receptor in one run are independent and identically
distributed, and the member-based SE of a run mean, or of a member-paired ratio of two runs
(`grading.paired_ratio`: the SE of the mean of `a − R·b`, over `mean b`), is a consistent
estimate of the seed-to-seed sd of that quantity, with 15 degrees of freedom. "Paired" between
settings means member k of both runs has the same release times and the same seed for the
default generator. Between sub-step counts the generator is consumed at different rates, so
the draws line up only at the start; between settings with the same count (vertical grids,
convection options) they line up draw for draw until a data-dependent draw (a convective
redistribution that fires in one run and not the other) shifts the stream.

**What the member-based error cannot see** is anything common to the members of a run. The
code has no such random component. It also cannot see what is common to *cases*: runs with the
same seed and layout on different nights consume the same device random numbers, particle by
particle, so member k of one night is correlated with member k of another (section 3). The
studies' seed-42 records on all nights are such runs.

A member SE is itself uncertain by about 18% (15 dof), so single "3σ" entries picked from many
are weak evidence.

## 2. Seed replicates: does the member SE predict the scatter between seeds?

**Design (stated before the runs, `dev/agent/progress/SECHECK.md`).** For each case (night x
receptor) and seed s, the ratio e_s = mean F(32)/mean F(128) − 1 of the 0–40 m footprint with
its member-paired SE σ_s. If the true seed-to-seed sd is λ·σ, then
`Q = Σ_s (e_s − ê)²/σ_s²` (ê the inverse-variance mean) is λ²·χ²(R − 1) for R seeds; summed
over cases, λ̂² = ΣQ/Σ(R − 1). Intervals from the χ² quantiles and from a Monte Carlo null that
also draws each σ̂² with 15 dof (and, in a third version, makes the seed-42 entries of
different nights correlated as measured in section 3). The seed-42 arm is the existing records
(not rerun); the new seeds were run on main 4f1cfc9 with the A5a item-4 runner unchanged except
for `--seed`, after checking that main reproduces the seed-42 32-sub-step record of 19 Jan bit
for bit (`outputs/agents/SECHECK/check/`, measured).

**What ran (measured; `outputs/agents/SECHECK/records/`, holds in `gpu_holds.log`).** Production,
TAC 185 m, TAC 10 m and MHD 10 m together, 16 x 20,000 each, 12 h back, 40 levels, Δt 60 s:
19 Jan and 29 Jan 2024 at three new seeds each (32 and 128 sub-steps; 29 Jan also 64 at two;
the third seeds ran on 20 Dec, after the review). Also A5's
case (17 Jan) at 40 and 240 levels, 12 h, two new seeds (section 2b). The plan named 4 Jan and
17 Jan production as well; the GPU lock went to other agents from 21:23 to 23:40 and those
nights were withdrawn unrun. A5's own 17 Jan batch (seeds 42 and 1042, from task A5 and its
review) was added to the test afterwards; it is reported separately below.

| selection (32 vs 128, 0–40 m) | cases | dof | λ̂ | 95% CI (MC) | P(no inflation) |
|---|---|---|---|---|---|
| **production, pre-stated nights (19 and 29 Jan): primary** | 6 | 18 | **1.16** | **0.81–1.67** | 0.24 |
| production, with A5's 17 Jan batch (added after the plan) | 9 | 21 | 1.10 | 0.79–1.53 | 0.34 |
| production, TAC 185 m, pre-stated nights | 2 | 6 | 1.71 | 1.01–3.68 | 0.023 |
| production, TAC 185 m, with A5's TACn | 3 | 7 | 1.63 | 1.00–3.21 | 0.026 |
| production, TAC 10 m | 2 | 6 | 0.71 | 0.42–1.52 | 0.83 |
| production, MHD 10 m (with A5's MHD and TAC 13 UTC) | 4 | 8 | 0.70 | 0.44–1.31 | 0.88 |
| production, seed 42 left out (new seeds only) | 6 | 12 | 0.95 | 0.64–1.53 | 0.61 |
| new seeds only, TAC 185 m | 2 | 4 | 1.26 | 0.70–3.54 | 0.21 |
| stable cases (TAC both inlets; with half kick 19 Jan) | 7 | 15 | 1.45 | 0.99–2.19 | 0.028 |
| other cases (MHD on convective mornings, 13 UTC cases) | 5 | 9 | 0.69 | 0.44–1.22 | 0.91 |
| run means at one count, all (each seed's mean at 8–128 sub-steps) | 36 | 66 | 0.98 | 0.79–1.15 | 0.72 |
| run means at one count, new seeds only | 15 | 27 | 0.79 | 0.59–1.05 | 0.95 |
| run means at one count, TAC 185 m | 12 | 22 | 1.20 | 0.87–1.64 | 0.16 |
| vertical grid 40 vs 240 (section 2b) | 3 | 3 | 0.63 | 0.34–2.25 | 0.77 |

(Full table, per-case z and the χ² and correlated-null intervals: `outputs/agents/SECHECK/
analysis.md` §2. "P(no inflation)" is the Monte Carlo probability of a ΣQ this large at λ = 1.
The "stable" row includes the half-kick 19 Jan pair, 42 against 43, which is the entry that
prompted this task. Production and half kick at seed 42 on the same night are nearly
duplicates: member footprints correlate at r 0.84–0.98 at Tacolneston and 0.55–0.99 at Mace
Head, measured. Before the third seeds the run-means interval was 1.07 (0.85–1.28), and the
review's Monte Carlo with members of one seed correlated across counts at the measured 0.25
gave the same interval.)

Per case, TAC 185 m, 32 vs 128 (measured): 19 Jan +2.49% ± 0.12% (seed 42), +2.50% ± 0.17%,
+2.04% ± 0.16%, +2.24% ± 0.12%; 29 Jan +2.37% ± 0.11% (seed 42), +1.81% ± 0.14%, +1.98% ±
0.22%, +2.12% ± 0.15%; A5's 17 Jan +3.41% ± 0.35% (42), +2.94% ± 0.31% (1042). The seed-42
entry is the highest or equal highest in all three.

**Reading.**
- *Plain run means:* the member SE of a run mean predicts the seed scatter (λ̂ 0.98, 95%
  0.79–1.15 over 66 dof; new seeds alone 0.79). This is the tighter bound the HALFKICK
  reviewer's 1.5 asked for, for means.
- *The 32-vs-128 ratio, pre-stated primary test:* λ̂ 1.16, 95% 0.81–1.67 (18 dof, P 0.24).
  λ = 1 is not rejected and an inflation above about 1.7 is excluded. Adding A5's batch, which
  the plan did not name, gives 1.10 (0.79–1.53); section 4 uses the pre-stated 1.67 as the
  upper bound. (Before the third seeds, with 12 dof, the primary row was 1.37, 0.92–2.21.)
- *By site:* at TAC 10 m and Mace Head λ̂ is below 1 (upper bounds 1.5 and 1.3). At TAC 185 m
  it is 1.71 on the pre-stated nights (1.01–3.68, P 0.023; the split by inlet was pre-stated,
  as one of about four secondary splits). The excess comes from the seed-42 entries.
- *Is it a code difference? No (measured).* The 19 Jan seed-42 128-sub-step record, rerun at
  its own source tree (e145f29e, exported; `src/` differs from main in 11 files), is bit for bit
  identical to A5A-SUB's record in every observable (`/scratch/u6za/chxmr.u6za/SECHECK/rerun_f/`).
- *Does the shared seed explain it? Per the pre-stated reading, yes (measured, `analysis.md`
  §8).* With seed 42 left out, the three new seeds of each night agree within their member SEs
  (λ̂ 1.26, 0.70–3.54, P 0.21, 4 dof). Seed 42 sits +0.33% ± 0.13% above the new-seed mean of
  its night, averaged over the two nights with the two seed-42 errors correlated at their
  measured r 0.85 (z 2.6). The pre-stated rule for "seed 42 was a high draw" (new-seed CI
  contains 1, d42 > 0 beyond 2 SE) is met; that for "member SE understates" (new-seed lower
  bound above 1) is not. A shared draw this high has P about 0.03 at λ = 1 (the all-seeds test
  with the seed-42 entries as one draw, ρ = 1: P 0.029). Before the third seeds the review read
  the evidence as leaning the other way; the third seeds moved it.
- *Not settled.* The new-seed test has 4 dof: at λ = 2 its power is about 0.65, so an
  inflation of 1.5–2 at TAC 185 m is not excluded (upper bound 3.5). The code gives no
  mechanism for an excess at one inlet (section 1). The one different-seed control cell of
  section 3 that is not near zero is production TAC 185 m at 128 sub-steps (now r +0.13 ± 0.04
  over 39 pairs; the review's run-wise permutation on the earlier 24 pairs gave P 0.006, about
  0.13 after allowing for 21 cells).
- *The 19 Jan half-kick discrepancy* (+0.30% ± 0.10% against −0.26% ± 0.15%): for this purpose
  seed 43 is an independent replicate. It shares 47 of seed 42's 48 release streams, shifted by
  one release, but release times carry no measurable member correlation: member k of seed 43
  against member k + 1 of seed 42 on 19 Jan, 15 site-count cells, r −0.71 to +0.33, mean −0.03
  (measured). Its device generator, which carries the correlation (section 3), is seeded
  differently. The seed-42 entry belongs to the TAC 185 m pattern above (its production twin is
  the high seed-42 entry of 19 Jan, influence r 0.88), and seed 43 lies about 2σ below what
  seed 42 implies (argued, from the review). It is consistent with the TAC 185 m reading.

**Runs after the review (reading pre-stated in the progress file before the runs).** One GPU
hold, 20 Dec 03:13–03:33 UTC: the seed-42 rerun above, and the third seeds (119300, 129300) at 32
and 128. Fourth to sixth seeds did not get the lock; their commands are in the progress file.

### 2b. The vertical grid (40 against 240 levels)

A5's 240-level 48-hour run used 29.5 GB of host memory (its record), above this task's limit,
so the replicates are A5's case at 12 hours, both grids with the met cache on the device
(`realmet_on_device.py`, a memory setting, the same for every arm; not shown to be bit-neutral),
no seed-42 arm. Paired by member within a seed, the grid runs share their draws until a
convective redistribution fires differently, and the member correlation is high (r 0.6–0.9),
so the paired SEs are small (TAC 13 UTC: 0.03%). Measured (`analysis.md` §6), 40 vs 240
levels, ratio ± member-paired SE:

| receptor | seed 317100 | seed 317200 |
|---|---|---|
| Mace Head 13 UTC | +0.52% ± 0.11% | +0.65% ± 0.13% |
| Tacolneston 13 UTC | +0.47% ± 0.03% | +0.51% ± 0.04% |
| Tacolneston 06 UTC | +0.03% ± 0.13% | +0.09% ± 0.11% |

The two seeds agree within their SEs (ΣQ = 1.2 on 3 dof, λ̂ 0.63, 95% 0.34–2.25). At most this
shows that the member-paired grid estimator is not grossly optimistic at 12 hours. It bounds
nothing for A5A-GRID's 48-hour entries: these are different runs (about half the 48-hour values,
+1.04% and +0.67%), with no seed-42 arm, and their upper bound (2.25) is weaker than the
sub-step test's.

## 3. Shared random numbers between cases

**Measured** from the studies' own records (A5A-SUB `item4`, its review, HALFKICK `item4`; all
seed 42, same layout; `analysis.md` §3). Member k of one night against member k of another
night, same scheme, site and count:

| | TAC 185 m | TAC 10 m | MHD 10 m |
|---|---|---|---|
| production, seed 42, member footprints, mean r over night pairs | +0.45 to +0.60 | +0.37 to +0.51 | +0.46 to +0.55 |
| half kick, seed 42, same | +0.28 to +0.47 | +0.37 to +0.55 | +0.39 to +0.62 |
| production, seed 42, influence on the 32-vs-128 ratio, mean r | +0.41 ± 0.08 | +0.28 ± 0.09 | +0.35 ± 0.11 |
| half kick, seed 42, same | +0.27 ± 0.06 | +0.25 ± 0.06 | +0.39 ± 0.07 |

(Ranges are over the counts 8–128. The null sd of one r from 16 members is 0.26; the "± " are
the spread of the pair values over √pairs, which treats overlapping pairs as independent and so
is optimistic. The review's permutation null, which keeps that dependence, gives z +5.6 to
+12.8 for every seed-42 cell.) Nights run at different seeds show no comparable correlation
(mean r between −0.18 and +0.25), with one exception: production TAC 185 m at 128 sub-steps,
r +0.13 ± 0.04 over 39 pairs (+0.21 over the first 24; section 2).

**Mechanism.** Derived from the code (the review, `REVIEW.md` §a): on the GPU every sub-step
draws full-buffer tensors whether a particle is active or not, and particle j sits at the same
buffer index on every night, so with one seed particle j receives the same device random numbers
on every night until the first data-dependent draw (a convective redistribution that fires on
one night and not the other) offsets the streams. The early draws, which shape a 12-hour
footprint near the receptor most, are therefore shared. Measured: release times alone carry no
correlation (seed 43 against seed 42, section 2, r ≈ 0); the same seed on different nights at
different counts, which shares only the start and the first draws, gives r 0.03–0.42. So the
correlation comes from the shared device draws, not the release times. It follows that
`simulation.rng_streams: independent` alone does not stop the sharing: it changes the release
streams, but the device generator is still seeded with the run seed. Only distinct seeds do.

**Consequence (derived).** An equally weighted mean of a ratio over K nights run at one seed
has variance `SE_indep² · (1 + (K − 1)·ρ)` for a mean pairwise correlation ρ of the nights'
errors, not `SE_indep²` (for an inverse-variance mean this is an approximation). With ρ ≈ 0.3
and K = 6–8 the SE is about 1.6–1.8 times what the studies quoted. The correct SE needs no new
runs: delete member k from every run of every night at once (a joint jackknife over the member
index), which keeps the member as the unit across cases. That SE is itself an estimate with
15 dof (about ±18%), so z has a range. Recomputed so (`analysis.md` §4; reproduced to the digit
by the review's own implementation):

| pooled statement (records of PR #103 / #105) | value | SE as quoted | z | joint-jackknife SE | z | z range (95%, SE with 15 dof) | P (t15) |
|---|---|---|---|---|---|---|---|
| half kick, TAC 185 m, 32 vs 128, 8 cases | +0.18% | 0.045% | +4.1 | 0.081% | +2.2 | +1.4 to +3.0 | 0.041 |
| half kick, TAC 10 m, 64 vs 128, 8 cases | −0.13% | 0.036% | −3.6 | 0.071% | −1.8 | −1.2 to −2.5 | 0.085 |
| half kick, TAC 185 m − TAC 10 m at 32, 6 nights (HALFKICK's H0 test) | +0.23% | 0.073% | +3.1 | 0.128% | +1.8 | +1.2 to +2.4 | 0.093 |
| production order R = (e32 − e128)/(e64 − e128), 10 TAC rows | 3.24 | 0.19 | — | 0.28 | — | — | — |

The order row has A5A-SUB's 9 TAC rows plus A5's 17 Jan TACn as the tenth, as A5A-SUB's
`order_pool.md` does. It gives p = log2(R − 1) = 1.16 ± 0.18 (was ± 0.12): still consistent
with first order. HALFKICK stated the H0 test as 3.3 SE (from rounded numbers); recomputed from
the records it is 3.1. Across all pooled statements of `analysis.md` §4 the SE grows by 1.50 to
2.22.

## 4. What changes in this week's conclusions

Two different corrections apply. **Within one case** (one night, one seed) the SE scales by λ:
`analysis.md` §7 gives every within-case entry with z as stated (recomputed from the rounded
value and SE), at the primary λ̂ = 1.16 and at its 95% upper bound 1.67. The λ of the sub-step
test is applied to the grid and option entries by extrapolation (the grid replicates, section
2b, neither support nor refute that), and at TAC 185 m the site's own bound is wider
(section 2). **Pooled over nights run at one seed**, the SE scales by
the cross-case factor of section 3 (1.5–2.2, measured from the records), and by λ on top.

Selected entries (all 50 are in `analysis.md` §7):

| study | statement | value ± SE as stated | z | z at λ̂ = 1.16 | z at λ = 1.67 |
|---|---|---|---|---|---|
| A5 (#98) | stable night 17 Jan TAC 185 m 06 UTC, 32 vs 128 sub-steps, 0–40 m | +3.41% ± 0.35% | +9.7 | +8.4 | +5.8 |
| A5A-SUB (#103) | 19 Jan TAC 185 m, 32 vs 128, production | +2.49% ± 0.12% | +20.8 | +17.8 | +12.4 |
| A5A-GRID (#102) | Mace Head 13 UTC, 40 vs 240 levels, production | +1.04% ± 0.05% | +20.8 | +17.9 | +12.4 |
| A5A-GRID (#102) | Tacolneston 13 UTC, 40 vs 240, production | +0.67% ± 0.05% | +13.4 | +11.5 | +8.0 |
| A5A-GRID (#102) | Tacolneston 13 UTC, 40 vs 240, convection off | +0.24% ± 0.04% | +6.0 | +5.2 | +3.6 |
| A5A-GRID (#102) | Tacolneston 06 UTC, 40 vs 240, convection off | +0.38% ± 0.08% | +4.8 | +4.1 | +2.8 |
| CONVFIX (#107) | option vs production, Mace Head, 40 levels | −4.79% ± 0.04% | −119.8 | −102.9 | −71.5 |
| CONVFIX (#107) | option vs production, Tacolneston 06 UTC, 40 levels | −1.61% ± 0.03% | −53.7 | −46.1 | −32.1 |
| CONVFIX (#107) | option on, Mace Head, 40 vs 240 | −1.23% ± 0.07% | −17.6 | −15.1 | −10.5 |
| A5A-GRID (#102) | Tacolneston 06 UTC, 40 vs 240, production (never a 2σ result) | +0.23% ± 0.12% | +1.9 | +1.6 | +1.1 |

Pooled statements (section 3, joint jackknife; λ = 1):

| statement | z as stated | z, members as the unit (range) |
|---|---|---|
| half kick, TAC 185 m residual at 32, 8 cases (+0.18%) | +4.1 | +2.2 (1.4 to 3.0) |
| half kick, TAC 10 m at 64, 8 cases (−0.13%) | −3.6 | −1.8 (−1.2 to −2.5) |
| half kick, TAC 185 m − TAC 10 m at 32, 6 nights (+0.23%) | +3.1 (3.3 as stated) | +1.8 (1.2 to 2.4) |
| production order, 10 TAC rows: p = 1.16 | ± 0.12 | ± 0.18 |

**What stands, what does not (derived from the tables):**
- The stable-night sub-step error (+3.4% at 32 against 128 on 17 Jan, +2.5% on 19 Jan) stands
  at any λ the data allow (z ≥ 5.8 at the upper bound; z ≥ 2.7 even at TAC 185 m's own new-seed
  upper bound of 3.5).
- The large grid and convection-option entries (Mace Head and Tacolneston by day 40 vs 240, the
  option's footprint change, the option's reversed sensitivity at Mace Head) stand, as do all
  entries above z 3.4 as stated. The smallest that stand are at z 2.1 (4 Jan Mace Head 32 vs
  128; option on, Tacolneston 06 UTC, 40 vs 240).
- **24 within-case entries are 2σ results as stated (z 2.0 to 3.3) but not at λ = 1.67**
  (`analysis.md` §7, last column; generated from every particle-run entry of the tables and
  "more measured pairs" of `substep-error.md` and `grid-sensitivity.md` on main; it excludes
  offline probes, the idealised 4-member moving-h night and diagnostics). By study:
  - A5A-SUB: the 185 m residual with the half kick on 17 and 19 Jan; 2 Jan Mace Head 32 vs 128.
  - HALFKICK: 17 Jan TAC 185 m at 16; 29 Jan at 32. (Its seed test, 42 against 43, −0.56% ±
    0.16%, z 3.5, stands at 1.67 but not at TAC 185 m's own upper bound.)
  - A5A-GRID: Tacolneston 06 UTC concentration 40 vs 240; the three 160-vs-240 placement-only
    steps; variant (a) at TACn and the closure effect at Mace Head; variant (b) minus production
    at TACn concentration; convection off at Mace Head 1–5 km, at TACn concentration and the
    three against production at one grid; placement only at TACn 40 vs 160; four of the
    FLEXPART-style grid comparisons.
  - CONVFIX: option on, 160 vs 240, at Tacolneston 06 UTC and 13 UTC.
  They remain the best estimates; their significance is not established by one seed.
- The pooled half-kick statements (the "185 m residual" at +0.18% and the TAC 10 m 64-run
  offset) are below 2.3σ once the members are kept as the unit across nights. HALFKICK's H0
  ("noise or selection") for the 185 m residual: by its own pre-stated rule (refuted beyond
  3 SE, confirmed as noise within 2 SE) it is now *confirmed as noise* (+0.23% at 1.8σ; range
  1.2–2.4).
- **The 64-sub-step offset** (`analysis.md` §5). Measured as δ = F(64)/[F(128) + (F(32) −
  F(128))/3] − 1, zero for a first-order error.
  - At seed 42, TAC 10 m: production −0.10% ± 0.06% (5 nights), half kick −0.14% ± 0.06%
    (8 cases), with the joint jackknife. The two are the same draw: their δ pseudo-values
    correlate at r 0.84–0.96 on the same night.
  - This task's pre-stated test (new seeds, 29 Jan, two seeds): +0.11% ± 0.05%, z +2.04. That
    narrowly fails "within 2 SE of 0", and does not meet the criterion against (δ < 0 beyond
    2 SE) either: **inconclusive by its own rule**, and opposite in sign to seed 42. Like for
    like on 29 Jan, seed 42 gives −0.07% ± 0.07% and sits −0.17% ± 0.08% (z −2.1) below the
    new seeds. At Mace Head the new seeds give −0.13% ± 0.07% (z −1.9) where seed 42 gives
    +0.09%: single-seed δ values swing by about 2σ either way.
  - **The stronger evidence is task HKLOOSE's independent half-kick seeds** (100042–400042 on
    19 and 29 Jan, 32 and 64 only; recomputed here from its records): d = F(64)/F(32) − 1 at
    TAC 10 m is +0.02% ± 0.05% over its four seeds, −0.03% ± 0.035% with seed 43, against
    −0.15% ± 0.06% at seed 42 (8 cases, joint jackknife; −0.15% and −0.13% on these two nights).
    A persistent −0.15% is excluded at about 3.6 SE. This relies on 32 ≈ 128 with the half
    kick.
  - "9 of 9 option-on cases and 4 of 5 production nights" is about 3 independent pieces of
    evidence: δ pseudo-values correlate across the seed-42 cases at mean r 0.37 (half kick, 8
    cases; effective number 2.2) and 0.29 (production, 5; 2.3); production duplicates the half
    kick night by night (r about 0.9); seed 43 adds one independent case (measured; effective
    numbers derived).
  - Reading: the offset is seed 42's 64-run draw, seen on every night because every seed-42
    64-run uses the same device random numbers, not a property of the count.

## 5. Recommendation

1. **Within one case, keep the member-paired SE** (`grading.paired_ratio`); it is the right
   estimator given the code, and pairing by member between settings is valid whatever
   correlation the shared draws give. At Tacolneston 185 m an inflation up to about 2 is not
   yet excluded (4 new-seed dof); a decision that rests on a 185 m entry needs more seeds.
2. **Never pool cases run at one seed as if they were independent.** Either give every case
   (night, receptor batch) its own seed, or compute the pooled SE with the joint jackknife over
   the member index (`analyse.py`, `jackknife` with a function of all runs), and state that
   SE's own uncertainty (15 dof). `simulation.rng_streams: independent` alone is not enough:
   the device generator, which carries the cross-case correlation, is seeded with the run seed
   either way, so the seeds themselves must differ. The same holds for any "k of n cases agree
   in sign" argument.
3. **Replicate seeds must not overlap in release streams:** with `legacy` streams release `i`
   of seed `s` is release `i + d` of seed `s − d`, so seeds should differ by at least 48 (seed 43
   shares 47 of seed 42's streams; measured, this overlap carries no member correlation, but
   there is no reason to rely on that). This task used `100000 + 1000·day + 100·replicate` (and
   `300000 + …` for the grid runs), all `legacy`.
4. **For a decision that rests on one entry near 2–4 SE**, run a second independent seed before
   stating it; the member SE has 15 dof (±18%), and an entry selected as the largest of many is
   not a 3σ result.
5. **Report the seed design** with every table: which runs share a seed, and whether a pooled SE
   allows for it.

## Regenerating

```bash
# CPU only: every table of analysis.md from the saved records (A5, A5A-SUB, HALFKICK, HKLOOSE,
# SECHECK); reads and, by default, writes the main checkout's outputs/agents/SECHECK
CUDA_VISIBLE_DEVICES="" python scripts/validation/standard_errors/analyse.py
# GPU, under the shared lock (one hold, about 15-20 min): seed replicates of a night, e.g.
flock outputs/agents/gpu.lock timeout -k 30 1440 python \
    scripts/validation/standard_errors/run_seeds.py outputs/agents/SECHECK/records \
    2024-01-29:128:129100 2024-01-29:128:129200 2024-01-29:64:129100 2024-01-29:64:129200 \
    2024-01-29:32:129100 2024-01-29:32:129200 --met-cache <cache dir>
# grid replicates (A5's case, 12 h): jobs a5:240:SEED and a5:40:SEED
```

Run from a checkout with `PYTHONPATH=<checkout>/src`. The runners read
`data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr`; in a worktree make `data/era5-arco/`
a directory holding a link to that one store only, not a link to the whole project store
directory. Seeds: `run_seeds.seed_for(night, replicate)`.
