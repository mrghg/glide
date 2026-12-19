# Are the member-based standard errors sound? (task SECHECK)

This week's real-meteorology studies (PRs #98, #102, #103, #105, #107) quote standard errors
from the spread of 16 members run in one GPU batch, paired between the two settings compared.
This page asks whether those errors predict the scatter between independent seeds, and what
they cannot see. It changes no code under `src/`. Development data only: the January 2024
EUROPE ERA5 store. Records: `outputs/agents/SECHECK/` in the main checkout.

**In short.**
- Within one case the member-based SE is the right estimator given the code (derived): the 16
  members are independent and identically distributed, with nothing random shared per batch.
  Measured: for run means it predicts the seed scatter (inflation λ̂ 1.07, 95% upper 1.28); for
  the 32-vs-128 ratio the primary test gives λ̂ 1.26 (95% 0.87–1.91), so no inflation is shown,
  but up to about 1.9 is not excluded. TAC 185 m alone shows an excess (λ̂ 1.9, 1.1–4.6) that
  comes from its seed-42 entries; the data cannot say whether that is one shared draw or a real
  underestimate there.
- Between cases the studies' pooled errors are too small (measured): every night was run at
  seed 42, and the same random numbers drive member k on every night (member correlation
  0.3–0.6). Pooled SEs grow by 1.5–2.1 when the members are kept as the unit. The pooled
  "185 m residual" with the half kick and the TAC 10 m "64-run offset" fall below 2.3σ, and new
  independent seeds do not reproduce the 64-run offset.
- Recommendation: a seed of its own for every case (or the joint jackknife over the member
  index when cases share a seed), widely separated seeds for replicates, and a second seed
  before relying on any single entry near 2–3 SE.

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
  1829). Each particle gets its own elements; nothing random is drawn once per batch and
  applied to many particles.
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
same seed and layout on different nights consume the same random numbers member by member, so
member k of one night is correlated with member k of another. The studies' seed-42 records on
all nights are such runs. Pooled or cross-case statements that treat the nights as independent
understate their errors (section 3).

Two smaller points: seed 43 is not an independent replicate of seed 42 (release `i` of seed
43 is release `i + 1` of seed 42, so 47 of 48 release streams are shared, shifted by one); and
a member SE is itself uncertain by about 18% (15 dof), so single "3σ" entries picked from many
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
19 Jan and 29 Jan 2024 at two new seeds each (32 and 128 sub-steps; 29 Jan also 64). Also A5's case (17 Jan) at 40 and 240 levels, 12 h, two new seeds
(section 2b). The GPU lock was contended: after the third hold the lock went to other agents from 21:23
to 23:40, and the planned 4 Jan night, third seeds and further grid seeds were withdrawn
unrun (progress file).

| selection (32 vs 128, 0–40 m) | cases | dof | λ̂ | 95% CI (MC) | P(no inflation) |
|---|---|---|---|---|---|
| **production, all seeds (primary, pre-stated)** | 9 | 15 | **1.26** | **0.87–1.91** | 0.13 |
| production, TAC 185 m (with A5's TACn, seeds 42/1042) | 3 | 5 | 1.88 | 1.10–4.56 | 0.010 |
| production, TAC 10 m | 2 | 4 | 0.76 | 0.42–2.12 | 0.71 |
| production, MHD 10 m (with A5's MHD and TAC 13 UTC) | 4 | 6 | 0.79 | 0.47–1.71 | 0.73 |
| production, seed 42 left out (new seeds only) | 6 | 6 | 1.16 | 0.71–2.45 | 0.27 |
| new seeds only, TAC 185 m | 2 | 2 | 1.49 | 0.73–8.90 | 0.13 |
| stable cases (TAC both inlets; with half kick 19 Jan) | 7 | 11 | 1.65 | 1.10–2.75 | 0.007 |
| other cases (MHD on convective mornings, 13 UTC cases) | 5 | 7 | 0.76 | 0.47–1.52 | 0.80 |
| run means at one count, all (each seed's mean at 8–128 sub-steps) | 36 | 54 | 1.07 | 0.85–1.28 | 0.38 |
| run means at one count, new seeds only | 15 | 15 | 0.88 | 0.62–1.34 | 0.74 |
| run means at one count, TAC 185 m | 12 | 18 | 1.29 | 0.92–1.87 | 0.08 |
| vertical grid 40 vs 240 (section 2b) | 3 | 3 | 0.63 | 0.34–2.25 | 0.77 |

(Full table, per-case z and the χ² and correlated-null intervals: `outputs/agents/SECHECK/
analysis.md` §2. "P(no inflation)" is the Monte Carlo probability of a ΣQ this large at λ = 1.
The "stable" row includes the half-kick 19 Jan pair, 42 against 43, which is the entry that
prompted this task and is nearly a duplicate of the production 19 Jan seed-42 entry: their
32-vs-128 influence vectors at seed 42 correlate at r 0.88; production and half kick at seed
42 correlate at r 0.8–0.97 on every night, measured.)

Per case, TAC 185 m, 32 vs 128 (measured): 19 Jan +2.49% ± 0.12% (seed 42), +2.50% ± 0.17%,
+2.04% ± 0.16%; 29 Jan +2.37% ± 0.11% (seed 42), +1.81% ± 0.14%, +1.98% ± 0.22%; A5's 17 Jan
+3.41% ± 0.35% (42), +2.94% ± 0.31% (1042). The seed-42 entry is the highest in all three.

**Reading.**
- *Plain run means:* the member SE of a run mean predicts the seed scatter (λ̂ 1.07, 95%
  0.85–1.28 over 54 dof; new seeds alone 0.88). This is the tighter bound the reviewer's 1.5
  asked for, for means.
- *The 32-vs-128 ratio, pre-stated primary test:* λ̂ 1.26, 95% 0.87–1.91 (15 dof). λ = 1 is
  not rejected; an inflation up to about 1.9 is not excluded. The data bound the factor, they
  do not measure it.
- *By site:* at TAC 10 m and Mace Head λ̂ is below 1 (upper bounds 2.1 and 1.7). At TAC 185 m
  it is 1.88 (1.10–4.56, 5 dof, P = 0.01). The excess comes entirely from the seed-42 entries,
  which are the highest on all three nights. The correlated null (seed-42 entries sharing a
  normal at ρ = 0.4, as measured for this site) does not make that likely (P = 0.011), and
  the new seeds alone are too few to tell (2 dof, 0.73–8.9). So at TAC 185 m either seed 42
  drew one unusually high common value, or the member SE there understates the seed scatter by
  a factor of order 1.5–2. **The data cannot determine which.** The code gives no mechanism for
  the second (section 1). Not checked: that main reproduces the seed-42 *128*-sub-step records
  bit for bit (only the 32-sub-step one was rerun; a code difference at 128 would look exactly
  like this, and is argued unlikely because every change since is behind an option that is off).
- *The 19 Jan half-kick discrepancy* (+0.30% ± 0.10% against −0.26% ± 0.15%): seed 43 is not an
  independent replicate, and the seed-42 entry belongs to the TAC 185 m pattern above (its
  production twin is the high seed-42 entry of 19 Jan). It is consistent with the TAC 185 m
  reading; it is not evidence of a general inflation.

### 2b. The vertical grid (40 against 240 levels)

A5's 240-level 48-hour run used 29.5 GB of host memory (its record), above this task's limit,
so the replicates are A5's case at 12 hours, both grids with the met cache on the device
(`realmet_on_device.py`, a memory setting, the same for every arm), no seed-42 arm. Paired by
member within a seed, the grid runs share their draws until a convective redistribution fires
differently, and the member correlation is high (r 0.6–0.9), so the paired SEs are small
(TAC 13 UTC: 0.03%). Measured (`analysis.md` §6), 40 vs 240 levels, ratio ± member-paired SE:

| receptor | seed 317100 | seed 317200 |
|---|---|---|
| Mace Head 13 UTC | +0.52% ± 0.11% | +0.65% ± 0.13% |
| Tacolneston 13 UTC | +0.47% ± 0.03% | +0.51% ± 0.04% |
| Tacolneston 06 UTC | +0.03% ± 0.13% | +0.09% ± 0.11% |

The two seeds agree within their SEs (ΣQ = 1.2 on 3 dof, λ̂ 0.63, 95% 0.34–2.25): no sign
that the high pairing correlation makes the grid SEs optimistic, at the power of two seeds.
(These are 12-hour runs, smaller than A5A-GRID's 48-hour +1.04% and +0.67%; not a replication
of those values.)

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
is optimistic.) Nights run at different seeds show no comparable correlation (mean r between
−0.18 and +0.25, from few independent runs so far).

The same random numbers drive member k on every night, and the meteorology of different nights
is not different enough to decorrelate them: a particle that starts with a downward velocity
and draws more downward kicks in its first sub-steps is near the ground early on any night.
(Argued; the release times are shared too, but the mean release time of 20,000 particles varies
by about 7 s between members, too little to matter for a 12-hour footprint.)

**Consequence (derived).** An inverse-variance mean of a ratio over K nights run at one seed
has variance `SE_indep² · (1 + (K − 1)·ρ)` for a mean pairwise correlation ρ of the nights'
errors, not `SE_indep²`. With ρ ≈ 0.3 and K = 6–8 the SE is about 1.6–1.8 times what the
studies quoted. The correct SE needs no new runs: delete member k from every run of every night
at once (a joint jackknife over the member index), which keeps the member as the unit across
cases. Recomputed so (`analysis.md` §4):

| pooled statement (records of PR #103 / #105) | value | SE as quoted | z | joint-jackknife SE | z |
|---|---|---|---|---|---|
| half kick, TAC 185 m, 32 vs 128, 8 cases | +0.18% | 0.045% | +4.1 | 0.081% | +2.2 |
| half kick, TAC 10 m, 64 vs 128, 8 cases | −0.13% | 0.036% | −3.6 | 0.071% | −1.8 |
| half kick, TAC 185 m − TAC 10 m at 32, 6 nights (HALFKICK's H0 test) | +0.23% | 0.073% | +3.1 | 0.128% | +1.8 |
| production order R = (e32 − e128)/(e64 − e128), 10 TAC rows (A5A-SUB) | 3.24 | 0.19 | — | 0.28 | — |

The last gives p = log2(R − 1) = 1.16 ± 0.18 (was ± 0.12): still consistent with first order.

The same applies to the 64-sub-step offset the HALFKICK review found (section 4): every 64-run
at seed 42 on every night uses the same random numbers, so "the 64 run is low in 9 of 9 cases"
is close to one draw seen nine times. Production and half-kick runs at seed 42 share their
random numbers too (the half kick changes the displacement, not the draws), so they are not
independent confirmations of each other.

## 4. What changes in this week's conclusions

Two different corrections apply. **Within one case** (one night, one seed) the SE scales by λ:
the table gives z as stated, at the point estimate λ̂ of the primary test (floored at 1) and at
its 95% upper bound. **Pooled over nights run at one seed**, the SE scales by the cross-case
factor of section 3 (1.5–2.1, measured from the records), and by λ on top.

| study | statement | value ± SE as stated | z | z at λ̂ = 1.26 | z at λ = 1.91 (95% upper) |
|---|---|---|---|---|---|
| A5 (#98) | stable night 17 Jan TAC 185 m 06 UTC, 32 vs 128 sub-steps, 0-40 m | +3.41% ± 0.35% | +9.7 | +7.7 | +5.1 |
| A5A-SUB (#103) | 19 Jan TAC 185 m, 32 vs 128, production | +2.49% ± 0.12% | +20.8 | +16.5 | +10.9 |
| A5A-SUB (#103) | 185 m residual with the half kick, 17 Jan, 32 vs 128 | +0.42% ± 0.18% | +2.3 | +1.9 | +1.2 |
| A5A-SUB (#103) | 185 m residual with the half kick, 19 Jan, 32 vs 128 | +0.30% ± 0.10% | +3.0 | +2.4 | +1.6 |
| A5A-GRID (#102) | Mace Head 13 UTC, 40 vs 240 levels, production | +1.04% ± 0.05% | +20.8 | +16.5 | +10.9 |
| A5A-GRID (#102) | Tacolneston 13 UTC, 40 vs 240, production | +0.67% ± 0.05% | +13.4 | +10.7 | +7.0 |
| A5A-GRID (#102) | Tacolneston 06 UTC, 40 vs 240, production | +0.23% ± 0.12% | +1.9 | +1.5 | +1.0 |
| A5A-GRID (#102) | Tacolneston 06 UTC concentration, 40 vs 240, production | -0.24% ± 0.10% | -2.4 | -1.9 | -1.3 |
| A5A-GRID (#102) | Tacolneston 13 UTC, 40 vs 240, convection off | +0.24% ± 0.04% | +6.0 | +4.8 | +3.1 |
| A5A-GRID (#102) | Tacolneston 06 UTC, 40 vs 240, convection off | +0.38% ± 0.08% | +4.8 | +3.8 | +2.5 |
| A5A-GRID (#102) | Tacolneston 06 UTC, 160 vs 240, placement only | -0.20% ± 0.07% | -2.9 | -2.3 | -1.5 |
| A5A-GRID (#102) | Mace Head 13 UTC, 160 vs 240, placement only | +0.20% ± 0.07% | +2.9 | +2.3 | +1.5 |
| CONVFIX (#107) | option vs production, Mace Head, 40 levels | -4.79% ± 0.04% | -119.8 | -95.2 | -62.8 |
| CONVFIX (#107) | option vs production, Tacolneston 06 UTC, 40 levels | -1.61% ± 0.03% | -53.7 | -42.7 | -28.1 |
| CONVFIX (#107) | option on, Mace Head, 40 vs 240 | -1.23% ± 0.07% | -17.6 | -14.0 | -9.2 |
| CONVFIX (#107) | option on, Tacolneston 06 UTC, 40 vs 240 | -0.39% ± 0.11% | -3.5 | -2.8 | -1.9 |
| CONVFIX (#107) | option on, Tacolneston 06 UTC, 160 vs 240 | -0.15% ± 0.07% | -2.1 | -1.7 | -1.1 |
| CONVFIX (#107) | option on, 19 Jan Mace Head, 40 vs 240 | +0.70% ± 0.19% | +3.7 | +2.9 | +1.9 |
| CONVFIX (#107) | convection off, 19 Jan Mace Head, 40 vs 240 | +0.18% ± 0.17% | +1.1 | +0.8 | +0.6 |

Pooled statements (section 3, joint jackknife; λ = 1):

| statement | z as stated | z, members as the unit |
|---|---|---|
| half kick, TAC 185 m residual at 32, 8 cases (+0.18%) | +4.1 | +2.2 |
| half kick, TAC 10 m at 64, 8 cases (−0.13%) | −3.6 | −1.8 |
| half kick, TAC 185 m − TAC 10 m at 32, 6 nights (+0.23%) | +3.1 | +1.8 |
| production order, 10 TAC rows: p = 1.16 | ± 0.12 | ± 0.18 |

**What stands, what does not (derived from the tables):**
- The stable-night sub-step error (+3.4% at 32 against 128 on 17 Jan, +2.5% on 19 Jan) stands
  at any λ the data allow (z ≥ 5 at the upper bound).
- The large grid and convection-option entries (Mace Head and Tacolneston by day 40 vs 240, the
  option's footprint change, the option's reversed sensitivity at Mace Head) stand.
- Entries at z of 2–3.5 as stated do not survive the upper bound of λ as 2σ results: the 185 m
  residual on single nights, Tacolneston 06 UTC 40 vs 240 (production and concentration), the
  160-vs-240 steps, the option's Tacolneston 06 UTC 40-vs-240 and 160-vs-240 entries, and 19 Jan
  Mace Head with the option on. They remain the best estimates; their significance is
  not established by one seed.
- The pooled half-kick statements (the "185 m residual" at +0.18% and the TAC 10 m 64-run
  offset) are below 2.3σ once the members are kept as the unit across nights; HALFKICK's H0
  ("noise or selection") for the 185 m residual is not refuted by its own pre-stated test
  (+0.23% at 1.8σ against its 3σ threshold).
- **The 64-sub-step offset** (`analysis.md` §5). Measured as δ = F(64)/[F(128) + (F(32) −
  F(128))/3] − 1, zero for a first-order error. At seed 42, TAC 10 m: production −0.10% ± 0.06%
  (5 nights), half kick −0.14% ± 0.06% (8 cases), with the joint jackknife; the two are the
  same draw (r 0.8–0.97). At the two new seeds (29 Jan): **+0.11% ± 0.05%**. The independent
  seeds do not reproduce it; they differ from seed 42 by 0.21% ± 0.08%. Reading: the offset is
  seed 42's 64-run draw, seen on every night because every seed-42 64-run uses the same random
  numbers, not a property of the count or of a count-dependent code path. One night of new
  seeds only; the pre-stated test (δ within 2 SE of 0 at new seeds) is met at 2.0 SE, on the
  edge, so this is supported, not settled.

## 5. Recommendation

1. **Within one case, keep the member-paired SE** (`grading.paired_ratio`) unless section 2
   says otherwise; it is the right estimator given the code, and pairing by member between
   settings is valid whatever correlation the shared draws give.
2. **Never pool cases run at one seed as if they were independent.** Either give every case
   (night, receptor batch) its own seed, at least 48 apart under the `legacy` release streams
   (or use `simulation.rng_streams: independent` and seeds that differ), or compute the pooled
   SE with the joint jackknife over the member index (`analyse.py`, `jackknife` with a function
   of all runs). The same holds for any "k of n cases agree in sign" argument.
3. **Replicate seeds must not overlap:** with `legacy` streams release `i` of seed `s` is
   release `i + d` of seed `s − d`; seed 43 is not a replicate of seed 42. This task used
   `100000 + 1000·day + 100·replicate` (and `300000 + …` for the grid runs), all `legacy`.
4. **For a decision that rests on one entry near 2–3 SE**, run a second independent seed before
   stating it; the member SE has 15 dof (±18%), and an entry selected as the largest of many is
   not a 3σ result.
5. **Report the seed design** with every table: which runs share a seed, and whether a pooled SE
   allows for it.

## Regenerating

```bash
# CPU only: every table of analysis.md from the saved records (A5, A5A-SUB, HALFKICK, SECHECK)
CUDA_VISIBLE_DEVICES="" python scripts/validation/standard_errors/analyse.py \
    --out outputs/agents/SECHECK
# GPU, under the shared lock (one hold, about 15-20 min): seed replicates of a night
flock outputs/agents/gpu.lock timeout -k 30 1440 python \
    scripts/validation/standard_errors/run_seeds.py outputs/agents/SECHECK/records \
    2024-01-29:128:129100 2024-01-29:64:129100 2024-01-29:32:129100 --met-cache <cache dir>
# grid replicates (A5's case, 12 h): jobs a5:240:SEED and a5:40:SEED
```

Run from a checkout with `PYTHONPATH=<checkout>/src` and `data/era5-arco` present (in a
worktree, a link to the project store). Seeds: `run_seeds.seed_for(night, replicate)`.
