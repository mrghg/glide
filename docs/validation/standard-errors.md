# Are the member-based standard errors sound? (task SECHECK)

DRAFT: results are filled in as the runs finish.

This week's real-meteorology studies (PRs #98, #102, #103, #105, #107) quote standard errors
from the spread of 16 members run in one GPU batch, paired between the two settings compared.
This page asks whether those errors predict the scatter between independent seeds, and what
they cannot see. It changes no code under `src/`. Development data only: the January 2024
EUROPE ERA5 store. Records: `outputs/agents/SECHECK/` in the main checkout.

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

(results pending)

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

(pending)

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

(pending)
