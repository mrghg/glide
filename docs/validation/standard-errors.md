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

(results pending)

## 4. What changes in this week's conclusions

(pending)

## 5. Recommendation

(pending)

## Regenerating

(pending)
