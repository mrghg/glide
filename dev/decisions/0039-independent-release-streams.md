# 0039 — Independent random streams for a release's own draws (proposed)

**Context.** Decision 0021 made seeded runs reproducible. Release `i` draws its
release times, and for `kind: samples` with a height range its heights after
them, from a CPU `torch.Generator` seeded with `seed + i`. The run seeds torch's
default generators with `seed` (`torch.manual_seed`). The A7 review (S1) found
that on the CPU these streams overlap. Task RNGSTREAM audited every random draw
in a run. Records are in `outputs/agents/RNGSTREAM/` of the main checkout;
labels: measured (M), derived (D), argued (A).

| Draw | Generator, CPU | Generator, CUDA | Per |
| --- | --- | --- | --- |
| Release times (seeded) | MT19937 seeded `seed + i`, float32 `uniform_`, then moved to the device | same (CPU draw) | release |
| `samples` heights (seeded) | the same generator, after the times | same (CPU draw) | release |
| Release times and heights, unseeded | device default, consumed in turn | device default (Philox) | release |
| Release positions | none: fixed points (the volume and column classes in `release_generator.py` are not used by the runtime) | none | — |
| Hanna random start u', v', w' (0037) | default MT19937, `randn(3, N)` once per batch | default Philox | batch |
| Meander starting velocities | none: they start at 0 (the stationary start is tests only and has its own generator) | none | — |
| Turbulence and meander step noise | default, `randn_like`; on the dynamic CPU path only for active particles | default; all particles (static path) | sub-step / step |
| Interface transmission at h | default, `rand_like` | default | sub-step |
| Emanuel convection | default `rand` (no generator is passed) | default | met interval |
| Placeholder scheme | default `randn_like`, for active particles; starts at 0 | default | step |

Forward runs: the runtime only integrates backward. The engine's `backward`
flags change signs, not draws (A).

**Dependences found.**

1. *Release 0 and the default CPU generator are one stream (M).* Both are
   MT19937 seeded with `seed`, so `torch.rand` after `manual_seed(s)` equals
   `Generator(s).uniform_` bit for bit (`torch_level_cpu.log`). For float32 and
   n ≥ 16, CPU `randn` makes elements j and j + 8 of each 16-block by
   Box-Muller from the uniforms U_j (radius) and U_{j+8} (angle). In a real run
   (Hanna, seed 42 and 43–50, n = 4096; `coupling_summary_cpu.txt`):
   - the identity u'_j² + u'_{j+8}² = −2 log(1 − U_j) holds to a median of 7e-8
     (2e-3 at most, float32 rounding near U = 1), against about 1.4 for
     independent draws;
   - corr(U, |u'|) = +0.33;
   - for the second particle of each pair, whose angle is its own release
     time, corr(U, u') = −0.69. The sign of its starting velocity along x
     follows its release time.
   - The placeholder's first step noise reuses the same uniforms (A, from the
     same generator equality).
2. *`samples` heights (M).* Release 0's heights are uniforms n…2n−1 of the same
   stream. In a one-release batch they fix v' in the same way: identity to a
   median of 7e-8, corr(H, |v'|) = +0.34, corr(H, v') = −0.69 on the second
   particles. In a batch of two equal releases they fix release 1's u' instead
   (same numbers): a coupling between releases. w' is not affected (it uses
   uniforms 2N…3N−1).
3. *Consecutive seeds share streams (M, test).* Release i of the run with seed
   s is the same stream as release 0, and the default CPU generator, of the run
   with seed s + i. Ensembles of multi-release runs on consecutive seeds
   therefore share release times between members, on CPU and CUDA alike (the
   release draws are made on the CPU). On the CPU the first batch's random
   start of run s + i also reuses run s's release-i uniforms. Single-release
   ensembles are not affected.
4. *Only the low 32 bits of a CPU seed count (M).* `manual_seed(s)` and
   `manual_seed(s + 2**32)` give the same stream. Per-release torch
   generators with hashed seeds would collide with probability about
   M² / 2³³ for M streams.
5. *CUDA (M).* Release draws are CPU MT19937; the start and the noise come
   from CUDA Philox seeded with the same integer. These are different
   generators. Over seeds 42–50, n = 4096, there is no identity (median
   residual 1.36) and every correlation is consistent with zero
   (`coupling_summary_cuda.txt`; pooled |z| ≤ 1.3 for the legacy coupling
   terms).
6. *Not dependences (A, D).* Box-Muller's two outputs are independent normals,
   so the step noise's (j, j + 8) pairing couples nothing. Draws taken in turn
   from one stream are disjoint. Releases i ≥ 1 within a run use MT19937
   seeded `seed + i`, distinct from the default `seed`. Unseeded runs draw
   everything in turn from one default generator. The test-only meander
   generator (`initial_seed + 0x6D65616E`) meets a release stream only in a
   run of 1.8e9 releases.
7. *Batch dependence (A).* The random start and all the noise come from the
   device's default stream in batch order, so their realisation depends on a
   release's batch companions and on the batches before it. Their
   distribution does not. Release times and heights do not depend on the batch
   under either scheme (tested). Nothing here changes this.

**Decision (proposed).** Add `simulation.rng_streams: legacy | independent`,
default `legacy`. Under `independent`, release i's times and heights come from
two numpy PCG64 streams,
`PCG64(SeedSequence(entropy=seed, spawn_key=(purpose, i)))`, with purpose 1 for
times and 2 for heights (`lpdm.rng_streams`):

- Uniforms are the top 24 bits of the raw 64-bit outputs, times 2⁻²⁴. This
  depends only on PCG64 and `SeedSequence`, which numpy keeps stream-stable,
  and the values are pinned by a test.
- The default generators are still seeded with `seed`, so the starting
  velocities and every other draw are as under `legacy`.
- Unseeded runs are unchanged.

**Whether to turn it on is the human's decision.** Turning it on:

- changes the release times (and `samples` heights) of every seeded run, on CPU
  and CUDA, so every seeded footprint moves by sampling noise;
- needs the CPU and CUDA golden fixtures regenerated (CUDA too, because the
  release times change there as well);
- changes nothing else: same default seeding, same noise streams, same output
  layout. `run_metadata.json` echoes the option.

With the option off, the CPU smoke golden output is bit-identical to `main`
(measured at 4247dc7, `golden-cpu-off-4247dc7.compare.txt`: 0 cells differing,
endpoints identical; the harness notes that `resolved_config_sha256` differs, as
it does for every new config field).

**Evidence that it removes the couplings and changes nothing else.**

- *Couplings gone (M).* Under `independent` the identity residual is O(1)
  (median 1.38) and every correlation is consistent with zero on CPU, pooled
  over seeds 43–50: |z| ≤ 1.8, with SE 0.0055 on the mean correlation, so a
  correlation of 0.02 would show at 3.6 SE. The same holds on CUDA.
  `tests/test_rng_streams.py` asserts both sides at n = 1024: legacy coupling
  present, independent within 4 SE of zero.
- *Footprints, synthetic case (M).* The case is built to make release time
  matter (`scripts/ens_synth.py`):
  - analytic met, Hanna convective (H 150 W m⁻², h 1200 m);
  - wind 6 m s⁻¹ turning 60° per hour;
  - one 1-h release of 1,024 particles at 50 m, 3 h back;
  - a ±1° grid of 50 × 50 cells and four layers.

  Seeds 5001–5040 were pre-registered, and 5041–5080 were added after the
  first block was seen, as a replication; both schemes, paired by seed.
  - *Run-level functionals* (lowest-layer total, the same in the first age
    bin, x and y centroids): pooled over 80 seeds every |z| ≤ 1.33. The lowest
    layer +0.11% ± 0.35%; the first age bin +0.11% ± 0.51%; centroids within
    0.0002° ± 0.0002°. The smallest differences detectable at 80% power are
    1.2%, 1.7%, 0.0004° and 0.0007°. One entry, the first age bin, was at
    z = −2.66 in block 1 and +3.01 in block 2: opposite signs, not a
    replicated difference.
  - *Per cell: a real redistribution (M, replicated).* The global test is
    Q = mean over cells of the paired t², with its null from sign flips of
    whole runs. Block 1 gives Q = 1.37 (p = 0.001), block 2 Q = 1.46
    (p = 0.0005), and the pooled 80 seeds Q = 1.78 against a null mean of
    1.02. In the pooled set, 11 cells have sign-flip p < 0.001 (0.7 expected).
    In cells that every run reaches the differences are 3–5%, in both
    directions, with no net change in the totals or centroids
    (`ens_synth_arms_legacy_independent.txt`, `ens_synth_percell_signflip.txt`).
- *Footprints equivalent (M), January 2024 smoke.* The shipped smoke physics
  (Hanna, meander, Emanuel convection, 60 s step) at Mace Head 10 m,
  2024-01-01 00 UTC, but 12 h back (not 1 day, for time) and 2,000 particles.
  Seeds 6001–6030, both schemes, paired by seed. Pre-registered rule: |z| < 3
  for every functional. All six |z| ≤ 1.01:
  - 0–40 m total +0.16% ± 0.39%;
  - 40–1000 m total +0.15% ± 0.25%;
  - 1000–5000 m total −0.27% ± 0.38%;
  - the near-field (within 2°) 0–40 m total +0.44% ± 0.52%;
  - centroids within 0.013° (lon) and 0.003° (lat).

  The smallest differences detectable at 80% power are 1.3%, 0.85%, 1.3% and
  1.8% of the means. Per cell (105 cells of the 0–40 m layer): no cell at
  |t| > 3.66, and the global sign-flip test gives Q = 1.31, p = 0.07
  (`ens_smoke_analysis.txt`, `ens_smoke_arms.txt`). One receptor and one date:
  this covers a winter night release at a coastal site, nothing more.
- *Did the old coupling bias the ordinary footprint? Yes, cell by cell, in the
  synthetic case (M).* A third arm tests the mechanism (added after the
  per-cell excess was seen, prediction written first). It keeps the legacy
  draws but shuffles each release's times with a permutation from a separate
  generator. That keeps the same set of times, the same starting velocities
  and the same noise stream, and breaks only the pairing of a particle's time
  with its starting velocity. Over seeds 5001–5040 (`ens_synth_arms_C.txt`):
  - legacy against shuffled: Q = 1.62 (p = 0.0005), 6 cells at p < 0.001;
  - shuffled against independent: Q = 0.98 (p = 0.79), none.

  So the cell differences come from the coupling, and `independent` is
  equivalent to legacy without it. The mechanism (D): for the second particle
  of each pair the sign of the starting u' follows its release time (corr
  −0.69). Release times early and late in the window then start with opposite
  mean offsets of order σ_u T_L. Where the wind turns over the release window,
  those offsets move the footprint between neighbouring cells, without moving
  totals or centroids.

  The January 2024 smoke ensemble does not resolve this per cell: Q = 1.31,
  p = 0.07, with 2,000 particles and only 105 visited cells in the 0–40 m
  layer. How large it is in production, at 20,000 particles in real
  meteorology, is not measured. In the synthetic case it is about 0.14 of one
  1,024-particle run's cell noise (derived: (Q − 1)/M ≈ (δ/σ_d)² with
  Q − 1 ≈ 0.75 at M = 80, and σ_d ≈ √2 σ_run because the pairing correlation
  is small), so about 0.6 of the cell noise of a 20,000-particle run in the
  same case.
  Only the first batch of a seeded CPU run is affected: release 0, and for
  `samples` also the particles whose starting u' or v' reuses release 0's
  height uniforms. CUDA runs are not affected.
- *A7 subset standard error at K = 10 (M, D).* Pair correlation ρ of the
  per-particle contributions of particles j and j + 8, from each particle's own
  footprint (`footprint_subsets = n`), pooled over 80 runs (40,960 pairs,
  SE 0.005):
  - legacy: −0.014 ± 0.005 for the x-weighted sum; −0.003 for the lowest-layer
    total, −0.002 for the y-weighted sum and +0.002 for the lowest layer in the
    first age bin;
  - independent: all within 1.2 SE of zero.

  With K not dividing 8 (pairs split), E[SE²]/Var = (1 − ρ/(K − 1))/(1 + ρ)
  (D). At K = 10 this moves the standard error by about 1% (at most 1.5% at
  three standard errors), and on the conservative side for the negative ρ
  measured. The direct variance-ratio check has less power and agrees: 1.02
  (legacy) and 0.73 (independent) for the lowest-layer total over 80 runs,
  inside the 0.1% bounds 0.55–1.66. The low independent value is probably
  chance in this set of seeds (A): its release-time means are themselves
  under-dispersed, at 0.73 of their expected variance against 1.01 over 5,000
  seeds (M).

  The README's advice to use K = 8 on CPU can go once `independent` is on.
  Under `legacy` the bias in the standard error is about 1% in this case.

**Rationale.** A per-purpose, per-release stream is the smallest change that
removes every same-state pair found. It keeps a release's draws independent of
its batch and of other runs, and it leaves the captured CUDA graph and the noise
untouched. Deriving from (seed, purpose, index) rather than from `seed + i`
removes the sharing between seeds. PCG64 with `SeedSequence` gives 128-bit
states, so streams do not collide by birthday. Hashing into torch generators
would collide, because they keep only 32 bits (dependence 4).

**Rejected alternatives.**

- *Seed release 0 with `seed + 1`, or the default generators with a hashed
  seed, inside MT19937:* removes dependence 1 for the first release, but keeps
  seed sharing between runs and the 32-bit collisions.
- *Also draw the random start per release, from its own stream:* would make
  the starting velocities batch-independent too. Not needed to remove any
  coupling, and it would change the noise realisation on CUDA as well. Kept
  as a possible follow-up.
- *Seed every stream by SHA-256 of a tag:* equivalent in effect to
  `SeedSequence`, but needs a custom PRNG or the 32-bit torch seed.

**Status.** Proposed, 19 Dec 2026 (task RNGSTREAM). Option off by default; no
default and no fixture changed.
