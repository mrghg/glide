# SUBCOUNT: how few turbulence sub-steps suffice with the half kick

Started 21 Dec 2026 16:35:54 UTC; **final report due 22 Dec 00:35 UTC**. Branch
`agent/SUBCOUNT` from origin/main 369e676. A study: nothing under `src/`, no default, fixture
or test changes. Records `outputs/agents/SUBCOUNT/` (main checkout), large files
`/scratch/u6za/chxmr.u6za/SUBCOUNT/`. Limits: 8 CPU threads, 20 GiB, 3 GPU-hours (shared).

## Design and expectations (committed before any run)

**Question.** With `turbulence.drift_displacement: half`, how large is the sub-step error of
8, 16 and 32 sub-steps against 128 (and the limit) on real meteorology, with every case at its
own seed? And with the full kick (today's default), at 16 and 32 on the same cases and seeds.

**Cases** (meteorology-only rules fixed by earlier tasks before their runs; met cached, so no
store reads): A5A-SUB's six nights, 06 UTC release, classed by ERA5 h at TAC 06 UTC against the
185 m inlet (A, inlet above h: 25 Jan, h 103 m, the strongly stable shallow night, MHD stable
too; B, near h: 17 Jan 168 m, 29 Jan 192 m, 19 Jan 214 m; C, well inside: 4 Jan 430 m, 2 Jan
963 m), and HALFKICK's two days, 12 UTC release, the most negative h/L at TAC at 12 UTC (27 Jan
−2.5, 17 Jan −2.3; weakly convective, h 490–640 m). Every run releases TAC 185 m, TAC 10 m and
MHD 10 m together (16 × 20,000 each, 12 h back, 40 levels, CUDA eager). Mace Head is convective
at 06 UTC on 29, 19 and 4 Jan (h/L −22, −9.2, −3.3) and on both days.

**Seeds.** Case seed = 600000 + 1000·day (+500 for 12 UTC): N02 602000, N04 604000, N17
617000, N19 619000, N25 625000, N29 629000, D17 617500, D27 627500 (`runner.subcount_seed`).
Cases are at least 500 apart (release streams seed+0..47 disjoint; distinct device generators).
Within a case every count and both kicks share the seed and are paired by member.

**Statistic.** e_c(n) = 100·ln[mean_k F_k(n) / mean_k F_k(128)] for case c, member-paired,
jackknife SE over the 16 members. Observables: 0–40 m footprint total (primary), 40–1000 m and
1–5 km layers, the concentration proxy, the 0–50 km ring of the 0–40 m layer (near-receptor
cells), the 0–40 m footprint in age bands 0–3 h and 3–12 h, per-cell errors from the kept
0–40 m cell fields, and `runtime.substep_exceedance`. Pooled over cases, **cases are the
unit**: primary = equal-weight mean, SE = between-case sd/√K, t on K−1 dof, leaving out entries
whose member SE exceeds 0.4% (expected: 25 Jan and 27 Jan TAC 185 m, small footprints);
secondary = inverse-variance mean with member SEs (valid: distinct seeds) and the heterogeneity
χ². By receptor and regime (TAC nights; MHD; days). Member correlation of F_k(n) with F_k(128)
and of half with full at one count is measured and reported; the jackknife over paired members
is valid whatever it is.

**Power (derived).** Per-case SE of e(n) at an independent seed: about 0.10% (TAC 10 m),
0.13–0.15% (TAC 185 m, MHD) (HKLOOSE/SECHECK records); SECHECK bounds the inflation at 1.3.
Per case: resolved at 2 SE 0.20–0.30%, at 3 SE 0.30–0.45% (×1.3 at the inflation bound). Over
K = 8 cases (6 at TAC 185 m after exclusions), if the case-to-case scatter is noise only, the
case-mean SE is about 0.035–0.055%: resolved at 2 SE ≈ 0.07–0.11%, at 3 SE ≈ 0.11–0.16%; a
real regime dependence shows as excess scatter (χ²) and widens the t interval.

**Budget (derived from the HALFKICK/SECHECK walls, 3 runs at once: 128 ≈ 930 s, 32 ≈ 260 s,
16 ≈ 170 s, 8 ≈ 120 s; host RSS ≈ 5 GB per run, so at most 3 at once under 20 GiB).** Half
kick {8, 16, 32, 128} for two cases per hold ≈ 1,000–1,100 s. Plan, in order:
H1 half N17+N19; H2 half N29+D17; H3 half N04+D27; H4 half N02+N25 (≈ 1.2 GPU-h for all eight
cases); H5 eager cost (solo, interleaved 8, 16, 32, 8, 16, 32 at 3 h, `GLIDE_PHASE_TIMERS=1`,
≈ 10 min); H6–H7 full kick {16, 32, 128} on N17+N19, N29+N04 (≈ 0.5 GPU-h); H8–H9 half 64 on
all cases (≈ 0.6 GPU-h); then full kick on N02, N25, D17, D27; compiled timing last (only with
a warm cache, 16 and 32). **Dropped first:** compiled timing; full kick on the last four cases
(then cite SECHECK's independent-seed production values); half 64 on the days and 25 Jan; full
kick on N04/N29. The eight half-kick cases are dropped last.

**More cases, not longer runs or more members.** 48 h is impossible within a hold (128 at 48 h
≈ 3,700 s against the 1,500 s limit) and the sub-step error is made near the surface in the
first hours (A5A-SUB: stationary from 3 h). More particles per run would cost less than
proportionally (A5: 4× particles ≈ 1.85× wall) but the 128 run at 3 per hold is already at
930 s of 1,500 and memory caps concurrency; and with cases as the unit, the error that matters
(mean and worst case over regimes) is limited by the number of cases, not by per-case noise
once that is below the case-to-case spread.

**Expectations (argued from the first-order theory and the columns).** With the half kick the
leading first-order stationary term is gone; left are second-order stationary terms and smaller
first-order transient and interface terms. Closed columns: stable and neutral flat (|e| ≤ 0.001
at 8–64); convective 0–40 m +0.32% (8), +0.23% (16), +0.13% (32), 0–10 m +1.2% (8). Expected on
real meteorology, half kick, case means: TAC nights e8 +0.2 to +0.5%, e16 +0.1 to +0.3%, e32 0
to +0.15%; MHD and days |e| ≤ 0.3% at 8, positive if the convective column carries over;
worst single cases up to about twice the means. Full kick: e32 +1.7 to +2.5% at TAC nights
(SECHECK's new seeds), e16 about 2.1–2.3 × e32 (first order), MHD and days −0.5 to +1.2%.
Order: half kick p ≥ 1.5 (second order would give (e8 − e32)/(e16 − e32) ≈ 5, first order ≈ 3);
full kick p ≈ 1. Error of 128 against the limit: half kick ≤ 0.05% (negligible), full kick
about e32/3 ≈ 0.6–0.8%. Exceedance: the boundary-layer fraction is zero at every count
(T_Lw ≥ 30 s there under the floors, so Δ > 0.5 T_Lw needs n < 4); the free-troposphere
fraction is ~10⁻⁵–10⁻⁴ at 8 and falls with n; it will not predict where the error is.

**What counts against "16 suffices within 0.5%" (pre-stated).** For each count n with the half
kick and each receptor: *supported* if the 95% interval of the primary case-mean e(n), shifted
by the extrapolated error of 128 with its uncertainty, lies within ±0.5% and no single case is
beyond 0.5% at ≥ 3 member SE; *refuted* if a receptor's case-mean is beyond ±0.5% at ≥ 2 SE
(cases as unit), or a single case is beyond 0.5% at ≥ 3 SE (reported as an unreplicated
entry); otherwise *inconclusive*. The same test at 1% (the human's tolerance). The order test
counts against "second order" if p = 2 is rejected at 2σ while p = 1 is not.

**Columns (CPU, item 2).** (a) `wm_more`: HALFKICK's coupled closed columns (stable 00 UTC TAC,
neutral, convective; option on; seed 11) extended from 4 to 12 chunks (300,000 particles per
count, paired by particle) at 4–128: paired SE of e(n) − e(128) ≈ 0.0003 by layer (0–10 m,
0–40 m, the layer below h). (b) `wm_indep`: each count its own seed and noise (8 chunks at 8–32,
4 at 64 and 128): unpaired, SE ≈ 0.0015 against 1 per count; a check that the coupled
differences are not a coupling artefact. Pinning 0.05% unpaired would need about 1.6 M
particles per count and regime (≈ 75,000 CPU-s at 8–32 alone), so the paired design carries
the precision. (c) `steep`: T_L floors off (the only way Δ/T_Lw > 1 in the boundary layer):
the stable TAC column (Δ/T_Lw up to 8.8 at 8) and a 30 m shallow column (up to 2.6), option on
and off. Expected: (a) as above; (c) the half kick leaves O(0.1) near the ground at 8 where
Δ/T_Lw > 1 (the reviewer's +0.12), falling fast once Δ/T_Lw < 1; irrelevant under the default
floors.

## Status

- 16:41 setup: data link (January 2024 store only, ignored), met cache of symlinks to
  HALFKICK's read-only cache, runner holds through `gpu_hold.sh` (`gpu-runs --label`).
- 16:46 draft PR #117. Columns launched (wm_more → steep → wm_indep, 5 jobs). Queue driver
  `outputs/agents/SUBCOUNT/queue.sh` (one waiter at a time, cutoff 22:40 UTC).
- H1 (half, N17+N19) 17:00:04–17:16:49 (1,005 s), rc 0.
- H2 (half, N29+D17) 17:55:50–18:12:21 (991 s), rc 0. GPU turns come about every 55 min
  (three other agents), so at most H3–H7 fit before the 22:40 cutoff. Queue v2/v3 (17:38,
  17:59): the full-kick 16/32 runs ride in the half holds (`gpu-runs` runs may carry their own
  kick, `DAY:HOUR:COUNT:SEED:full`) and are compared with the shared-seed half 128 (and with
  full 128 where H6–H9 supply it). H5 = eager cost (3 h, solo).
- 17:40 incident (mine): my 17:19 docs edit had dropped the `## Reproducing` heading; restored.
- H3 (half N04+D27, full 16/32 N17+N19) 18:40:56–19:01:49 (1,253 s); H4 (half N02+N25, full
  16/32 N29+D17) 19:30:44–19:51:31 (1,247 s); H5 (eager cost, 3 h, solo) 20:12:28–20:16:57
  (269 s). All rc 0.
- 19:55 queue v4: the 17 Jan TAC 185 m entry at 8 (+0.70% ± 0.22%, z 3.2) is the only one
  meeting a pre-stated criterion, so H6 replicates 17 Jan (half, seed 690000, labelled
  `_rep690000`, never pooled) beside full 128 on N17+N19; H7 full 128 N29+N04 and full 16/32
  on N02, N25, N04, D27; H8 full 128 N02, N25, D17. **Deviation from the drop order:** half 64
  dropped (HKLOOSE measured 64 at independent seeds) to make room for the replicate.
- 19:5x minor (mine): the queue.sh v4 comment says 19:58; it was written at 19:55.
- H6 (full 128 N17+N19, half N17 replicate at 690000) 20:32:07–20:51:25 (1,158 s), rc 0.
  CPU columns all done by 20:54 (wm_more 144, steep 48, wm_indep 96 specs, all rc 0).
- 20:55 fresh-context review (Opus subagent) of the docs section against the outputs: 22
  items, mostly ranges and labels; substantive: the 0.5% single-entry criterion has two
  readings (now both given), "did not replicate" overstated (replicate compatible, combined
  +0.46% ± 0.17%), two small resolved case means had been called unresolved, missed
  full-kick expectations unreported, and a BEL byte from an unescaped `\a` in my edit
  script. All corrected (21:01).
- H7 (full 128 N29+N04; full 16/32 N02, N25, N04, D27) 21:04:15–21:24:00 (1,185 s), rc 0.
- 21:27 `outputs/agents/SUBCOUNT/queue_h9.sh`: H9 = full 128 D27 + half replicates of N19
  (693000) and N29 (694000) at 128/16/8, queued when H8 starts (before the 22:40 cutoff).
- H8 (full 128 N02, N25, D17) 21:46:47–22:02:38 (951 s), rc 0. H9 waiting since 21:47.
