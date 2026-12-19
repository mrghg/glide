# A5A-SUB — A5a items 1-4: where the stable-night sub-step error comes from

- status: PR OPEN #103 (draft; all runs done)
- queue: A   model: claude-opus-5-5   branch: agent/A5A-substep (stacked on agent/A5-convergence, PR #98)
- started: 2026-12-18   updated: 2026-12-19
- plan:
  - **Scope.** QUEUE.md (main) A5a items 1-4 only; item 5 (vertical grid) is another agent's.
    No change under `src/`, no default, not decision 0027. Switches are private subclasses
    inside the harness script, so the production path is untouched by construction.
  - **Harness** `scripts/validation/substep/column.py`: one horizontally uniform column, the
    production `HannaScheme.step` (dynamic CPU path) backward and, with the A6 forward mode
    (`_forward_in_time`), forward. No advection (uniform column, no mean vertical motion: it
    cannot change a height); the step's met time weight is the runtime's (step midpoint).
    Eulerian-Gaussian start velocities in both directions (the theorem's premise; decision 0037's
    start has the same law). Counts dt/ρ by layer and age; snapshots at 3/6/9/12 h back.
    Per-particle diagnostics: first age inside the boundary layer, residence in/above h.
  - **Coupled noise** (`coupled_engine_class`): runs at different sub-step counts share one
    Brownian path (a coarse sub-step's OU normal is the sum of the fine ones over √m: exactly
    N(0,1), so each run has the production law). Differences between counts are then paired
    by particle. Pilot (3 h, 5,000 particles, 16 vs 64): per-particle correlation 0.89, SE of the
    difference 3x smaller than unpaired. The interface's uniform draw is not coupled.
  - **Item 1 case (how the profile is taken).** ERA5 at the Tacolneston grid point (52.50 N,
    1.25 E), January 2024 EUROPE store: hourly h, u*, upward sensible heat flux (GLIDE's
    de-accumulation, -J m-2 / 3600) from 16 Jan 18 UTC to 17 Jan 06 UTC
    (`outputs/agents/A5A-SUB/met/surface_series.csv`; 06 UTC: h 168 m, u* 0.237, H -12.1 W m-2,
    h/L 1.7, stable regime). θ: uniform N = 0.02 s-1 (ERA5 at TAC 06 UTC: 1.1-1.2 K per 100 m from
    10 to 400 m), steady so ρ is steady. Wind 2.5 m/s at the ground rising linearly to 7 m/s at h,
    constant above, so the free-troposphere closure is at its floor just above h (K = 0.1 m2 s-1;
    ERA5's levels give Ri 10-25 there). Receptor row 175-195 m (the 185 m inlet ± 10 m) at
    06 UTC; source layer 0-40 m; 12 h back.
    - steady: the 06 UTC column held for 12 h; backward 16/32/128 (2 x 25k, coupled); forward
      12-h residence in the receptor row from 0-40 m at 32 and 128 (2 x 25k each).
    - moving h: the hourly night column; backward 16/32/64/128/256 (4 x 25k, coupled, seed 1);
      forward reference from 0-40 m at 18, 21, 00, 03 UTC to the receptor row at 06 UTC, at 128
      and 256 (2 x 25k each, independent seeds) — the snapshot form of reciprocity.
  - **Item 2 switches** (on the case that reproduces; each at 32 and 128, coupled and paired with
    production at the same seed): free interface (TPM97 rule off), lid at h, decision 0030 off
    (`_fd_drift_gradient_only`), density drift off, basal layer (`basal_zero_gradient`, `z_ubl_m`
    10 m), the 4σ clip off; receptor height 50/100/150/185/250/400 m; outer step 30/60/120 s at
    fixed sub-step lengths; particle diagnostics (first-crossing age, residence above/below h).
  - **Item 3**: error against sub-step length per switch, order fitted with uncertainty, 128
    against the forward reference (forward's own 128 vs 256 stated).
  - **Item 4 night-selection rule (fixed before any item-4 run; from
    `outputs/agents/A5A-SUB/met/classify_nights.out`, surface fields only).** Release 06-07 UTC,
    12 h back (6 h if GPU time is short; stated), A5's `run_realmet.py` physics and observables,
    32/64/128, 16 members x 20,000 per site, sites TAC 185 m, TAC 10 m and MHD 10 m in one run.
    Nights where TAC is in GLIDE's stable regime at 06 UTC (h/L > 1), excluding 15-17 Jan, by
    ERA5 h at 06 UTC against the 185 m inlet: (A) inlet above h (h < 185 m): all such nights
    (25 Jan, h 103 m); (B) inlet near h (185-300 m): the two with h closest to 185 m (29 Jan
    192 m, 19 Jan 214 m); (C) inlet well inside (h >= 370 m): the first in date order with
    370-600 m (4 Jan, 430 m) and the first with h >= 900 m (2 Jan, 963 m). MHD's regime on each
    night is reported, not selected on. Order of running if GPU time runs short: 25, 29, 4, 19,
    2 Jan.
  - **Runtime/memory.** CPU: up to 26 single-thread processes, about 0.4-1 µs per
    particle-sub-step; item 1 about 670 CPU-minutes (about 50 min wall); item 2 about 1,500
    CPU-minutes. Host memory under 15 GB. GPU (item 4, after 00:30 UTC, under the shared lock,
    eager, holds <= 25 min): about 5 / 10 / 18 min per night at 32 / 64 / 128 (A5: 301 / 573 /
    1,099 s for 12 h), about 2.75 GPU-hours for five nights; met cache
    /scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache.
- done:
  - **Summary, revised after the independent review (19 Dec; `outputs/agents/A5A-SUB/review/
    REVIEW.md`, no blocking findings, nine should-fix items applied below; every number from the
    reviewer's runs was recomputed by me from its records and is labelled as its run).**
    1. The stable-night error at 32 sub-steps is mostly the sub-step's first-order well-mixed
       error inside the boundary layer, carried by the drift kick moving the particle within its
       own sub-step (leading-order mechanism derived by me and independently by the reviewer;
       measured in closed columns and on a synthetic night).
    2. The boundary-layer-top interface is **not excluded**: in the one synthetic case its
       switch changes the error by −0.16% ± 0.07% of +1.87% (about 9%). With the half kick, the
       185 m inlet keeps a residual on both real nights tested (+0.42% ± 0.18% on 17 Jan,
       +0.30% ± 0.10% on 19 Jan) while the 10 m inlet does not (+0.13% ± 0.09%, +0.02% ±
       0.09%); the synthetic night has none (−0.01% ± 0.06%). The residual is unexplained; the
       interface or floor-set exchange is one candidate.
    3. Paired real nights (production and half kick, same seeds and batch layout): 17 Jan TAC
       185 m production +3.74% ± 0.25% (reviewer's production runs), half kick +0.42% (mine),
       production − half kick +3.32% ± 0.14%, 89% ± 4% removed; 19 Jan TAC 185 m 88% ± 4%
       removed (production mine, half kick reviewer's); Mace Head on 19 Jan (convective at
       06 UTC) production −0.52% ± 0.14%, production − half kick −0.70% ± 0.08%: the
       convective sign measured on real meteorology (`item4/paired_hk.md`).
    4. 128 sub-steps: half kick at 128 against production at 128, paired, is −1.16% ± 0.09%
       (TAC 185 m) and −0.84% ± 0.04% (TAC 10 m) on 17 Jan, −0.66% ± 0.03% and −0.63% ±
       0.02% on 19 Jan (synthetic night −0.67% ± 0.05%). This reads as production's error at
       128 only if both schemes converge to the same limit and the half kick's own error at 128
       is small (assumed; its 32-vs-128 residual says it is at most a few tenths at 185 m).
    5. Steady-case reciprocity (receptor 17 m above a held stable h): backward/forward
       **1.101 ± 0.021 at 128** and 1.215 ± 0.023 at 32 in production, a 4.8σ departure from the
       reciprocity theorem at the finest count run; 1.029 ± 0.019 with the half kick. The forward
       run carries most of it (−8.7% from 32 to 128 against −0.8% backward). Not explained.
    6. Order: p = 1.06 (1.02-1.10) on the synthetic night (16-256, coupled). On real
       meteorology only pooled: (e32 − e128)/(e64 − e128) = 3.24 ± 0.19 over ten TAC rows, p =
       1.16 (1.04-1.28) (`item4/order_pool.md`); single nights range 2.6-4.6 with SEs 0.4-1.2
       and cannot determine it.
    7. The half kick is a **candidate, not yet a fix** (see proposed follow-ups).
    - Review response: I checked each of the nine should-fix findings against the records and
      agree with all of them; nothing is disputed. Checks made: the paired real-night table and
      the pooled order recomputed with my own scripts (identical); one gate-harness pair rerun
      (identical); the reviewer's column records read for the 30% and steep-column figures (not
      rerun). One addition: the counted gate rerun shows the half kick is exercised by only 9 of
      the 41 gate tests (verified, below).
    8. The steady case (h held, receptor above h) did not reproduce the effect at its precision;
       the study moved to the moving-h case, which did. That departs from the wording of the
       task's stop rule ("if the steady case doesn't reproduce it, try moving h") only in that
       both were run in parallel from the start; stated here explicitly.
  - **Item 1 (measured; records `outputs/agents/A5A-SUB/item1/`, tables `night_b_tables.md`,
    `steady_b_tables.md`; seeds and counts in each record's `spec`).**
    - *Steady case* (TAC 06 UTC column held 12 h, receptor 175-195 m, 17 m above h = 168 m):
      backward 0-40 m residence 16 vs 128 **+2.6% ± 1.6%**, 32 vs 128 **+0.8% ± 1.6%** (2 x 25k,
      coupled, r 0.2: the interface coin is not coupled and crossings drive this case). Only 19% of
      backward particles reach the boundary layer in 12 h (through the floor-set transmission,
      σ_min/σ_FT). Not resolved as a model of the effect at this precision. It shows something
      else instead: backward against forward (12-h residence; V_R·b / V_S·f; forward 4 x 25k)
      is **1.215 ± 0.023 at 32 and 1.101 ± 0.021 at 128**; the forward run (surface to above h)
      moves by −8.7% between 32 and 128 while the backward moves by −0.8% (measured). With the
      half kick the ratio is 1.059 ± 0.020 and 1.029 ± 0.019 (`item2f/steady_recip.md`; see
      follow-ups).
    - *Moving h* (the hourly TAC night, h falling through the inlet height in forward time; t_r
      06 UTC, 12 h back; 4 x 25k, coupled to 256, seed 1): 0-40 m residence against 256, paired:
      **16: +4.70% ± 0.07%, 32: +2.13% ± 0.06%, 64: +0.86% ± 0.06%, 128: +0.25% ± 0.06%**
      (r 0.92-0.93). Fit d = c(Δ^p − Δ_256^p): **p = 1.06** (Δχ² = 1: 1.02-1.10; bootstrap sd 0.04),
      χ² 0.6 on 2 dof. 32 vs 128 **+1.88%** and 64 vs 128 **+0.61%** (derived: differences of the
      paired values against 256). Real meteorology (A5): +3.41% ± 0.35% and +0.94% ± 0.21%. Same
      sign, first order, about half the size at 32: the case reproduces the effect.
    - By layer (32 vs 256, paired): 0-10 m +2.5%, 10-20 +2.3%, 20-40 +1.8%, 40-80 +1.4%, 80-120
      +0.7%, 120-200 m 0, 200-300 −0.6%, 300-400 −1.3% (measured): mass moves from the upper half
      of the boundary layer to the lower half, smoothly with height, not at h. The excess grows
      with age (+0.9% at 1-2 h back to +2.2% at 4-8 h; measured), as a bias of the stationary
      state would.
    - Against the forward reference (snapshot reciprocity at 3/6/9/12 h back; forward from 0-40 m
      at 128 and 256, 2 x 25k each, independent seeds): backward 256 against forward 256 +0.45%,
      −0.03%, −0.41%, +1.14% (each ± 1.8-2.6%); backward 128 against forward 256 +1.30%, +0.21%,
      −1.01%, +1.14%; forward 128 against forward 256 −1.3%, +1.1%, 0.0%, +2.7% (± 2.5-3.5%)
      (measured). The forward reference agrees with backward 128 and 256 within its noise (about
      ±1% pooled); it cannot resolve the 0.25% between 128 and 256.
  - **Item 2b (measured; `outputs/agents/A5A-SUB/item2b/`): the closed column, no interface.**
    The 00 UTC TAC column (h 377 m, u* 0.515, H −51 W m-2, stable) with a lid at h, started in
    the well-mixed state (uniform start reweighted by ρ(z0)), 6 h: 0-40 m residence per metre
    over the column mean **1.031 ± 0.003 at 32, 1.009 ± 0.003 at 128** (1 = well mixed);
    32 − 128 paired **+0.0219 ± 0.0008**, with the same profile as the night case (0-10 m +0.026,
    300-377 m −0.016). The error is the sub-step's stationary (well-mixed) error inside the
    stable boundary layer; it needs no interface.
  - **Item 2b/2c switches in the closed column (measured; 32 − 128, 0-40 m, paired, 2 x 25k
    unless marked; `wm.py`):** production +0.0219 ± 0.0008; decision 0030 off +0.0219 ± 0.0008;
    density drift off +0.0222 ± 0.0008; zero basal gradient +0.0225 ± 0.0008; 4σ clip off
    +0.0213 ± 0.0011 (1 chunk); T_Lw held at 30 s in the whole boundary layer +0.0305 ± 0.0008
    (larger); T_L floors off +0.0356 ± 0.0002 (larger, mostly in 0-10 m: +0.051). None of the
    boundary terms carries it; it grows where T_L is shorter.
  - **Mechanism (derived; checked against the measured profile).** The sub-step adds the drift
    kick Δ·D to w' and then moves the particle with the new w', so the drift's displacement
    within a sub-step is D·Δ² against the exact D·Δ²/2. The excess D·Δ²/2 per sub-step is a
    spurious mean velocity v_s = (Δ/2)·E[D] = (Δ/2)·∂σ_w²/∂z in the well-mixed state (E[1 +
    w'²/σ_w²] = 2; the density part is negligible). Balancing v_s·p against K·∂p/∂z with
    K = σ_w²·T_Lw gives a stationary bias δ ln p(z) = ∫ (Δ / 2T_Lw) ∂ ln σ_w²/∂z dz: first order in
    Δ, scaled by Δ/T_Lw, and of the sign of ∂σ_w²/∂z. Stable profile (σ_w ∝ 1 − z/h): downward
    v_s, excess near the ground. With the scheme's own σ_w and T_Lw (30 s floor;
    `mechanism.py`, derived) the 00 UTC column's 32 − 128 differences by layer are: 0-10 m
    +0.0246, 20-40 +0.0214, 80-120 +0.0105, 160-200 −0.0014, 300-377 −0.0157, 0-40 pooled +0.0226;
    measured (paired) +0.026, +0.020, +0.010, −0.001, −0.0158, +0.0219 ± 0.0008. The absolute
    values agree too (derived 1.030 and 1.0075 at 32 and 128; measured 1.031 and 1.009). (A
    first estimate with T_Lw = 30 s everywhere over-predicted the top layer about 2x.) The same
    formula gives, for a neutral column (h 800 m, u* 0.4) +0.003 and a convective one (h 1000 m,
    u* 0.3, H +100 W m-2) −0.012 in 0-40 m (32 − 128), and −1.6% at 32 against well mixed for the
    convective one, beside physics.md §8's measured −1.7% for its convective column (another
    column; derived, compared loosely). Item 2e measures both columns.
    - The formula is the **leading term in σ_w·T_L/H** (diffusion limit), not exact. The
      reviewer's derivation shows the other O(Δ²) local errors (coefficients frozen at the
      sub-step start, the doubled displacement-noise covariance, the T_L-gradient terms)
      cancel in the height marginal at leading order, and gives the full leading term as
      ∂ln p/∂z = (1 − 2k)(Δ/2T_Lw)(∂ln σ_w² + ∂ln ρ), k the share of the kick removed from
      the displacement (derived, reviewer). `mechanism.py` drops the density term (about 1-3%
      of the term in a stable boundary layer, derived by the reviewer) and integrates from
      2 m. Outside the limit the coefficient is off: in the reviewer's `smoothT` column
      (σ_w·T_L/h about 0.36 near the ground) production at 32 is +0.0652 ± 0.0009 against +0.0495
      predicted (0-5 m of 50 m), about 30% high at every count, while the half kick gives
      −0.0016 ± 0.0006 and no kick −0.0658 (measured by the reviewer, `review/col_summary.md`;
      I checked the records, did not rerun `col.py`). The share-of-kick structure holds there; the
      coefficient does not.
  - **The test of the mechanism: move with half the kick (measured; `move_kick` 0.5 in
    `column.py`, a diagnostic of the harness's engine subclass: the particle is displaced with
    w' − ½Δ·D, the exact displacement of a constant acceleration over the sub-step; w' keeps
    the whole kick).** 32 − 128, paired:
    - stable closed column (00 UTC TAC; `item2d/wm06_halfkick.md`, 2 x 25k, seed 5): 0-40 m
      32 − 128 **−0.0003 ± 0.0007**, 16 − 128 +0.0003 ± 0.0008 (production +0.0219 ± 0.0008 and
      +0.0518 ± 0.0008); every layer within ±0.001; 0-40 m at 128: 1.0017 ± 0.0029 of well mixed.
      With no kick in the displacement (`move_kick` 0; `item2d/wm06_nokick.md`) the sign flips:
      32 − 128 −0.0220 ± 0.0008, 16 − 128 −0.0498 ± 0.0008. The error is linear in the share of
      the kick, as derived;
    - convective closed column (h 1000 m, u* 0.3, H +100 W m-2; `item2e/wmconv_*.md`, 2 x 25k,
      seed 7): 0-40 m 32 − 128 production **−0.0100 ± 0.0008** (derived −0.012), half kick
      **+0.0010 ± 0.0008**; 16 − 128 −0.0227 and +0.0013 ± 0.0008. A small residual remains in
      0-10 m with the half kick (+0.0042 ± 0.0018 at 32, +0.0066 ± 0.0019 at 16);
    - neutral closed column (h 800 m, u* 0.4, H 0; `item2e/wmneut_*.md`): 0-40 m 32 − 128
      production +0.0030 ± 0.0011 (derived +0.003), half kick −0.0009 ± 0.0011;
    - the moving-h night case (`item2d/sw_halfkick` against `item2/sw_production`, seed 3,
      4 x 25k): 0-40 m residence 32 vs 128 **−0.01% ± 0.06%** (production +1.87% ± 0.06%). Half
      kick against production at 128: −0.67% ± 0.05%.
  - **Item 2, the switches on the moving-h night case (measured; `item2/switches.md`,
    `item2/switch_effect_on_error.txt`; seed 3, 4 x 25k per count, coupled; each switch is a
    private subclass, paired with production by particle).** 0-40 m residence, 32 vs 128:
    production **+1.87% ± 0.06%**; interface rule off (crossing ignored) +1.70% ± 0.05%; lid at h
    (reflect both ways) +1.81% ± 0.06%; decision 0030 off +1.87%; density drift off +1.91%;
    zero basal gradient +1.94%; z_ubl 10 m +1.97%; 4σ clip off +1.91%; half kick **−0.01%**. The
    change each switch makes to the 32-vs-128 error, per particle: interface off −0.16% ± 0.07%,
    lid −0.05% ± 0.05%, decision 0030 off +0.00% ± 0.06%, density drift off +0.05% ± 0.08%, clip
    off +0.04% ± 0.04%, basal +0.08% ± 0.06%, z_ubl 10 m +0.10% ± 0.07%. In this synthetic case
    the interface carries about 9% of it (−0.16% ± 0.07% of +1.87%); that does not exclude it as
    the source of the residual left by the half kick on real nights (summary, point 2). The half
    kick removes the rest here. No ground-reflection switch was run (queue item 2 listed one; not
    done). (Interface off and density drift off
    change the 128 value itself by −2.7% and −2.0%: they matter for the answer, not for its
    sub-step dependence.)
    - receptor height (20 m rows; same count pairing): 10 m (0-20 m row, added at 23:30,
      `specs_extra.py rz010`) +1.73% ± 0.04%, 50 m +1.74% ± 0.04%, 100 m +1.91%,
      150 m +1.91%, 185 m +1.87%, 250 m +1.92%, 400 m +1.66% ± 0.12%. No peak near h (h falls
      from 430 to 153 m over the night); a receptor inside the boundary layer all night (50 m)
      has nearly the same error.
    - steady column, receptor inside the boundary layer (00 UTC column held, h 377 m;
      `steady00`): +2.41% ± 0.04%. Moving h is not needed either.
    - outer step at a fixed sub-step length of 1.875 vs 0.469 s: Δt 30 s (16 vs 64) +1.90% ±
      0.06%, 60 s +1.87%, 120 s (64 vs 256) +1.83% ± 0.06%. The error is set by the sub-step
      length, not the outer step.
    - particles (`item1/diagnose_night_b_32_256.md`): the excess grows from +1.5% of the band at
      1-2 h back to +2.3-2.7% at 3-8 h, a bias of the near-stationary state; the split by first
      boundary-layer age or boundary-layer fraction shows groups of opposite sign, but the half
      kick run has a similar split with a zero total (`item2d/diagnose_sw_halfkick_32_128.md`),
      so the split is not evidence for a mechanism at the interface (argued).
  - **Item 3 (measured unless marked).** The term: the drift kick Δ·D entering the displacement
    of its own sub-step in full (the stationary mean velocity (Δ/2)·∂σ_w²/∂z it leaves, derived;
    removed by the half kick in every case run, measured). Order on the moving-h night case:
    **p = 1.06 (Δχ² = 1: 1.02-1.10; bootstrap sd 0.04), χ² 0.6 on 2 dof** (16-256, 4 x 25k,
    coupled, against 256). Is 128 converged? 128 vs 256 is +0.25% ± 0.06%; the fit's limit puts
    128 at +0.52% above Δ → 0 (derived: c·Δ_256^p = 0.27% added); the half-kick run, itself flat
    from 32 to 128, puts production's 128 at +0.67% ± 0.05% above it (assuming one limit; the
    two estimates differ by 0.15%). Against the forward reference (forward from 0-40 m to the
    receptor row, 256 sub-steps, 2-6 x 25k per release time, independent seeds; snapshots at 3,
    6, 9, 12 h back, inverse-variance pooled; the backward snapshots' correlation between times is
    not included): backward 128 **−0.08% ± 0.86%**, backward 256 −0.29% ± 0.85%, backward 32
    +1.86% ± 0.87%, backward 16 +4.08% ± 0.89% (`item1/night_b_tables.md`). The forward run
    confirms the sign and size of the 32 error at about 2σ and agrees with 128 within its ±0.9%;
    it cannot see 0.5%. Its own convergence: forward 128 against forward 256 differs by
    +0.09% ± 1.22% (per release time, inverse-variance pooled; unpaired); being the same scheme, it carries its
    own sub-step error, about 0.25% at 256 (argued). The synthetic 0.5-0.7% is the synthetic case
    only. On the real nights the paired half-kick-against-production figures at 128 are larger:
    −1.16% ± 0.09% and −0.84% ± 0.04% (17 Jan, TAC 185 m and 10 m) and −0.66% ± 0.03% and
    −0.63% ± 0.02% (19 Jan) (summary, point 4, with its condition).
  - **Item 4, real meteorology (measured; `outputs/agents/A5A-SUB/item4/nights_table.md`,
    records `realmet_*_night<date>.json`).** Nights by the rule fixed before any run (plan
    above); all five run, 12 h back, 16 members x 20,000 particles per site, seed 42, A5's
    `run_realmet.py` physics and estimator (members matched; the counts do not share noise),
    95% from Student's t with 15 dof. 0-40 m footprint, 32 vs 128 (64 vs 128):

    | night (rule) | ERA5 h at TAC 06 UTC | TAC 185 m | TAC 10 m | MHD 10 m (MHD h/L) |
    |---|---|---|---|---|
    | 25 Jan (A: inlet above h) | 103 m | +1.57% ± 0.84% (+0.28%) | +2.65% ± 0.25% (+1.02%) | +1.19% ± 0.12% (stable, 2.3) |
    | 29 Jan (B: near h) | 192 m | +2.37% ± 0.11% (+0.77%) | +1.99% ± 0.07% (+0.59%) | +0.27% ± 0.20% (convective, −22) |
    | 19 Jan (B) | 214 m | +2.49% ± 0.12% (+0.79%) | +1.95% ± 0.10% (+0.52%) | −0.52% ± 0.14% (convective, −9.2) |
    | 4 Jan (C: well inside) | 430 m | +1.52% ± 0.10% (+0.39%) | +1.34% ± 0.09% (+0.30%) | −0.46% ± 0.13% (convective, −3.3) |
    | 2 Jan (C) | 963 m | +1.43% ± 0.12% (+0.42%) | +0.97% ± 0.11% (+0.21%) | +0.26% ± 0.12% (stable, 2.3) |
    | 17 Jan (A5's record, other batch layout) | 168 m | +3.41% ± 0.35% (+0.94%) | — | — |
    | 17 Jan (reviewer's production pair, this configuration; no 64) | 168 m | +3.74% ± 0.25% | +2.55% ± 0.10% | −0.04% ± 0.14% (convective, −27) |

    Every stable TAC footprint is high at 32 sub-steps, by +1.0% to +2.7% (+3.4% on A5's night);
    the surface inlet is affected about as much as the 185 m one, and an inlet near h is not
    singled out (29 and 19 Jan, inlet inside h, +2.4% and +2.5%; 4 and 2 Jan, h 430 and 963 m,
    +1.5% and +1.4%). Mace Head, all six nights with the regime of its column at 06 UTC:
    stable 25 Jan +1.19% and 2 Jan +0.26%; convective 29 Jan +0.27% ± 0.20%, 19 Jan −0.52%,
    4 Jan −0.46%, 17 Jan −0.04%. There is no clean split by the 06 UTC regime: a 12-h footprint
    mixes regimes along the path. The direct measurement of the convective sign is the paired
    19 Jan half-kick result (summary, point 3). Order: pooled only (summary, point 6). The 25 Jan TAC 185 m footprint is
    small (186 against 1,600-3,700) and its interval includes 0. GPU: 10 holds, 10-11 min
    (128 alone) and 6 min (32 and 64 together) per night, 00:20-01:44 UTC
    (`item4/gpu_holds.log`).
  - **The half kick on the real nights, paired (measured; `item4/paired_hk.md`, my
    `paired_hk.py`; diagnostic `run_nights.py --half-kick`, every sub-step adjusted: 99,840 and
    24,960 calls in the 128 and 32 runs).** Same seed 42, 16 x 20,000, same three-site batch,
    so member i of every run is the same release; jackknife SEs over the members. 17 Jan:
    production runs by the reviewer (`review/item4/`, 02:01-02:13 UTC), half-kick runs mine.
    19 Jan: production runs mine (item 4), half-kick runs by the reviewer (02:14-02:25 UTC).
    I recomputed every value from the four records of each night with my own script; they agree
    with the reviewer's `hk_paired.out` to the last digit.

    | night, site | production 32 vs 128 | half kick 32 vs 128 | production − half kick | removed | half kick 128 / production 128 − 1 |
    |---|---|---|---|---|---|
    | 17 Jan TAC 185 m | +3.74% ± 0.25% | +0.42% ± 0.18% | +3.32% ± 0.14% | 89% ± 4% | −1.16% ± 0.09% |
    | 17 Jan TAC 10 m | +2.55% ± 0.10% | +0.13% ± 0.09% | +2.42% ± 0.05% | 95% ± 3% | −0.84% ± 0.04% |
    | 17 Jan MHD 10 m (convective) | −0.04% ± 0.14% | +0.04% ± 0.14% | −0.08% ± 0.18% | — | +0.13% ± 0.10% |
    | 19 Jan TAC 185 m | +2.49% ± 0.12% | +0.30% ± 0.10% | +2.19% ± 0.05% | 88% ± 4% | −0.66% ± 0.03% |
    | 19 Jan TAC 10 m | +1.95% ± 0.10% | +0.02% ± 0.09% | +1.93% ± 0.03% | 99% ± 5% | −0.63% ± 0.02% |
    | 19 Jan MHD 10 m (convective) | −0.52% ± 0.14% | +0.18% ± 0.17% | −0.70% ± 0.08% | 135% ± 41% | +0.16% ± 0.05% |

    The earlier comparison of the half kick with A5's +3.41% was unpaired (A5's batch held
    other receptors, so its random streams differ) and is replaced by this table. My GPU hold for
    17 Jan: 10.7 min, 01:44-01:55 UTC.
- verified:
  - No change under `src/`, so the CPU suite, golden fixtures, GPU parity and graph capture are
    not affected (not rerun). `ruff format`, `ruff check` and pre-commit (gitleaks) on every
    commit. Every harness run asserts that `lpdm` is imported from this worktree.
  - Harness checks: the analysis reproduces A5's +3.41% ± 0.35% and +0.94% ± 0.21% from A5's
    records (`nights_table.py`); the closed-column production numbers match physics.md §8's
    (stable +2.2% at 32 in 0-40 m there, 32 − 128 +2.2% here); the derived profile
    (`mechanism.py`) matches the measured stable one layer by layer.
  - **The half kick against the existing gates: weak evidence.** The gate tolerances are
    ±0.09 (near-surface, lowest 5% and 0-40 m) and ±0.08 (stable) to ±0.20 (neutral,
    convective) for the BL-top gate, against an effect of about 0.02 at 32 sub-steps;
    production passes the near-surface gate even at 8 sub-steps, so passing says little. Gate
    values, near-surface harness imported unchanged, one seed (20261125), lowest 5% / 0-40 m
    (measured by the reviewer, `review/gates.jsonl`, adjusted calls exactly 360·n in every
    half-kick run):

    | regime | variant | 4 | 8 | 32 |
    |---|---|---|---|---|
    | stable | production | 1.153 / 1.143 | 1.075 / 1.068 | 1.031 / 1.022 |
    | stable | half kick | 0.997 / 0.994 | 0.997 / 0.994 | 1.012 / 1.001 |
    | convective | production | 0.856 / 0.789 | 0.946 / 0.935 | 0.992 / 0.996 |
    | convective | half kick | 0.983 / 0.980 | 1.001 / 1.019 | 1.003 / 1.015 |

    At 32 the two cannot be told apart at one seed (seed s.d. about 0.017, test docstring). I
    reran the stable 8-sub-step pair with the reviewer's script in my worktree
    (`fixcheck/gate_check_stable8.jsonl`): production 1.0753 / 1.0681 and half kick 0.9969 /
    0.9944, identical to the reviewer's values (2,880 adjusted calls = 360 × 8).
  - The 41 selected gate tests rerun with the committed plugin and a per-test call counter
    (`fixcheck/pytest_halfkick_counted.log`, 02:35-02:56 UTC): 41 passed, 3 skipped (the slow
    `_full` variants), 57,920 adjusted calls in all. The patch was active in only 9 of the 41:
    the three near-surface gates (11,520 each = 360 steps × 32), the three fast BL-top gates
    (stable 11,520; neutral and convective 3,840), the two static/dynamic bit-identity tests
    (160 each) and the stable-top exchange test (3,840). The other 32 (σ-floor gradient
    function checks, the two `test_physics.py` well-mixed tests) made 0 adjusted calls: they do
    not exercise the half kick at all. (The counter also printed 11,520 against the three
    skipped `_full` tests; that is a stale value from the preceding test, since the skip is raised
    in setup; those tests did not run.) The first 41-test run (22:35,
    `pytest_halfkick.log`) predates the counter and does not by itself show the patch was active;
    the 2-test check (15,360 calls, `pytest_halfkick_verify.log`) and the slow run did. The three
    slow `_full` BL-top variants (GLIDE_SLOW_TESTS=1) pass with the patch, 22.5 min
    (`fixcheck/pytest_halfkick_slow.log`; no per-test counts). Both sub-step paths call the
    patched engine methods, so the static/dynamic bit-identity test still holds.
  - Chunk scatter (reviewer's finding 10): the scatter of the paired differences between chunks
    is slightly larger than the per-particle SE predicts (χ² 35.3 on 24 dof over eight families,
    p = 0.07; reviewer's `overdisp.out`). Not significant; the per-particle SEs are kept, and
    a chunk-based SE would be the check (not computed).
- docs:
  - docs/physics.md §8, the sub-step row: where the error comes from (mechanism, derived; the
    half-kick test, measured; the interface's share). docs/VALIDATION.md §11, the sub-step
    bullet: diagnosed, with links. No new page.
- handoff:
  - Suggested PROGRESS.md "Current state" line: A5a items 1-4 (PR #103, stacked on #98): the
    stable-night sub-step error is mostly the sub-step's first-order well-mixed error, carried
    by the drift kick within its own sub-step; the BL-top interface carries about 9% in the one
    synthetic case and is not excluded as the source of a +0.3-0.4% residual at the 185 m inlet
    on real nights. A half-kick displacement removes it in synthetic columns and 88-89% of it
    (paired) on two real nights at 185 m; it is a candidate, not yet a fix. Steady-case
    reciprocity is off by 10% at 128 (not explained). Item 5 (vertical grid) is a separate task.
  - Resources used: GPU 11 holds, 94.5 min in total (00:20-01:55 UTC, eager, under the lock;
    budget 4 h); CPU up to 26 single-thread workers, about 22 GB resident at most; /home quota
    31 GB used of 101 GB (nothing over 1 GB written there); particle arrays and the met cache
    (18 GB) on /scratch.
  - Not done: queue item 2's ground-reflection switch; queue item 1's "both starts of decision
    0037" (the harness uses the Eulerian Gaussian start only; equivalence with the production
    start argued, not run); half-kick runs of the item-4 nights other than 17 and 19 Jan; a
    forward reference precise enough to see production's 0.5% at 128 directly; the +0.3-0.4%
    residual at 185 m with the half kick; the steady case's remaining forward dependence with
    the half kick; a chunk-based SE. Deviation: the steady case did not reproduce the effect and
    the study used the moving-h case (summary, point 8).
  - Records: `outputs/agents/A5A-SUB/<item>/` (JSON per run, spec inside; tables `*.md`);
    per-particle arrays `/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/particles/<item>/`; met
    cache `/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/met`.
  - Regenerate (from the worktree, `W`; `O=outputs/agents/A5A-SUB` of the main checkout,
    `P` the particle dir; `export PYTHONPATH=$W/src`):
    - specs: `python scripts/validation/substep/specs_item1.py > $O/item1/specs.jsonl` (also
      `specs_item2.py`, `specs_item2b.py`, `specs_item2c.py`), and
      `python scripts/validation/substep/specs_extra.py <set>` for `item2d`, `item2e`, `item2f`,
      `item2f_forward`, `more_forward`, `more_steady`, `rz010`;
    - runs: `python scripts/validation/substep/launch.py $O/<item>/specs.jsonl $O/<item> $P/<item>
      --jobs 26 --max-total 26` (CPU, one thread each);
    - tables (in `scripts/validation/substep/`): `python analyse.py $O/item1 $P/item1 --prefix
      night_b --ref 256 --forward night_f --boot 200 --json $O/item1/night_b_tables.json`;
      `python analyse.py $O/item1 $P/item1 --prefix steady_b --ref 128 --boot 0`;
      `python switches.py $O/item2 $P/item2 --json $O/item2/switches.json`;
      `python switches.py $O/item2d $P/item2d`; `python wm.py $O/<item> $P/<item> <prefix>`
      (wm06_*, wm09_production, wmconv_*, wmneut_*); `python diagnose.py $O/item1 $P/item1
      night_b 32 256`; `python mechanism.py --column fixed:376.6,0.515,-51.4`;
      `python steady_recip.py $O/item1 steady` and `$O/item2f steadyhk`;
    - item 4 (GPU, under the lock): `STOP_AFTER=02:30 scripts/validation/substep/gpu_queue.sh
      $O/item4 2024-01-25 2024-01-29 2024-01-04 2024-01-19 2024-01-02`, then
      `python scripts/validation/substep/nights_table.py $O/item4
      outputs/agents/A5/records/realmet`;
    - the half kick against the gates: `PYTHONPATH=src:scripts/validation/substep pytest -p
      halfkick_plugin tests/test_near_surface_well_mixed.py tests/test_bl_top_well_mixed.py
      tests/test_sigma_floor_gradient.py tests/test_physics.py -k 'well_mixed or floor or bl_top
      or near_surface'` (GLIDE_SLOW_TESTS=1 for the `_full` variants).
- proposed follow-ups:
  - **The half kick: a candidate, not yet a fix.** In
    `HannaScheme._integrate_vertical_substeps`, displace by (w' − ½Δ·a)·Δ, a the drift passed
    with the w' update (`drift_w`), w' stored as now. What it does (derived, mine and the
    reviewer's): it removes the leading-order stationary error. What it does not do: it is not
    second order (the other O(Δ²) local errors remain, so transients stay first order); it
    degrades where the sub-step is comparable to T_L (reviewer's steep column, Δ/T_L up to 3.75
    at 8 sub-steps: +0.12 with the half kick against +1.07 in production; measured by the
    reviewer); it leaves +0.3-0.4% at the 185 m inlet on two real nights. Evidence for it:
    closed stable, neutral and convective columns, the synthetic night, the paired real nights,
    the steady-case ratio 1.10 → 1.03 at 128. Before adoption: the A5b comparison (symmetric
    splitting, exact joint OU), transient tests (emission pulse) and interface tests in a column,
    golden fixtures, GPU parity and cost. A production version should pass the kick explicitly
    inside the loop (the plugin and harness rely on the w' update being the last tensor-drift
    call before the displacement); define which velocity the interface rule sees when
    |w'| < ½|a|Δ (the displacement and stored w' can then disagree in sign; rare, argued); and
    document that the 4σ clip acts before the correction, so the displacement velocity can
    exceed 4σ_w by ½|a|Δ (reviewer's findings 11-13).
  - The steady-case reciprocity mismatch is now a finding (summary, point 5). Open: why the
    forward run still moves +3.1% ± 2% from 32 to 128 with the half kick (the floor-set exchange
    across the top, decision 0030's first-order residual, is one candidate; argued).
  - Why the real night's 32-vs-128 error (+3.41%) is about twice the synthetic one (+1.88%):
    not explained. The half kick removes all but +0.4% of it on the real night, so the same term
    carries most of it; the size depends on the meteorology along the 12-h paths (the other
    stable nights give +1.0% to +2.7%). The +0.4% residual (TAC 185 m with the half kick) is
    open.
- reference issues: none
- incidents:
  - own: the item-2c launcher chain did not start the first time (a shell chain failed silently);
    caught from the empty log, switches smoke-tested, relaunched. No result affected.
  - own: a first estimate of the mechanism with T_Lw = 30 s everywhere over-predicted the top
    layer about 2x and was written in the progress file; replaced by `mechanism.py` with the
    scheme's own T_Lw, which matches.
  - own: I reverted the real-meteorology half-kick option believing the CUDA static path does
    not call the engine methods; reading `hanna.py` showed both paths call
    `_integrate_vertical_substeps`, and a CPU smoke run counted 5,600 adjusted calls; restored.
  - own: a draft figure for the forward run's own 128 vs 256 (+0.07% ± 1.4%, from differences of
    pooled rows) was replaced by the direct pooled value (+0.09% ± 1.22%).
  - own: the first forward half-kick runs of the steady case (`item2f`, 22:45 UTC) ran without
    the half kick: `move_kick` lived only in the coupled engine, and forward specs had
    `n_fine` 0, so the plain engine ran and the option was ignored (caught because they matched
    the production forward runs to the last digit). Records set aside in
    `item2f/invalid_no_halfkick/`, the four running 128s stopped (my PIDs), the harness now
    refuses `move_kick` without `n_fine`, and the forward runs were relaunched with
    `n_fine = n_substeps`. All other half-kick runs (items 2d, 2e, backward 2f) had `n_fine`
    128 and are valid. While stopping them, my own `pgrep -f` loop matched and killed its own
    shell (no other process affected).
  - GLIDE: the steady-case reciprocity mismatch (backward/forward 1.101 ± 0.021 at 128,
    production) is a finding, cause not established (summary, point 5).
  - own (from the review): my documents said the interface was excluded and that the half kick
    "passes the gates" as verification; the review showed the first overstated one synthetic
    case and the second is weak evidence (gate tolerances 4-10x the effect). Corrected.
  - own (from the review): I compared the half kick on 17 Jan with A5's unpaired +3.41%; the
    paired comparison replaces it. I also selected Mace Head rows when stating the convective
    sign; all rows are now listed.
  - pre-existing (from the review): `tests/test_near_surface_well_mixed.py` docstring said "At
    the default 16 sub-steps"; reworded to "At 16 sub-steps (the default until 30 Nov 2026)".
- question:
- handled:
  - in-session: 2026-12-18 task A5A-SUB assigned by the operator (Matt) through the coordinating
    session: A5a items 1-4, unattended overnight, report by 03:30 UTC 19 Dec.
