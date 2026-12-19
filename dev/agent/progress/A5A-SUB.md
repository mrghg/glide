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
    off +0.04% ± 0.04%, basal +0.08% ± 0.06%, z_ubl 10 m +0.10% ± 0.07%. The interface carries
    at most about a tenth of it; the half kick removes it. (Interface off and density drift off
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
    own sub-step error, about 0.25% at 256 (argued). For the real-meteorology night, first order
    through A5's +3.41% at 32 vs 128 would put 128 about 1.1% above the limit (derived, assumes
    p = 1).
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
    | 17 Jan (A5's record) | 168 m | +3.41% ± 0.35% (+0.94%) | — | — |

    Every stable TAC footprint is high at 32 sub-steps, by +1.0% to +2.7% (+3.4% on A5's night);
    the surface inlet is affected about as much as the 185 m one, and an inlet near h is not
    singled out (29 and 19 Jan, inlet inside h, +2.4% and +2.5%; 4 and 2 Jan, h 430 and 963 m,
    +1.5% and +1.4%). MHD at 06 UTC is negative where its column is convective (4 and 19 Jan)
    and positive where stable (25 Jan), the sign the mechanism gives (argued; a 12-h footprint
    mixes regimes). The 32/64 ratios (about 3) are first order. The 25 Jan TAC 185 m footprint is
    small (186 against 1,600-3,700) and its interval includes 0. GPU: 10 holds, 10-11 min
    (128 alone) and 6 min (32 and 64 together) per night, 00:20-01:44 UTC
    (`item4/gpu_holds.log`).
  - **The half kick on the real night (measured; diagnostic, `run_nights.py --half-kick`, which
    imports `halfkick_plugin`; 99,840 and 24,960 adjusted calls = every sub-step of the 128 and
    32 runs; record `item4/realmet_*_night20240117hk.json`).** 17 Jan, sites as above, 12 h
    back, 16 x 20,000, seed 42, 32 vs 128 with the half kick: **TAC 185 m +0.42% ± 0.18%** (95%
    +0.05 to +0.80; production on A5's record +3.41% ± 0.35%), TAC 10 m +0.13% ± 0.09%, MHD 10 m
    +0.04% ± 0.14%. The half kick removes about 88% of the real night's error at 185 m; a residual
    of +0.4% remains (2.3σ; not diagnosed). The half-kick 128 value at TAC 185 m, 3215, is 1.5%
    below A5's production 128 value, 3264 (different runs, not paired; the first-order
    extrapolation puts production's 128 about 1.1% high, derived). One GPU hold, 10.7 min,
    01:44-01:55 UTC.
- verified:
  - No change under `src/`, so the CPU suite, golden fixtures, GPU parity and graph capture are
    not affected (not rerun). `ruff format`, `ruff check` and pre-commit (gitleaks) on every
    commit. Every harness run asserts that `lpdm` is imported from this worktree.
  - Harness checks: the analysis reproduces A5's +3.41% ± 0.35% and +0.94% ± 0.21% from A5's
    records (`nights_table.py`); the closed-column production numbers match physics.md §8's
    (stable +2.2% at 32 in 0-40 m there, 32 − 128 +2.2% here); the derived profile
    (`mechanism.py`) matches the measured stable one layer by layer.
  - The half kick against the existing gates (diagnostic, `halfkick_plugin.py`, no `src/`
    change): `tests/test_near_surface_well_mixed.py`, `test_bl_top_well_mixed.py`,
    `test_sigma_floor_gradient.py` and the well-mixed tests of `test_physics.py` pass with every
    sub-step moved by w' − ½Δ·D: 41 passed, 3 skipped (the slow `_full` BL-top variants; GLIDE_SLOW_TESTS unset) in 22 min
    (`outputs/agents/A5A-SUB/fixcheck/pytest_halfkick.log`, `collected.txt`); the patch is
    exercised (15,360 adjusted calls in the stable near-surface case and the stable-top
    exchange test, `fixcheck/pytest_halfkick_verify.log`). Both sub-step paths (static and
    dynamic) call the patched engine methods, so the static/dynamic bit-identity test still
    holds.
    The three slow variants (`test_uniform_column_stays_uniform_across_the_boundary_layer_top_full`,
    GLIDE_SLOW_TESTS=1) also pass with the patch: 3 passed in 22.5 min
    (`fixcheck/pytest_halfkick_slow.log`).
- docs:
  - docs/physics.md §8, the sub-step row: where the error comes from (mechanism, derived; the
    half-kick test, measured; the interface's share). docs/VALIDATION.md §11, the sub-step
    bullet: diagnosed, with links. No new page.
- handoff:
  - Suggested PROGRESS.md "Current state" line: A5a items 1-4 (PR #103, stacked on #98): the
    stable-night sub-step error is the sub-step's first-order well-mixed error, carried by the
    drift kick within its own sub-step, not by the BL-top interface; a half-kick displacement
    removes it in synthetic columns and about 88% of it on the real 17 Jan night; a decision on
    adopting it is proposed, not made. Item 5 (vertical grid) is a separate task.
  - Resources used: GPU 11 holds, 94.6 min in total (00:20-01:55 UTC, eager, under the lock;
    budget 4 h); CPU up to 26 single-thread workers, about 22 GB resident at most; /home quota
    31 GB used of 101 GB (nothing over 1 GB written there); particle arrays and the met cache
    (18 GB) on /scratch.
  - Not done: a half-kick run of the item-4 nights other than 17 Jan; a forward reference
    precise enough to see production's 0.5% at 128 directly; the +0.4% residual with the half
    kick on the real night; the steady case's remaining forward dependence with the half kick.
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
  - **A decision on the displacement within a sub-step** (the fix, described, not made): in
    `HannaScheme._integrate_vertical_substeps`, displace by (w' − ½Δ·a)·Δ, where a is the
    drift passed with the w' update (`drift_w`), and keep the stored w' as now. Evidence above:
    it removes the sub-step dependence in stable, neutral and convective closed columns and on
    the synthetic night, flips sign at a full kick removed, passes the existing well-mixed,
    BL-top (fast and slow) and σ-floor gates, and brings the steady case's backward/forward
    ratio from 1.10 to 1.03 ± 0.02 at 128. Open before adopting it: how it interacts with the
    TPM interface's remainder flight and with the ground reflection (tests pass; not analysed),
    the small convective 0-10 m residual (+0.4% at 32), golden fixtures and GPU parity (the
    default path changes), and whether the default count of 32 can then come down (cost).
  - The steady case (receptor 17 m above a held stable h): backward/forward 1.215 ± 0.023 at
    32 and 1.101 ± 0.021 at 128 in production; 1.059 ± 0.020 and 1.029 ± 0.019 with the half
    kick (`item2f/steady_recip.md`, measured; backward 2 x 25k, forward 4 x 25k, independent
    seeds). Most of the production mismatch is the same term in the forward (upward) run; the
    forward half-kick run still moves +3.1% ± 2% from 32 to 128 (the floor-set exchange across
    the top, decision 0030's first-order residual; argued).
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
  - GLIDE: none found. The steady case's backward/forward mismatch is recorded under follow-ups,
    not as an error.
- question:
- handled:
  - in-session: 2026-12-18 task A5A-SUB assigned by the operator (Matt) through the coordinating
    session: A5a items 1-4, unattended overnight, report by 03:30 UTC 19 Dec.
