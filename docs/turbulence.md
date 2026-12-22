# Turbulence

The turbulence scheme's job is narrow and well defined: given a particle's
position and the local meteorology, return the velocity variance $\sigma_i^2$ and
Lagrangian timescale $T_{Li}$ for each component. Everything else — the
Ornstein–Uhlenbeck update, the well-mixed drift, ground reflection, the backward
sign convention — is the model core, described in [physics.md](physics.md).

GLIDE's production scheme is `hanna_1982`: Hanna (1982) boundary-layer profiles
in three stability regimes, a gradient-Richardson closure above the boundary
layer, and an optional unresolved-mesoscale "meander" process. Coefficients and
conventions follow **FLEXPART v11**, so that GLIDE's dispersion is directly
comparable to a reference the field already trusts. The equations were
reimplemented from the primary literature; no FLEXPART source is included (see
[NOTICE](../NOTICE)).

**Contents**

1. [The scheme interface](#1-the-scheme-interface)
2. [How a profile is assembled](#2-how-a-profile-is-assembled)
3. [Stability classification](#3-stability-classification)
4. [Boundary-layer profiles](#4-boundary-layer-profiles)
5. [The Lagrangian-timescale floors](#5-the-lagrangian-timescale-floors)
6. [Above the boundary layer](#6-above-the-boundary-layer)
7. [Meander: unresolved mesoscale motion](#7-meander-unresolved-mesoscale-motion)
8. [The legacy surface-layer override](#8-the-legacy-surface-layer-override)
9. [Configuration](#9-configuration)
10. [References](#10-references)

---

## 1. The scheme interface

`TurbulenceScheme` (`src/lpdm/turbulence/base.py`) is a small ABC with a
name-keyed registry, so a scheme is selected by string in the run YAML and
inherits the runtime's machinery — sub-stepping, per-window field caching, GPU
graph capture — with no bespoke plumbing:

```python
class TurbulenceScheme(ABC):
    name: ClassVar[str]

    def required_met_keys(self) -> tuple[str, ...]: ...
    def initialize_state(self, n_particles, *, device, dtype) -> TurbulenceState: ...
    def step(
        self, particles, state, met_window, t_alpha, dt_seconds, active_mask, engine
    ) -> tuple[Tensor, TurbulenceState]: ...
```

`required_met_keys` is cross-checked against the meteorology reader at startup,
so a scheme asking for a field the store does not have fails loudly rather than
silently defaulting.

Two schemes are registered:

| Name | Role |
| --- | --- |
| `hanna_1982` | Production. State `{u', v', w'}`, plus `{u_m, v_m}` with meander enabled. Requires `t`, `ustar`, `shf` beyond the baseline. |
| `placeholder_constant_ou` | Regression pin only. Vertical OU with fixed $T_L = 300$ s, $\sigma_w^2 = 1\ \mathrm{m^2\ s^{-2}}$, no horizontal turbulence, no drift. Requires no meteorology. Used to isolate runtime plumbing from physics in a few end-to-end tests. |

The physics itself lives in **standalone free functions** —
`in_bl_sigma_TL`, `obukhov_length`, `free_trop_diffusivity`,
`brunt_vaisala_squared` and so on — deliberately, so each can be unit-tested
against literature values in isolation. Graph capture wraps the *assembled*
per-step call; it never inlines these away.

---

## 2. How a profile is assembled

`_column_turbulence(z)` returns
$(\sigma_u, \sigma_v, \sigma_w, T_{Lu}, T_{Lv}, T_{Lw})$ at any height, for
every particle at once. It is callable at arbitrary
$z$ because the well-mixed drift finite-differences $\sigma_w$ through the
profile (`_column_sigma_w`, which evaluates $\sigma_w$ alone and can be told
which side of $h$ to use: the drift's stencil never crosses $h$, decision
0028, [physics.md §3.3 and §5](physics.md)). The order of operations matters:

```
1. Boundary-layer profile        in_bl_sigma_TL(z, h, u*, w*, h/L, lat)
                                 → stable / neutral / unstable, selected per particle
2. Surface-layer override        z < 0.1h        [OFF by default]
3. FLEXPART T_L floors           T_Lu,T_Lv ≥ 10 s ; T_Lw ≥ 30 s
4. Free-troposphere override     z > h           Richardson closure
5. Numerical floors              σ ≥ 1e-3 m/s ; T_L ≥ 1 s
```

The σ floor is not only numerical at a stable boundary-layer top: there the
profile $1.3u_\ast(1 - z/h)$ falls below it in a layer
$\sigma_{\min}h/(1.3u_\ast)$ deep (under 1 m in 44% of stable ERA5 columns
over Europe), and it sets the turbulent exchange across $h$ (§6, decision
0030). The drift's $\partial\sigma_w^2/\partial z$ is the analytic derivative of
the floored profile (zero where the floor binds) for a boundary-layer particle
whose ±1 m stencil is cut at $h$ or touches the floor, and the stencil
everywhere else ([physics.md §3.3](physics.md), `in_bl_dsigw2_dz`).

Step 3 comes **before** step 4 deliberately. The free-troposphere closure derives
$(\sigma_w, T_{Lw})$ as a *pair* satisfying $K_z = \sigma_w^2 T_{Lw}$; flooring
its $T_L$ afterwards would silently change the diffusivity it was constructed to
represent. FLEXPART likewise floors only inside its boundary-layer routine.

All three regime branches are evaluated for every particle and combined with
`torch.where` rather than branching. On a GPU this is faster than the data-
dependent control flow it replaces, and it is a prerequisite for graph capture.

The sampling height is $z_{\mathrm{eval}} = \max(z, 2\ \mathrm{m})$ — the
unresolved basal layer described in [physics.md §5](physics.md#5-boundary-conditions).

**The boundary-layer depth is held within limits.** The depth $h$ interpolated
from the meteorology is replaced by
$\min(\max(h, h_{\min}), h_{\max})$ before anything uses it: the regime
selection ($h/L$), $w_\ast$, every profile and timescale, and the test
$z > h$ for the free troposphere. $h_{\min}$ and $h_{\max}$ are
`turbulence.boundary_layer_depth_min_m` and `_max_m`, fixed when the scheme is
built (the same constants on both step paths, and to the compiled step). The
defaults, 50 m and no maximum, are GLIDE's long-standing behaviour. The
validation runs set 100 m and 4,500 m, the values FLEXPART (`hmixmin`,
`hmixmax`) and NAME (`Min B L Depth`, `Max B L Depth`) use in the reference
runs ([reference-runs.md](reference-runs.md) §7;
[decision 0024](../dev/decisions/0024-boundary-layer-depth-limits-and-meander-timescale.md)).

---

## 3. Stability classification

The regime follows the ratio of boundary-layer depth to Obukhov length.

$$
L \ =\  -\ \frac{u_\ast^3\  T_v\  \rho\  c_p}{\kappa\  g\  H}
\qquad
w_\ast \ =\  \left(\frac{g\  h\  H}{T\  \rho\  c_p}\right)^{1/3}
$$

with $\kappa = 0.4$, $c_p = 1005\ \mathrm{J\ kg^{-1}K^{-1}}$,
$g = 9.80665\ \mathrm{m\ s^{-2}}$, $\rho = p_s/(R_d T)$, and $h$ the
boundary-layer depth. $T$ is the temperature at the lowest model level, used as a
surface proxy; $T_v$ is approximated by $T$ (the humidity correction is small and
deferred). $w_\ast$ is set to zero wherever $H \le 0$, where it is undefined.

$H$ is the **upward** sensible heat flux. This is worth stating loudly, because
ERA5 stores the opposite: ECMWF's convention is positive *downward*, so a daytime
upward flux is stored negative. GLIDE negates on read. Getting this wrong inverts
the stability classification on every real met field — which is exactly what
happened before the 2026-07-02 audit, and it is the single easiest thing to get
wrong when preparing meteorology from a non-ERA5 source (see
[met_schema.md](met_schema.md)).

$$
\begin{aligned}
h/L > 1 &\quad\Rightarrow\quad \text{stable} \cr
-1 \le h/L \le 1 &\quad\Rightarrow\quad \text{neutral} \cr
h/L < -1 &\quad\Rightarrow\quad \text{unstable / convective}
\end{aligned}
$$

$L \to \pm\infty$ (hence $h/L \to 0$, neutral) wherever $|H|$ falls below a
numerical threshold. Thresholds match FLEXPART's defaults.

---

## 4. Boundary-layer profiles

Throughout, $\zeta = z/h$ and $u_\ast$ is friction velocity. Note two things that
are easy to misread: $\sigma_v$ tracks $\sigma_w$ (both $1.3u_\ast$), **not**
$\sigma_u$; and the three $T_L$ components differ from one another in the stable
regime but not the neutral one.

### Stable — Hanna (1982) Eqs. 7.19–7.24

$$
\sigma_u = 2.0\ u_\ast(1-\zeta),
\qquad
\sigma_v = \sigma_w = 1.3\ u_\ast(1-\zeta)
$$

$$
T_{Lu} = 0.15\ \frac{h}{\sigma_u}\ \zeta^{1/2},
\qquad
T_{Lv} = 0.07\ \frac{h}{\sigma_v}\ \zeta^{1/2},
\qquad
T_{Lw} = 0.10\ \frac{h}{\sigma_w}\ \zeta^{0.8}
$$

The $\sigma$ profiles are **linear** in $(1-\zeta)$, not $(1-\zeta)^{3/4}$ — a
form that appears in some secondary references and was corrected here against
FLEXPART v11.

Each timescale divides by **its own** $\sigma$. That is easy to lose: the
coefficient ratio $0.07/0.15 = 0.467$ tempts you to write
$T_{Lv} = 0.467\ T_{Lu}$, but since $\sigma_u = 2.0\ u_\ast(1-\zeta)$ and
$\sigma_v = 1.3\ u_\ast(1-\zeta)$ that leaves $T_{Lv}$ short by
$\sigma_v/\sigma_u = 0.65$ at every height. GLIDE had exactly that error until
2026-08-17; `test_in_bl_stable_timescales_match_hanna` now pins all three
components against the published equations.

### Neutral — Hanna (1982) Eqs. 7.25–7.27

$$
\sigma_u = 2.0\ u_\ast\ e^{-3|f|z/u_\ast},
\qquad
\sigma_v = \sigma_w = 1.3\ u_\ast\ e^{-2|f|z/u_\ast}
$$

$$
T_{Lu} = T_{Lv} = T_{Lw} = \frac{0.5\ z}{\sigma_w\left(1 + 15|f|z/u_\ast\right)}
$$

Note the differing Ekman-decay exponents, $3|f|$ for $\sigma_u$ against $2|f|$ for
the other two.

In both the stable and neutral regimes $u$ is the **along-wind** component and
$v$ the **cross-wind** one. Whether GLIDE applies them along and across the wind
or east and north is `horizontal_frame` (§9; [physics.md](physics.md) §3.4,
decision 0032).

$f = 2\Omega\sin\phi$ is the true per-latitude Coriolis parameter (FLEXPART
hardcodes $10^{-4}\ \mathrm{s^{-1}}$), but taken in **absolute value**, floored at
$10^{-5}$. Without the absolute value the decay exponents change sign in the
Southern Hemisphere and $\sigma$ *grows* with height; without the floor the
equator degenerates.

### Unstable / convective — Caughey (1982) Eq. 4.15; Ryall & Maryon (1998); Hanna (1982) Eq. 7.17

$$
\sigma_u = \sigma_v = u_\ast\left(12 - 0.5\ \frac{h}{L}\right)^{1/3}
$$

$$
\sigma_w = \sqrt{\ 1.2\ w_\ast^2\ (1 - 0.9\zeta)\ \zeta^{2/3} \ +\  (1.8 - 1.4\zeta)\ u_\ast^2\ }
$$

$$
T_{Lu} = T_{Lv} = 0.15\ \frac{h}{\sigma_u}
$$

$T_{Lw}$ is piecewise, tested in the order shown:

$$
T_{Lw} =
\begin{cases}
\dfrac{0.10\ z}{\sigma_w\left(0.55 - 0.38\ |z/L|\right)} & |z/L| < 1 \quad \text{(near-surface)} \cr[2.2ex]
\dfrac{0.59\ z}{\sigma_w} & \zeta < 0.1 \quad \text{(shallow)} \cr[2.2ex]
0.15\ \dfrac{h}{\sigma_w}\left(1 - e^{-5\zeta}\right) & \text{otherwise (bulk mixed layer)}
\end{cases}
$$

The two $\sigma_w$ contributions are the convective ($w_\ast$) and shear ($u_\ast$)
scalings: near the surface the second dominates, in the mid mixed layer the
first.

**Height-varying $\sigma_u$, $\sigma_v$.** In the stable and neutral regimes
$\sigma_u$ and $\sigma_v$ fall with height. After every sub-step's vertical
displacement the scheme rescales $u'$ and $v'$ by
$\sigma(z_{\rm new})/\sigma(z_{\rm old})$, each by its own $\sigma$, the exact
integral of Thomson's well-mixed term $u'w'\,\partial_z\ln\sigma_u$ for these
independent Gaussian components (decision 0035, [physics.md](physics.md)
§3.3). It reuses the profile evaluations the sub-steps make anyway. The private
switch `HannaScheme._no_horizontal_gradient_correction` turns it off for A/B
comparisons (the behaviour before 0035, and FLEXPART's).

---

## 5. The Lagrangian-timescale floors

$$
T_{Lu},\ T_{Lv} \ge 10\ \mathrm{s}, \qquad T_{Lw} \ge 30\ \mathrm{s}
$$

These are FLEXPART v11's floors, and they are on by default
(`turbulence.flexpart_tl_floors`). They are not cosmetic.

Every $T_{Lw}$ formula above vanishes as $z \to 0$. The vertical diffusivity is
$K = \sigma_w^2 T_{Lw}$, so an unfloored $T_{Lw}$ collapses $K$ in the lowest
metres and **traps particles there**. In a backward run, trapped particles
accumulate residence time next to the receptor, which inflates the near-field
surface footprint — which in turn over-estimates the inferred enhancement.

This was measured, not theorised. GLIDE's v2 validation over-estimated mean CH₄
enhancements, worst at polluted low-inlet sites, on stable nights: near-surface
$K$ was running 3–8× below FLEXPART's. Turning the floors on was the fix.

The floor also bounds the sub-step ratio in the boundary layer: with
$T_{Lw} \ge 30$ s, a sub-step of $\Delta t/n$ is at most $\Delta t/(30n)$ of
$T_{Lw}$ there, 0.0625 at the default $n = 32$ and $\Delta t = 60$ s
([physics.md](physics.md) §6). Above the boundary layer there is no such floor;
`runtime.substep_exceedance` in `run_metadata.json` reports how often the sub-step is long
compared with $T_{Lw}$ there.

Set `flexpart_tl_floors: false` only to reproduce legacy A/B comparisons; it
reverts to a 1 s floor.

---

## 6. Above the boundary layer

For $z > h$, the boundary-layer scalings do not apply and GLIDE uses a
first-order **gradient-Richardson closure** built from the meteorology's own
vertical structure:

$$
\theta = T\left(\frac{p_0}{p}\right)^{\kappa},\quad \kappa = R_d/c_p
\qquad
N^2 = \frac{g}{\theta}\frac{\partial\theta}{\partial z}
\qquad
S^2 = \left(\frac{\partial u}{\partial z}\right)^2 + \left(\frac{\partial v}{\partial z}\right)^2
$$

$$
\mathrm{Ri} = \frac{N^2}{S^2},
\qquad
\ell = \frac{\kappa z}{1 + \kappa z/\lambda},\quad \lambda = 100\ \mathrm{m}
$$

$$
F(\mathrm{Ri}) =
\begin{cases}
\sqrt{1 - 16\ \mathrm{Ri}} & \mathrm{Ri} < 0 \quad\text{(unstable; rare aloft)}\cr[1ex]
\left(1 - \mathrm{Ri}/\mathrm{Ri}_c\right)^2 & 0 \le \mathrm{Ri} < \mathrm{Ri}_c \cr[1ex]
0 & \mathrm{Ri} \ge \mathrm{Ri}_c = 0.25 \quad\text{(sub-critical, laminar)}
\end{cases}
$$

$$
K_z = \mathrm{clamp}\left(\ell^2 \left|\frac{\partial \mathbf{U}}{\partial z}\right| F(\mathrm{Ri}),\ \ 0.1,\ \ 50\right)\ \mathrm{m^2\ s^{-1}}
$$

which is then split into the $(\sigma_w, T_{Lw})$ pair the Langevin equation
needs, using the buoyancy timescale:

$$
T_{Lw} = \mathrm{clamp}\left(\frac{0.5}{N},\ 1,\ 1000\right)\ \mathrm{s}
\quad\text{(100 s where } N^2 \le 10^{-6}\ \mathrm{s^{-2}}\text{)},
\qquad
\sigma_w = \sqrt{K_z / T_{Lw}}
$$

Horizontal free-troposphere turbulence is treated as isotropic with the vertical,
$\sigma_u = \sigma_v = \sigma_w$; the *horizontal* spread that actually matters
aloft comes from the meander process (§7), which runs at all altitudes.

**The $K_z$ floor of $0.1\ \mathrm{m^2\ s^{-1}}$ is load-bearing.** The scheme
this replaced used fixed constants ($\sigma = 0.1\ \mathrm{m\ s^{-1}}$,
$T_L = 100$ s, so $K \approx 1\ \mathrm{m^2\ s^{-1}}$), and that was a one-way
trap: a particle that left the boundary layer was effectively frozen and could
never mix back down, starving the surface footprint. A background floor
guarantees the free troposphere is never fully still.

The vertical gradients are central differences over the model levels using the
**true 3-D geopotential heights**, not the bounding-box-mean level array — so
they are correct per column even where the terrain varies sharply. The pressure
$p$ in $\theta$ is likewise **each column's own** pressure at each level
(`HourlyMetTensors.pressure_hpa`: on model levels the hydrostatic
reconstruction of decision 0010; on pressure levels the level pressure,
regridded with the column onto the AGL levels), at the window midpoint like
$T$. Until decision 0025 it was the met domain's area-mean pressure of each AGL
level, which over high ground put the wrong pressure into $\theta$. Because $N^2$
is a small difference of $\partial_z \ln T$ and $\kappa\,\partial_z \ln p$, that
mattered: $N^2$ was 5–55% too low between 0.5 and 10 km over the Jungfraujoch
(31 Dec 2023 12 UTC), and a release there lost 18% of its 0–40 m sensitivity
when it was corrected (seed-to-seed noise 0.5%; decision 0025). The resulting
$\sigma/T_L$ fields are built once per meteorology hour on the grid, then
interpolated trilinearly to each particle above the boundary layer.

**The jump at $h$.** Nothing makes the closure meet the boundary-layer profile
at $h$: in a convective boundary layer $\sigma_w$ drops from about 0.7 to
0.05 m s⁻¹ there, in a stable one it rises from the profile's 1 mm s⁻¹ floor
to the closure's value. GLIDE does not smooth the jump. It treats $h$ as an
interface (decision 0028, [physics.md §5](physics.md)): the drift is differenced on each
side separately, a particle crossing $h$ inside a sub-step is transmitted with
probability $\min(1, \sigma_{wB}/\sigma_{wA})$ ($w'$ scaled by the ratio of
the $\sigma_w$ on the two sides; $u'$, $v'$ by the sub-step rescale
$\sigma(z_{\rm new})/\sigma(z_{\rm old})$ of decision 0035, which contains the
jump) or reflected, and velocities are carried as $u'/\sigma$ across outer
steps so that a moving $h$ rescales them. The $\sigma$
on each side of $h$ come from `_interface_sigmas`, once per outer step.

**At a stable $h$ the floor is the exchange.** There $\sigma_w$ just below $h$
is the floor, 1 mm s⁻¹, and the interface passes $\sigma_{\min}/\sqrt{2\pi}$
(0.4 mm s⁻¹) each way; that resistance dominates the exchange between the
free troposphere and the boundary layer, so the exchange scales with
$\sigma_{\min}$ below about 10⁻² m s⁻¹ (0.11×, 1× and 6× at 10⁻⁴, 10⁻³ and
10⁻², measured). FLEXPART has no such exchange: it reflects at $h$, has no
vertical turbulence above it, and floors at 10⁻⁶. The floor value (10⁻³ now)
and the options for it are an open question in decision 0030.

The air density of the well-mixed density drift ([physics.md §3](physics.md)),
$\rho = p/(R_d T)$, and its vertical gradient are built the same way: once per
window on the grid, from each column's own pressure and the local $T$, with
$\partial\rho/\partial z$ differenced on the true per-column heights
(`HannaScheme._density_fields`, decision 0025).

---

## 7. Meander: unresolved mesoscale motion

The scheme above parameterises three-dimensional turbulence (small eddies) and
the resolved wind carries grid-scale advection. Between them is a gap: quasi-2-D
mesoscale motions *larger* than turbulent eddies but *smaller* than the
meteorology grid resolves. Neglecting them under-disperses the plume
horizontally.

GLIDE follows the Maryon (1998) "meandering" scheme that NAME originated and
FLEXPART adopted — an **independent** horizontal OU process layered on top of the
Hanna $u'/v'$ turbulence, applied at all altitudes. Two things differ from
FLEXPART v11. FLEXPART's term is **off by default** there (`LTURBULENCE_MESO = 0`,
"recommended"; its source says only that it "is found to give issues"), and when
on it also perturbs the vertical velocity, which GLIDE's does not. The
validation plan (Tier 2) sets out how the term is tested given that.

$$
\sigma_{m,i} = C_m \cdot \mathrm{std}_{\text{local}}(U_i), \quad i \in \lbrace u, v\rbrace
\qquad
\tau_m = \tfrac{1}{2}\ \Delta t_{\text{met}}
$$

$\mathrm{std}_{\text{local}}$ is the standard deviation of the grid-scale wind
component over the $(2r+1)^2$ horizontal neighbourhood of the particle (default
$r=1$, a 3×3 stencil), computed per level and interpolated to the particle. The
assumption is that grid-scale wind variability carries information about the
sub-grid variability. $C_m$ is FLEXPART's `turbmesoscale`, default 0.16. The
timescale is half the input-field interval, on the reasoning that linear
interpolation between fields already recovers about half of the sub-interval
variability. Unless `timescale_seconds` is set, GLIDE takes $\Delta t_{\text{met}}$
from the store (the spacing of its time coordinate) when the run starts and fixes
$\tau_m$ for the run: 1800 s on hourly ERA5, 5400 s on 3-hourly fields such as
the UM's
([decision 0024](../dev/decisions/0024-boundary-layer-depth-limits-and-meander-timescale.md)).

**The exact answer it is tested against.** With a uniform $\sigma_m$ and $\tau_m$
and nothing else moving the particles, each horizontal displacement $X$ is the
integral of an Ornstein–Uhlenbeck velocity. From rest ($u_m = 0$ at $t = 0$):

$$
\mathrm{Var}\ X(t) = 2\sigma_m^2\tau_m^2\left[\frac{t}{\tau_m}
- 2\left(1 - e^{-t/\tau_m}\right) + \frac{1}{2}\left(1 - e^{-2t/\tau_m}\right)\right]
$$

which grows as $2\sigma_m^2 t^3/(3\tau_m)$ for $t \ll \tau_m$ and as
$2\sigma_m^2\tau_m t - 3\sigma_m^2\tau_m^2$ (diffusion with
$K = \sigma_m^2\tau_m$) for $t \gg \tau_m$. GLIDE's step updates the velocity
exactly, $u_k = a\ u_{k-1} + \sigma_m\sqrt{1 - a^2}\ \eta_k$ with
$a = e^{-\Delta t/\tau_m}$, then moves by $u_k\Delta t$, so after $n$ steps

$$
\mathrm{Var}\ X_n = \Delta t^2\sigma_m^2\ \frac{1 - a^2}{(1 - a)^2}\sum_{m=1}^{n}\left(1 - a^m\right)^2
$$

which differs from the continuous form by less than $2\Delta t/t$. The Tier 0
test (`test_meander_alone_gives_the_exact_ou_displacement_variance`,
`tests/test_hanna.py`) runs the scheme's step on both paths with a fixed
$\sigma_m = 1\ \mathrm{m\ s^{-1}}$, $\tau_m = 1800$ s, $\Delta t = 60$ s and
everything else off, and matches the discrete form to sampling noise
(20,000 particles) from $t = \tau_m/6$ to $12\tau_m$.

Resolution dependence falls out for free: a finer meteorology grid has smaller
wind differences between neighbouring cells, hence a smaller $\sigma_m$, because
more of the mesoscale is already resolved. That is the behaviour NAME's
resolution-dependent meander is designed to have, without a hand-tuned
per-resolution constant.

The process has **no drift term** and symmetric forcing, so unlike the vertical
drift it needs no backward sign flip. Leaving out the drift is an approximation:
$\sigma_m$ varies in the horizontal, and without a correction particles can
slowly collect where it is small. By default the state $(u_m, v_m)$ starts at
zero; `stationary_start: true` starts it from $N(0, \sigma_m^2)$ (what the zero
start costs, and the option, are below).

**In the step** (both execution paths, and the scheme's forward mode). The state
is $u_m, v_m$ (east, north; m s⁻¹), one pair per particle; nothing else is carried
for the meander: no $\sigma$ carry (unlike $u', v', w'$, decision 0028) and no
drift, so when $\sigma_m$ at the particle changes the velocity keeps its value and
relaxes towards the new $\sigma_m$ over $\tau_m$. Once per outer step, after the
turbulence sub-step loop, $\sigma_{m,u}$ and $\sigma_{m,v}$ are interpolated
(trilinear) to the particle's position at the start of the turbulence part of the
step, after the step's mean advection and before the sub-steps' displacements,
with the height clamped to `z_ubl_m`; the velocity is updated as above with $\eta$
from the default generator; the particle moves by $\mp u_m\Delta t$ (− backward).
$\sigma_m$ comes from the met window's midpoint fields and is cached per window,
so it varies in space and is piecewise constant in time. $\tau_m$ is one number
for the run. A particle not yet released keeps its state unchanged. For a uniform
$\sigma_m$ each component is stationary at $N(0, \sigma_m^2)$ with
autocorrelation $e^{-|t|/\tau_m}$, and the process is time-reversible; where
$\sigma_m$ varies, a particle's velocity variance is an exponentially weighted
average of $\sigma_m^2$ along its recent path, not the local value.

**How large that effect is (Tier 0 meander test, part 2; task A03).** Particles
spread evenly in area over the EUR box (30° W – 40° E, 32 – 72° N) at 50 m,
1 km and 5 km, moved by nothing but the meander term for 10 days backward from
2 January 2019 00 UTC on hourly ERA5 (`scripts/validation/a03/meander_evenness.py`,
GH200, 49 million particles, 3 min). Two replicas with independent positions and
draws separate the systematic unevenness (what they share) from particle noise
(what they do not). Over interior cells, as the standard deviation of
final/initial count − 1:

| Height | $\sigma_m$ mean (99th pct.) | 0.25° cells, 183 particles: systematic / noise | 1° cells, 2,925 particles: systematic / noise |
| --- | --- | --- | --- |
| 50 m | 0.087 (0.24) m s⁻¹ | 1.9% / 5.9% | 0.75% / 0.86% |
| 1 km | 0.099 (0.24) m s⁻¹ | 1.7% / 6.2% | 0.57% / 0.91% |
| 5 km | 0.096 (0.18) m s⁻¹ | 0.8% / 6.2% | 0.35% / 0.90% |

The systematic part is real and is the missing drift: its pattern matches the
diffusion-limit prediction $\delta\rho/\rho \approx t\ \nabla^2 \bar K$ with
$K = \sigma_m^2\tau_m$ (regression slope 0.7–0.9). At these particle densities it
is below the particle noise everywhere; it would equal the noise at about 1,800
particles per 0.25° cell at 50 m. The term itself is small in this field: with
$\sigma_m \approx 0.09\ \mathrm{m\ s^{-1}}$ the 10-day RMS meander displacement is
about 5 km.

**Decision (Matt Rigby, 24 Nov 2026): no drift term in v1.** The effect is
recorded as a known approximation (`docs/physics.md`, approximations table) and
left uncorrected: below particle noise at the validation's particle counts, and a
correction would change the physics before the freeze for an effect under the
noise floor. Revisit if dense-cloud uses (many releases averaged per cell) need it.

**What the zero start costs (task MEANDER, 18 Dec 2026).** The turbulent
velocities of a released particle are drawn from their local distribution
(decision 0037); the meander velocities start at zero and reach
$N(0, \sigma_m^2)$ over $\tau_m$. For a uniform $\sigma_m$ the displacement
variance of a particle whose meander starts from the stationary distribution is
$2\sigma_m^2\tau_m^2\left[t/\tau_m - (1 - e^{-t/\tau_m})\right]$, and the
from-rest form above is that less

$$
(\sigma_m\tau_m)^2\left(1 - e^{-t/\tau_m}\right)^2
$$

(*derived*). For a uniform $\sigma_m$ the zero start therefore makes the plume
too narrow, in each horizontal direction, by a variance that grows to
$(\sigma_m\tau_m)^2$ within a few $\tau_m$ and then stays (that it stays on real
meteorology, where $\sigma_m$ varies along the path, is *argued*): a length $\sigma_m\tau_m$ of 0.18 km at
$\sigma_m = 0.1\ \mathrm{m\ s^{-1}}$ and 0.81 km at $0.45\ \mathrm{m\ s^{-1}}$
on hourly meteorology. In the January 2024 EUROPE store $\sigma_m$ has a median
of 0.06–0.09, a 99th percentile of 0.37–0.46 and a maximum of 1.2–1.7 m s⁻¹
between 10 and 700 m (`scripts/validation/meander_start/sigma_m_stats.py`).

*Measured* (task MEANDER, with the stationary start as a test-only attribute that
is now the option below: the velocities start from $N(0, \sigma_m^2)$ with
$\sigma_m$ at the particle at its first step), same seed and same other random
draws as the zero start:

- **Forward against backward, prescribed uniform $\sigma_m$**
  (`tests/test_reciprocity_meander.py`,
  `scripts/validation/meander_start/run_synthetic.py`; steady 5 m s⁻¹ wind,
  surface sources 11–19 km upwind of the receptor, 32 sub-steps, GPU; three
  cases: a 5–15 m inlet in a stable layer, and a 5–15 m and a 650–750 m inlet in
  unstable air). A source 58 km wide across the wind does not see the start
  (paired change within 0.2%). Rows of cells 2.8 km wide do. At 0.45 m s⁻¹ the
  zero start is 7–11% too high in the row under the plume axis and 21–47% too
  low in the rows either side, against a forward run whose meander is
  stationary; the stationary start is within −3 to +2% of that forward run.
  The same rows differed from the forward by −6 to +3% with no meander at all,
  so in that harness the stationary start was verified only to that. MEANDERFIX
  traced that residual to two known properties of the model (the column read
  after each step's advection, and the point release's step lattice; below and
  VALIDATION.md §3), which the corrected harness copies into the forward
  reference; with it the stationary start puts every row of `near` at 0.45 m s⁻¹
  at the case's common offset.
  At 0.1 m s⁻¹ the stationary start lowers the axis row by 0.5–0.7% and raises
  the rows either side by 6% in the unstable cases, and changes nothing in the
  stable one, whose plume is narrower than the row. The cross-wind fractions
  follow the variance above (stable case at 0.45 m s⁻¹, axis row: 0.907 derived
  and 0.903 measured from rest, 0.819 and 0.817 stationary). In the first 5 km
  at 0.45 m s⁻¹ the wide source also changes, by up to 1.5%: velocities that
  differ between particles from the first step spread the arrivals along the
  wind, and in the stable case they also remove an aliasing of the cell edges
  against the 300 m spacing that the particles keep there
  ([physics.md](physics.md), known limitations: single crossings).
- **Real meteorology, paired runs** (`scripts/validation/meander_start/run_real_pairs.py`;
  Mace Head 10 m and Tacolneston 185 m, a night and a day hour, January 2024,
  five or six paired samples of 100,000 particles per release; 0–40 m footprint
  summed over ages).
  - *Sums over rings of cells around the receptor* hide most of the change,
    because the cells under the plume's axis and those beside it change in
    opposite senses. On the output grid of the shipped configurations (cells of
    about 23 × 26 km) every ring is within 0.2% on 15 January ($\sigma_m$ 0.08–0.19 m s⁻¹);
    the largest change is +0.49% ± 0.04%, in Tacolneston's own cell on the
    night of the month's largest $\sigma_m$ there (5 January: 0.45–0.68 m s⁻¹ in
    1.8–4.9 m s⁻¹ of wind).
  - *Single cells of the shipped grid*: on that night the twelve cells holding
    40% of Tacolneston's footprint change by 2.0% root mean square (standard
    errors 0.3%), about −1% along the plume and up to +6.2% ± 0.3% beside it.
    The day's other three releases, and 15 January in blocks of 25 km, show at
    most 0.35% beyond their noise.
  - *Single cells of 2.8 km*: on 15 January the cells with at least 0.5%
    of the footprint change by 1.0–1.5% root mean square at three of the four
    releases (0.3% at the fourth), and single cells by up to 5%.

So the zero start costs little on cells of tens of kilometres at ordinary
$\sigma_m$, and one to several per cent per cell where the cells or the plume are
not much wider than $\sigma_m\tau_m$: on kilometre-scale grids, and on the
shipped grid when $\sigma_m$ is large and the plume narrow. The real-meteorology
numbers rest on two dates and one seed per date and grid (five members of one
run, whose standard errors have 4 degrees of freedom; members of one GPU run
were checked to be independent samples by the independent review, see
VALIDATION.md). The tables are in
[VALIDATION.md §3](VALIDATION.md#how-the-meander-velocities-start--test_reciprocity_meanderpy).

**The option `stationary_start` (task MEANDERFIX, 19 Dec 2026; proposed
[decision 0040](../dev/decisions/0040-stationary-meander-start.md)).**
`turbulence.meander.stationary_start: true` starts each released particle's
meander velocities from $N(0, \sigma_m^2)$; the default, false, keeps the zero
start and every output unchanged. It follows decision 0037's conventions.
`initialize_state` stores standard normals $\xi$ in $u_m, v_m$ and marks the
particle unstarted; the particle's first active step, which starts at its
release node (decision 0036), replaces $\xi$ by $\xi \sigma_m$ with the
$\sigma_m$ that step interpolates for its own meander update (at the advected
position), before the update, and clears the mark. Each release's $\xi$ come
from a stream of that release's own, numpy PCG64 seeded by `SeedSequence(run
seed, spawn_key=(101, release_idx))`, Box–Muller from the raw outputs, its
particles in generation order, so a release's start does not depend on its
batch, its companions or a reused scheme object; no draw is taken from torch's default
generators (the turbulent start and the step noise), the stream shares no state
with the release-time generators, and a run with the option on and the same
seed's run with it off share every other draw. It works on both execution paths
(on the compiled one the mark is one more input of the captured step) and in the
scheme's forward mode.
*Measured* (MEANDERFIX):
- With the option off, the CPU smoke golden is bit-identical and the compiled CUDA
  one passes (0 cells differing).
- Through the run path in uniform meteorology, the meander displacement matches
  the discrete OU variance of the configured start within 0.2% (200,000 particles,
  s.e. 0.22%), with the option on and off.
- The corrected forward/backward harness puts every row of the `near` case at
  σ_m = 0.45 m s⁻¹ at the case's common offset with the option on (−0.84% to
  −0.86%; one seed). With the zero start the axis is +8.3% and the flank −22.8%.
  That harness makes the forward reference read the column fields where the
  backward does (after each step's advection: the step's start, backward), so it
  no longer tests the resulting error of order $U\Delta t \cdot \partial h/\partial x$,
  which production runs carry (HXREC open issue 2); a centred read is a
  follow-up, not done.
- On four January 2024 nights some inversion quantities change systematically,
  with a sign that varies by site and night: on 5 January the British Isles box
  by +0.319% ± 0.036% for Tacolneston and −0.088% ± 0.012% for Mace Head; on the
  other nights every quantity by ≤ 0.1%. These are shifts of the mean, which do
  not average away over an inversion's releases (5 members, so 4 degrees of
  freedom).

The tables are in VALIDATION.md §3.

Meander is **off by default** in code so existing baselines stay bit-identical,
and **on** in every shipped example config.

---

## 8. The legacy surface-layer override

`turbulence.surface_layer_override`, default **false**, and best left that way.

FLEXPART v11 has no separate surface-layer treatment — the regime formulas of §4
run to the ground, bounded by the $T_L$ floors of §5 — and GLIDE now follows it.
When enabled, a Monin–Obukhov treatment replaces the profile below
$z_{sl} = 0.1h$:

$$
\sigma_w =
\begin{cases}
1.3\ u_\ast\left(1 - 3z/L\right)^{1/3} & \text{unstable } (z/L < 0)\cr
1.3\ u_\ast & \text{stable / neutral}
\end{cases}
\qquad
T_L = \frac{\kappa z}{\sigma}
$$

with $\sigma_u, \sigma_v$ taken from §4 evaluated at $\max(z, z_{sl})$. The floors
of §5 are applied afterwards, so enabling both still bounds $T_L$.

Two reasons it is off. First, $T_L = \kappa z/\sigma$ falls to seconds as
$z \to 0$, undercutting the floors that §5 exists to impose. Second, it puts a
discontinuity in $\sigma_w$ and $K$ at the $0.1h$ seam, which the drift's finite
difference straddles. That is the same defect decision 0028 removed at $h$, and
the seam is not treated as an interface: enabling the override reintroduces it.
A run with the override on logs a warning saying so once, at the start, and records
the same message in `run_metadata.json` under `runtime.physics_warnings` (an empty
list for the defaults).

The stable branch being **constant in height** is itself a correction. An earlier
form, $1.3u_\ast(1 + 5z/L)$, *grew* with stability — that expression is the $\phi_m$
momentum-gradient function, not a $\sigma_w$ scaling — and it over-mixed the
nocturnal near-surface layer.

---

## 9. Configuration

```yaml
turbulence:
  scheme: hanna_1982          # required; or placeholder_constant_ou
  n_substeps: 32              # sub-steps per outer step, every particle (physics.md §6)
  flexpart_tl_floors: true    # §5 — leave on
  surface_layer_override: false   # §8 — leave off
  horizontal_frame: wind      # wind | grid; grid reproduces runs before 0032
  drift_displacement: full    # full | half; half = the corrected sub-step displacement (off)
  boundary_layer_depth_min_m: 50    # §2; validation runs: 100
  boundary_layer_depth_max_m: null  # §2; null = no maximum; validation runs: 4500
  meander:
    enabled: true             # §7
    coefficient: 0.16         # C_m, FLEXPART `turbmesoscale`
    stencil_radius: 1         # 3×3 neighbourhood
    timescale_seconds: null   # null → half the store's met interval (1800 s hourly)
    stationary_start: false   # §7; true: u_m, v_m start from N(0, σ_m²), not 0
```

`horizontal_frame` sets which way Hanna's along-wind ($\sigma_u$, $T_{Lu}$) and
cross-wind ($\sigma_v$, $T_{Lv}$) statistics point: `grid` applies them east and
north (GLIDE's behaviour before decision 0032, kept to reproduce earlier runs);
`wind`, the default since 28 Nov 2026, applies them along and across the mean
wind at each particle, as FLEXPART does ([physics.md](physics.md) §3.4). It
matters in stable and neutral conditions only (decision 0032).

`n_substeps` is the number of equal sub-steps every particle takes in every
outer step, with every coefficient re-evaluated at the particle's height at the
start of each (decision 0027, [physics.md](physics.md) §6). It is a physics
setting: the default, 32 for v1 (16 until 30 Nov 2026), keeps the near-surface
well-mixed error within the tested tolerance at `dt_seconds: 60`; on the
emission-pulse case the predicted enhancement is about 1% below the default's own 128-sub-step
result, the finest count tested, and 32 is not shown to meet a 1% tolerance
(decision 0027, "Revised for v1"). On six stable January nights at Tacolneston the 0–40 m
footprint at 32 with the default `drift_displacement: full` is +1.3% to +5.0% above the
best converged reference, the half kick at 128 sub-steps; with `half` it is within 0.5% of
it, one noisy entry apart ([validation/substep-error.md](validation/substep-error.md#the-default-against-the-half-kick-at-128-sub-steps)). It is a **count, not a length**: the sub-step is
`dt_seconds / n_substeps`, so changing `dt_seconds` changes it. If you change
`dt_seconds`, keep `dt_seconds / n_substeps` at or below 1.875 s; the run logs the
sub-step length, warns when it is longer than 1.875 s (60 s over the default
count), and records it in
`run_metadata.json` (`runtime.substep_exceedance.substep_seconds`). The step's GPU cost grows in
proportion to it. The keys `substep_c` and `max_substeps` of the old per-particle
adaptive schedule are refused. How often a sub-step is long compared with
$T_{Lw}$ is recorded for every run in `run_metadata.json` under
`runtime.substep_exceedance` ([physics.md](physics.md) §6).

`drift_displacement` (task HALFKICK, off by default) sets how much of a
sub-step's own drift kick $\Delta a$ the sub-step's displacement carries:
`full` (GLIDE's behaviour) moves the particle with the updated $w'$, so the
drift displaces it by $a\Delta^2$; `half` moves it with $w' - \Delta a/2$, the
displacement of a constant acceleration, and keeps the whole kick in the stored
$w'$. `full` leaves a first-order error in the well-mixed state (a stable closed column, Tacolneston's 00 UTC profile, at 32
sub-steps holds 1.030 of its share in 0–40 m, where 1 is correct); `half` removes its leading
term (1.001). On real meteorology the sub-step dependence left with `half` is
below what the one-seed studies resolve; they do not show that fewer than 32
sub-steps suffice. Why, what the boundary rules see, and the evidence:
[physics.md](physics.md) §6 ("The drift in the displacement") and
[validation/substep-error.md](validation/substep-error.md); the proposal to turn
it on is [decision 0042](../dev/decisions/0042-half-kick-drift-displacement.md).

**Extra meteorology required by `hanna_1982`:**

| Key | ERA5 variable | Units | Used for |
| --- | --- | --- | --- |
| `ustar` | `friction_velocity` | m s⁻¹ | all $\sigma$, $T_L$ |
| `shf` | `surface_sensible_heat_flux` | W m⁻² (or J m⁻², de-accumulated) | $L$, $w_\ast$ |
| `t` | `temperature` | K | $L$, $w_\ast$, $\rho$, $\theta$, $N^2$ |

---

## 10. References

- Caughey, S. J. (1982). Observed characteristics of the atmospheric boundary
  layer. In *Atmospheric Turbulence and Air Pollution Modelling*, Reidel.
- Hanna, S. R. (1982). Applications in air pollution modeling. In *Atmospheric
  Turbulence and Air Pollution Modelling*, Reidel.
- Maryon, R. H. (1998). Determining cross-wind variance for low-frequency wind
  meander. *Atmos. Environ.* 32, 115–121.
- Ryall, D. B., Maryon, R. H. (1998). Validation of the UK Met Office NAME model
  against the ETEX dataset. *Atmos. Environ.* 32, 4265–4276.
- Stohl, A., Forster, C., Frank, A., Seibert, P., Wotawa, G. (2005). Technical
  note: The Lagrangian particle dispersion model FLEXPART version 6.2. *Atmos.
  Chem. Phys.* 5, 2461–2474. (§4.5 meander.)
- Stohl, A., Hittenberger, M., Wotawa, G. (1998). Validation of the Lagrangian
  particle dispersion model FLEXPART. *Atmos. Environ.* 32, 4245–4264.
- Wilson, J. D., Sawford, B. L. (1996). Review of Lagrangian stochastic models
  for trajectories in the turbulent atmosphere. *Boundary-Layer Meteorol.* 78,
  191–210.

Plus the core-model references in [physics.md §9](physics.md#9-references) —
Thomson (1987), Wilson & Flesch (1993), Stohl & Thomson (1999), Flesch et al.
(1995).
