# The GLIDE model

What GLIDE computes, and the equations it integrates to get there. This page is
the model formulation: the stochastic differential equation, the coordinate
system, the backward-in-time construction, the boundary conditions, and the
definition of the footprint it produces.

The two parameterisations that supply coefficients to those equations get their
own pages — [turbulence.md](turbulence.md) for the turbulence strength $\sigma$
and memory timescale $T_L$ (both defined in §2), and
[convection.md](convection.md) for deep convective transport. How the code is
organised to run this at scale is [architecture.md](architecture.md).

**Contents**

1. [What a footprint is](#1-what-a-footprint-is)
2. [Coordinates, state, and notation](#2-coordinates-state-and-notation)
3. [The governing equations](#3-the-governing-equations)
4. [Running backward in time](#4-running-backward-in-time)
5. [Boundary conditions](#5-boundary-conditions)
6. [Time stepping](#6-time-stepping)
7. [Footprint accumulation](#7-footprint-accumulation)
8. [Known approximations](#8-known-approximations)
9. [References](#9-references)

---

## 1. What a footprint is

An atmospheric measurement at a receptor — a tall-tower inlet, say — responds to
surface fluxes upwind of it. The **footprint** is the linear sensitivity that
connects the two:

$$
\Delta c(\mathbf{x}_r, t_r) \ =\  \int  \int f(\mathbf{x}_r, t_r \ |\  \mathbf{x}_s, t_s)\  F(\mathbf{x}_s, t_s)\  \mathrm{d}\mathbf{x}_s \  \mathrm{d}t_s
$$

Reading that from the inside out:

- $\mathbf{x}_r, t_r$ — where and when the **receptor** measures.
- $\mathbf{x}_s, t_s$ — where and when a **source** emits. The integral runs over
  every source location and every earlier time.
- $F$ — the surface flux at that source (e.g. mol m⁻² s⁻¹).
- $f$ — the **footprint**: how much the receptor's reading responds to a unit
  flux at that source. Large where the air arriving at the receptor recently
  touched the ground; zero where it never went.
- $\Delta c$ — the resulting enhancement in measured concentration above
  background.

Computing $f$ for one receptor by running a forward model from every possible
source is hopeless; running **one backward simulation from the receptor** gives
the whole field at once. That adjoint relationship is why Lagrangian particle
dispersion models (LPDMs) used for flux inversion run backward, and it is what
GLIDE is built to do.

Following Seibert & Frank (2004), the footprint of a backward run is the
**residence time** the released particle ensemble spends in each source volume,
per unit released mass. GLIDE accumulates that, divided by the dry-air density at
each particle as it is counted (§7, decision 0022); converting it to a
concentration-per-flux sensitivity in STILT units is a post-processing step
(`lpdm.comparison.to_stilt_surface_footprint`).

---

## 2. Coordinates, state, and notation

Each particle carries four numbers:

| Symbol | Meaning | Units |
| --- | --- | --- |
| $\lambda$ | longitude (held as $x$, below) | degrees east |
| $\phi$ | latitude (held as $y$, below) | degrees north |
| $z$ | height **above ground level** (AGL) | metres |
| $m_p$ | mass weight — the share of the release this particle represents | dimensionless |

plus the turbulent velocity state $(u', v', w')$ described below, and
$(u_m, v_m)$ when the *meander* process is enabled — an extra, slower horizontal
wobble standing in for eddies too large for the turbulence scheme but too small
for the meteorology grid to resolve (see [turbulence.md §7](turbulence.md#7-meander-unresolved-mesoscale-motion)).

### Notation

These recur throughout, and are worth having in one place.

| Symbol | What it means |
| --- | --- |
| $u, v, w$ | wind components: eastward, northward, upward (m s⁻¹) |
| $\mathbf{U}$ | the **resolved** wind — what the meteorology actually carries, interpolated to the particle |
| $u', v', w'$ | the **turbulent fluctuation** each particle carries: its own departure from the resolved wind. This is the model's memory of the eddy it is riding, and it is a state variable, not a random number redrawn each step. |
| $\sigma_u, \sigma_v, \sigma_w$ | how vigorous the turbulence is in each direction — the standard deviation of the corresponding fluctuation (m s⁻¹) |
| $T_{Lu}, T_{Lv}, T_{Lw}$ | **Lagrangian timescales**: how long a particle remembers its fluctuation before it decorrelates (s). Written $T_L$ where the component does not matter. |
| $K = \sigma_w^2 T_{Lw}$ | the eddy diffusivity these two imply — a convenient single number for "how fast does this layer mix" (m² s⁻¹) |
| $h$ | boundary-layer depth (m) |
| $\rho$ | air density, $\rho = p/(R_d T)$, with $p$ pressure, $T$ temperature and $R_d = 287.05$ J kg⁻¹ K⁻¹ the gas constant for dry air |
| $\Delta t$ | the integration step (`simulation.dt_seconds`; 60 s in the shipped configs) |
| $N$ | the number of particles in one release |
| $g_a$ | the density-weighted velocity PDF — the distribution of vertical velocities the *air itself* has at a given height. The well-mixed condition is a statement about this. |
| $a$, $b$ | the **drift** (deterministic acceleration) and **diffusion** (random forcing) coefficients of the Langevin equation, §3 |
| $C_0$, $\varepsilon$ | the Kolmogorov constant for the Lagrangian structure function, and the turbulent kinetic energy dissipation rate — the inertial-subrange quantities $b$ is tied to |

Two conventions worth stating, because both are easy to misread:

- **A prime always means a turbulent fluctuation, never a derivative.** $w'$ is
  the particle's vertical velocity departure from the resolved wind.
- **Subscripts $u$, $v$, $w$ on $\sigma$ and $T_L$ select the component**, not a
  derivative or a location. $T_{Lw}$ is the vertical Lagrangian timescale.

Two choices in the state table do real work.

**Height is geometric metres above ground, not pressure.** Every piece of the
physics is naturally posed in AGL: $\sigma_w$ and $T_L$ scale with $z/h$ where
$h$ is boundary-layer depth, surface reflection happens at $z = 0$, and the
footprint's surface layer is "0–40 m above the ground". Carrying pressure
internally would mean converting at every one of those points. GLIDE converts
once, in the meteorology reader, and the integration loop never sees a pressure
coordinate.

**The vertical grid follows the terrain.** ERA5 pressure levels are
quasi-horizontal — they cut through mountains, so levels below the local surface
exist by construction and carry ERA5's fictitious below-ground extrapolation. The
reader therefore resamples each met hour onto a **fixed terrain-following AGL
ladder** shared by all columns, excluding sub-surface levels, in the manner of
FLEXPART's `verttransform`. The vertical velocity is transformed into that frame:

$$
w_{\mathrm{AGL}} \ =\  w \ -\  s(z)\left(u\ \frac{\partial h_s}{\partial x} + v\ \frac{\partial h_s}{\partial y}\right),
\qquad
s(z) = \max\left(0,\  1 - \frac{z}{z_{\mathrm{top}}}\right)
$$

Here $h_s$ is the surface elevation (m), $x$ and $y$ are eastward and northward
distance (m), so $\partial h_s/\partial x$ and $\partial h_s/\partial y$ are the
terrain slopes; $z_{\mathrm{top}}$ is the top of the AGL grid
(`met_domain.alt_max_m`), and $s(z)$ is a taper running from 1 at the ground to 0
there.

The bracketed term is the vertical velocity a particle riding the horizontal wind
needs simply to hold its height above sloping ground; subtracting it leaves the
motion *relative to the terrain*, which is what an AGL coordinate should evolve.
The taper relaxes the correction to zero at the model top so orography does not
perturb the stratosphere.

Without this, a near-surface particle crossing an 800 m hill rides the terrain
upward by roughly the full hill height; with it, it holds its AGL to a few metres
(`tests/test_terrain_transport.py`). The consequence for footprints is not
subtle: before the fix, 86.6% of high-terrain cells had *zero* surface footprint.

The default ladder is 40 levels from 0 to `met_domain.alt_max_m`, stretched
geometrically from a `first_layer_m` (10 m) lowest layer (decision 0017;
interim until task A5). `met_domain.vertical_levels` replaces it with a
stretched grid of any count, or an explicit list; the pre-A01 default was a
fixed 23-level ladder. **This grid, not the source's
level count, sets the vertical resolution the physics sees** — see
[met_schema.md](met_schema.md).

Horizontal displacements are computed in metres and converted to degrees with a
local spherical metric,

$$
\frac{\partial \lambda}{\partial x} = \frac{1}{111320 \  \lvert\cos\phi\rvert}\ \mathrm{deg\ m^{-1}},
\qquad
\frac{\partial \phi}{\partial y} = \frac{1}{110540}\ \mathrm{deg\ m^{-1}}
$$

with $\lvert\cos\phi\rvert$ floored at 0.05 (about 87°) so the polar singularity
cannot produce an infinite zonal step.

**Positions are held in metres from the met domain's centre** (task A4,
`lpdm/local_frame.py`): an equirectangular frame with the $x$ axis scaled by the
cosine of the centre latitude $\phi_0$,

$$
x = 111320\,\cos\phi_0\,(\lambda - \lambda_0), \qquad y = 110540\,(\phi - \phi_0),
$$

where $(\lambda_0, \phi_0)$ is the centre of `met_domain`. A $y$ metre is a
model metre everywhere; an $x$ metre is one at $\phi_0$ and
$\cos\phi/\cos\phi_0$ of one elsewhere, so the equations of motion in the frame
are the ones above with the metric applied exactly:
$\mathrm{d}x/\mathrm{d}t = u\,\cos\phi_0/\lvert\cos\phi\rvert$ (same floor) and
$\mathrm{d}y/\mathrm{d}t = v$. The frame is affine in $(\lambda, \phi)$, so the
meteorology grid, regular in longitude and latitude, is regular in it too, and the
interpolation only needs the grid's end points expressed in metres. There is no
map-projection error at any latitude or domain size: the motion is the same as in
degrees, and the frame changes only how float32 rounds a position. Positions are
converted to degrees where degrees are needed: at release, at the footprint
gridder, in the endpoint and trajectory-diagnostic outputs (which stay in degrees),
for the Coriolis parameter, and for $\cos\phi$ in the metric.

One float32 ulp of a position, in true metres (`scripts/validation/a4/precision_table.py`):

| met domain | degrees: median / max | metres from the centre: median / max |
| --- | --- | --- |
| EUROPE stores (every shipped ERA5 config) | 0.42 / 0.84 m | 0.25 / 0.69 m |
| `local_smoke_test.yaml` (California) | 0.67 / 0.71 m | 0.03 / 0.06 m |
| global (illustrative) | 0.84 / 1.70 m | 0.70 / 2.00 m |
| Arctic, 50–85° N (illustrative) | 0.84 / 1.09 m | 0.26 / 0.84 m |

The frame's $x$ is stretched by $\cos\phi_0/\cos\phi$ away from $\phi_0$ (0.72 to
3.7 on the EUROPE domain; up to 20, at the clamp, on a global one), which only
coarsens the rounding of $x$ there; one frame therefore serves any domain the
degrees did, and none is split. Changing frame moves particles by float32
rounding, which turbulence then decorrelates; a run in the old degrees arithmetic
is available with `GLIDE_POSITION_FRAME=degrees` (architecture.md §8).

---

## 3. The governing equations

GLIDE is a **first-order Lagrangian stochastic model** in the sense of Thomson
(1987): turbulent velocity is a state variable with memory, not a random
displacement applied to position. This matters for footprints because the
near-field — the first few $T_L$ after release, right next to the receptor and
right next to the ground — is exactly the regime a zeroth-order random-walk model
gets wrong, and it is where the footprint is largest.

The trajectory of one particle obeys

$$
\mathrm{d}u_i' = a_i(\mathbf{x}, \mathbf{u}', t)\ \mathrm{d}t \ +\  b_{ij}\ \mathrm{d}\xi_j,
\qquad
\mathrm{d}x_i = \left(U_i + u_i'\right)\mathrm{d}t
$$

The index $i$ runs over the three directions (east, north, up), so this is three
coupled equations. Term by term:

- $x_i$, $U_i$, $u_i'$ — position, resolved wind and turbulent fluctuation in
  direction $i$. The second equation just says the particle moves at the total
  wind, resolved plus turbulent.
- $a_i$ — the **drift**: the deterministic part of how the fluctuation evolves
  (units m s⁻²). Mostly it pulls $u_i'$ back toward zero over a time $T_L$, but
  not only that — §3.3 is entirely about the rest of it.
- $b_{ij}$ — the **diffusion coefficient**: how hard the random kicks are, in
  $\mathrm{m\ s^{-3/2}}$. GLIDE's is diagonal, so each component is kicked
  independently.
- $\mathrm{d}\xi_j$ — a Wiener increment: Gaussian white noise with mean zero and
  variance $\mathrm{d}t$. This is the only stochastic ingredient.

That the *velocity* gets the random kick, and the position merely integrates the
velocity, is what makes this a first-order model.

GLIDE integrates this by **operator splitting**: within one step, the resolved
advection is applied first, then the turbulent velocity is updated and its
displacement applied, then (once per meteorology window) convection. Each piece
is described below. (The order of the first two is first order in $\Delta t$
under vertical wind shear; `simulation.step_splitting` offers the reverse and a
symmetric split, off by default: §6, "The order of advection and turbulence".)

### 3.1 Resolved advection

$$
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = \mathbf{U}(\mathbf{x}, t)
$$

integrated with a second-order Runge–Kutta midpoint step. Backward in time:

$$
\mathbf{x}^{\ast} = \mathbf{x}_n - \tfrac{1}{2}\Delta t\  \mathbf{U}\left(\mathbf{x}_n, t_{n-1/2}\right),
\qquad
\mathbf{x}_{n-1} = \mathbf{x}_n - \Delta t\  \mathbf{U}\left(\mathbf{x}^{\ast}, t_{n-1/2}\right)
$$

Here $\mathbf{x}_n$ is the particle position at step $n$; the starred quantity is
a throwaway half-step probe, used only to get a better wind estimate. The state
that survives is the position at step $n-1$, one step further back in time.

Both stages evaluate the wind at the **same** midpoint time
$t_{n-1/2} = t_n - \Delta t/2$, which is what makes this the midpoint rule
rather than a half-and-half hybrid. $\mathbf{U}$ comes from trilinear interpolation
(`grid_sample`) of the two bracketing meteorology hours, linearly weighted in
time by $\alpha = (t_{n-1/2} - t_{\mathrm{hour}}) / 3600$, where
$t_{\mathrm{hour}}$ is the start of the bracketing hour — so $\alpha$ runs from 0
at the start of that hour to 1 at the end.

The vertical index used by that interpolation is a piecewise-linear lookup into
the AGL level array, not a linear-in-metres mapping — the ladder is stretched, so
treating it as uniform would systematically warp the vertical wind shear.

Convergence is verified at second order in $\Delta t$
(`test_rk2_advection_second_order_in_dt`) and against an analytic solid-body
rotation (`test_solid_body_rotation_advection_returns_to_start`).

### 3.2 The turbulent velocity: an exact Ornstein–Uhlenbeck step

For each component, GLIDE uses the **exact** solution of the homogeneous OU
process over $\Delta t$, with the inhomogeneous drift added as a forward-Euler
increment:

$$
u_{n+1}' = r\ u_n' + a_{\mathrm{drift}}\ \Delta t + \sigma\sqrt{1 - r^2}\ \eta,
\qquad r = e^{-\Delta t / T_L},\quad \eta \sim \mathcal{N}(0,1)
$$

with

- $u_n'$ — the fluctuation at step $n$; $u_{n+1}'$ is the same particle one step
  later. The formula is applied to each of $u'$, $v'$, $w'$ with that component's
  own $\sigma$ and $T_L$.
- $r$ — how much of the old fluctuation is retained over one step. It is exactly
  the autocorrelation at lag $\Delta t$: $r \to 1$ for a step much shorter than
  $T_L$ (perfect memory), $r \to 0$ for a step much longer (memory lost).
- $a_{\mathrm{drift}}$ — the drift $a$ from the equation above, minus the
  relaxation part that $r$ already accounts for. In GLIDE this is the well-mixed
  correction of §3.3, and it is zero for the horizontal components.
- $\sigma$ — the target standard deviation for this component, so
  $\sigma\sqrt{1-r^2}$ is exactly the amount of fresh randomness needed to keep
  the spread at $\sigma$.
- $\eta$ — a fresh standard normal draw (mean 0, variance 1) per particle per
  step.

Two properties are worth stating explicitly.

*It is unconditionally stationary.* Set $a_{\mathrm{drift}} = 0$: if
$\mathrm{Var}(u_n') = \sigma^2$ then
$\mathrm{Var}(u_{n+1}') = r^2\sigma^2 + \sigma^2(1-r^2) = \sigma^2$, for
**any** $\Delta t$. A naive Euler
discretisation of $\mathrm{d}u' = -u'/T_L\ \mathrm{d}t + b\ \mathrm{d}\xi$ loses
this and blows up once $\Delta t > 2T_L$. The accuracy limit on $\Delta t$ in
GLIDE therefore comes from the *drift* term and from position integration, not
from stability (§6).

*It has the right inertial-subrange limit.* As $\Delta t / T_L \to 0$,
$\sigma\sqrt{1-r^2} \to \sigma\sqrt{2\Delta t/T_L}$, i.e. $b\sqrt{\Delta t}$ with

$$
b^2 = \frac{2\sigma^2}{T_L}
$$

which is the standard Thomson (1987) diffusion coefficient. It is what ties the
model to real turbulence: in the inertial subrange the theory fixes
$b^2 = C_0\varepsilon$, with $C_0$ the Kolmogorov constant for the Lagrangian
structure function and $\varepsilon$ the rate at which turbulent kinetic energy
dissipates. Choosing $\sigma$ and $T_L$ is therefore equivalent to choosing
$C_0 \varepsilon$. $b$ is diagonal — GLIDE carries no cross-correlation between
$u$ and $w$, in common with FLEXPART and other regional models
(Stohl & Thomson 1999).

Two consequences are checked numerically. The **autocorrelation**, i.e. how
strongly a particle's vertical velocity now resembles its velocity a lag $\tau$
ago, should decay as $R(\tau) = e^{-\tau/T_L}$; that and the stationary variance
are verified by `test_ou_autocorrelation_and_stationarity`. And the **Taylor
dispersion curve** — the growth of $\sigma_z^2$, the variance of particle height
about the ensemble mean, as travel time $t$ increases — should follow
(`test_taylor_dispersion_curve_ballistic_to_diffusive`):

$$
\sigma_z^2(t) = 2\sigma_w^2 T_L\left[t - T_L\left(1 - e^{-t/T_L}\right)\right]
$$

which is $\sigma_w t$ at short times (**ballistic** — particles still fly
straight) crossing over to $\sqrt{2Kt}$ at long times (**diffusive** — memory
lost, ordinary random walk).

### 3.3 The drift term, and why it is not just $-w'/T_L$

In *homogeneous* turbulence the drift is pure relaxation, $a = -w'/T_{Lw}$. The
real boundary layer is nothing of the sort: $\sigma_w$ varies strongly with
height, and air density falls with height. The **well-mixed condition** (Thomson
1987) — an ensemble distributed according to the air's density-weighted velocity
PDF must stay so distributed forever, absent sources — then *determines* the
extra drift terms. They are not optional corrections; omitting them makes the
model wrong in a specific, measurable way.

For a density-weighted Gaussian velocity PDF, the forward vertical drift is

$$
a_w \ =\  \underbrace{-\frac{w'}{T_{Lw}}}_{\text{relaxation}}
\ +\  \underbrace{\frac{1}{2}\left(1 + \frac{w'^2}{\sigma_w^2}\right)\frac{\partial \sigma_w^2}{\partial z}}_{\sigma\text{-gradient (Thomson 1987)}}
\ +\  \underbrace{\frac{\sigma_w^2}{\rho}\frac{\partial \rho}{\partial z}}_{\text{density (Stohl and Thomson 1999)}}
$$

**The $\sigma$-gradient term** pushes particles down the gradient of turbulence
intensity. Without it, particles accumulate in low-turbulence regions — they
drift *up* the $\sigma_w$ gradient, pile up above the boundary layer, and stop
recycling to the surface. In GLIDE's own history this was not a theoretical
concern: removing it under-dispersed the surface footprint badly. It is the
single most important term in this equation after the relaxation.

The $(1 + w'^2/\sigma_w^2)$ factor is velocity-dependent and is re-evaluated
every sub-step with the current $w'$. Freezing it at the step-start value
systematically under-drifts freshly released particles, whose $w'$ is still near
zero — a real bug caught by `test_hanna_well_mixed_no_runaway_lofting`.

$\partial\sigma_w^2/\partial z$ is a central finite difference (±1 m) of the
assembled $\sigma_w$ profile **on the particle's own side of the
boundary-layer top** $h$: below $h$ the boundary-layer profile (with the
optional surface layer), above it the free-troposphere closure. Within 1 m of
$h$ the stencil stops at $h$ and evaluates that side's profile there
(decision 0028). $\sigma_w$ jumps at $h$ (in a convective boundary layer from
about 0.7 to 0.05 m s⁻¹), and the drift must not difference the jump: a
stencil straddling it turns the jump into a drift of order
$(\sigma_{BL}^2 - \sigma_{FT}^2)/(2\delta)$ on the particles within $\delta$ of
$h$. Until decision 0028 the stencil did straddle it, and in a column started
uniform the 50 m above $h$ ended up holding from 0.4 to 11.5 times its share,
depending on the sub-step. The jump is handled instead by the interface rule
of §5. (The optional surface layer's seam at $0.1h$ is still differenced
across; it is off by default.)

**Where the stencil is replaced by the analytic gradient** (decision 0030). A
boundary-layer particle whose stencil is cut at $h$ ($z + \delta > h$) or
touches the floor $\sigma_{\min}$ = `SIGMA_MIN_M_S` = 1 mm s⁻¹ (at either
probe or at the particle) takes the analytic $\partial\sigma_w^2/\partial z$
of the floored profile $\max(\sigma_H, \sigma_{\min})$ instead
(`in_bl_dsigw2_dz`: the regime formula's derivative, zero where the floor
binds). Every other particle keeps the stencil, bit for bit. In a stable
boundary layer $\sigma_H = 1.3u_\ast(1 - z/h)$ reaches the floor a depth
$d = \sigma_{\min}h/(1.3u_\ast)$ below $h$, and the stencil was wrong there
twice over: it differenced across the floor's corner, putting a drift inside
the floor layer where $\sigma_w$ is flat, and when $d < \delta$ (44% of
stable ERA5 columns over Europe) the stencil cut at $h$ returned the gradient
up to $\delta/2$ lower down, where it is several times larger. In a column
with $d$ = 0.68 m the ratio of downward to upward exchange across $h$ was
3.6–3.9 and fell only 16% from 16 to 64 sub-steps (upward transfer out of
the boundary layer was suppressed about 3.7-fold); with the analytic
gradient it is 1.14–1.18 at 16 sub-steps and 0.97–1.07 at 64, a first-order
sub-step residual (two harnesses, decision 0030; the gate in
`tests/test_sigma_floor_gradient.py`). With the optional surface-layer
override on, the stencil is used everywhere, $h$ and the floor included.

Once the gradient is right, the floor is what sets turbulent exchange across a
stable $h$: the Hanna profile has none, and the interface (§5) passes
$\sigma_{\min}/\sqrt{2\pi}$, 0.4 mm s⁻¹, each way. Exchange scales with
$\sigma_{\min}$ below about 10⁻² m s⁻¹ (0.11, 1 and 6 times the 10⁻³ value at
10⁻⁴, 10⁻³ and 10⁻²). FLEXPART floors at 10⁻⁶ and reflects
at $h$ instead. The floor is kept at 10⁻³ m/s; choosing its value from physics or data is left for after the freeze (decision 0030).

**The density term** exists because the well-mixed condition is enforced in
Cartesian $z$, but the equilibrium distribution of air is $\propto \rho(z)$. Over
a deep boundary layer $\rho$ at the top can be 20% below the surface value.
Without the term, an initially $\rho$-weighted ensemble relaxes toward uniform,
biasing surface concentrations — and in a backward run that bias propagates
straight into the inferred flux. Stohl & Thomson measured +5.5% mean (range
+1–15%) on surface concentrations in their CAPTEX runs.

$\rho = p/(R_d T)$ and $\partial\rho/\partial z$ are built on the meteorology
grid once per window and sampled trilinearly per particle. $p$ is each
column's own pressure at each level and $T$ the local temperature, both at the
window midpoint, and $\partial\rho/\partial z$ is differenced on the column's
own geopotential heights, so the density is the density of the particle's own
column, as in FLEXPART (decision 0025). The column pressure is the one deep
convection uses (`HourlyMetTensors.pressure_hpa`): on model levels the
hydrostatic reconstruction from the surface pressure (decision 0010), on
pressure levels the level pressure, both regridded with the column onto the
terrain-following levels. Until decision 0025 the scheme used the met domain's
area-mean pressure of each terrain-following level instead; over terrain above
1,000 m that made $\rho$ too high by a median 24–31% (up to 56%) and the drift
term wrong by a median 3–12% (up to 24% at 40 m; measured in PR #61).

**Horizontal components: an exact rescale, not a drift** (decision 0035).
$\sigma_u$ and $\sigma_v$ vary with height too, and for Gaussian $u'$
independent of $w'$ the well-mixed condition adds $u'w'\,\partial_z\ln\sigma_u$
to the $u'$ equation (likewise $v'$). Along the displacement $dz = w'\,dt$ that
term integrates exactly to

$$
u' \to u'\,\frac{\sigma_u(z_{\rm new})}{\sigma_u(z_{\rm old})},
$$

so GLIDE applies it as a rescale after every sub-step's displacement (interface
rule and reflection included), each component by its own $\sigma$ (along-wind
and cross-wind in the `wind` frame, §3.4). It keeps $u'/\sigma_u$ at
$N(0, 1)$ at every height whatever the vertical scheme does, depends only on the
end points (so it is the same backward in time), and needs no new evaluation:
$\sigma(z_{\rm new})$ is the next sub-step's coefficient evaluation, and after
the last sub-step the end-of-step $\sigma$ that the carry (§5) stores anyway.
Without it a particle carried its $u'$ into heights with a different
$\sigma_u$: near a stable top $\langle u'^2/\sigma_u^2\rangle$ grew to about 2
within an hour. FLEXPART has no such term. There is still no *horizontal*
well-mixed drift (for horizontal gradients of $K$; §3.4, decision 0032).

Both terms are gated by well-mixed tests that run in CI: a uniform ensemble stays
uniform under constant $\rho$
(`test_v1_well_mixed_hanna_backward_path`), and a $\rho$-weighted ensemble stays
$\rho$-weighted under varying $\rho$
(`test_v1_density_weighted_well_mixed_with_F2`).

### 3.4 Which way the horizontal components point

Hanna's horizontal statistics are **along** the mean wind ($\sigma_u$, $T_{Lu}$)
and **across** it ($\sigma_v$, $T_{Lv}$). They differ in stable conditions
($K_u/K_v \approx 3.3$) and neutral ones ($\sigma_u > \sigma_v$), and are equal in
convective conditions and the free troposphere. `turbulence.horizontal_frame`
(decision 0032; Hanna only) sets which way they point:

- `grid`: $u'$ is applied eastward and $v'$ northward, whatever
  the wind. A stable plume is then wider east–west than north–south whichever
  way it travels (the along-wind to cross-wind width ratio of a test plume was
  1.75 with an easterly-bound wind and 0.57 with a northerly-bound one). This
  was GLIDE's behaviour before decision 0032 and is kept to reproduce earlier
  runs.
- `wind` (the default since 28 Nov 2026): inside each outer step $u'$ and $v'$ are the along-wind and cross-wind
  components; the OU update, the sub-step $\sigma$ rescale (§3.3), the
  $\sigma$ carry, the boundary-layer-top interface and the $4\sigma$ clip act on
  them, and each horizontal displacement
  rotates them to east/north by the direction of the mean wind at the particle
  (one direction per particle per outer step). Between steps the carried $u'$,
  $v'$ are east/north. Where the mean wind is no faster than $\sigma_u$ the
  direction is not meaningful and the particle keeps the grid axes for that
  step. FLEXPART rotates the same way (`windalign`), but carries the velocities
  wind-relative between steps. That is exact when the wind turns in time, but
  where the direction varies in space it turns a particle's velocity as the
  particle moves, which collects tracer at calm points even in isotropic
  turbulence; the east/north carry is exact for isotropic turbulence and after a
  fast turn in time leaves only a covariance transient lasting about $T_L$
  (decision 0032, measured).

`wind` is the default (decision 0032, adopted 28 Nov 2026, after a check of
three calm or turning-wind winter cases at UK sites found every 1-hour age bin
of the footprint from 0 to 12 h within particle noise). Runs and fixtures made
before then used `grid`; the golden fixtures were regenerated with `wind` on
30 Nov 2026 (task FIXREGEN). The meander process (§7 of
[turbulence.md](turbulence.md)) is defined on the grid's u and v and is not
rotated, as in FLEXPART. With either frame there is no horizontal well-mixed
drift (above), which with `wind` leaves a small sink at calm points (decision
0032).

---

## 4. Running backward in time

Backward integration is **not** the same as running forward with the wind
reversed. Reversing the mean advection is correct; reversing the whole drift is
not, and Smith's reciprocal theorem — that the backward model equals the
$U$-reversed forward model — is false in inhomogeneous turbulence.

From Flesch, Wilson & Yee (1995), the backward drift is

$$
a^{b} \ =\  -a^{f} \ +\  b^2 \frac{\partial \ln g_a}{\partial w'}
\ =\  -a^{f} - \frac{2w'}{T_{Lw}}
$$

where $a^{f}$ and $a^{b}$ are the forward and backward drifts, and $g_a$ is the
density-weighted velocity PDF — the distribution of vertical velocities the air
itself holds at that height. The $\partial \ln g_a / \partial w'$ term is what
makes the reversal non-trivial: it knows about the *shape* of that distribution,
so the answer depends on the turbulence, not just on the sign of time.

For a symmetric Gaussian $g_a$ it evaluates to $-2w'/T_{Lw}$, as above.
Substituting the forward drift from §3.3, the $-w'/T_{Lw}$ relaxation comes back
**unchanged**, while the two inhomogeneity terms flip sign together:

$$
a^{b}_w \ =\  -\frac{w'}{T_{Lw}}
\ -\  \frac{1}{2}\left(1 + \frac{w'^2}{\sigma_w^2}\right)\frac{\partial \sigma_w^2}{\partial z}
\ -\  \frac{\sigma_w^2}{\rho}\frac{\partial \rho}{\partial z}
$$

In code this is exactly what happens: the forward drift is assembled and then
negated, with the relaxation supplied separately by the exact-OU factor $r$.

Getting this sign wrong is not a small error. It converts the $\sigma$-gradient
correction into a one-way upward pump; when it was wrong, the entire Mace Head
particle population lofted to ~2 km and stayed there.

The random forcing is symmetric, so the noise term needs no sign treatment. The
displacement of position simply runs the other way: $z_{n+1} = z_n - w'\Delta t$.

**The reciprocity test** (`tests/test_reciprocity.py`, task A6). Flesch,
Wilson & Yee's relation
$\rho(\mathbf{x}_r)\,P_b(\mathbf{x}_s \mid \mathbf{x}_r) = \rho(\mathbf{x}_s)\,P_f(\mathbf{x}_r \mid \mathbf{x}_s)$
(velocities started from the Eulerian distribution at both ends) makes the
backward footprint of a receptor cell, counted as $\Delta t/\rho$, equal the
forward model's time-integrated concentration at that cell from a unit source
spread over each source cell. The test runs the forward model through the
production scheme with a private flag (`HannaScheme._forward_in_time`, which
no configuration can set): the same code with the drift unnegated and the
displacement $+w'\Delta t$; ground reflection, the boundary-layer-top
interface (§5) and the velocity carry are shared unchanged.

What this can and cannot show:

- **It checks the sign construction above, exactly.** In a steady,
  horizontally uniform column the backward step with noise $\eta$ is, bit for
  bit, the forward step with $-\eta$ from the negated velocities: with
  $w' \to -w'$ the negated drift, the reversed displacement and the symmetric
  noise reproduce the forward path (derived; measured bit-identical over
  120 steps, both regimes, `outputs/agents/A6/review/pathwise.log`, and
  asserted in the default suite by
  `test_backward_step_is_the_forward_step_with_the_velocity_negated`). The
  companion that removes the sign flip breaks this identity.
- **Beyond the signs it tests the shared scheme, not "backward against
  forward".** Because the start distribution is symmetric in $w'$, the
  backward run is the forward process in law, so the comparison reduces to
  the transfer symmetry of the one discrete scheme both directions use:
  $\rho_s K(s \to r) = \rho_r K(r \to s)$ between cells (derived). A failure
  cannot be assigned to the forward or the backward side.
- **In a steady column it does not test the backward formulation where
  time matters.** That is the job of the moving-$h$ case below.
- **Its start is not production's.** The harness starts both directions
  from the equilibrium (Eulerian) turbulent velocities, as the theorem
  assumes; production releases did too from 30 Nov 2026 (decision 0037),
  before which they started at $w' = 0$.

At a 60 s step and 16 sub-steps (the default until 30 Nov 2026; 32 since) the test does not pass the
validation plan's criteria in every case: near the ground by the scheme's
near-surface well-mixed error, and for receptors near a stable
boundary-layer top by the drift defect where $\sigma_w$ reaches its floor
(decision 0030, since merged: measured on a scratch merge, the stable-top
cells move most of the way to agreement and one stable case still fails
narrowly, away from $h$). A row-level diagnostic across a stable $h$
(`row_transfer`; it measures what decision 0030's gate measures, so it is not
a separate test) sees the boundary-layer source rows the cell test drops: it
gives 3.0–3.8 with the drift gradient before 0030 against 1.13 now, and at
16 sub-steps the rows 40–160 m below $h$ alone give 1.3–1.4, falling to
about 1 at 64. Results and the open acceptance are in
[VALIDATION.md §3](VALIDATION.md#3-the-analytic-verification-tests).

**Reciprocity when the meteorology varies in time**
(`tests/test_reciprocity_moving_h.py`). Let $p$ be the forward transition
density of the (position, velocity) process and
$P_a(\mathbf{x}, \mathbf{u}, t) = \rho(\mathbf{x})\,g(\mathbf{u}; \mathbf{x}, t)$
the well-mixed state, $g$ Gaussian with the local, time-dependent $\sigma$.
Thomson's well-mixed condition with its non-stationary term (in GLIDE the
velocity carry, `_carry_velocities`, §5) makes $P_a$ a solution of the
forward Kolmogorov equation at every $t$, provided $\rho$ itself satisfies
continuity (steady $\rho$ with no mean vertical motion in the test). The
backward model is the time reversal of the forward process about $P_a$:

$$
q(\mathbf{x}_s, \mathbf{u}_s, t_s \mid \mathbf{x}_r, \mathbf{u}_r, t_r)
= p(\mathbf{x}_r, \mathbf{u}_r, t_r \mid \mathbf{x}_s, \mathbf{u}_s, t_s)\,
\frac{P_a(\mathbf{x}_s, \mathbf{u}_s, t_s)}{P_a(\mathbf{x}_r, \mathbf{u}_r, t_r)},
\qquad t_s < t_r .
$$

Integrating over velocities drawn from $g$ at each start ($g(\cdot\,; t_s)$
forward, $g(\cdot\,; t_r)$ backward), with particles started uniformly in a
receptor cell $R$ at $t_r$ (backward) or a source cell $S$ at $t_s$
(forward), gives (derived)

$$
V_R\;\mathrm{E}_b\!\left[\frac{\mathbf{1}\{X(t_s) \in S\}}{\rho(X(t_s))}\right]
= V_S\;\mathrm{E}_f\!\left[\frac{\mathbf{1}\{X(t_r) \in R\}}{\rho(X(t_r))}\right].
$$

It relates one source time to one receptor time. In steady meteorology both
sides depend only on $t_r - t_s$, so residence times summed over the run
(the steady test's maps) compare too; with time-varying meteorology they do
not, since a forward run fixes $t_s$ and a backward run fixes $t_r$, so the
moving-$h$ case compares snapshots, the positions at the other end time. Both
directions step the same piecewise meteorology: the step between $t$ and
$t + \Delta t$ uses the met at $t + \Delta t/2$ (the production backward
runtime's choice, `main._advection_alpha_wind_mean`), so the backward run
meets it in reverse order. Then the backward run is no longer the mirror of
the forward one (bit for bit they part within 20 steps;
`test_backward_is_not_the_mirror_of_forward_when_h_moves`), and the
comparison tests the time reversal itself: the order in which the met is
read and the carry across a moving $h$. In a morning column ($h$ 450 →
1,350 m in 3 h, free-troposphere $\sigma$ changing between windows) it passes
the plan's criteria in 5 of 6 runs at 64 sub-steps; at 16 (the default until 30 Nov 2026) a
surface receptor fails by the near-surface well-mixed error that a steady
control shows too, and removing the carry or reading the met in the wrong
order fails clearly (measured). The near-surface error is the leading
explanation of the 16-sub-step failure, not a proven one: the carry and the
met timing act once per outer step, whatever the sub-step count, so the part
that shrinks from 16 to 64 sub-steps is not a direct error of them, but the
positions and velocities they act on depend on the sub-steps, so refinement
cannot exclude a smaller time-handling error (argued). A comparison with too
few jointly selected cells is reported as insufficient coverage, not as a
pass or a detected fault. The test resolves per-cell shifts
of about 10% and shifts of the sum of about 2%; smaller time-handling errors
(a carry weakened to $(\sigma_{\rm now}/\sigma_{\rm last})^{0.75}$) pass it
([VALIDATION.md §3](VALIDATION.md#3-the-analytic-verification-tests)).

**Reciprocity of the written footprint** (`tests/test_reciprocity_pulse.py`,
task PULSE). The two tests above compare particle-level sensitivities in their
own harness. The application uses the footprint *store*: the enhancement at a
receptor from a surface flux $F$ is
$\Delta\chi = \sum f\,F\,M_{\rm air}/h_{\rm sfc}$ over the source cells of the
surface layer and the age bins the emission covers (§7). This test runs the
production run path (`main._run`, synthetic met through a `MetReader`),
reads `footprints.zarr`, applies exactly that formula to a pulse that
straddles two age-bin edges, and compares the result with a forward tracer
emitted over the same patch and interval and counted at the receptor with
$1/\rho_d$ at each particle, as the relation above requires. The two agree to
0.5% at 16 sub-steps and to 0.2% at 64 (millions of particles per count),
while planted unit and age-bin faults move the prediction by 5–22%
(measured). The sub-step count changes the predicted enhancement itself by
−2.2% at 16 and −0.7% at 32 relative to 64
([VALIDATION.md §3](VALIDATION.md#3-the-analytic-verification-tests)).

**Reciprocity across a horizontal change in $h$**
(`tests/test_reciprocity_hx.py`, task HXREC). In every test above the met is
horizontally uniform. Here, in a steady uniform wind, $h$ rises from 400 to
1,000 m over 2.75 km of the wind's path, and the receptor is a 650–750 m inlet
7 km downwind of the transition, with one surface patch under the shallow
layer and one under the deep layer; the comparison is the PULSE one (the
written store with its documented units against a forward tracer), in steady
state. Three things come out of it (measured, before decision 0037). The
release at $u' = v' = w' = 0$, production until decision 0037, under-predicts
the deep-layer patch 1–5 km upwind by 16%, the same with $h$ uniform; started
from the Eulerian Gaussian, as the theorem above assumes and production does
since decision 0037 (#91), the two directions agree to about 1%. The column is
read once per outer step, after the advection: forward in time that is the
step's end and backward its start, so the two directions see a horizontal
change $U\Delta t$ apart (300 m here), worth about 1.1% on the shallow-layer
patch: an outer-step splitting error that sub-stepping does not touch (its
order in $\Delta t$ is argued to be first, not yet shown). And a residual of about 1% for this elevated inlet, which the uniform
column shares, is not yet explained. Reading $h$ with the horizontal
variation ignored (frozen at the receptor's column) moves the shallow-layer
patch by 9%, which the test catches; no horizontally uniform case can
([VALIDATION.md §3](VALIDATION.md#3-the-analytic-verification-tests)).

**Mass bookkeeping.** Each particle carries a weight $m_p = 1/N$, where $N$ is
the number of particles in that release — so one particle represents $1/N$ of the
released mass and the weights of a release sum to 1. It is set at release and
never modified by transport; convection redistributes particles between levels
but conserves their number and weight. Total weight is checked in the physics
tests as a conservation invariant.

**When a particle stops: by its own age.** Every particle is followed for
`simulation.length_seconds` back from its *own* release time, then stops. The
run has no single end time for all particles: a release made two hours after
another stops two hours (of model time) later, whatever else shares its batch.
In the code this is the per-particle `active_mask` in `main._run`: a particle is
active while the backward cursor lies between its release time and that time
minus the length; each batch's cursor runs from its latest release-window end
to its earliest release time minus the length. A particle counts for a step
when it is active at the step's upper (later) end, so its last step ends
exactly one length before its release, to within one step where the length is
not a whole number of steps. This is the rule the reference runs use
([reference-runs.md](reference-runs.md) §1: 240 h from each particle's own
release). Tests: `test_each_particle_stops_its_own_length_after_its_release` and
`test_every_particle_followed_for_full_simulation_length`
(`tests/test_main_runtime.py`).

---

## 5. Boundary conditions

The footprint is dominated by near-ground residence time, so the ground boundary
is where correctness matters most.

**Ground: smooth-wall reflection.** A particle that crosses $z = 0$ within a
sub-step is reflected by the *joint* mapping

$$
(z,\  w') \ \longmapsto\  (-z,\  -w')
$$

Both must reverse. Reflecting only the position — a real bug in GLIDE's history —
leaves the reflected particle still pointing downward into the boundary for
roughly a $T_L$ worth of steps, which biases near-surface residence time and
inflates the surface footprint. The engine's `reflect_surface` returns both
values as a pair specifically so the joint reversal is hard to omit.

**The unresolved basal layer.** Wilson & Flesch (1993, §7b) show that smooth-wall
reflection is exactly well-mixed-preserving only where the velocity PDF is
homogeneous and symmetric over the step — which it is not in the near-surface
layer, where $\sigma_w$ has its strongest gradient. The standard device is to
declare a thin basal layer over which the statistics are held constant. GLIDE
does this by clamping the *sampling* height:

$$
z_{\mathrm{eval}} = \max(z,\  z_{\mathrm{ubl}}), \qquad z_{\mathrm{ubl}} = 2\ \mathrm{m\ (default)}
$$

$\sigma$, $T_L$, the drift, and the density gradient are all evaluated at
$z_{\mathrm{eval}}$. **The particle's position is not clamped** — only the
profile lookup. At 2 m the layer is thinner than any practical release altitude,
so it intercepts nothing but the post-reflection bounce. Note this is the
opposite of the "artificial unattainability" schemes that clamp particles to
$z = 0$ or restrict $\Delta t$ to prevent crossings; those always violate the
well-mixed condition, and GLIDE contains none of them.

**The boundary-layer top: an interface** (decision 0028). At $h$ the
turbulence switches from the boundary-layer profile to the free-troposphere
closure, and $\sigma_w$, $\sigma_{u,v}$ and $T_L$ jump. GLIDE treats $h$ as an
interface after Thomson, Physick & Maryon (1997). Inside every sub-step, after
the displacement and before the ground reflection, a particle whose
displacement crossed $h$ from side $A$ to side $B$ is

- **transmitted** with probability $\min(1, \sigma_{wB}/\sigma_{wA})$, with
  $w'$ scaled by $\sigma_{wB}/\sigma_{wA}$ and the part of the displacement
  beyond $h$ by $\sigma_{wB}/\sigma_{wA}$ (the rest of the sub-step flown at the
  new speed); $u'$ and $v'$ are rescaled by the sub-step rescale of §3.3,
  $\sigma(z_{\rm new})/\sigma(z_{\rm old})$ with each $\sigma$ on its own side,
  which contains the jump $\sigma_B(h)/\sigma_A(h)$ (before decision 0035 the
  interface applied that jump itself and nothing rescaled for the profile on
  either side);
- otherwise **reflected**: $z \to 2h - z$, $w' \to -w'$.

$\sigma_A$ and $\sigma_B$ are the one-sided limits at $h$: the boundary-layer
profile at $h$ and the closure at $h$, evaluated once per outer step from the
particle's column. The transmission probabilities balance the flux through $h$
in each direction in a well-mixed state ($\alpha_{AB}\sigma_A = \alpha_{BA}\sigma_B$),
and the scaling maps the flux-weighted velocity distribution of one side onto
the other's, so a uniform column stays uniform for any sub-step when $\sigma$
is constant on each side; the derivation is in decision 0028. The rule depends
only on the direction of the displacement and on $|w'|$, so the backward model
(which is the forward model written for $-w'$, §4) uses it unchanged. Air
density is continuous at $h$, so TPM's density factor is 1. This is the
"alternative approach" of TPM's §3, the one of their two Gaussian schemes that
stays accurate at long steps; it assumes, as TPM state, that exchange across
$h$ is limited by diffusion on either side rather than by weaker turbulence
within the inversion itself. Decision 0028 compares every element of GLIDE's
implementation with the paper and records the reasons for each choice.

Between outer steps $h$ moves (time interpolation of the meteorology, advection
into another column) and a particle can find itself on the other side without
having crossed. It is neither transmitted nor reflected. Instead every
particle's $u'$, $v'$, $w'$ are scaled at the start of each step by $\sigma$ at
its position now over $\sigma$ at its position at the end of its last step,
with that step's meteorology (`sigma_last` in the scheme state). This is the
exact integral of the nonstationary term $(w'/2\sigma_w^2)\,\partial_t\sigma_w^2$
of the Gaussian well-mixed drift (Thomson 1987) over the change between steps;
it also covers changes of regime, $u_\ast$ or $w_\ast$ and convective
redistribution. In a steady column the ratio is 1 to within $10^{-4}$. Within
the step, changes of $\sigma_u$, $\sigma_v$ with height are taken by the
sub-step rescale of §3.3 (decision 0035), which ends at the same end-of-step
$\sigma$ the carry starts from, so no change is counted twice.

**Domain edges: drop and count.** A particle leaving the horizontal `met_domain`
bounding box, or rising above `met_domain.alt_max_m`, has no valid meteorology —
the coordinate normalisation would clamp it to the grid edge and it would be
pushed by edge winds for the rest of the run. Such particles have their liveness
bit cleared and are never advected or accumulated again. The count is reported in
`run_metadata.json`. There is no lower kill: $z = 0$ is handled by reflection.

**The top of the model.** `met_domain.alt_max_m` is the top of the vertical
grid (the AGL ladder ends there). A particle that rises above it — by the
resolved wind, turbulence or convection — is **removed**, not reflected and
not held below the top:
- within the step that takes it there, its meteorology is that of the top
  level (the coordinate normalisation clamps $z$ to the grid);
- the footprint is counted for that step at the height the particle reached,
  then the particle's liveness bit is cleared (`_within_met_domain`, applied in
  `main._run` after the gridder on both step paths: `alt <= alt_max_m` is
  inside), so it counts for nothing afterwards;
- its end record in `endpoint_particles.parquet` keeps that position, above the
  top, and it is counted in `escaped_this_step` and `escaped_met_domain_total`.

The convection scheme places particles within the grid's layers, so it takes a
particle above `alt_max_m` only when a configured list of levels
(`met_domain.vertical_levels`) ends above it; with the default ladder, removal
at the top comes from the resolved and turbulent vertical motion. Test:
`test_particle_reaching_the_model_top_is_removed` (`tests/test_main_runtime.py`).
The reference models differ: FLEXPART holds a particle just below its top level
(near 80 km), NAME removes it at its domain top
([reference-runs.md](reference-runs.md) §2, which requires that no particle be
removed below 20 km). GLIDE's shipped configurations set `alt_max_m` to
15,000 m, so a validation configuration must raise it to at least 20,000 m to
meet that rule.

---

## 6. Time stepping

The outer step $\Delta t$ is `simulation.dt_seconds` (60 s in the shipped
configs). Because the OU update is unconditionally stationary (§3.2), the
constraint on $\Delta t$ comes from two other places:

- the **forward-Euler drift increment**, whose error grows once
  $\Delta t \gtrsim T_L/5$. Wilson & Flesch (1993) derive an explicit spurious
  "bias velocity" $w_B$ for the near-surface layer, growing in proportion to
  $\Delta t/T_L$ — that is, the integration itself invents a slow drift that is
  not in the physics. Stohl & Thomson (1999) recommend the stricter
  $\Delta t \le 0.05\ T_L$.
- the **reflection bias**, whose magnitude also scales with $\Delta t/T_L$.

Near-surface $T_{Lw}$ falls to tens of seconds, so the turbulence is
**sub-stepped** within the outer step (advection is not). Every particle takes
the same number of equal sub-steps in every outer step (decision 0027):

$$
\Delta t_{\mathrm{sub}} = \frac{\Delta t}{n},
\qquad n = \texttt{turbulence.n\_substeps}\ (\text{default } 32)
$$

Inside the sub-step loop, the OU update, the displacement, and the ground
reflection all run at $\Delta t_{\mathrm{sub}}$, so a particle that crosses the
ground mid-step is reflected before the next sub-step rather than at the end of
the outer step. At the start of every sub-step after the first, $\sigma$, $T_L$,
$\partial\sigma_w^2/\partial z$ and the density term are re-evaluated at the
particle's current height (its horizontal position, and so the column, are those
of the start of the outer step), as in FLEXPART, and the
$(1 + w'^2/\sigma_w^2)$ factor uses the current $w'$.

**Why one fixed count, re-evaluated every sub-step.** Both parts are needed for
the well-mixed condition at the shipped $\Delta t = 60$ s. Measured by the
occupancy of the lowest 5% of a horizontally uniform boundary layer relative to
its well-mixed share (WM investigation, `outputs/agents/WM/`, 2026-11-25):

- **Coefficients held at their outer-step values** (GLIDE until decision 0027)
  make the sub-steps a random walk with the diffusivity $\sigma_w^2 T_{Lw}$ of
  the *starting* height and no compensating drift, which collects particles
  where $T_{Lw}$ is short — at the ground. Neutral boundary layer: 1.67 at
  $\Delta t = 60$ s, getting *worse* as the sub-steps shrank, against 1.03 at
  $\Delta t = 15$ s. Re-evaluating $T_L$ alone brought it to 1.33.
- **A sub-step length that depends on the particle's height** (each particle
  its own count $\lceil \Delta t/(c\,T_{Lw,p}) \rceil$ from its starting
  $T_{Lw}$, as GLIDE did, or a count re-chosen every sub-step, as FLEXPART does)
  gives 1.31 even with the coefficients re-evaluated, falling only in
  proportion to $c$. A count that only *adds* sub-steps where
  $T_{Lw}$ is short biases too: with
  $k_p = \max(n, \lceil \Delta t/(0.125\,T_{Lw,p}) \rceil)$ (16 at the 30 s
  floor) the neutral lowest 5% is 1.090 for $n = 4$ and 1.035 for $n = 8$, above
  both the fixed count it starts from (1.038, 1.018) and the fixed $n = 16$ it
  refines to near the ground (1.006); same-seed differences from the fixed
  count +0.052 ± 0.006 and +0.017 ± 0.007 (5 seeds; convective +0.136 and
  +0.033, stable −0.044 and −0.001, where under-resolution at the ground
  dominates).
- A count shared by all particles but taken as the batch maximum (the WM
  prototype) fixed the bias, but made a release's footprint depend on which
  other releases share its batch; a fixed count is deterministic per release,
  needs no data-dependent loop bound, and is what the CUDA-graph path runs
  anyway (decision 0004).

**Choosing $n$.** The target is the well-mixed share within ±0.05 in the
lowest 5% of the boundary layer and in the 0–40 m layer where footprints are
counted, after particle noise. Measured on B7's three regimes with the
boundary-layer top a reflecting lid applied inside every sub-step (the lid
replaces the interface of §5 there), $\Delta t = 60$ s, 20,000 particles,
5 seeds, records every 15 min from 2 to 6 h
(`scripts/validation/wm_near_surface/interface_study.py`, harness `closed`;
`outputs/agents/WM/interface/study/tables.md`, code of decision 0028). Mean over
seeds; standard errors 0.002–0.008, seed standard deviation 0.002–0.017:

| | stable ($h$ 400 m, $H$ −20 W m⁻²) | neutral ($h$ 1,500 m, $u_\ast$ 0.4 m s⁻¹) | convective ($h$ 1,500 m, $H$ +200 W m⁻²) |
| --- | --- | --- | --- |
| before decision 0027 (cap 6) | 1.787 / 1.750 | 1.660 / 1.788 | 0.965 / 0.905 |
| $n = 4$ (15 s) | 1.160 / 1.145 | 1.024 / 1.028 | 0.850 / 0.787 |
| $n = 8$ (7.5 s) | 1.078 / 1.068 | 1.011 / 1.009 | 0.938 / 0.910 |
| **$n = 16$ (3.75 s)** | **1.039 / 1.040** | **1.004 / 1.007** | **0.971 / 0.964** |
| $n = 32$ (1.875 s) | 1.021 / 1.022 | 1.006 / 1.009 | 0.987 / 0.983 |

(lowest 5% / 0–40 m.) **The default is 32 for v1** (decision 0027, revised 30
Nov 2026): on the predicted receptor enhancement of an emission pulse (paired,
PRs #89 and #92), 32 is −0.70 ± 0.09% against 64 (95% interval −0.91 to −0.49%)
and −0.96 ± 0.20% against 128 (−1.46 to −0.45%), so its error is about 1%; 16 is
−2.15 ± 0.14% against 64. (Measured before decisions 0036 and 0037.) Below, $n = 16$ is the
smallest count that meets the closed-column target in every regime: $n = 8$ leaves the stable lowest 5% at +0.078 ± 0.005 and the
convective 0–40 m at −0.090 ± 0.007. The error is first order in
$\Delta t_{\mathrm{sub}}$ (it roughly halves from $n = 16$ to 32), positive where
$\sigma_w$ falls with height (stable) and negative where it rises near the
ground (convective), as Wilson & Flesch (1993) predict. Decision 0027 first
reported smaller convective errors (0.994 / 0.987 at $n = 16$): those runs used
the drift stencil that straddled $h$, which in this closed column acts at the
lid. With only the stencil reverted to the straddling one, this code gives
0.994 / 0.987 (convective, $n = 16$) and 0.971 / 0.940 ($n = 8$) again (5 seeds,
`study/closed_nostencil.jsonl`), so the stencil alone accounts for the change.
That it does so by adding a spurious drift at the lid that depletes the top of
the column, and with it raises every other level, is argued, not measured.

**The boundary-layer top** (decision 0028; harnesses `open2h`, `openbl`,
`hvar`, same column, above $h$ a stably stratified free troposphere,
$N$ = 0.015 s⁻¹, no wind, so $K_z$ is the closure's 0.1 m² s⁻¹ floor):

- *Uniform in $[0, 2h]$, lid at $2h$.* The exact answer is uniform. With the
  interface, each of the bands $h - 200$ … $h - 50$, $h - 50$ … $h$,
  $h$ … $h + 50$ and $h + 50$ … $h + 200$ m holds 0.94–1.03 of its share at
  $n$ = 8, 16 and 32 in all three regimes (5 seeds; the stable
  residual below and just above $h$, −0.056, −0.033, −0.016 in $h - 50$ … $h$
  at $n$ = 8, 16, 32, falls with the sub-step like the near-surface error, and
  the 10 m just above $h$ follow the concentration just below, as a consistent
  interface should). Before (PR #69 head) the 50 m above $h$ held 11.5, 9.0,
  6.0, 1.8 and 0.44 times its share in the convective column at $n$ = 4, 8,
  16, 32 and 64 (trapped above $h$ at long sub-steps, pumped down at short
  ones), 3.3 to 0.39 in the neutral column, 0.96–1.12 in the stable one; main
  was worse (convective 9.9, neutral 4.6, stable 0.53).
- *Uniform in $[0, h]$, open top.* After 2–6 h, 0.974–0.976 of the particles
  are still in a convective or neutral boundary layer at every $n$ from 4 to
  32, within 0.003 of the diffusion limit (0.973, from
  $\partial_t c = \partial_z(K\partial_z c)$ with the scheme's own
  $K = \sigma_w^2 T_{Lw}$, `interface_diffusion_limit.py`). The stable boundary
  layer keeps 0.992–0.995, more than the diffusion limit's 0.93, which does not
  apply there ($T_{Lw}$ grows without bound as $\sigma_w \to 0$ at $h$).
- *$h$ moving* (a triangle wave between 0.75 and 1.25 $h_0$, 2-h period).
  Without carrying $u'/\sigma$ across steps the 10 m below $h$ held 1.20
  (neutral), 1.15 (convective) and 0.87 (stable) of their share; with it, all
  bands are within 0.016 of 1 (3 seeds, $n = 16$).

The PR #69 code's own "fine-step reference" for the open top (all particles
still in the boundary layer at a 0.9375 s step) was therefore biased, and its
10 m finite-difference probe reversed the bias rather than removing it (in
the uniform column the 50 m above $h$ then held 0.33 of its share, 3 seeds).

**The basal clamp.** Below $z_{\mathrm{ubl}}$ (§5) every coefficient is
sampled at $z_{\mathrm{ubl}}$, so the profile the particle sees is flat there.
Below $z_{\mathrm{ubl}}$ the finite-difference
stencil, clamped to $[z_{\mathrm{ubl}}, z_{\mathrm{ubl}} + \delta]$, nevertheless
returns the one-sided gradient just above the clamp, a drift where the profile is
flat. `HannaScheme(basal_zero_gradient=True)` sets $\partial\sigma_w^2/\partial z$
to zero strictly below the clamp, leaving the density drift unchanged
(`test_basal_zero_gradient_only_below_the_clamp`). Same-seed differences from the
default in the closed column, at $n = 8$ and at $\Delta t$ = 1.875 s, are at most
0.003 in the lowest 5% and the 0–40 m layer in all three regimes (5 seeds; in
0–2 m, within ±0.025 and its noise), so the default keeps the stencil as it was
and the switch stays for comparisons.

**Sub-steps long compared with $T_{Lw}$.** In the boundary layer the FLEXPART
floor $T_{Lw} \ge 30$ s bounds $\Delta t_{\mathrm{sub}}/T_{Lw}$ by
$\Delta t/(30\,n)$, 0.0625 at the defaults ($n = 32$; 0.125 at $n = 16$). Above the boundary layer there is no
floor: the free-troposphere closure gives $T_{Lw} = 0.5/N$, a few seconds in
strong inversions. Every sub-step of every active particle is checked against
$\Delta t_{\mathrm{sub}} > 0.5\,T_{Lw}$ and $\Delta t_{\mathrm{sub}} > T_{Lw}$,
with $T_{Lw}$ at the sub-step's own height, and counted as boundary layer
($z \le h$) or free troposphere. On the CUDA-graph path the counts are taken
inside the captured step and kept on the device (no host synchronisation); the
runtime reads them once per met window and `run_metadata.json` records the run
totals under `runtime.substep_exceedance` (sub-steps, exceedances of each
threshold and their fractions, the worst ratio, per layer, and the number of met
windows with an exceedance). The integration does not change where the ratio is
large: the OU velocity update stays exact, but the displacement
$w'\,\Delta t_{\mathrm{sub}}$ over-states the variance of the exact integrated
OU displacement, $2\sigma_w^2T_L^2(r - 1 + e^{-r})$ with
$r = \Delta t_{\mathrm{sub}}/T_L$, by the factor $r^2/[2(r-1+e^{-r})]$ (1.59 at
$r = 1.58$). On the reference multi-site run
(`configs/ab_multisite_perf.yaml`, January, 144 releases; GH200, 25 Nov 2026)
no boundary-layer sub-step exceeded $0.5\,T_{Lw}$ at $n$ = 4, 8 or 16 (worst
ratio $60/(30n)$, as the floor implies), and in the free troposphere 11.6%,
0.0039% and 0.00005% of sub-steps did at $n$ = 4, 8 and 16 (worst ratios 2.28,
1.16 and 0.83; $\Delta t_{\mathrm{sub}} > T_{Lw}$ in 0.0027%, 0.000012% and
none; code of decision 0027 alone, one seed). With decision 0028 (3 seeds) the
free troposphere holds 52.7% of the sub-steps, and 0.052% (n = 8) and
0.00026% (n = 16) of them exceed $0.5\,T_{Lw}$ (worst ratios 1.65–1.68 and
0.81–0.83; $\Delta t_{\mathrm{sub}} > T_{Lw}$ in 0.00026% and none); still no
boundary-layer sub-step does. The boundary-layer half of the counter is
structurally zero at the defaults: with $T_{Lw} \ge 30$ s it needs
$\Delta t/n > 15$ s. It is kept for runs without the floors, with a longer
step or fewer sub-steps. This count replaced task A1's count of
particle-steps that reached the old cap of 6 (2.6% on the same run, worst ratio
1.58), which could not say how many exceeded the target.

**Cost.** The re-evaluation is one full profile evaluation, two
$\sigma_w$-only evaluations for the finite-difference gradient (bit-identical to
taking $\sigma_w$ from the full profile,
`test_sigma_w_probe_is_bit_identical_to_the_full_profile`) and one density
lookup per sub-step. On the same run, GPU-synchronised phase
timers, the step took 4.49 ms (code before this decision, 6 iterations without
re-evaluation), 5.18, 9.66 and 11.72 ms at $n$ = 4, 8 and 16 with decision
0027 alone. The boundary-layer-top interface of decision 0028 (two σ
evaluations per outer step, a uniform random number and a few element-wise
operations per sub-step) adds 1.6 ms at $n = 16$: 11.92 against 13.50 ms run
back to back on a quiet node, and 13.29–13.50 ms over three runs (8.67–8.69 ms
at $n = 8$; `outputs/agents/WM/interface/bench/timing_table.md`). At $n = 16$
the step costs about 155 s more over the run than before decision 0027, about
13% of its wall time (1,233–1,340 s, against 1,157 s), and about 80 s more
than $n = 8$. Reading meteorology still dominates (52–62% of wall time).

**Effect on footprints.** The reference run (`configs/ab_multisite_perf.yaml`,
144 releases at three sites, 5 days back) against its golden fixture, made with
the code before decision 0027 (median over releases; 3 seeds, seed standard
deviation in brackets; `outputs/agents/WM/interface/bench/`): with decisions
0027 and 0028 at $n = 16$ the 0–40 m footprint is +47.9% (0.2%), the
40–1,000 m layer +119% (0.9%), the 1–5 km layer −31.0% (0.05%) and the total
−4.2% (0.02%); by site, 0–40 m +44.7% (Mace Head), +55.9% (Ridge Hill) and
+45.4% (Tacolneston), +34.6% to +77.2% across their day and night releases. At
$n = 8$ the same seed gives a 0–40 m footprint within 0.4% (median; at most
1.2% in any site's day or night releases), and the share of sub-steps spent
above the boundary layer is 52.6% against 52.7%: real footprints are converged
in $n$ between 8 and 16. With decision 0027 alone they were not (0–40 m −16%
and +15% at $n$ = 8 and 16, 72% and 61% of sub-steps above the boundary layer),
because the boundary-layer top was not well mixed. The smoke run (Mace Head,
one release, one day, 3 seeds) changes by +92.0%, +94.4% and +95.8% in 0–40 m
at $n$ = 8, 16 and 32 (seed standard deviation 0.4–0.6%) and −6.6% in total.

**Rogue-trajectory clip.** At the end of each sub-step's velocity update,

$$
\lvert u_i' \rvert \le 4\ \sigma_i
$$

A true Gaussian exceeds $4\sigma$ with probability $\sim 6\times10^{-5}$, so this
is a safety net, not a physics change. It exists because where a sub-step is
long compared with $T_{Lw}$ *and* $\sigma_w$ sits near its numerical floor — the stable boundary-layer
top, where $\sigma_w \to 0$ — the $(1 + w'^2/\sigma_w^2)$ factor can snowball the
drift into a NaN. FLEXPART has the equivalent clip.

**The drift in the displacement** (`turbulence.drift_displacement`, task
HALFKICK; off by default, proposed in
[decision 0042](../dev/decisions/0042-half-kick-drift-displacement.md)). Write
the backward step in the time-mirrored velocity $v = -w'$, which makes it the
forward Thomson scheme (§4), and let $A$ be the drift of §3.3 at the sub-step's
start, $a_\Delta = e^{-\Delta/T_{Lw}}$, $\Delta = \Delta t_{\mathrm{sub}}$. Each
sub-step does

$$
v_1 = a_\Delta v + A\ \Delta + \sigma_w\sqrt{1-a_\Delta^2}\ \eta,
\qquad v_1 \leftarrow \mathrm{clip}(v_1, \pm 4\sigma_w),
\qquad z_1 = z + (v_1 - k\ A\ \Delta)\ \Delta,
$$

then the interface rule at $h$ and the ground reflection. `full` is $k = 0$
(GLIDE until now): the kick $A\Delta$ enters the displacement of its own
sub-step whole, so it moves the particle by $A\Delta^2$ where a constant
acceleration moves it by $A\Delta^2/2$. `half` is $k = 1/2$. The mean
displacement of the exact process over $\Delta$ is
$v\Delta + \tfrac12(-v/T_{Lw} + A)\Delta^2$; the scheme's is
$v\Delta + (-v/T_{Lw} + (1-k)A)\Delta^2$. The other $O(\Delta^2)$ differences of
the one-step moments (the $-v/T_{Lw}$ term, coefficients frozen at the
sub-step's start, the doubled covariance of displacement and noise, the
$T_{Lw}$-gradient terms) cancel in the height marginal of the stationary state
at leading order; the drift term does not (derived independently by task A5A-SUB
and its review, [validation/substep-error.md](validation/substep-error.md)). In
the well-mixed state $\langle A \rangle = \rho^{-1}\partial_z(\rho\sigma_w^2)$,
so the excess is a mean velocity $(\tfrac12 - k)\Delta\langle A\rangle$, and
balancing it against the diffusive flux $K\ \partial_z p$ with
$K = \sigma_w^2 T_{Lw}$ gives, to leading order in $\sigma_w T_{Lw}/H$ (the
diffusion limit),

$$
\frac{\partial \ln p}{\partial z} = (1 - 2k)\ \frac{\Delta}{2T_{Lw}}
\left(\frac{\partial \ln \sigma_w^2}{\partial z} + \frac{\partial \ln \rho}{\partial z}\right).
$$

At $k = 0$ that is a surplus near the ground where $\sigma_w$ falls with height
(stable) and a deficit where it rises (convective), first order in $\Delta$;
$k = 1/2$ removes the term, leaving $O(\Delta\ (\sigma_w T_{Lw}/H)^2)$ and
$O(\Delta^2)$. It is not a second-order scheme: the other local errors remain, so
transients stay first order, and where $\Delta$ is comparable to $T_{Lw}$ the
correction is no longer the right one (the review's steep column). What else the
option does, each chosen from the derivation:

- *The stored velocity and the boundary rules.* Only the displacement changes.
  The stored $w'$ is the clipped $v_1$ (sign restored), the velocity at the end
  of the sub-step on the constant-acceleration path
  $v(t) = v_1 - A(\Delta - t)$, and the ground reflection and the interface rule
  act on it. Both decide whether a particle crossed from its positions (start and
  displaced end), never from the sign of $w'$. The ground reflection maps the
  path past the wall to its mirror image, $(z, w') \to (-z, -w')$ at every time,
  so at the sub-step's end it is the displaced position mirrored and the end
  velocity reversed, which is what the code does with either $k$. Reflecting
  the displacement velocity $v_1 - A\Delta/2$ instead would store a velocity half
  a kick behind the particle. The interface rule (decision 0028) is exactly
  well-mixed-consistent where $\sigma_w$ is constant on each side, where $A = 0$
  and the option changes nothing; with $A \neq 0$ beside $h$ it is first order in
  $\Delta$ anyway, and the option moves the crossing point by $O(A\Delta^2)$.
  (Splitting the sub-step at the crossing time of the constant-acceleration
  path would remove that first-order error for both options; the review of
  task HALFKICK found no need for it at the 0.005 level in a 50 m band, the
  measured change beside $h$ being the bulk correction's.)
  When $|v_1| < |A|\Delta/2$ the displacement and the stored velocity have
  opposite signs (the path turned within the sub-step); the rule needs no
  special case, since it uses only the side of each end and $|w'|$: a particle
  that crossed upwards and ends moving down is transmitted (above $h$, moving
  down, as on the path) or reflected (below $h$, moving up, the mirror path).
  This needs $|w'| < |A|\Delta/2$, about $10^{-3}$ m s⁻¹ against $\sigma_w$ of
  0.1–1 m s⁻¹ inside the boundary layer (argued).
- *The clip first, then the correction.* The 4σ clip bounds the stored velocity,
  which feeds the next sub-step's $(1 + w'^2/\sigma_w^2)$ factor, the snowball it
  exists to stop; the displacement velocity feeds nothing back. Correcting after
  the clip keeps the stored $w'$ (and with it $u'$, $v'$, the interface rule's
  inputs and the next sub-step) bit-identical between the two options. The
  displacement velocity can then exceed $4\sigma_w$ by $|A|\Delta/2$: in the
  stable column of §8 at the clip,
  $|A| \le \tfrac12 (1+16) |\partial_z\sigma_w^2| \approx 0.02$ m s⁻², so by
  about 0.02 m s⁻¹ against $4\sigma_w \approx 2.6$ m s⁻¹ at the default
  1.875 s sub-step (derived).
- *The σ_w floor* (decision 0030). Where the floor binds the drift's gradient is
  zero (analytic gradient) and its density part is
  $\sigma_{\min}^2 \partial_z\ln\rho \approx 10^{-10}$ m s⁻², so the
  correction vanishes there; nothing to treat.
- *The free troposphere.* The closure's drift has the same form, so the same
  derivation holds on that side and the correction applies there too (switching
  it off above $h$ would put a step in the displacement rule at $h$ for no
  reason). There $T_{Lw}$ can be short; where $\Delta > 0.5\ T_{Lw}$ (counted in
  `runtime.substep_exceedance`) the diffusion-limit argument does not hold.
- *Horizontal turbulence and meander: no change.* $u'$, $v'$ have no drift in
  their OU update; decision 0035's rescale after each displacement is the exact
  integral of Thomson's term $u'w'\ \partial_z\ln\sigma_u$. Even read as a kick,
  that term has zero mean given $(z, w')$ and, for Hanna's independent
  zero-mean Gaussian components,
  $\langle u'^2 w'\rangle = \langle u' w'^2\rangle = 0$, so moving it into or out of the displacement changes no mean horizontal
  displacement and no covariance with the vertical one at $O(\Delta^2)$; in a
  horizontally uniform column the horizontal position does not feed back on the
  coefficients at all. The meander is an OU process with a constant time scale
  and no drift. Neither has a drift kick to move (derived).
- *Every path.* The change is inside the one sub-step loop
  (`_integrate_vertical_substeps`) that the dynamic CPU path, the static path,
  the compiled CUDA-graph core and the forward (reciprocity-test) runs share; the
  correction uses the drift of the direction of integration with the same
  direction factor as the displacement. The option is a construction-time
  constant, so the compiled step specialises on it once (no graph break,
  `test_step_core_traces_as_one_graph_no_breaks`).

The measured effect, the tests and the cost are in
[validation/substep-error.md](validation/substep-error.md).

**The order of advection and turbulence** (`simulation.step_splitting`, task
SPLITORDER; off by default, proposed in
[decision 0044](../dev/decisions/0044-step-splitting-order.md)). Each outer
step splits the resolved advection $A$ from the turbulence step $T$. GLIDE does
$A$ then $T$ (`advect_first`) on every path and in both directions: the wind is
taken at the height the particle starts the step at (both RK2 stages at the
step's midpoint time; the RK2 probe moves $z$ by the resolved $w$ only), and the
turbulence column ($h$, $u_\ast$, $\sigma$, the wind axes) is read at the
advected position. Time is symmetric under reversal (the midpoint); the height
of the advection wind and the column of the turbulence step are not. Where $U$
depends on $z$ only, the backward position at node $n$ is
$x_0 - \Delta t \sum_{j<n} U(z_j)$, the left Riemann sum over the step heights,
and the sum telescopes against the trapezoid rule (the continuous path to
$O(\Delta t^2)$ per step):

$$
x_n^{A\ T} - x_n = +\tfrac12\ \Delta t\ \big[U(z_n) - U(z_0)\big],
\qquad
x_n^{T\ A} - x_n = -\tfrac12\ \Delta t\ \big[U(z_n) - U(z_0)\big]
$$

(derived; $x$ is the ordinary downwind coordinate and the backward path is
$x_0 - \int U\ ds$, so $A$ then $T$ falls short upwind when the particle has
risen into faster wind and over-travels when it has come down). The error is
first order in $\Delta t$, of opposite sign for the two orders, and with $U$ a
function of height alone a boundary term: it does not grow with travel time, and
at a node it depends only on the current height and the release height. With
$U(x, z, t)$ it is $\tfrac12\Delta t$ times the difference between the wind at
the node and at the release, plus a part that does not telescope where the
profile changes along the path. A particle counted near the ground far upwind
then carries the difference between the near-ground winds at the two ends, which
need not be small (task SPLITORDER, Mace Head on 25 January 2024). Neither order is the more accurate. `symmetric` (half
the advection, $T$, the other half: Strang splitting) gives the trapezoid,
$O(\Delta t^2)$; its half legs take the wind at their own midpoint times
($t - \Delta t/4$, $t - 3\Delta t/4$) and the turbulence column at the
half-advected position, which also makes the column read second order (it is
read at the step's end by `advect_first` and at its start by
`turbulence_first`, first order where $h$ varies along the wind, the HXREC
effect of §4). `turbulence_first` is the exact time reverse of `advect_first`
(forward $T$ then $A$ retraces backward $A$ then $T$ when the vertical moves are
replayed in reverse; `symmetric` is its own reverse). Cost: `symmetric` takes
two RK2 legs, four wind evaluations per step against two; `turbulence_first`
none extra. Every path applies the order: the dynamic path's runtime legs, the
static path's fold in `_step_core` (a construction-time constant, one graph),
the runtime's legs for a scheme that does not fold advection, and the forward
reciprocity harness. The reciprocity test's forward run used the same order as
the backward run, so the two differed by $\Delta t\ [U(z_S) - U(z_R)]$, which
produced most of its along-wind pattern (A6TABLE review; measured again in
task SPLITORDER: the true mirror removes it, and `symmetric` against itself
agrees with the mirror). The ground: an advection leg moves the height by the
resolved $w$ with no clamp. Under `advect_first` the turbulence step that follows
reflects any particle the leg took below the ground, with the smooth-wall map
$(z, w') \to (-z, -w')$ at the end of its first sub-step. A leg that ends the
step (`turbulence_first`, the second half leg of `symmetric`) gets the same joint
map right after it (`TurbulenceScheme.ground_after_advection`), so no node is
below the ground in any arrangement (before this, found in task SPLITORDER, such
particles were left below the ground at the node and not counted). Measured effects, on the reciprocity cases and on real
footprints, are in [validation/step-splitting.md](validation/step-splitting.md).

---

## 7. Footprint accumulation

At every step, every live particle inside the output grid adds

$$
\Delta f = \frac{m_p \  \Delta t}{\rho_d}
$$

to the cell it occupies, in its own time-ago bin, in its own release's slice,
where $\rho_d$ is the **dry-air density at the particle** as it is counted
(`output_grid.density_weighting: dry_air`, the default; decision 0022). With
`density_weighting: none` the density is left out and $\Delta f = m_p\,\Delta t$.
The grid is 5-dimensional:

$$
f\big[\ \text{release},\ \text{time ago},\ z,\ \text{lat},\ \text{lon}\ \big]
$$

Raw units are **s m³ kg⁻¹** with `dry_air` (residence time per unit released
mass, divided by the dry-air density) and **seconds** with `none` (weight is
dimensionless and sums to 1 per release). The footprint store declares which, in
the attributes `density_weighting` and `units` of the dataset and of its
`footprint` variable, and `run_metadata.json` repeats them under
`footprint_units`. The vertical bins are set
by `output_grid.z_edges_m`, an arbitrary strictly-ascending edge list — e.g.
`[0, 40, 1000, 5000]` gives a 0–40 m surface bin matching the FLEXPART/NAME
convention, a mixed-layer bin, and a free-troposphere bin. Every axis of the grid
is binned half-open, $[\text{lo}, \text{hi})$: layer $k$ holds
$z_k \le z < z_{k+1}$, as the horizontal cells hold $[\text{lo}, \text{hi})$ of
longitude and latitude and time-ago bin $k$ the ages $[k, k+1)$ × the bin width.
So a particle on the ground ($z = 0$, for example a release at 0 m, counted by
`trapezoid` at its release point) is in the first layer, a particle exactly on an
interior edge is in the layer above it, and one exactly at the top edge is
outside the grid, as one at exactly the east or north edge is. (Until the review
of PR #66 the layers were $(\text{lo}, \text{hi}]$, which dropped every deposit
at exactly $z = 0$; nothing else lands exactly on an edge in practice.)
Accumulating *directly*
into a bin that matches the reference's surface layer makes the downstream unit
conversion exact rather than a depth-weighted approximation.

Time-ago bins are `output_grid.time_bin_seconds` wide (default 3,600 s, one
hour; decision 0016) and are measured from each particle's **own** release
window end, so a multi-release batch produces correctly-aged footprints for
every release from one sweep, and bin *k* of a release covers the same absolute
interval for all its particles. Every particle is followed for
`simulation.length_seconds` from its own release time, so one released at the
start of its window reaches an age of the length plus the window's duration.
`n_time_bins` counts the bins of travel to resolve, and the `time_ago` axis adds
one bin per started bin width of the longest release window, so that travel
stays on the axis. (A particle starts from a step boundary, not its exact
release time. The boundaries are one global grid, whole steps since
1970-01-01 UTC, whatever releases share a batch. With `trapezoid` a particle
starts from the boundary nearest its release, never after its window's end; a
window with no boundary in it (shorter than a step) starts all its particles
from the boundary nearest its midpoint, which can be up to half a step after
its end, and those first seconds, at negative ages, are counted in the youngest
bin. The particle is counted for the steps whose upper ends lie in
(node − length, node]. With `endpoint` it starts from the boundary at or below
its release (decision 0036). So when a window starts between steps its counted ages can run
up to that offset, less than one step, past the length plus the duration; with
`trapezoid`, which splits each step's ages exactly between bins, the axis also
covers that offset, which can add one bin; `endpoint` bins each step by its
starting age, which stays on the axis, so its axis is unchanged.) `time_ago_start_hours` and `time_ago_end_hours` give each
bin's edges. With `n_time_bins: 1` all ages collapse into one bin, giving the
time-integrated footprint the FLEXPART comparison uses. With more bins,
`n_time_bins × time_bin_seconds` must cover the simulation length; a
configuration that does not is refused unless it sets
`output_grid.drop_older_ages: true`, and then ages past the last bin are
dropped rather than clamped, so the axis labels stay honest.

Particles outside the grid horizontally, vertically, in time-ago, or in release
index contribute nothing.

### 7.1 Explainer: counting a particle's residence within a step

**The problem.** A footprint cell's value is the time the released particles
spend in that cell (per unit released mass, divided by the air density), summed
over the particles. For one particle it is the time integral

$$
\int 1[\mathbf{x}(t)\in\text{cell}]\ \frac{m_p}{\rho_d}\ dt ,
$$

where $1[\cdot]$ is 1 while the particle is in the cell and 0 otherwise. The model
does not know the path between steps: it knows each particle's position at the
step times $t_0 = $ release, $t_1 = t_0 - \Delta t$, $t_2$, … (backward in time,
$\Delta t = 60$ s by default). So the integral over each step has to be estimated
from the step's two end positions, and the **counting rule**
(`output_grid.deposition.position`, task A2) says how.

**The rules** (figure, panel a: one particle's height over its first five steps
from a 10 m release, with the 0–40 m layer shaded):

![Where endpoint and trapezoid count a particle's residence, and how trapezoid splits a half step between age bins](img/residence-counting.png)

*Panel (a): an illustrative height path (not a GLIDE trajectory); the deposits
and totals are counted by GLIDE's own `_deposit_step`. Panel (b): the age-bin
split, by GLIDE's `_age_bin_pieces`. Script:
`scripts/validation/figures/residence_counting.py`.*

- `endpoint` (the default until decision 0029 was adopted, 30 Nov 2026): all of
  $\Delta t$ at the step's **end** position, a
  right-rectangle rule in time. Its blind spot is the first step: the particle's
  release position is never counted, and a step's residence is credited to
  wherever the particle has got to after 60 s. For a surface inlet this removes
  about half a step of residence from the receptor's own cell, where the footprint
  is largest (−10.8% in the receptor's 0–40 m cell of the smoke run; decision
  0029). Away from the release it is unbiased at 60 s.
- `trapezoid` (the default): $\Delta t/2$ at the step's **start** position and $\Delta t/2$ at
  its **end** position, i.e. the trapezoidal rule for the time integral. Summed
  over a trajectory it counts the same interior positions as `endpoint` with the
  same weights, plus half a step at the release and minus half a step at the
  particle's last position (*derived*), so it supplies exactly what `endpoint`
  misses. Scored against fine-time residence it is within 0.5% everywhere on the
  smoke run (decision 0029). What it still gets wrong is what any two-point rule
  gets wrong: a crossing between two step times is credited by where the step's
  end points fall, so single cells only a few steps wide carry errors of a few
  per cent (±2% with 1 km cells at 3 m s⁻¹).
- Two rules were tried and **removed**. The RK2 `midpoint` (decision 0026)
  counted at the advection predictor, which leaves out the step's turbulent and
  convective motion, so in the vertical it counted the first step at the
  release height (+5% on the smoke run's 0–40 m total relative to `endpoint`). `step_mean` counted all
  of $\Delta t$ at the mean of the start and end positions; averaging two heights
  moves residence away from the ground when a step's vertical displacement is
  comparable to the 40 m layer (−3 to −5% of the 0–40 m layer outside the
  receptor's cell on the smoke run, up to −15% in strong turbulence; decision
  0029). Configuration validation rejects both, with the reason.

In panel (a) the particle truly spends 158 s in the layer over the five steps;
`trapezoid` counts 150 s and `endpoint` 120 s, the difference being the half step
at the release (*measured*, the figure script). Over a whole trajectory only the
release end matters, because the trajectory's other end is days back and far
away.

**Age bins, and how trapezoid splits a half step between them.** With
`n_time_bins > 1` the footprint also resolves *when*: bin $k$ holds residence at
ages $[k, k+1)$ × `time_bin_seconds`, the age being the time before the particle's
own release window's end. A backward step covers each particle's ages
$[e, e + \Delta t)$, $e$ its age at the step's start. The particles of a batch
share one step clock, but each counts its age from its own release window's
end, so whenever a window ends between steps (a column or satellite sounding at
an arbitrary time, say) the step's age interval straddles bin edges, even when the
bin width is a multiple of $\Delta t$. `trapezoid` therefore treats its start half
as standing for the ages $[e, e + \Delta t/2)$ and its end half for
$[e + \Delta t/2, e + \Delta t)$, and splits each half by its overlap with the
bins; each piece keeps its half's position and density (panel b: a step of ages
80–140 s against 120 s bins gives 30 + 10 = 40 s to the first bin and 20 s to the
second, the exact split; binning each half by one age gave 60 / 0). A half spans
at most ⌈(Δt/2) / width⌉ + 1 bins, which is two for any bin at least half a step
wide; the number of pieces depends only on the configuration, so the shapes are
static and there is no host sync. For a stationary particle the seconds per bin
are then exact for any alignment of release windows, steps and bins, including
the runtime's short first step (*measured*: `tests/test_deposition_position.py`,
`tests/test_tracer_benchmark.py::test_misaligned_release_residence_and_one_bin_emission_are_exact`,
which also checks the predicted enhancement of an emission active in a single
bin). With one bin (time-integrated, the default for FLEXPART comparisons) there
is nothing to split and nothing is restricted. The overlaps are computed in int64
ticks of $2^{-20}$ s, not in float64 (which Apple's MPS backend cannot allocate):
every float32 age of 8 s or more is a whole number of ticks, so the split is exact
on the age the runtime carries, and each piece's seconds are one correctly
rounded conversion to the grid's dtype; with the whole-second steps, bins and
windows the config allows, this equals the earlier float64 arithmetic bit for bit
(*measured*: `tests/test_age_bin_pieces.py`, ages 2.2–3.0 × 10⁶ s).
An explicit `output_grid.accumulation_dtype: float64` is refused on an MPS device;
the default, `auto`, is float32 there (below).

`endpoint` is **unchanged** and still counts a whole step in the bin of its
starting age. Where a release window ends off the step grid, it therefore moves
up to $\Delta t$ of each straddling step into the neighbouring bin: in fully
covered bins the shifts in and out cancel, but at the ends of a release's
lifetime they do not (up to 4.4 s of 120 s per bin in the test above,
*measured*), and an emission active in only some bins is mistimed by up to one
step. When windows end on the step grid and the bin width is a multiple of
$\Delta t$ (every shipped configuration), both rules put every step in one bin.

### 7.2 Implementation details

`endpoint` deposits with $\rho_d$ at the end position and the step's mid-time.
`trapezoid` deposits each half with its own $\rho_d$, at its own position and time
(the start at $t$, the end at $t-\Delta t$). A
particle's first step is counted half at its release point; a particle that
leaves the met domain keeps the end half of its last step, which is dropped,
like `endpoint`'s, if it lies outside the output grid. Vertical layers
are half-open, as above, so a release at 0 m is counted in the first layer.

**One deposit per node** (task FREEZE). The end half of one step and the start
half of the next are at the same position and time, so the runtime deposits them
together, at the start of each step before the step moves the particles
(`lpdm.main._deposit_trapezoid_node`), and the batch's last end half after its
last step: one $\rho_d$ lookup and one spatial index per node, each particle
weighted by the halves it is active in, $(a_{k-1}\Delta t_{k-1} + a_k \Delta
t_k)/2$ with $a$ its active flag in each step, and split exactly between age bins
(the two halves' age intervals are contiguous; the split is in int64 ticks, so
each bin's seconds are exact). This gives the footprint of two separate half
deposits per step (kept as `_deposit_step`, the reference in
`tests/test_trapezoid_nodes.py`) up to the order of float additions; at a node
on a met-window edge $\rho_d$ comes from the window of the step after it, which
holds the same hour's fields at that time (the separate halves took each step's
own window). The deposit is outside the captured graph, so the static (CUDA)
step's graph, shapes and outputs are the same as for `endpoint` (decision 0004),
and positions are in the run's horizontal frame (§2): they convert to degrees at
the gridder and look up $\rho_d$ with grid bounds in that frame, and the runtime
refuses a gridder built in another frame than the engine's. Each node computes
the spatial index once and scatters once per age-bin piece
($\lceil\Delta t/w\rceil + 1$ pieces with several bins of width $w$, so two
when $w \ge \Delta t$; one with a single bin). Kernel
deposition (decision 0012) is deferred to after v1; deposition is a delta at the
chosen position(s).

**Scored against fine-time residence** (decision 0029;
`scripts/validation/score_residence_counting.py`, outputs in
`$GLIDE_AGENT_OUTPUTS/agents/A2/counting/`). The scorer measures each rule's
counting error apart from the trajectory error. It records the production
step's sub-step positions (60 s outer step, 16 sub-steps of 3.75 s), rebuilds
each particle's path at the sub-step times (advection and meander spread
uniformly over the step), and takes as reference the midpoint rule on that path
with 8 samples per sub-step (0.47 s), each sample binned by its own cell and age
and divided by its own $\rho_d$. The three rules are counted from the same
trajectories. The reference is converged: 1, 2 and 4 samples per sub-step differ
from 8 by ≤ 0.025% in every region of the smoke run and the synthetic columns, and the composite trapezoid on the sub-step positions by ≤ 0.1%.
The offline tallies of each rule match production runs of that rule, same seed,
to the float32 accumulation of the production grid (exactly, with a float64
grid), and the hooked run is bit-identical to an unhooked one. The scorer's
tallies are in degrees, so it runs GLIDE in the degrees frame
(`GLIDE_POSITION_FRAME=degrees`, §2) and exits if given another; the scores above
predate the metric frame, which differs from degrees by float32 rounding.

Error against the reference on the smoke run (Mace Head, 10 m inlet, 1 day, CPU,
three seeds, 0–40 m unless stated, mean over seeds; the s.d. over seeds is
≤ 0.27 percentage points; `tables/scores_smoke_w.md`):

| rule | receptor cell | ring 1 | rings 2–3 | rings 4–10 | beyond 10 | 0–40 m total | 40–1000 m | first hour | cell-wise L1 |
|---|---|---|---|---|---|---|---|---|---|
| `endpoint` | −10.77% | +0.17% | −0.12% | +0.03% | +0.07% | −1.25% | +0.04% | −7.59% | 1.62% |
| `step_mean` | +0.74% | −2.87% | −3.85% | −4.91% | −4.02% | −3.46% | +0.21% | +0.09% | 3.64% |
| `trapezoid` | −0.44% | +0.17% | −0.12% | +0.03% | +0.02% | −0.03% | +0.00% | −0.34% | 0.35% |

(Rings are Chebyshev distances in cells from the receptor's cell; "first hour" is
the first hourly time-ago bin; the L1 error is Σ|rule − reference| over the
0–40 m cells divided by the reference's 0–40 m total.) The same release at 12 UTC
(daytime; `tables/scores_smokeday_w.md`, three seeds): `endpoint` −7.69% in the
receptor's cell and −0.60% in total, `step_mean` +0.59% and −0.1 to −1.4% in the
rings, `trapezoid` −0.28% and within ±0.06% elsewhere (L1 0.88 / 0.80 / 0.28%).

- `endpoint` misses about one step of release residence in the receptor's cell
  and is unbiased elsewhere. The right-rectangle rule on the sub-step positions
  has a receptor-cell error proportional to its spacing (−0.66, −1.32, −2.6,
  −5.2% at 3.75, 7.5, 15 and 30 s), which locates the error at the first step.
- `step_mean` gets the first step about right but undercounts the surface layer
  everywhere else: the mean of two heights a layer-depth apart lies above the
  layer the particle spent its time in. In horizontally uniform, equilibrated
  Hanna columns at Δt = 60 s (no receptor, so nothing but this mechanism) it
  undercounts 0–40 m by 14.6% ($u_*$ = 1 m s⁻¹, $h$ = 300 m and 1,000 m), 6.4%
  (convective, $h$ = 1,500 m) and 0.9% ($u_*$ = 0.4 m s⁻¹), while `endpoint`
  and `trapezoid` are within 0.1%.
- `trapezoid` is within 0.5% of the reference in every region of the smoke run
  and of the synthetic plumes from a 10 m release (neutral, convective, stable;
  25 km cells), with cell-wise L1 errors of 0.05–0.35%.
- Where cells are only a few steps wide, single crossings show: with 1 km cells
  and a 3 m s⁻¹ wind (5.5 steps per cell) `trapezoid` is −2.0% in the receptor's
  cell and +1.9% in the next ring, `step_mean` +3.6% and −0.9%, `endpoint`
  −23% and +1.9%; the 0–40 m totals of `trapezoid` and `step_mean` are within
  0.01%, and the L1 errors are 0.72%, 0.94% and 3.25%.
- The analytic plume (`tests/test_plume_footprint.py`: homogeneous OU, $u' = 0$,
  release at 50 m, 500 m cells = 100 s of travel; run here with 16 OU sub-steps
  per outer step) cannot rank the rules. Its release is above the 0–40 m layer,
  so `trapezoid` and `endpoint` count the same 0–40 m residence (*derived* above;
  *measured* equal). With deterministic along-wind motion, the cell indicator is
  sampled at fixed phases, so the column errors are aliasing, and which of
  `endpoint` and `step_mean` wins depends on where the cell edges fall: near the
  receptor (< 2 $T_L$), mean relative column error against the reference,
  `endpoint` / `step_mean`, three seeds, is 2.0% / 0.0% at Δt = 5 s with the
  test's geometry (edges on step times) and 0.4% / 2.0% with the receptor 0.63
  of a cell from the edge; 8.4% / 0.8% and 7.6% / 4.0% at 20 s; 21% / 38% and
  41% / 21% at 60 s, where every rule is 26% off in the far field (one or two
  samples per 100 s column). The reference itself is within 1–2% of the closed
  form at every Δt (`tables/scores_synth_u.md`). The A2 acceptance test ("`step_mean`
  no worse at Δt, better at 4Δt") passes partly because of that alignment: with
  the edges moved, `step_mean` is still better at 20 s but worse at 5 s.

Against `endpoint` on production runs (same seeds, so the changes are paired;
`tables/production_*.md`): on the smoke run `trapezoid` adds +11.66% (s.d. over
seeds 0.03) to the receptor's 0–40 m cell and +1.25% to the 0–40 m total, and
changes every ring by ≤ 0.05%; `step_mean` gives +12.9% in the cell, −3.0 to
−4.9% in the rings and −2.24% in total. On the reference configuration (`configs/ab_multisite_perf.yaml`, GPU, 144
releases from Mace Head 10 m, Ridge Hill 90 m and Tacolneston 185 m, 5 days back,
seeds 42/43/44; `tables/production_ref.md`), `trapezoid` changes only the 10 m
inlet: Mace Head +7.49% in the receptor's cell and +0.37% on the 0–40 m total
(day +0.26%, night +0.45%), every ring ≤ 0.05%; at the two elevated inlets the
release half lies above the 0–40 m layer and the change is ≤ 0.04% everywhere.
`step_mean` lowers the 0–40 m total at every site (−2.0% Mace Head, −3.2% Ridge
Hill, −3.5% Tacolneston), most near elevated inlets at night (Ridge Hill rings
2–3 −16%, Tacolneston receptor cell −13%). The s.d. over seeds of these paired
changes is ≤ 0.01 points for `trapezoid` and ≤ 0.08 for `step_mean` except its receptor cells (≤ 2.1);
for scale, endpoint's own 0–40 m total varies between seeds by 0.26–0.44% per
release (median).

**Accumulation precision.** The footprint is summed in float64 by default and
rounded once when the batch is written; the store stays float32
(`output_grid.accumulation_dtype`: `auto`, the default, is float64 on CPU and
CUDA and float32 on MPS, which has no float64 tensors, with a warning; `float32`
and `float64` force one; decision 0029, adopted 30 Nov 2026). The run records the
dtype it used in `run_metadata.json`. On
the reference configuration (seed 42, worst cell per release among cells above
25% of the layer's maximum, outside the receptor's 3 × 3; decision 0029) the
float32 error against float64 is p90 0.11–0.14%, max 0.29% in 40–1000 m for
`endpoint`, and p90 0.51–0.76%, max 1.21% for `trapezoid`, which adds twice as
many half-sized contributions. With float64 grids the two rules agree to
≤ 0.026% in 0–1000 m outside the receptor's cells; the remaining 1–5 km
difference is the half step `trapezoid` does not count at each particle's final
position (correlation 0.9986 with that prediction). Cost: about 0.1 GiB more
device memory (one batch's grid), no measurable time.

**The dry-air density at the particle.** $\rho_d = (p - e)/(R_d T)$ with
$R_d = 287.05$ J kg⁻¹ K⁻¹ and the vapour pressure $e = q p / (0.622 + 0.378 q)$
from the specific humidity $q$. $T$, $q$ and the surface pressure $p_s$ are
interpolated to the particle's position (trilinearly, with the same vertical
lookup as the wind) in the step's met window and with the step's time weight,
as the step itself uses them. The met window holds no 3-D pressure, so the
pressure at the particle's height $z$ above the ground is the surface pressure
carried up hydrostatically,

$$
p(z) = p_s \exp\!\left(-\frac{g\,z}{R_d\,\bar T_v}\right), \qquad T_v = T\,(1 + 0.6077\,q),
$$

with the layer-mean virtual temperature $\bar T_v$ taken at $z/2$. This is the
hypsometric relation GLIDE already uses to reconstruct model-level pressure
from the surface pressure (decision 0010), applied from the ground to the
particle; the midpoint rule's error is below 10⁻⁷ in $p$ over the 40 m
layer. The fields move to the device once per met window; each step is tensor
operations on the whole particle buffer, with no host synchronisation
(decision 0004). Dividing while counting captures the pairing of residence and
density (more time near the ground at night, in denser air) that dividing the
summed residence by one density per cell misses (decision 0022).

**Conversion to STILT units.** For a `dry_air` footprint,

$$
f_{\mathrm{STILT}}(y,x) \ =\  \frac{m_{\mathrm{air}}}{h_{\mathrm{sfc}}} \sum_{t}\sum_{z \in \text{surface layer}} f\big[t,z,y,x\big]
$$

giving $\mathrm{m^2\ s\ mol^{-1}}$, equivalently
$(\mathrm{mol/mol})/(\mathrm{mol\ m^{-2}\ s^{-1}})$, for the dry-air mole
fraction (`docs/reference-runs.md` §6). Here $h_{\mathrm{sfc}}$ is the depth of
the surface layer being integrated over — 40 m by convention, and **not** the
boundary-layer depth $h$ of §2 — and $m_{\mathrm{air}} = 0.02897\ \mathrm{kg\ mol^{-1}}$
is the molar mass of dry air. For a `none` footprint (plain seconds) the density
is applied afterwards, as in Lin et al. (2003) Eq. 5, dividing by a surface air
density $\bar\rho$ (a scalar, or a 2-D field from `surface_air_density_from_met`, on pressure- or model-level stores);
that is biased where residence and density vary together (decision 0022).
`to_stilt_surface_footprint` reads the footprint's `density_weighting`
attribute, applies the matching formula, and refuses a density for a `dry_air`
footprint, which would divide twice. Bins that only partially overlap the chosen
surface layer are credited by their overlap fraction.

The whole chain — advection, turbulence, reflection, gridding, and the STILT
conversion — is validated end-to-end against an analytic reflected-Gaussian plume
in `tests/test_plume_footprint.py`, matching absolute magnitude to within 1%.

---

## 8. Known approximations

Stated plainly, because they bound what the model can be trusted for.

| Approximation | Consequence |
| --- | --- |
| Gaussian vertical velocity PDF everywhere — no skewed convective-boundary-layer PDF | Under-represents the updraft/downdraft asymmetry of a strongly convective BL. Thomson (1987, §5.2) found ground-level concentration relatively insensitive to skewness even where dispersion aloft is sensitive, so this is defensible for a surface-flux footprint model — but it is a modelling choice, not a free lunch. |
| A fixed sub-step count, $n = 32$ at $\Delta t = 60$ s (1.875 s; 16 until 30 Nov 2026) | Near-surface well-mixed error, closed boundary layer, at $n = 32$: +2.1% / +2.2% (stable, lowest 5% / 0–40 m), +0.6% / +0.9% (neutral), −1.3% / −1.7% (convective), particle noise about ±1% (§6; at $n = 16$: +3.9% / +4.0%, +0.4% / +0.7%, −2.9% / −3.6%); the same first-order error leaves the top 50 m of a stable boundary layer 1.6% short (3.3% at 16). The predicted enhancement of an emission pulse is about 1% below the 128-sub-step result (decision 0027; [VALIDATION.md §3](VALIDATION.md#3-the-analytic-verification-tests)). In the free troposphere $T_{Lw}$ can fall below the sub-step; how often is recorded per run (`runtime.substep_exceedance`). Where it comes from (task A5a, 18-19 Dec 2026, reviewed; [dev/agent/progress/A5A-SUB.md](../dev/agent/progress/A5A-SUB.md)): each sub-step adds the drift kick $\Delta\,a$ to $w'$ and then moves the particle with the new $w'$, so the drift displaces it by $a\Delta^2$ where a constant acceleration gives $a\Delta^2/2$. To leading order in $\sigma_w T_{Lw}/H$ (the diffusion limit) this leaves $\partial \ln p/\partial z = (\Delta/2T_{Lw})(\partial \ln\sigma_w^2/\partial z + \partial \ln\rho/\partial z)$: first order in $\Delta$, a surplus near the ground where $\sigma_w$ falls with height (stable), a deficit where it rises (convective) (derived twice, independently; it reproduces the measured stable profile layer by layer, and is about 30% low in a review column with $\sigma_w T_{Lw}/H \approx 0.36$). Moving each particle with $w' - \Delta a/2$ removes it: `turbulence.drift_displacement: half` (§6, "The drift in the displacement"; off by default, proposed in [decision 0042](../dev/decisions/0042-half-kick-drift-displacement.md)). With it the closed columns are within 0.006 of well mixed at every count from 8 to 64 (stable 32: 1.001 against 1.030), the stable-top exchange ratio of the σ-floor gate falls from 1.16 to 1.07 at 16 sub-steps, and on six real nights and two days no sub-step dependence is resolved between 8 and 64 (pooled differences against 128 within 0.2%; differences that small are not resolved at one seed), against +1% to +2.7% for production at 32. The pre-stated interface test failed in 2 of 24 entries; the independent review attributes the change beside $h$ to the bulk correction, not the interface. Where the sub-step approaches $T_L$ the correction is not the right one (steep column, $\Delta/T_L$ up to 3.75: +0.12 left, production +1.07) (measured; [validation/substep-error.md](validation/substep-error.md)) |
| The boundary-layer top is a jump of $\sigma_w$ and $T_{Lw}$ to the free-troposphere closure, treated as a Thomson–Physick–Maryon interface (§5, decision 0028) | Well-mixed-consistent for any sub-step if $\sigma$ were constant on each side; the interface does not smooth the jump, which is a property of the two parameterisations, not of the atmosphere. $h$ is fixed per particle within an outer step. Horizontal velocities are scaled on transmission like $w'$. The optional surface layer's seam at $0.1h$ is not treated as an interface. |
| Turbulent exchange across a stable boundary-layer top is set by the numerical floor $\sigma_{\min}$ = 1 mm s⁻¹ (§3.3, decision 0030) | The Hanna profile vanishes at a stable $h$, so the floor, through the interface, passes $\sigma_{\min}/\sqrt{2\pi}$ (0.4 mm s⁻¹) each way; exchange scales with $\sigma_{\min}$ below about 10⁻² m s⁻¹. The value was chosen for numerical safety, not as a physical exchange rate; FLEXPART reflects at $h$ instead. Open question. |
| Turbulence support fields ($\rho$, free-troposphere $\sigma/T_L$, meander $\sigma$) built once per meteorology hour at the window midpoint | A met-cadence approximation (<1%/hr drift), matching how FLEXPART-class models refresh turbulence fields. Per-particle interpolation through those fields is unchanged. |
| Deep convection works on the transport grid's levels: a mover is placed between levels `dest − 1` and `dest` (not in the layer its mass describes), the bottom layer's mass is near zero (pressure constant-extrapolated below ERA5's lowest model level), the cloud base and top are grid levels, and detrainment is linear in level index (task A5A-GRID and its review) | In the one case measured (17 Jan 2024), the Mace Head 0–40 m footprint on 40 levels is +1.04% ± 0.05% above 240 levels, and −0.02% ± 0.04% with convection off; Tacolneston keeps +0.24% (day) and +0.38% (night) without convection. Correcting the placement alone lowers the default Mace Head 0–40 m footprint 4.8%, reverses the grid sensitivity to −1.27% ± 0.08%, and exposes the bottom-layer mass error (0–10 m drains about 3.5% per event offline); a fix needs both. Both are corrected behind `convection.emanuel.mass_consistent_layers` (off by default; task CONVFIX, decision 0041 proposed): a well-mixed column then stays well mixed within 0.02% per event in every bin against the true air mass (measured by the independent review); the default Mace Head 0–40 m footprint falls 4.79% ± 0.04% (Tacolneston −3.09% by day, −1.61% at night), and the 40-vs-240 sensitivity becomes −1.23% ± 0.07% at Mace Head (on a more convective day, 19 January, +0.70% against production's +4.39%; +0.18% with convection off that day; ± are spreads over 16 releases of one day, one seed). The remainder is argued, not shown, to come from the cloud base, top and flux being diagnosed on grid levels (an offline fixed-cloud test; no particle run with a fixed cloud) ([validation/grid-sensitivity.md](validation/grid-sensitivity.md) §6). With the option off the defects stand. |
| Deep convection assigns each particle to the nearest meteorology column | Each (lon, lat) column has its own parcel lift, trigger and matrix (task A02), fired once per meteorology interval read from the store. A particle near a column boundary takes the nearest column's matrix rather than a blend. See [convection.md](convection.md) §1 and §7. |
| Each step's residence is counted from at most two positions: half at each end (`output_grid.deposition.position: trapezoid`, the default; decision 0029) or the step's end (`endpoint`) | The cell indicator is sampled at 60 s, so a particle crossing a cell or bin edge during a step is credited by where its sample points fall, not by when it crossed. Scored against fine-time residence on the same trajectories (§7): `endpoint` misses the first half step at the release point (−10.8% in the receptor's 0–40 m cell and −1.25% on the 0–40 m total of the smoke run) and is otherwise within ±0.2%; the removed `step_mean` undercounted the 0–40 m layer wherever a step's vertical displacement is comparable to it (−3 to −5% outside the receptor's cell on the smoke run, up to −15% in strong turbulence); `trapezoid` is within 0.5% in every region scored. Where cells are only a few steps wide, single crossings leave errors of a few per cent per cell for every rule (±2% with 1 km cells at 3 m s⁻¹), and with deterministic along-wind motion (the analytic plume) they alias. |
| Initial $u', v', w'$ drawn from $N(0, \sigma^2)$ at the particle when it first moves (decision 0037), through the first step's σ carry, so σ is taken at the start of its first step (the release position moved by at most one step of mean wind), not exactly at the release point | Until 30 Nov 2026 particles started at $u' = v' = w' = 0$, which this table called harmless (equilibration within one $T_L$, typically ~100 s). It was not for near-field sources of an elevated inlet: for a 650–750 m inlet in a 1,000 m convective layer, the sensitivity to a surface patch 1–5 km upwind was 16% low against a forward tracer and against the same run started from the Eulerian Gaussian (16.5% ± 0.2% at 64 sub-steps; −1.4% with the Eulerian start), and about 1% for patches 7–19 km upwind (task HXREC, PR #90, measured; [VALIDATION.md §3](VALIDATION.md#3-the-analytic-verification-tests)). Decision 0037 resolves it. The meander velocities still start at 0. |
| Virtual temperature approximated as $T$ in the Obukhov length | Humidity correction is small; deferred. |
| Horizontal turbulence on the grid axes (`turbulence.horizontal_frame: grid`, kept to reproduce runs made before 28 Nov 2026; the default is now `wind`) | Hanna's along-wind statistics are applied east–west and the cross-wind ones north–south, so stable and neutral plume spread depends on the wind direction relative to the grid (§3.4). `wind`, the default, applies them along and across the wind, as FLEXPART does (decision 0032). |
| No horizontal well-mixed drift, for either frame | Particles collect slowly where horizontal $K$ is small (the meander row below is the same effect). With `wind`, $K$'s orientation follows the wind, which adds a sink at calm points of $2\pi(K_u - K_v)$ times the concentration, a disk of tracer of about 220 m (stable) to 540 m (neutral) radius per hour (decision 0032, derived; measured in a test vortex). In three calm or turning-wind winter cases at UK sites no deficit was found near the receptor or in the plume core (decision 0032, "Calm and turning-wind cases"). |
| $u'$, $v'$ rescaled for the vertical gradient of $\sigma_u$, $\sigma_v$ by end points only | Exact for Hanna's independent Gaussian components (decision 0035); would need revisiting if a $u'w'$ covariance were added. Before decision 0035 there was no correction, and near a stable top $\langle u'^2/\sigma_u^2\rangle$ grew to about 2 within an hour (as in FLEXPART). |
| Free-troposphere horizontal turbulence treated as isotropic with the vertical | The unresolved-mesoscale horizontal spread is carried separately by the meander process. |
| Meander process has no drift correction for its spatially varying $\sigma_m$ | Particles collect slowly where $\sigma_m$ is small: after 10 days, 0.8–1.9% systematic unevenness in 0.25° cells and 0.35–0.75% in 1° cells, below particle noise at validation particle counts (task A03; [turbulence.md §7](turbulence.md#7-meander-unresolved-mesoscale-motion)). Left uncorrected in v1 (decision of 24 Nov 2026). |
| Meander velocities start at zero and reach $N(0, \sigma_m^2)$ over $\tau_m$, while the turbulent velocities start from their stationary distribution (decision 0037) | The plume is too narrow, along and across the wind, by a displacement variance $(\sigma_m\tau_m)^2(1 - e^{-t/\tau_m})^2$: at most a length $\sigma_m\tau_m$, 0.1–0.2 km at the median $\sigma_m$ and 0.7–0.8 km at its 99th percentile on hourly ERA5 (10–700 m; derived for a uniform $\sigma_m$). Measured against the stationary start (task MEANDER, [VALIDATION.md §3](VALIDATION.md#how-the-meander-velocities-start--test_reciprocity_meanderpy)), 0–40 m footprint summed over ages: sums over rings of cells around the receptor change by under 0.5% on the shipped output grid (cells of about 25 km); single cells of that grid by 2.0% root mean square, up to 6%, on the most meander-prone night of January 2024 at Tacolneston, and by no more than 0.35% beyond the noise in the other releases run; single cells of 2.8 km by 1.0–1.5% root mean square, up to 5%, on a day of ordinary $\sigma_m$ (15 January). Two dates, one seed per date and grid. In a synthetic forward/backward test with rows 2.8 km wide 11–19 km upwind, the axis row is up to 0.7% high at $\sigma_m$ = 0.1 m s⁻¹ and 7–11% high at 0.45 m s⁻¹. The option `turbulence.meander.stationary_start` (default false; task MEANDERFIX, proposed decision 0040) starts them from $N(0, \sigma_m^2)$ instead. |

Beyond these, the transport physics as a whole **has not been validated against
external references**. The analytic tests below verify GLIDE against closed-form
solutions; they do not establish that the parameterisations are right for the
real atmosphere. See [VALIDATION.md](VALIDATION.md) and
[../STATUS.md](../STATUS.md).

---

## 9. References

- Flesch, T. K., Wilson, J. D., Yee, E. (1995). Backward-time Lagrangian
  stochastic dispersion models and their application to estimate gaseous
  emissions. *J. Appl. Meteor.* 34, 1320–1332.
- Lin, J. C., Gerbig, C., Wofsy, S. C., Andrews, A. E., Daube, B. C., Davis,
  K. J., Grainger, C. A. (2003). A near-field tool for simulating the upstream
  influence of atmospheric observations: STILT. *J. Geophys. Res.* 108, 4493.
- Seibert, P., Frank, A. (2004). Source–receptor matrix calculation with a
  Lagrangian particle dispersion model in backward mode. *Atmos. Chem. Phys.* 4,
  51–63.
- Stohl, A., Thomson, D. J. (1999). A density correction for Lagrangian particle
  dispersion models. *Boundary-Layer Meteorol.* 90, 155–167.
- Taylor, G. I. (1921). Diffusion by continuous movements. *Proc. London Math.
  Soc.* 20, 196–212.
- Thomson, D. J. (1987). Criteria for the selection of stochastic models of
  particle trajectories in turbulent flows. *J. Fluid Mech.* 180, 529–556.
- Thomson, D. J., Physick, W. L., Maryon, R. H. (1997). Treatment of interfaces
  in random walk dispersion models. *J. Appl. Meteor.* 36, 1284–1295. (GLIDE
  uses the §3 "alternative approach", with §4's treatment of jumps of $h$ in
  time; checked against the paper, decision 0028.)
- Wilson, J. D., Flesch, T. K. (1993). Flow boundaries in random-flight
  dispersion models: enforcing the well-mixed condition. *J. Appl. Meteor.* 32,
  1695–1707.
- Wilson, J. D., Legg, B. J., Thomson, D. J. (1983). Calculation of particle
  trajectories in the presence of a gradient in turbulent-velocity variance.
  *Boundary-Layer Meteorol.* 27, 163–169.
