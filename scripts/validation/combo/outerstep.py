"""Hooks and idealised cases of task OUTERSTEP (docs/validation/outer-step-convergence.md),
used by ``runner.py outerstep`` and ``runner.py oscolumn``. A study: nothing under ``src/``
changes; the hooks act inside the runner's own process only.

**Common random numbers across outer steps** (``install_common_noise``). In production every
random number of the step comes from torch's default generator, in the order the step asks:
per sub-step three normals (u′, v′, w′) and the boundary-layer-top coin, then two normals per
outer step for the meander. Runs at 60, 30 and 15 s with the same sub-step length therefore
fall out of register after the first outer step (two meander normals per outer step), and
their members do not pair. The hook replaces the source of the numbers, not their
distribution:

* sub-steps: one generator of its own, read in sequence. The sub-step length is the same at
  every outer step and the steps start at the same time, so sub-step j of the run gets the
  same numbers whatever the outer step;
* meander: a second generator gives a pair of normals per ``BASE_S`` (15 s). An outer step of
  k ticks uses their Ornstein-Uhlenbeck combination
  η = sqrt((1 − a²)/(1 − a^{2k})) Σ_i a^{k−1−i} ξ_i, a = exp(−BASE_S/τ_m), which is N(0, 1)
  and independent from step to step; with σ_m constant the meander velocity at the end of the
  step is then the same number at every outer step;
* convection: its own generator, seeded per met bracket, so its draws neither depend on nor
  shift the others.

Every number is still an independent standard normal or uniform, so no expected value
changes; only the correlation between runs does.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

BASE_S = 15.0
SUBSTEP_S = 1.875
STATE: dict = {"steps": 0, "installed": False}


class CommonNoise:
    """The stand-ins for ``torch.randn_like`` / ``torch.rand_like`` inside one step core."""

    def __init__(self, seed: int, base_s: float = BASE_S):
        self.seed, self.base_s = int(seed), float(base_s)
        self.g_sub = self.g_meander = None
        self.n_normal = 0
        self.plan: tuple[int, int, float] = (0, 1, 1.0)

    def _gens(self, device):
        if self.g_sub is None:
            self.g_sub = torch.Generator(device=device)
            self.g_sub.manual_seed(self.seed * 1_000_003 + 11)
            self.g_meander = torch.Generator(device=device)
            self.g_meander.manual_seed(self.seed * 1_000_003 + 500_009)

    def begin(self, n_substeps: int, dt_seconds: float, tau_m: float) -> None:
        k = float(dt_seconds) / self.base_s
        self.n_normal = 0
        self.plan = (3 * int(n_substeps), int(round(k)), float(tau_m))
        self.k_exact = k

    def randn_like(self, x, **_kw):
        self._gens(x.device)
        i, self.n_normal = self.n_normal, self.n_normal + 1
        n_sub, k, tau = self.plan
        if i < n_sub:
            return torch.randn(x.shape, generator=self.g_sub, device=x.device, dtype=x.dtype)
        # Meander: u then v. Each tick's pair is drawn when u is asked for.
        if abs(self.k_exact - k) > 1e-9 or k < 1:
            raise RuntimeError(f"the outer step is not a multiple of {self.base_s} s")
        if i == n_sub:
            a = math.exp(-self.base_s / tau)
            w = np.array([a ** (k - 1 - j) for j in range(k)])
            w = w * math.sqrt((1 - a * a) / (1 - a ** (2 * k)))
            acc = torch.zeros((2, *x.shape), device=x.device, dtype=x.dtype)
            for wj in w:  # one draw per tick: the stream does not depend on k
                acc += float(wj) * torch.randn(
                    (2, *x.shape), generator=self.g_meander, device=x.device, dtype=x.dtype
                )
            self._pair = acc
            return acc[0]
        if i == n_sub + 1:
            return self._pair[1]
        raise RuntimeError("more normals than one step core draws")

    def rand_like(self, x, **_kw):
        self._gens(x.device)
        return torch.rand(x.shape, generator=self.g_sub, device=x.device, dtype=x.dtype)


def install_common_noise(seed: int) -> CommonNoise:
    """Wrap ``HannaScheme._step_core`` (and the convection's generator) for this process."""

    from lpdm.convection import emanuel as E
    from lpdm.turbulence.hanna import HannaScheme

    noise = CommonNoise(seed)
    if STATE["installed"]:
        raise RuntimeError("common noise is already installed")
    core = HannaScheme._step_core
    randn_like, rand_like = torch.randn_like, torch.rand_like

    def wrapped(self, **kw):
        noise.begin(self.n_substeps, kw["dt_seconds"], self.meander_timescale_seconds)
        torch.randn_like, torch.rand_like = noise.randn_like, noise.rand_like
        try:
            out = core(self, **kw)
        finally:
            torch.randn_like, torch.rand_like = randn_like, rand_like
        want = 3 * self.n_substeps + (2 if self.meander_enabled else 0)
        if noise.n_normal != want:
            raise RuntimeError(f"{noise.n_normal} normals drawn in a step, expected {want}")
        STATE["steps"] += 1
        return out

    HannaScheme._step_core = wrapped
    convect = E.EmanuelReducedConvection.maybe_convect

    def maybe_convect(self, *args, **kw):
        eng, win = kw["engine"], kw["met_window"]
        g = torch.Generator(device=eng.device)
        g.manual_seed(noise.seed * 1_000_003 + 700_001 + int(win.metadata.time_start.timestamp()))
        kw["generator"] = g
        return convect(self, *args, **kw)

    E.EmanuelReducedConvection.maybe_convect = maybe_convect
    STATE.update(installed=True, core=core, convect=convect)
    return noise


def uninstall_common_noise() -> None:
    from lpdm.convection import emanuel as E
    from lpdm.turbulence.hanna import HannaScheme

    if STATE["installed"]:
        HannaScheme._step_core = STATE.pop("core")
        E.EmanuelReducedConvection.maybe_convect = STATE.pop("convect")
        STATE["installed"] = False


# ----------------------------------------------------------------------------- column

# Idealised cases: ``nearrec.column_met`` keywords, the release height, hours, and the layers
# whose residence is measured (0 to each of ``below`` m). A deep stable layer (h 1500 m) keeps the
# ground and the boundary-layer top apart, so each can be in play alone; h rises downwind by
# 10 m per km and the resolved w is -2 cm/s at h (falling to 0 at the ground), stronger than
# on the real nights so that the error is measurable at 15 s.
_DEEP = dict(h0=1500.0, grad_m_per_km=10.0, w0=-0.02)
COLUMN_CASES: dict[str, tuple[dict, float, float, tuple[float, ...]]] = {
    "interior": (_DEEP, 750.0, 1.0, (650.0,)),  # neither the ground nor h in play
    # Added after "interior" ran: there the symmetric error at 120 s is below its paired noise,
    # so its order cannot be read. The same with forcing far beyond a real night's (w +50 cm/s at
    # h, 17.5 m/s of shear, h rising 20 m per km, u* 0.5), chosen only to make the error visible.
    "interior_strong": (
        dict(h0=3000.0, grad_m_per_km=20.0, w0=0.5, u_top=20.0, ustar=0.5),
        1500.0,
        0.5,
        (1200.0,),
    ),
    "ground": (_DEEP, 10.0, 2.0, (40.0, 200.0)),
    "interface": (_DEEP, 1450.0, 1.0, (1350.0,)),
    "both": (dict(h0=217.0, grad_m_per_km=1.0, w0=-0.01), 185.0, 3.0, (40.0,)),
    "jan17like": (dict(h0=277.0, h_end=168.0, grad_m_per_km=1.3), 185.0, 3.0, (40.0,)),
}


def column_run(met, *, split: str, dt: float, hours: float, z0: float, below: tuple,
               members: int, n_per: int, seed: int) -> dict:  # fmt: skip
    """Backward run in an idealised column on the CPU static path (production
    ``_step_core``, ``drift_displacement: half``, sub-steps of 1.875 s) with common random
    numbers. Trapezoid counting (half weight at the first and the last node), as the
    production deposit. Per member: residence below each ``below`` m (s per particle), its
    along-wind first moment (km), the mean along-wind position, mean height and height
    variance at the end; and the share of particles that touched the ground layer (< 10 m) or
    were ever on the other side of h (whether each boundary is in play)."""

    import sys
    from datetime import timedelta
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
    from nearrec import COLUMN_LAT0, COLUMN_LON0

    from lpdm.gpu_engine import GPUEngine
    from lpdm.turbulence import HannaScheme

    n_sub = dt / SUBSTEP_S
    if abs(n_sub - round(n_sub)) > 1e-9:
        raise SystemExit(f"dt {dt} is not a whole number of {SUBSTEP_S} s sub-steps")
    t0 = time.time()
    torch.manual_seed(seed)
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    scheme = HannaScheme(n_substeps=int(round(n_sub)), static_substeps=True,
                         drift_displacement="half", step_splitting=split)  # fmt: skip
    n = members * n_per
    p = torch.zeros(n, 4, dtype=torch.float32)
    p[:, 0], p[:, 1], p[:, 2], p[:, 3] = COLUMN_LON0, COLUMN_LAT0, z0, 1.0 / n
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    md = met.metadata
    span = (md.time_end - md.time_start).total_seconds()
    active = torch.ones(n, dtype=torch.bool)
    n_steps = int(round(hours * 3600 / dt))
    km = 111.32 * math.cos(math.radians(COLUMN_LAT0))
    ib = list(met.channel_names).index("blh")
    lon = np.asarray(md.lon, float)
    h_s, h_e = met.hour_start[ib, 0, 0].numpy(), met.hour_end[ib, 0, 0].numpy()
    res = {b: torch.zeros(n, dtype=torch.float64) for b in below}
    mom = {b: torch.zeros(n, dtype=torch.float64) for b in below}
    low_seen = torch.zeros(n, dtype=torch.bool)
    side0, crossed = None, torch.zeros(n, dtype=torch.bool)
    install_common_noise(seed)
    try:
        for k in range(n_steps + 1):
            z = p[:, 2]
            x_km = (COLUMN_LON0 - p[:, 0].double()) * km  # upwind distance
            w = dt * (0.5 if k in (0, n_steps) else 1.0)
            for b in below:
                c = (z <= b).double() * w
                res[b] += c
                mom[b] += c * x_km
            low_seen |= z < 10.0
            al = 1.0 - k * dt / span
            h_x = np.interp(p[:, 0].numpy(), lon, al * h_e + (1 - al) * h_s)
            side = z.numpy() > h_x
            side0 = side if side0 is None else side0
            crossed |= torch.from_numpy(side != side0)
            if k == n_steps:
                break
            t_cursor = md.time_end - timedelta(seconds=k * dt)
            t_alpha = ((t_cursor - md.time_start).total_seconds() - 0.5 * dt) / span
            p, state = scheme.step(particles=p, state=state, met_window=met, t_alpha=t_alpha,
                                   dt_seconds=dt, active_mask=active, engine=engine)  # fmt: skip
    finally:
        uninstall_common_noise()

    def by_member(x):
        return x.double().view(members, n_per).mean(1).tolist()

    z = p[:, 2].double()
    return {"residence_s": {f"{b:g}": by_member(res[b]) for b in below},
            "moment_num": {f"{b:g}": by_member(mom[b]) for b in below},
            "x_end_km": by_member((COLUMN_LON0 - p[:, 0].double()) * km),
            "z_end_m": by_member(z), "z2_end_m2": by_member(z * z),
            "share_touched_10m": float(low_seen.double().mean()),
            "share_crossed_h": float(crossed.double().mean()),
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


def check_meander(k_list=(1, 2, 4, 8), tau: float = 1800.0, n: int = 200_000) -> dict:
    """The meander combination: with a constant sigma the OU velocity after 120 s is the same
    number for every outer step, and each step's normal has mean 0, variance 1 and no
    correlation with the next one's."""

    out = {}
    final = {}
    for k in k_list:
        noise = CommonNoise(3)
        u = torch.zeros(n, dtype=torch.float64)
        a = math.exp(-k * BASE_S / tau)
        etas = []
        for _ in range(8 // k):
            noise.begin(0, k * BASE_S, tau)
            eta = noise.randn_like(u)
            noise.randn_like(u)
            u = a * u + math.sqrt(1 - a * a) * eta
            etas.append(eta)
        final[k] = u
        out[f"k={k}"] = {"mean": float(etas[0].mean()), "var": float(etas[0].var()),
                         "lag1": float((etas[0] * etas[-1]).mean()) if len(etas) > 1 else None,
                         "max |u - u(k=1)| after 120 s": float((u - final[k_list[0]]).abs().max())}  # fmt: skip
    return out
