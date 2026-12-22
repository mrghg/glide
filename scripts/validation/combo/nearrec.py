"""Diagnostic hooks of task NEARREC (docs/validation/near-receptor-step-order.md), used by
``runner.py nearrec`` and ``runner.py column``. A study: nothing under ``src/`` changes;
``HannaScheme._step_core`` is wrapped inside the runner's own process only.

The wrapper re-runs the production core with its advection legs taken out (the core's
own leg replaced by the identity and its order set to ``advect_first``, so it does
exactly: read the column at the particles' horizontal position, the sub-steps, the
meander, the gate) and applies the legs around it itself, as ``_step_core`` does. For
the three production orders the result is bit-identical to the unwrapped core (checked
by ``runner.py column --check``). The variants change one thing each:

* ``col``: where the column is read, as a position on the step's full advection leg:
  ``post`` (production: after the leading leg), ``start``, ``mid`` (half way between the
  start and the end of the full leg), ``end``. The particles are moved to that position
  for the core and moved back by the same horizontal offset afterwards (the turbulence
  displacements are additive in x, y, so this reads the column there and changes nothing
  else).
* ``honly``: only h (``blh``) is read at ``col``; everything else where production reads it.
* ``z0``: the leading leg's vertical displacement is applied after the sub-steps instead
  of before them (then the smooth-wall reflection, as after a trailing leg).
* ``hoff``: h offset by a constant (m) after the production clamp.

``diag`` records per step and per release block (members are contiguous blocks of
``n_particles``) a vector of counts and sums (``DIAG_KEYS``), on the device, no host sync
per step; ``subset`` records heights and h for the first ``subset`` particles of block 0
for the first ``subset_steps`` steps.
"""

from __future__ import annotations

import numpy as np
import torch

ORDERS = {
    # name: (leading leg fraction, trailing leg fraction)
    "AV": (1.0, 0.0),
    "SYM": (0.5, 0.5),
    "TF": (0.0, 1.0),
}

# Variants: base order and the one change (module docstring).
VARIANTS = {
    "AV": dict(order="AV"),
    "SYM": dict(order="SYM"),
    "TF": dict(order="TF"),
    "AVc0": dict(order="AV", col="start"),
    "AVcm": dict(order="AV", col="mid"),
    "AVhm": dict(order="AV", col="mid", honly=True),
    "AVz0": dict(order="AV", z0=True),
    "AVz0cm": dict(order="AV", col="mid", z0=True),
    "TFce": dict(order="TF", col="end"),
    "TFcm": dict(order="TF", col="mid"),
    "SYMce": dict(order="SYM", col="end"),
    "AVhp10": dict(order="AV", hoff=10.0),
    "AVhn10": dict(order="AV", hoff=-10.0),
    "AVhp2": dict(order="AV", hoff=2.0),
    "AVhn2": dict(order="AV", hoff=-2.0),
    # The vertical part of the leg rearranged, the horizontal leg and the column read kept
    # as AV's (added after an independent review, which proposed them as AVzs/AVzT):
    # AVzs: half of the resolved vertical move before the sub-steps (a half leg from the
    #       node), the other half after them (a half leg from the post-sub-step position,
    #       its dz only): a Strang split of the vertical motion alone, SYM's half-correction
    #       of the w term.
    # AVzT: all of it after the sub-steps (a full leg from the post-sub-step position, dz
    #       only): TF's vertical arrangement, the full reversal of the w term.
    # AVz0 (above) adds the leading leg's dz, computed from the node, after the sub-steps:
    # with w uniform over a step's turbulent excursion it equals AVzT, not AVzs.
    "AVzs": dict(order="AV", zsplit="half"),
    "AVzT": dict(order="AV", zsplit="after"),
}
# Hourly met windows: the half legs' time weights as HannaScheme._half_leg_alphas.
WINDOW_SPAN_S = 3600.0
BASE_SPLIT = {"AV": "advect_first", "SYM": "symmetric", "TF": "turbulence_first"}

DIAG_KEYS = (
    "n_active",
    "n_node_le40",  # z at the step's upper node (before anything moves) <= 40 m
    "n_postT_le40",  # after the sub-steps, before a trailing leg
    "n_end_le40",  # at the end of the step
    "n_elev",  # E: active with 100 m < z_node < 600 m
    "sum_E_dh_fullleg",  # h(end of full leg) - h(start), over E
    "sum_E_dz_fullleg",  # z displacement of the full leg (resolved w), over E
    "sum_E_hused_minus_hmid",  # h used by the turbulence - h at the half-way position, over E
    "n_E_above_hused_at_T",  # z at the start of the sub-steps > h used, over E
    "n_E_above_hmid_at_node",  # z_node > h(mid), over E (the symmetric reference)
    "n_leg_ground",  # leg crossings of z = 0 (leading or trailing)
    "n_E_below_hused_postT",  # in the boundary layer after the sub-steps, over E
    "sum_E_hused",  # h used, over E
    "n_cross_down_40",  # node above 40 m and end at or below 40 m
)

STATE: dict = {"variant": None, "diag": False, "subset": 0, "subset_steps": 240,
               "block": None, "rows": [], "sub": [], "calls": 0}  # fmt: skip
_ORIG: dict = {}


def _identity_leg(particles, *args, **kwargs):
    return particles


def install(variant: str, *, diag: bool = False, block: int | None = None, subset: int = 0,
            subset_steps: int = 240) -> None:  # fmt: skip
    """Wrap ``HannaScheme._step_core`` for this process (idempotent)."""

    from lpdm.turbulence.hanna import HannaScheme

    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant}; one of {sorted(VARIANTS)}")
    STATE.update(variant=variant, diag=diag, block=block, subset=subset,
                 subset_steps=subset_steps, rows=[], sub=[], calls=0)  # fmt: skip
    if "core" not in _ORIG:
        _ORIG["core"] = HannaScheme._step_core
        _ORIG["bilinear"] = HannaScheme._bilinear_at
        _ORIG["limit"] = HannaScheme._limit_blh
        HannaScheme._step_core = _wrapped_core


def uninstall() -> None:
    from lpdm.turbulence.hanna import HannaScheme

    if "core" in _ORIG:
        HannaScheme._step_core = _ORIG.pop("core")
        _ORIG.clear()


def _wrapped_core(self, **kw):
    v = dict(col="post", honly=False, z0=False, hoff=0.0, zsplit=None) | VARIANTS[STATE["variant"]]
    lead, trail = ORDERS[v["order"]]
    particles = kw.pop("particles")
    alpha = kw["alpha"]
    alpha_first, alpha_second = kw.get("alpha_first"), kw.get("alpha_second")
    dt = kw["dt_seconds"]
    engine = kw["engine"]
    active = kw["active_mask"]
    w_prime_in = kw["w_prime"]
    leg_args = (kw["m_start_uvw"], kw["m_end_uvw"])
    leg_kw = dict(level_arr=kw["level_arr"], ascending=kw["ascending"])
    gb = kw["grid_bounds"]
    adv = type(self)._advect_rk2

    def leg(p, a, seconds):
        return adv(self, p, *leg_args, a, gb, seconds, engine, **leg_kw)

    orig = particles
    if lead == 1.0:
        p_lead = leg(orig, alpha, dt)
    elif lead == 0.5:
        if alpha_first is None:
            raise RuntimeError("a half leg needs alpha_first: run with the symmetric split")
        p_lead = leg(orig, alpha_first, 0.5 * dt)
    else:
        p_lead = orig
    need_end = v["col"] in ("mid", "end") or STATE["diag"]
    p_end = None
    if need_end:
        p_end = p_lead if lead == 1.0 else leg(orig, alpha, dt)
    xy_post = p_lead[:, :2]
    xy_col = {
        "post": xy_post,
        "start": orig[:, :2],
        "mid": None if p_end is None else 0.5 * (orig[:, :2] + p_end[:, :2]),
        "end": None if p_end is None else p_end[:, :2],
    }[v["col"]]
    dz_lead = p_lead[:, 2] - orig[:, 2]
    p_in = p_lead.clone()
    if v["z0"]:
        p_in[:, 2] = orig[:, 2]
    half_shift = 0.25 * float(dt) / WINDOW_SPAN_S
    a_later = max(0.0, min(1.0, float(alpha) + half_shift))  # first half leg (backward)
    a_earlier = max(0.0, min(1.0, float(alpha) - half_shift))
    if v["zsplit"] == "half":
        p_in[:, 2] = leg(orig, a_later, 0.5 * dt)[:, 2]
    elif v["zsplit"] == "after":
        p_in[:, 2] = orig[:, 2]
    shift_back = v["col"] != "post" and not v["honly"]
    if shift_back:
        p_in[:, :2] = xy_col
    blh_field = kw["blh_field"]
    h_xy = xy_col if v["honly"] else None
    hoff = float(v["hoff"])
    bil = _ORIG["bilinear"]
    lim = _ORIG["limit"]

    def bilinear(field, lon0, lon1, lat0, lat1, px, py):
        if h_xy is not None and field is blh_field:
            px, py = h_xy[:, 0], h_xy[:, 1]
        return bil(field, lon0, lon1, lat0, lat1, px, py)

    saved_split = self.step_splitting
    self._advect_rk2 = _identity_leg
    self.step_splitting = "advect_first"
    if h_xy is not None:
        self._bilinear_at = bilinear
    if hoff:
        self._limit_blh = lambda b: lim(self, b) + hoff
    try:
        out = list(_ORIG["core"](self, particles=p_in, **kw))
    finally:
        self.step_splitting = saved_split
        for name in ("_advect_rk2", "_bilinear_at", "_limit_blh"):
            self.__dict__.pop(name, None)
    moved, w_new = out[0], out[3]
    if shift_back:
        moved = moved.clone()
        moved[:, :2] = moved[:, :2] + (xy_post - xy_col)
    if v["z0"]:
        moved = moved.clone()
        moved[:, 2] = moved[:, 2] + dz_lead
        moved, w_new = engine.reflect_surface(moved, w_new, z_surface=0.0)
    if v["zsplit"] is not None:
        a_tr, sec = (a_earlier, 0.5 * dt) if v["zsplit"] == "half" else (alpha, float(dt))
        dz_tr = leg(moved, a_tr, sec)[:, 2] - moved[:, 2]
        moved = moved.clone()
        moved[:, 2] = moved[:, 2] + dz_tr
        moved, w_new = engine.reflect_surface(moved, w_new, z_surface=0.0)
    post_t = moved
    n_leg_ground = (p_lead[:, 2] < 0.0) & active
    if trail > 0.0:
        moved = leg(moved, alpha if trail == 1.0 else alpha_second, trail * dt)
        n_leg_ground = n_leg_ground | ((moved[:, 2] < 0.0) & active)
        moved, w_new = engine.reflect_surface(moved, w_new, z_surface=0.0)
    am = active.unsqueeze(1)
    out[0] = torch.where(am, moved, orig)
    out[3] = torch.where(active, w_new, w_prime_in)
    if STATE["diag"]:
        _record(self, orig, p_lead, p_end, post_t, out[0], active, blh_field, gb, hoff,
                h_xy if h_xy is not None else (xy_col if shift_back else xy_post),
                n_leg_ground, v)  # fmt: skip
    STATE["calls"] += 1
    return tuple(out)


def _record(self, orig, p_lead, p_end, post_t, final, active, blh_field, gb, hoff, xy_h,
            n_leg_ground, v):  # fmt: skip
    x0, x1, y0, y1 = gb.lon_first, gb.lon_last, gb.lat_first, gb.lat_last
    bil, lim = _ORIG["bilinear"], _ORIG["limit"]

    def h_at(xy):
        return lim(self, bil(blh_field, x0, x1, y0, y1, xy[:, 0], xy[:, 1])) + hoff

    xy_mid = 0.5 * (orig[:, :2] + p_end[:, :2])
    h_s, h_m, h_e = h_at(orig[:, :2]), h_at(xy_mid), h_at(p_end[:, :2])
    h_used = h_at(xy_h)
    z_node = orig[:, 2]
    z_t = orig[:, 2] if v["z0"] else p_lead[:, 2]
    act = active
    elev = act & (z_node > 100.0) & (z_node < 600.0)
    f = torch.float64
    cols = [
        act,
        act & (z_node <= 40.0),
        act & (post_t[:, 2] <= 40.0),
        act & (final[:, 2] <= 40.0),
        elev,
        torch.where(elev, h_e - h_s, 0.0),
        torch.where(elev, p_end[:, 2] - orig[:, 2], 0.0),
        torch.where(elev, h_used - h_m, 0.0),
        elev & (z_t > h_used),
        elev & (z_node > h_m),
        n_leg_ground,
        elev & (post_t[:, 2] <= h_used),
        torch.where(elev, h_used, 0.0),
        act & (z_node > 40.0) & (final[:, 2] <= 40.0),
    ]
    stack = torch.stack([c.to(f) for c in cols])  # [K, N]
    n = stack.shape[1]
    b = STATE["block"] or n
    STATE["rows"].append(stack.view(len(cols), n // b, b).sum(-1).t())  # [B, K]
    if STATE["subset"] and STATE["calls"] < STATE["subset_steps"]:
        k = STATE["subset"]
        STATE["sub"].append(
            torch.stack(
                [
                    z_node[:k],
                    z_t[:k],
                    post_t[:k, 2],
                    final[:k, 2],
                    h_used[:k],
                    h_s[:k],
                    h_e[:k],
                    act[:k].to(z_node.dtype),
                ]
            ).float()  # fmt: skip
        )


def save(path) -> dict:
    """Write the diagnostics to ``path`` (npz); returns a small summary."""

    rows = torch.stack(STATE["rows"]).cpu().numpy() if STATE["rows"] else np.zeros((0,))
    sub = torch.stack(STATE["sub"]).cpu().numpy() if STATE["sub"] else np.zeros((0,))
    np.savez_compressed(path, rows=rows, keys=np.asarray(DIAG_KEYS), sub=sub,
                        sub_keys=np.asarray(["z_node", "z_T", "z_postT", "z_end", "h_used",
                                             "h_start", "h_end", "active"]))  # fmt: skip
    return {"steps": int(rows.shape[0]) if rows.ndim else 0, "calls": STATE["calls"],
            "variant": STATE["variant"], "path": str(path)}  # fmt: skip


# ----------------------------------------------------------------------------- column

COLUMN_LON0 = 1.5  # release longitude (deg) of the idealised column; the wind is westerly
COLUMN_LAT0 = 45.0


def column_met(h0: float, *, grad_m_per_km: float = 0.0, h_end: float | None = None,
               w0: float = 0.0, u_sfc: float = 2.5, u_top: float = 8.0, shear: bool = True,
               ustar: float = 0.2, shf: float = -15.0, span_h: float = 4.0,
               theta_h: float | None = None):  # fmt: skip
    """A steady or slowly changing idealised window, ``tests/test_reciprocity.reciprocity_met``
    (θ constant below ``h0``, N = 0.015 s⁻¹ above, hydrostatic p and T) with: h varying
    linearly along x (``grad_m_per_km``, h increasing eastward = downwind), h changing in
    time from ``h0`` at the window start to ``h_end`` at its end, a resolved w of ``w0``
    m s⁻¹ above h0 falling linearly to 0 at the ground, and a westerly wind rising
    from ``u_sfc`` to ``u_top`` at h0 (``shear``) or ``u_top`` everywhere. ``theta_h``: the
    height of the θ inversion and of the top of the wind ramp, if not ``h0`` (with h
    changing in time, the stratification can be put at the lowest h, so that the air
    above every h of the window is stably stratified)."""

    import sys
    from dataclasses import replace
    from datetime import timedelta
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
    import test_reciprocity as tr

    hp = h0 if theta_h is None else theta_h
    met = tr.reciprocity_met(hp, ustar, shf, u_surface=u_sfc if shear else u_top, u_top=u_top)
    md = met.metadata
    names = list(met.channel_names)
    level = np.asarray(md.level, dtype=float)
    lon = np.asarray(md.lon, dtype=float)
    km_per_deg = 111.32 * np.cos(np.radians(COLUMN_LAT0))
    h_x = h0 + grad_m_per_km * (lon - COLUMN_LON0) * km_per_deg  # [lon]
    start, end = met.hour_start.clone(), met.hour_end.clone()
    ib, iw = names.index("blh"), names.index("w")
    shape = start.shape[1:]
    start[ib] = torch.as_tensor(h_x, dtype=start.dtype).view(1, 1, -1).expand(shape)
    end[ib] = start[ib] + (0.0 if h_end is None else (h_end - h0))
    wcol = w0 * np.clip(level / hp, 0.0, 1.0)
    start[iw] = torch.as_tensor(wcol, dtype=start.dtype).view(-1, 1, 1).expand(shape)
    end[iw] = start[iw]
    md = replace(md, time_end=md.time_start + timedelta(hours=span_h))
    return replace(met, hour_start=start, hour_end=end, metadata=md)


def column_run(met, *, split: str, dt: float, n_substeps: int, hours: float, z0: float,
               members: int, n_per: int, seed: int, variant: str | None = None,
               trace: int = 0) -> dict:  # fmt: skip
    """Backward run in the idealised column on the CPU static path (``_step_core``, as on
    CUDA), from the window's end, all particles released at ``z0`` at the column's release
    point at once. Per member: the 0–40 m residence (s per particle) counted at the step
    nodes, by hour of age, and the mean height. ``variant`` installs the wrapper."""

    import sys
    from datetime import timedelta
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
    import test_reciprocity as tr

    from lpdm.gpu_engine import GPUEngine
    from lpdm.turbulence import HannaScheme

    if variant is not None:
        install(variant)
    else:
        uninstall()
    torch.manual_seed(seed)
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    scheme = HannaScheme(n_substeps=n_substeps, static_substeps=True,
                         drift_displacement="half", step_splitting=split)  # fmt: skip
    n = members * n_per
    p = torch.zeros(n, 4, dtype=torch.float32)
    p[:, 0] = COLUMN_LON0
    p[:, 1] = COLUMN_LAT0
    p[:, 2] = z0
    p[:, 3] = 1.0 / n
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    md = met.metadata
    span = (md.time_end - md.time_start).total_seconds()
    t_end = md.time_end
    sig = tr.eulerian_sigmas(scheme, met, p[:, :3], engine, t_alpha=1.0)
    state["u_prime"] = sig[:, 0] * torch.randn(n)
    state["v_prime"] = sig[:, 1] * torch.randn(n)
    state["w_prime"] = sig[:, 2] * torch.randn(n)
    state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    n_steps = int(round(hours * 3600 / dt))
    per_h = int(round(3600 / dt))
    res = np.zeros((members, int(np.ceil(hours))))
    traces = []
    for k in range(n_steps):
        z = p[:, 2]
        low = (z <= 40.0).view(members, n_per).double().mean(1).numpy()
        res[:, k // per_h] += low * dt
        if trace and k % trace == 0:
            traces.append(p[: trace and 2000, :3].clone().numpy())
        t_cursor = t_end - timedelta(seconds=k * dt)
        t_alpha = ((t_cursor - md.time_start).total_seconds() - 0.5 * dt) / span
        p, state = scheme.step(particles=p, state=state, met_window=met, t_alpha=t_alpha,
                               dt_seconds=dt, active_mask=active, engine=engine)  # fmt: skip
    uninstall()
    return {"res_by_hour": res.tolist(), "mean_z_end": float(p[:, 2].mean()),
            "final": p[:, :3].numpy() if trace else None}  # fmt: skip
