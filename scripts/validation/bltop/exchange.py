"""Directional exchange across the boundary-layer top vs sub-step count (BLTOP study).

Well-mixed open-top column (tests/test_bl_top_well_mixed.py harness: motionless
uniform column, BL profile below h, Richardson free-troposphere closure above,
reflecting lid at 2h, decision 0028 interface at h, decision 0030 drift) with
particles started uniform in [0, 2h] (stratified) and velocities drawn from the
local Eulerian Gaussian, so the near-h statistics are stationary from t = 0 for
a well-mixed-consistent model. Outer step 60 s; only n_substeps varies.

Inside every sub-step the interface call is tallied, per direction of the
model-time displacement (GLIDE runs backward in time; "up" = BL -> FT in the
model's integration direction):
  attempts      sub-step displacements that cross h,
  transmitted   ended on the other side,
  reflected     ended on the starting side,
and the particle time spent at the start of each sub-step within BAND m of h on
each side (particle-seconds). Rates = counts / that time (per second).

Usage: exchange.py COLUMN NSUB SEED [--particles N] [--hours H] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

import lpdm  # noqa: E402
from lpdm.turbulence import HannaScheme  # noqa: E402
from test_bl_top_well_mixed import _LidEngine, _met  # noqa: E402
from test_sigma_floor_gradient import _col  # noqa: E402

COLUMNS = {
    # name: (h m, u* m/s, H W m-2)
    "stable_shallow": (100.0, 0.10, -10.0),
    "stable_200": (200.0, 0.20, -20.0),
    "stable_thin_floor": (400.0, 0.45, -60.0),
    "convective": (1500.0, 0.3, 200.0),
    "neutral": (1500.0, 0.4, 0.0),
}
BAND = 50.0  # m: "near h" on each side
RECORD_EVERY = 5  # steps between occupancy records
SPINUP_STEPS = 10  # tallies and records from step 11 (10 min)


class TallyHanna(HannaScheme):
    """HannaScheme with the interface call tallied (no change to the physics:
    the parent's _cross_interface result is returned unchanged)."""

    def __init__(self, band_m: float, dt_seconds: float, **kw) -> None:
        super().__init__(**kw)
        self.band_m = float(band_m)
        self.sub_dt = float(dt_seconds) / self.n_substeps
        self.on = False
        # 0 att_up 1 tr_up 2 rf_up 3 att_dn 4 tr_dn 5 rf_dn 6 n_near_bl 7 n_near_ft
        # 8 att_up from beyond the band 9 att_dn from beyond the band
        self.t = torch.zeros(10, dtype=torch.float64)

    def _cross_interface(self, z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas):
        out = super()._cross_interface(z_from, xyz, w_p, u_p, v_p, blh, interface_sigmas)
        if self.on:
            zu = self.z_ubl_m
            from_ft = z_from.clamp(min=zu) > blh
            to_ft = xyz[:, 2].clamp(min=zu) > blh
            end_ft = out[0][:, 2].clamp(min=zu) > blh
            cross = from_ft != to_ft
            tr = cross & (end_ft != from_ft)
            rf = cross & (end_ft == from_ft)
            up, dn = ~from_ft, from_ft
            near_bl = up & (z_from > blh - self.band_m)
            near_ft = dn & (z_from <= blh + self.band_m)
            vals = torch.stack(
                [
                    (cross & up).sum(), (tr & up).sum(), (rf & up).sum(),
                    (cross & dn).sum(), (tr & dn).sum(), (rf & dn).sum(),
                    near_bl.sum(), near_ft.sum(),
                    (cross & up & ~near_bl).sum(), (cross & dn & ~near_ft).sum(),
                ]
            ).double()  # fmt: skip
            self.t += vals
        return out


def run(column: str, nsub: int, seed: int, n: int, hours: float) -> dict:
    blh, ustar, shf = COLUMNS[column]
    met = _met(blh, ustar, shf)
    span = 2.0 * blh
    engine = _LidEngine(span, device="cpu")
    scheme = TallyHanna(BAND, 60.0, meander_enabled=False, static_substeps=False, n_substeps=nsub)
    gen = torch.Generator().manual_seed(1000 * seed + 17)
    p = torch.zeros(n, 4)
    p[:, 1] = 45.0
    p[:, 2] = (torch.arange(n, dtype=torch.float32) + torch.rand(n, generator=gen)) * (span / n)
    p[:, 3] = 1.0 / n
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    col = _col(scheme, met, n)
    sig = scheme._sigmas_at(p[:, 2], **col)
    state["u_prime"] = sig[:, 0] * torch.randn(n, generator=gen)
    state["v_prime"] = sig[:, 1] * torch.randn(n, generator=gen)
    state["w_prime"] = sig[:, 2] * torch.randn(n, generator=gen)
    state["sigma_last"] = sig.clone()
    isig = scheme._interface_sigmas(**col)[:, 2, 0]  # σ_w at h: [BL side, FT side]
    active = torch.ones(n, dtype=torch.bool)
    torch.manual_seed(seed)

    steps = int(round(hours * 60))
    bands = {
        "0..40": (0.0, 40.0),
        "h-100..h-50": (blh - 100.0, blh - 50.0),
        "h-50..h": (blh - 50.0, blh),
        "h..h+50": (blh, blh + 50.0),
        "h+50..h+100": (blh + 50.0, blh + 100.0),
        "h-10..h": (blh - 10.0, blh),
        "h..h+10": (blh, blh + 10.0),
        "BL 0..h": (0.0, blh),
    }
    occ_sum = dict.fromkeys(bands, 0.0)
    n_rec = 0
    t0 = time.time()
    for step in range(1, steps + 1):
        scheme.on = step > SPINUP_STEPS
        p, state = scheme.step(
            p, state, met, t_alpha=0.5, dt_seconds=60.0, active_mask=active, engine=engine
        )
        if step > SPINUP_STEPS and step % RECORD_EVERY == 0:
            z = p[:, 2]
            for k, (lo, hi) in bands.items():
                occ_sum[k] += float(((z >= lo) & (z < hi)).float().mean()) / ((hi - lo) / span)
            n_rec += 1
    wall = time.time() - t0
    t = scheme.t.tolist()
    sub_dt = scheme.sub_dt
    time_bl = t[6] * sub_dt  # particle-seconds within BAND below h
    time_ft = t[7] * sub_dt
    sqrt2pi = math.sqrt(2.0 * math.pi)
    s_bl, s_ft = float(isig[0]), float(isig[1])
    # Continuous-time reference for a uniform column (density at h = band mean):
    # one-way crossing flux n σ/√(2π); transmitted min(σ_A, σ_B)/√(2π) both ways.
    ref = {
        "attempt_up": s_bl / (sqrt2pi * BAND),
        "attempt_down": s_ft / (sqrt2pi * BAND),
        "transmit_both": min(s_bl, s_ft) / (sqrt2pi * BAND),
    }
    return {
        "column": column, "h": blh, "ustar": ustar, "shf": shf,
        "n_substeps": nsub, "seed": seed, "particles": n, "hours": hours,
        "band_m": BAND, "spinup_steps": SPINUP_STEPS,
        "sigma_w_at_h": {"bl": s_bl, "ft": s_ft},
        "counts": {
            "attempt_up": t[0], "transmit_up": t[1], "reflect_up": t[2],
            "attempt_down": t[3], "transmit_down": t[4], "reflect_down": t[5],
            "attempt_up_outside_band": t[8], "attempt_down_outside_band": t[9],
        },
        "time_near_s": {"bl": time_bl, "ft": time_ft},
        "rates_per_s": {
            "attempt_up": t[0] / time_bl, "transmit_up": t[1] / time_bl,
            "reflect_up": t[2] / time_bl,
            "attempt_down": t[3] / time_ft, "transmit_down": t[4] / time_ft,
            "reflect_down": t[5] / time_ft,
        },
        "ref_continuous_rates_per_s": ref,
        "occupancy_rel_uniform": {k: v / n_rec for k, v in occ_sum.items()},
        "n_records": n_rec,
        "wall_s": wall,
        "threads": torch.get_num_threads(),
        "lpdm_file": lpdm.__file__,
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("column", choices=sorted(COLUMNS))
    ap.add_argument("nsub", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("--particles", type=int, default=40_000)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--out", default="outputs/agents/BLTOP/runs")
    ap.add_argument(
        "--sigma-min", type=float, default=None,
        help="side check only: override hanna.SIGMA_MIN_M_S (default 1e-3 m/s)",
    )  # fmt: skip
    a = ap.parse_args()
    tag = ""
    if a.sigma_min is not None:
        import lpdm.turbulence.hanna as H

        H.SIGMA_MIN_M_S = a.sigma_min
        tag = f"_floor{a.sigma_min:g}"
    res = run(a.column, a.nsub, a.seed, a.particles, a.hours)
    res["sigma_min_m_s"] = a.sigma_min if a.sigma_min is not None else 1e-3
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.column}_n{a.nsub}_s{a.seed}{tag}.json"
    f.write_text(json.dumps(res, indent=1))
    r = res["rates_per_s"]
    print(
        f"{a.column}{tag} n{a.nsub} s{a.seed} wall {res['wall_s']:.0f}s "
        f"up att {r['attempt_up']:.3e} tr {r['transmit_up']:.3e} | "
        f"dn att {r['attempt_down']:.3e} tr {r['transmit_down']:.3e} | "
        f"occ {json.dumps({k: round(v, 3) for k, v in res['occupancy_rel_uniform'].items()})}",
        flush=True,
    )


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
