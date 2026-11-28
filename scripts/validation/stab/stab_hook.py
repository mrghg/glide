"""Task STAB: a read-only diagnostic hook on ``HannaScheme.step``.

``install(out_dir)`` wraps ``HannaScheme.step`` and ``initialize_state``. Before each
step it re-derives, for every active particle, the column quantities the step itself
uses (the same interpolation helpers: h limited to the scheme's [h_min, h_max], u*,
H, p_s, T at the lowest level, hence L, h/L and w*), the particle's regime, and the
boundary-layer sigma_w and T_Lw at the particle's height (basal clamp z_ubl, FLEXPART
T_L floors), then calls the original step unchanged. It draws no random numbers and
writes nothing back, so a hooked run is bit-identical to an unhooked one (checked by
``check_readonly.sh``).

Recorded (saved at exit to ``out_dir``):

* ``steps.csv`` -- per outer step: active particles, those in the boundary layer
  (max(z, z_ubl) <= h), by regime, the regime switches, and particles near a
  threshold (||h/L| - 1| <= 0.2 and <= 0.1).
* ``switches.npz`` -- one row per regime switch: a boundary-layer particle whose
  column regime differs from the one at its previous step, where it was also in the
  boundary layer. Columns: from/to regime (0 stable, 1 neutral, 2 unstable), z/h, h,
  u*, latitude, h/L now, sigma_w and T_Lw at the previous and this step (what the
  particle experienced, including the change of met and height), and the
  three regimes' sigma_w and T_Lw evaluated "at the threshold" for this step's
  column and height: stable and neutral formulas (independent of h/L) and the
  unstable formula at h/L = -1, i.e. w* = u* / kappa^(1/3).
* ``nonswitch_hist.npz`` -- histograms of log10 ratios (this step / previous step)
  of sigma_w, T_Lw and K = sigma_w^2 T_Lw for boundary-layer particles that kept
  their regime (the background step-to-step variation), and for the switches.
* ``neutral_f.npz`` -- every 10th neutral boundary-layer particle (by index) at every
  step: latitude, z, z/h, u*, and the neutral sigma_w and T_Lw with GLIDE's
  f = max(|2 Omega sin(lat)|, 1e-5) and with FLEXPART's fixed f = 1e-4 s-1.

``fix_coriolis(value)`` replaces ``lpdm.turbulence.hanna.coriolis_parameter`` by a
constant (test-only switch for the paired f run; every neutral evaluation in the
scheme then sees |f| = value).
"""

from __future__ import annotations

import atexit
import json
from pathlib import Path

import numpy as np
import torch

import lpdm.turbulence.hanna as H

KAPPA_CBRT = H.KARMAN ** (1.0 / 3.0)
EDGES = np.linspace(-3.0, 3.0, 601)


def fix_coriolis(value: float) -> None:
    def const_f(latitude_deg: torch.Tensor) -> torch.Tensor:
        return torch.full_like(latitude_deg, float(value))

    H.coriolis_parameter = const_f


class _Recorder:
    def __init__(self, out_dir: Path) -> None:
        self.out = out_dir
        self.rows: list[dict] = []
        self.sw_events: list[np.ndarray] = []
        self.nf: list[np.ndarray] = []
        self.hist = {
            k: np.zeros(len(EDGES) - 1, np.int64)
            for k in (
                "keep_sw",
                "keep_tlw",
                "keep_K",
                "switch_sw",
                "switch_tlw",
                "switch_K",
            )
        }
        self.prev_regime: torch.Tensor | None = None
        self.prev_sw: torch.Tensor | None = None
        self.prev_tlw: torch.Tensor | None = None
        self.batch = -1
        self.step_in_batch = 0

    def reset(self, n: int) -> None:
        self.prev_regime = torch.full((n,), -1, dtype=torch.int8)
        self.prev_sw = torch.zeros(n)
        self.prev_tlw = torch.zeros(n)
        self.batch += 1
        self.step_in_batch = 0

    def _hist(self, key: str, ratio: torch.Tensor) -> None:
        v = np.log10(np.clip(ratio.double().cpu().numpy(), 1e-300, None))
        self.hist[key] += np.histogram(np.clip(v, -2.999, 2.999), EDGES)[0]

    @torch.no_grad()
    def observe(self, scheme, particles, met_window, t_alpha, active_mask, engine) -> None:
        n = particles.shape[0]
        if self.prev_regime is None or self.prev_regime.shape[0] != n:
            self.reset(n)
        self.step_in_batch += 1
        idx = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
        row = {
            "batch": self.batch,
            "step": self.step_in_batch,
            "time": str(met_window.metadata.time_start),
            "t_alpha": float(t_alpha),
            "n_active": int(idx.numel()),
        }
        if idx.numel() == 0:
            self.rows.append(row)
            return
        device, dtype = engine.device, engine.dtype
        xyz = particles[idx][:, :3].to(dtype)
        frame = engine.frame
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        lat = frame.lat_from_y(y)

        def surface(name):
            return scheme._interp_surface_field(
                met_window, name, t_alpha, x, y, device, dtype, frame=frame
            )

        blh = scheme._limit_blh(surface("blh"))
        sp = surface("sp")
        ustar = surface("ustar").clamp(min=H.USTAR_MIN_M_S)
        shf = surface("shf")
        t_s = scheme._interp_t_at_lowest_level(
            met_window, t_alpha, x, y, device, dtype, frame=frame
        )
        L = H.obukhov_length(ustar, shf, t_s, sp)
        hl = blh / L
        w_star = H.convective_velocity(blh, shf, t_s, sp, blh_min_m=scheme.blh_min_m)
        z_eval = z.clamp(min=scheme.z_ubl_m)
        in_bl = z_eval <= blh
        regime = torch.where(
            hl > H.H_OVER_L_STABLE_THRESHOLD,
            torch.zeros_like(hl, dtype=torch.int8),
            torch.where(
                hl < H.H_OVER_L_UNSTABLE_THRESHOLD,
                torch.full_like(hl, 2, dtype=torch.int8),
                torch.ones_like(hl, dtype=torch.int8),
            ),
        )
        floor = H.T_LW_FLOOR_FLEXPART_S if scheme.flexpart_tl_floors else H.T_L_MIN_S
        _, _, sw, _, _, tlw = H.in_bl_sigma_TL(z_eval, blh, ustar, w_star, hl, lat)
        sw = sw.clamp(min=H.SIGMA_MIN_M_S)
        tlw = tlw.clamp(min=floor)
        near = (hl.abs() - 1.0).abs()
        row.update(
            n_bl=int(in_bl.sum()),
            n_stable_bl=int((in_bl & (regime == 0)).sum()),
            n_neutral_bl=int((in_bl & (regime == 1)).sum()),
            n_unstable_bl=int((in_bl & (regime == 2)).sum()),
            n_stable_col=int((regime == 0).sum()),
            n_neutral_col=int((regime == 1).sum()),
            n_unstable_col=int((regime == 2).sum()),
            n_near02_bl=int((in_bl & (near <= 0.2)).sum()),
            n_near01_bl=int((in_bl & (near <= 0.1)).sum()),
            n_near02_stableside_bl=int((in_bl & (near <= 0.2) & (hl > 0)).sum()),
        )
        prev_r = self.prev_regime[idx.cpu()].to(device)
        prev_sw = self.prev_sw[idx.cpu()].to(device=device, dtype=dtype)
        prev_tlw = self.prev_tlw[idx.cpu()].to(device=device, dtype=dtype)
        both = in_bl & (prev_r >= 0)
        switch = both & (prev_r != regime)
        keep = both & (prev_r == regime)
        row["n_bl_both"] = int(both.sum())
        row["n_switch"] = int(switch.sum())
        for a in range(3):
            for b in range(3):
                if a != b:
                    row[f"n_sw_{a}{b}"] = int((switch & (prev_r == a) & (regime == b)).sum())
        if keep.any():
            r_sw = sw[keep] / prev_sw[keep]
            r_tl = tlw[keep] / prev_tlw[keep]
            self._hist("keep_sw", r_sw)
            self._hist("keep_tlw", r_tl)
            self._hist("keep_K", r_sw.pow(2) * r_tl)
        if switch.any():
            s = switch
            zz, hh, uu, la = z_eval[s], blh[s], ustar[s], lat[s]
            st = H._in_bl_stable(zz, hh, uu)
            nu = H._in_bl_neutral(zz, uu, H.coriolis_parameter(la))
            hl1 = torch.full_like(zz, -1.0)
            un = H._in_bl_unstable(zz, hh, uu, uu / KAPPA_CBRT, hl1)
            r_sw = sw[s] / prev_sw[s]
            r_tl = tlw[s] / prev_tlw[s]
            self._hist("switch_sw", r_sw)
            self._hist("switch_tlw", r_tl)
            self._hist("switch_K", r_sw.pow(2) * r_tl)
            cols = [
                prev_r[s].to(dtype),
                regime[s].to(dtype),
                zz / hh,
                hh,
                uu,
                la,
                hl[s],
                prev_sw[s],
                sw[s],
                prev_tlw[s],
                tlw[s],
                st[2].clamp(min=H.SIGMA_MIN_M_S),
                nu[2].clamp(min=H.SIGMA_MIN_M_S),
                un[2].clamp(min=H.SIGMA_MIN_M_S),
                st[5].clamp(min=floor),
                nu[5].clamp(min=floor),
                un[5].clamp(min=floor),
                torch.full_like(zz, float(self.batch)),
            ]
            self.sw_events.append(torch.stack(cols, 1).float().cpu().numpy())
        neu = in_bl & (regime == 1) & (idx % 10 == 0)
        if neu.any():
            zz, uu, la, hh = z_eval[neu], ustar[neu], lat[neu], blh[neu]
            f_loc = 2.0 * H.EARTH_ROTATION_RATE_S * torch.sin(torch.deg2rad(la))
            a = H._in_bl_neutral(zz, uu, f_loc)
            b = H._in_bl_neutral(zz, uu, torch.full_like(zz, 1e-4))
            cols = [
                la,
                zz,
                zz / hh,
                uu,
                a[2].clamp(min=H.SIGMA_MIN_M_S),
                b[2].clamp(min=H.SIGMA_MIN_M_S),
                a[5].clamp(min=floor),
                b[5].clamp(min=floor),
            ]
            self.nf.append(torch.stack(cols, 1).float().cpu().numpy())
        # Remember this step's values for the next step (out-of-BL: regime -1).
        ic = idx.cpu()
        self.prev_regime[ic] = torch.where(in_bl, regime, torch.full_like(regime, -1)).cpu()
        self.prev_sw[ic] = sw.float().cpu()
        self.prev_tlw[ic] = tlw.float().cpu()
        self.rows.append(row)

    def save(self) -> None:
        import pandas as pd

        self.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.out / "steps.csv", index=False)
        ev = np.concatenate(self.sw_events) if self.sw_events else np.zeros((0, 18), np.float32)
        np.savez_compressed(
            self.out / "switches.npz",
            events=ev,
            columns=np.array(
                [
                    "from",
                    "to",
                    "z_over_h",
                    "h",
                    "ustar",
                    "lat",
                    "h_over_L",
                    "sw_prev",
                    "sw_now",
                    "tlw_prev",
                    "tlw_now",
                    "sw_S",
                    "sw_N",
                    "sw_U1",
                    "tlw_S",
                    "tlw_N",
                    "tlw_U1",
                    "batch",
                ]
            ),
        )
        np.savez_compressed(self.out / "nonswitch_hist.npz", edges=EDGES, **self.hist)
        nf = np.concatenate(self.nf) if self.nf else np.zeros((0, 8), np.float32)
        np.savez_compressed(
            self.out / "neutral_f.npz",
            rows=nf,
            columns=np.array(
                ["lat", "z", "z_over_h", "ustar", "sw_loc", "sw_f1e4", "tlw_loc", "tlw_f1e4"]
            ),
        )
        (self.out / "hook_meta.json").write_text(
            json.dumps({"n_steps": len(self.rows), "n_switch_events": int(ev.shape[0])})
        )


def install(out_dir: str | Path) -> _Recorder:
    rec = _Recorder(Path(out_dir))
    orig_step = H.HannaScheme.step
    orig_init = H.HannaScheme.initialize_state

    def step(self, particles, state, met_window, t_alpha, dt_seconds, active_mask, engine):
        rec.observe(self, particles, met_window, t_alpha, active_mask, engine)
        return orig_step(
            self,
            particles=particles,
            state=state,
            met_window=met_window,
            t_alpha=t_alpha,
            dt_seconds=dt_seconds,
            active_mask=active_mask,
            engine=engine,
        )

    def initialize_state(self, n_particles, *, device, dtype):
        rec.reset(n_particles)
        return orig_init(self, n_particles, device=device, dtype=dtype)

    H.HannaScheme.step = step
    H.HannaScheme.initialize_state = initialize_state
    atexit.register(rec.save)
    return rec
