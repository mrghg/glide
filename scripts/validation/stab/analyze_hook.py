"""Task STAB: summarise the hook output of one or more runs.

    .venv/bin/python scripts/validation/stab/analyze_hook.py <run dir> [...] [--json out.json]

Per run: particle-steps (active, in the boundary layer), the regime split, the
fraction near a threshold, regime switches per boundary-layer particle-step and per
particle-hour, the threshold jumps (sigma_w, T_Lw, K = sigma_w^2 T_Lw of the regime
switched to over the regime switched from, evaluated at the threshold for the
particle's column and height), the step-to-step change the particles experienced at
a switch against the background change of non-switching particles, and the neutral
f comparison (FLEXPART's fixed 1e-4 over GLIDE's |f|).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REG = "SNU"


def q(v: np.ndarray, ps=(10, 50, 90)) -> list[float]:
    if v.size == 0:
        return [float("nan")] * len(ps)
    return [round(float(x), 4) for x in np.percentile(v, ps)]


def hist_q(counts: np.ndarray, edges: np.ndarray, ps=(10, 50, 90)) -> list[float]:
    c = np.cumsum(counts)
    if c[-1] == 0:
        return [float("nan")] * len(ps)
    mids = 0.5 * (edges[1:] + edges[:-1])
    return [round(float(10 ** mids[np.searchsorted(c, p / 100 * c[-1])]), 4) for p in ps]


def hist_abs_frac(counts: np.ndarray, edges: np.ndarray, thr: float) -> float:
    mids = 0.5 * (edges[1:] + edges[:-1])
    return float(counts[np.abs(mids) > np.log10(thr)].sum() / max(counts.sum(), 1))


def summarise(d: Path) -> dict:
    h = d / "stab_hook"
    st = pd.read_csv(h / "steps.csv")
    tot = st.sum(numeric_only=True)
    out: dict = {"run": str(d)}
    act, bl, both = int(tot.n_active), int(tot.n_bl), int(tot.n_bl_both)
    out["particle_steps_active"] = act
    out["frac_in_bl"] = bl / act
    out["frac_in_bl_by_regime"] = {
        "stable": tot.n_stable_bl / bl,
        "neutral": tot.n_neutral_bl / bl,
        "unstable": tot.n_unstable_bl / bl,
    }
    out["frac_all_by_column_regime"] = {
        "stable": tot.n_stable_col / act,
        "neutral": tot.n_neutral_col / act,
        "unstable": tot.n_unstable_col / act,
    }
    out["frac_neutral_bl_of_all_particle_time"] = tot.n_neutral_bl / act
    out["frac_bl_near_threshold_0.2"] = tot.n_near02_bl / bl
    out["frac_bl_near_threshold_0.1"] = tot.n_near01_bl / bl
    out["frac_bl_near_0.2_stable_side"] = tot.n_near02_stableside_bl / bl
    out["switches"] = int(tot.n_switch)
    out["switch_per_bl_particle_step"] = tot.n_switch / max(both, 1)
    dt = 60.0
    out["switch_per_bl_particle_hour"] = tot.n_switch / max(both, 1) * 3600.0 / dt
    out["switch_types"] = {
        f"{REG[a]}->{REG[b]}": int(tot[f"n_sw_{a}{b}"])
        for a in range(3)
        for b in range(3)
        if a != b
    }
    z = np.load(h / "switches.npz")
    ev = z["events"].astype(np.float64)
    cols = {c: i for i, c in enumerate(z["columns"])}
    fr, to = ev[:, cols["from"]], ev[:, cols["to"]]

    def c(name):
        return ev[:, cols[name]]

    jumps = {}
    pairs = {"S<->N": (0, 1), "N<->U": (1, 2), "S<->U": (0, 2)}
    sw = {0: c("sw_S"), 1: c("sw_N"), 2: c("sw_U1")}
    tl = {0: c("tlw_S"), 1: c("tlw_N"), 2: c("tlw_U1")}
    for name, (a, b) in pairs.items():
        m = ((fr == a) & (to == b)) | ((fr == b) & (to == a))
        if not m.any():
            continue
        # Ratio of the more unstable side (b) to the more stable side (a).
        rs = sw[b][m] / sw[a][m]
        rt = tl[b][m] / tl[a][m]
        rk = rs**2 * rt
        exp_s = c("sw_now")[m] / c("sw_prev")[m]
        exp_k = exp_s**2 * c("tlw_now")[m] / c("tlw_prev")[m]
        jumps[name] = {
            "n": int(m.sum()),
            "z_over_h_p10_50_90": q(c("z_over_h")[m]),
            "threshold_ratio_sigma_w_p10_50_90": q(rs),
            "threshold_ratio_T_Lw_p10_50_90": q(rt),
            "threshold_ratio_K_p10_50_90": q(rk),
            "threshold_abs_dsigma_w_m_s_p50": round(
                float(np.median(np.abs(sw[b][m] - sw[a][m]))), 4
            ),
            "experienced_abs_log10_sigma_w_p50_90": q(np.abs(np.log10(exp_s)), (50, 90)),
            "experienced_abs_log10_K_p50_90": q(np.abs(np.log10(exp_k)), (50, 90)),
        }
    out["threshold_jumps"] = jumps
    hz = np.load(h / "nonswitch_hist.npz")
    e = hz["edges"]
    out["experienced_ratio_now_over_prev"] = {
        k: {
            "p10_50_90": hist_q(hz[k], e),
            "frac_factor_gt_1.25": round(hist_abs_frac(hz[k], e, 1.25), 4),
            "frac_factor_gt_2": round(hist_abs_frac(hz[k], e, 2.0), 4),
        }
        for k in ("keep_sw", "switch_sw", "keep_K", "switch_K", "keep_tlw", "switch_tlw")
    }
    nf = np.load(h / "neutral_f.npz")
    r = nf["rows"].astype(np.float64)
    nc = {c: i for i, c in enumerate(nf["columns"])}
    if r.size:
        rs = r[:, nc["sw_f1e4"]] / r[:, nc["sw_loc"]]
        rt = r[:, nc["tlw_f1e4"]] / r[:, nc["tlw_loc"]]
        out["neutral_f"] = {
            "n_sampled": int(r.shape[0]),
            "lat_p10_50_90": q(r[:, nc["lat"]]),
            "z_p10_50_90": q(r[:, nc["z"]]),
            "z_over_h_p10_50_90": q(r[:, nc["z_over_h"]]),
            "ratio_sigma_w_f1e4_over_local_p10_50_90": q(rs),
            "ratio_T_Lw_p10_50_90": q(rt),
            "ratio_K_p10_50_90": q(rs**2 * rt),
            "frac_K_differs_gt_5pct": float(np.mean(np.abs(rs**2 * rt - 1) > 0.05)),
            "frac_T_Lw_at_floor_both": float(
                np.mean((r[:, nc["tlw_loc"]] <= 30.0001) & (r[:, nc["tlw_f1e4"]] <= 30.0001))
            ),
        }
    return out


def main() -> None:
    args = sys.argv[1:]
    js = None
    if "--json" in args:
        i = args.index("--json")
        js = args[i + 1]
        args = args[:i] + args[i + 2 :]
    res = [summarise(Path(a)) for a in args]
    txt = json.dumps(res, indent=1, default=float)
    print(txt)
    if js:
        Path(js).write_text(txt)


if __name__ == "__main__":
    main()
