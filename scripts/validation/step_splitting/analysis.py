"""Tables of the step-splitting study (task SPLITORDER; docs/validation/step-splitting.md).

    python scripts/validation/step_splitting/analysis.py recip RECIP_DIR [--json OUT]
    python scripts/validation/step_splitting/analysis.py realmet MAPS_DIR [--max-age-h 12] [--json OUT]

``recip``: the records of ``runner.py recip`` (one ``.json`` + ``.npz`` per case, seed,
outer step and backward:forward pair). Per case, step and pair: the agreement fraction and
the sum ratio (mean, s.e. over seeds), backward over forward by column (pooled over the
tested cells of all rows), and by row group (rows 0-2, 3-6, 7-12) near (k = 0-1) and far
(k = 10-12), as the A6TABLE review's ``va_compare.py``; then the paired differences of each
pair from the mirror pair ``AV:TF`` of the same seed.

``realmet``: the records and 0-40 m maps of ``runner.py realmet``. Each arrangement against
``advect_first`` at the same case and step, paired by member (same release seed): the
change of the 0-40 m total, of its first moment (footprint-weighted mean distance from the
receptor), of the share within 100 km, and of the footprint centroid (metres, east and
north, local tangent plane at the receptor); mean and member s.e. of the per-member
relative changes. And the per-cell change over the cells holding 90% of the receptor's
member-mean ``advect_first`` footprint: the rms relative change of the member-mean maps,
the rms expected from member noise alone (paired s.e. per cell), and the systematic part
sqrt(max(0, total² − noise²)).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

GROUPS = {"rows 0-2": slice(0, 3), "rows 3-6": slice(3, 7), "rows 7-12": slice(7, 13)}
K_MIN = -2
NEAR, FAR = [0 - K_MIN, 1 - K_MIN], [10 - K_MIN, 11 - K_MIN, 12 - K_MIN]
EARTH_RADIUS_M = 6_371_000.0
SITES = {
    "MHD": (-9.9046, 53.3267),
    "TACd": (1.1387, 52.5176),
    "TACn": (1.1387, 52.5176),
}
NEAR_KM = 100.0


def _se(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")


def _bf(b, f, t, rows=slice(None), ks=None) -> float:
    tt, bb, ff = t[rows], b[rows], f[rows]
    if ks is not None:
        tt, bb, ff = tt[:, ks], bb[:, ks], ff[:, ks]
    fs = np.where(tt, ff, 0).sum()
    return float(np.where(tt, bb, 0).sum() / fs) if fs > 0 else float("nan")


_NAME = re.compile(r"^(?P<case>.+)_s(?P<seed>\d+)_(?P<tag>.+)_b(?P<b>[A-Z]+)_f(?P<f>[A-Z]+)$")


def recip_metrics(npz: Path) -> dict:
    x = np.load(npz)
    b, f, t, lo, hi = x["backward"], x["forward"], x["tested"], x["lo"], x["hi"]
    ag = ((b - f) >= lo) & ((b - f) <= hi)
    out = {"frac_agree": float(ag[t].mean()), "sum_ratio": _bf(b, f, t)}
    for g, rows in GROUPS.items():
        out[g] = (_bf(b, f, t, rows, NEAR) - 1, _bf(b, f, t, rows, FAR) - 1)
    out["all"] = (_bf(b, f, t, slice(None), NEAR) - 1, _bf(b, f, t, slice(None), FAR) - 1)
    out["by_k"] = [_bf(b, f, t, slice(None), [i]) for i in range(t.shape[1])]
    return out


def recip(directory: Path) -> dict:
    res: dict[tuple, dict] = {}
    for p in sorted(directory.glob("*.npz")):
        m = _NAME.match(p.stem)
        if m is None:
            continue
        res[(m["case"], m["tag"], f"{m['b']}:{m['f']}", int(m["seed"]))] = recip_metrics(p)
    groups = sorted({k[:3] for k in res})
    table: dict[str, dict] = {}
    for case, tag, pair in groups:
        seeds = sorted(k[3] for k in res if k[:3] == (case, tag, pair))
        rows = [res[(case, tag, pair, s)] for s in seeds]
        entry = {"seeds": seeds}
        for key in ("frac_agree", "sum_ratio"):
            v = np.array([r[key] for r in rows])
            entry[key] = (float(v.mean()), _se(v), v.round(4).tolist())
        for g in [*GROUPS, "all"]:
            v = np.array([r[g] for r in rows])
            entry[g] = {
                "near": (float(np.nanmean(v[:, 0])), _se(v[:, 0])),
                "far": (float(np.nanmean(v[:, 1])), _se(v[:, 1])),
            }
        entry["by_k"] = np.nanmean(np.array([r["by_k"] for r in rows]), 0).round(4).tolist()
        mirror = [(s, res.get((case, tag, "AV:TF", s))) for s in seeds]
        mirror = [(s, m) for s, m in mirror if m is not None]
        if pair != "AV:TF" and mirror:
            d: dict[str, object] = {"seeds": [s for s, _ in mirror]}
            fa = np.array(
                [res[(case, tag, pair, s)]["frac_agree"] - m["frac_agree"] for s, m in mirror]
            )
            d["frac_agree"] = (float(fa.mean()), _se(fa))
            for g in [*GROUPS, "all"]:
                dv = np.array(
                    [np.array(res[(case, tag, pair, s)][g]) - np.array(m[g]) for s, m in mirror]
                )
                d[g] = {"near": (float(np.nanmean(dv[:, 0])), _se(dv[:, 0])),
                        "far": (float(np.nanmean(dv[:, 1])), _se(dv[:, 1]))}  # fmt: skip
            entry["minus_mirror_AV:TF"] = d
        table[f"{case}|{tag}|{pair}"] = entry
    return table


REGIME_H = {"convective": 1500.0, "stable": 400.0}
DT_DEFAULT, DX_M = 60.0, 3000.0


def _shift(m: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Each row of a [row, k] map displaced by eps[row] columns towards larger k (to first
    order: m(k) − eps·∂m/∂k, centred difference, one-sided at the ends)."""

    g = np.gradient(m, axis=1)
    return m - eps[:, None] * g


def predict(directory: Path) -> dict:
    """Derived: the same-order pairs predicted from the mirror pair of the same seed.

    In the mirror pair (backward AV, forward TF) the two maps agree in law. A forward
    particle from source row r counted in receptor row R travels Δt·[U(z_r) − U(z_R)]
    further downwind under AV than under TF, and a backward particle from R to r travels
    as much further upwind under TF than under AV (the telescoped sums; U at the row
    centres, the reciprocity column's profile). So forward AV is forward TF displaced by
    eps_r = Δt·[U(z_r) − U(z_R)]/dx columns towards larger k, and backward TF is backward
    AV displaced likewise. Predicted b/f of AV:AV is b_AV / shift(f_TF) and of TF:TF
    shift(b_AV) / f_TF, on the mirror pair's tested cells."""

    out: dict[str, dict] = {}
    for p in sorted(directory.glob("*_bAV_fTF.npz")):
        m = _NAME.match(p.stem)
        x = np.load(p)
        case = m["case"]
        regime = "convective" if case.startswith("convective") else "stable"
        h = REGIME_H[regime]
        edges = x["z_edges"]
        zc = 0.5 * (edges[1:] + edges[:-1])
        u = 3.0 + 3.0 * np.clip(zc / h, 0.0, 1.0)
        dt = DT_DEFAULT
        tag = m["tag"]
        if "_dt" in tag:
            dt = float(tag.split("_dt")[1].split("_")[0])
        rr = 0 if case.endswith("surface") else None
        if rr is None:
            continue
        eps = dt * (u - u[rr]) / DX_M
        b, f, t = x["backward"], x["forward"], x["tested"]
        preds = {"AV:AV": (b, _shift(f, eps)), "TF:TF": (_shift(b, eps), f)}
        for pair, (bb, ff) in preds.items():
            e = {}
            for g, rows in GROUPS.items():
                e[g] = (_bf(bb, ff, t, rows, NEAR) - 1, _bf(bb, ff, t, rows, FAR) - 1)
            e["all"] = (_bf(bb, ff, t, slice(None), NEAR) - 1, _bf(bb, ff, t, slice(None), FAR) - 1)
            meas = directory / p.name.replace("_bAV_fTF", "_b" + pair.replace(":", "_f"))
            if meas.exists():
                e["measured"] = {
                    g: v for g, v in recip_metrics(meas).items() if g in [*GROUPS, "all"]
                }
            out[f"{case}|{tag}|{pair}|s{m['seed']}"] = e
    return out


def print_predict(table: dict) -> None:
    print("\n# Derived from the mirror pair (eps_r shift) against measured, b/f − 1, near | far")
    for key, e in table.items():
        print(f"## {key}")
        for g in [*GROUPS, "all"]:
            pn, pf = e[g]
            line = f"  {g:9s} predicted {pn:+.4f} | {pf:+.4f}"
            if "measured" in e:
                mn, mf = e["measured"][g]
                line += f"   measured {mn:+.4f} | {mf:+.4f}"
            print(line)


def print_recip(table: dict) -> None:
    for key, e in table.items():
        case, tag, pair = key.split("|")
        fa, sr = e["frac_agree"], e["sum_ratio"]
        print(f"\n## {case} {tag} backward:forward {pair} (seeds {e['seeds']})")
        print(f"  agree {fa[0]:.4f} ± {fa[1]:.4f} {fa[2]}   sum ratio {sr[0]:.4f} ± {sr[1]:.4f}")
        for g in [*GROUPS, "all"]:
            n, f = e[g]["near"], e[g]["far"]
            print(
                f"  {g:9s} near(k0-1) {n[0]:+.4f} ± {n[1]:.4f}   far(k10-12) {f[0]:+.4f} ± {f[1]:.4f}"
            )
        bk = e["by_k"]
        print("  b/f by k: " + " ".join(f"{i + K_MIN}:{v:.3f}" for i, v in enumerate(bk)
                                        if np.isfinite(v) and 0 <= i + K_MIN <= 13))  # fmt: skip
        d = e.get("minus_mirror_AV:TF")
        if d:
            print(f"  minus mirror AV:TF (seeds {d['seeds']}): agree {d['frac_agree'][0]:+.4f} ± "
                  f"{d['frac_agree'][1]:.4f}")  # fmt: skip
            for g in [*GROUPS, "all"]:
                n, f = d[g]["near"], d[g]["far"]
                print(f"    {g:9s} near {n[0]:+.4f} ± {n[1]:.4f}   far {f[0]:+.4f} ± {f[1]:.4f}")


# --------------------------------------------------------------------------- real met


def _haversine_m(lon0, lat0, lon, lat):
    p0, p1 = np.radians(lat0), np.radians(lat)
    a = (np.sin((p1 - p0) / 2) ** 2
         + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lon - lon0) / 2) ** 2)  # fmt: skip
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


_RUN = re.compile(
    r"realmet_L40_dt(?P<dt>\d+)_n\d+_p\d+x\d+_h\d+_cuda_s\d+_(?P<case>[a-z0-9]+)_(?P<split>AV|TF|SYM)$"
)


def _stats(f: np.ndarray, d: np.ndarray, east: np.ndarray, north: np.ndarray) -> dict:
    """Per-member observables of 0-40 m maps ``f`` [member, lat, lon]."""

    tot = f.sum(axis=(1, 2))
    return {
        "total": tot,
        "moment_m": (f * d).sum(axis=(1, 2)) / tot,
        "near_share": (f * (d < NEAR_KM * 1e3)).sum(axis=(1, 2)) / tot,
        "east_m": (f * east).sum(axis=(1, 2)) / tot,
        "north_m": (f * north).sum(axis=(1, 2)) / tot,
    }


def _maps(x, idx: list[int], max_age_h: float | None) -> np.ndarray:
    """The members' 0-40 m maps, summed over every age, or over the ages below
    ``max_age_h`` (from the per-age maps)."""

    if max_age_h is None:
        return x["sfc"][idx].astype(np.float64)
    keep = x["time_ago_start_h"] < max_age_h - 1e-9
    return x["sfc_bins"][idx][:, keep].astype(np.float64).sum(axis=1)


def realmet(maps_dir: Path, max_age_h: float | None = None) -> dict:
    runs: dict[tuple, Path] = {}
    for p in sorted(maps_dir.glob("realmet_*.npz")):
        m = _RUN.match(p.stem)
        if m:
            runs[(m["case"], int(m["dt"]), m["split"])] = p
    out: dict[str, dict] = {}
    for (case, dt, split), path in sorted(runs.items()):
        if split == "AV" or (case, dt, "AV") not in runs:
            continue
        xa, xb = np.load(runs[(case, dt, "AV")]), np.load(path)
        names = [str(n) for n in xa["names"]]
        assert names == [str(n) for n in xb["names"]]
        lon, lat = xa["lon"], xa["lat"]
        lon2, lat2 = np.meshgrid(lon, lat)
        for site in sorted({n.rsplit("_", 1)[0] for n in names}):
            idx = [i for i, n in enumerate(names) if n.rsplit("_", 1)[0] == site]
            a = _maps(xa, idx, max_age_h)
            b = _maps(xb, idx, max_age_h)
            lon0, lat0 = SITES[site]
            d = _haversine_m(lon0, lat0, lon2, lat2)
            east = np.radians(lon2 - lon0) * EARTH_RADIUS_M * np.cos(np.radians(lat0))
            north = np.radians(lat2 - lat0) * EARTH_RADIUS_M

            sa, sb = _stats(a, d, east, north), _stats(b, d, east, north)
            e: dict[str, object] = {"members": len(idx)}
            for key in ("total", "moment_m", "near_share"):
                rel = sb[key] / sa[key] - 1.0
                e[f"{key}_rel"] = (float(rel.mean()), _se(rel))
            for key in ("moment_m", "east_m", "north_m"):
                diff = sb[key] - sa[key]
                e[f"{key}_diff"] = (float(diff.mean()), _se(diff))
            e["moment_m_AV"] = float(sa["moment_m"].mean())
            e["near_share_AV"] = float(sa["near_share"].mean())
            ma, mb = a.mean(0), b.mean(0)
            order = np.argsort(ma.ravel())[::-1]
            cum = np.cumsum(ma.ravel()[order])
            keep = order[: int(np.searchsorted(cum, 0.9 * cum[-1])) + 1]
            fa = ma.ravel()[keep]
            r = (mb.ravel()[keep] - fa) / fa
            dd = (b - a).reshape(len(idx), -1)[:, keep]
            se_cell = dd.std(0, ddof=1) / np.sqrt(len(idx)) / fa
            tot_rms = float(np.sqrt(np.mean(r**2)))
            noise_rms = float(np.sqrt(np.mean(se_cell**2)))
            e["cells_90pct"] = int(keep.size)
            e["cell_rms_rel"] = tot_rms
            e["cell_rms_noise"] = noise_rms
            e["cell_rms_systematic"] = float(np.sqrt(max(0.0, tot_rms**2 - noise_rms**2)))
            out[f"{case}|dt{dt}|{site}|{split}-AV"] = e
    return out


def print_realmet(table: dict) -> None:
    print("| case | dt | site | arrangement − AV | 0–40 m total | first moment (rel) | first moment "
          "(m) | centroid east, north (m) | share < 100 km (rel) | cells 90% | cell rms: total / "
          "noise / systematic |")  # fmt: skip
    print("|" + " --- |" * 11)
    for key, e in table.items():
        case, dt, site, split = key.split("|")

        def pm(v, scale=100.0, fmt="+.3f"):
            return f"{v[0] * scale:{fmt}} ± {v[1] * scale:.3f}"

        print(f"| {case} | {dt[2:]} | {site} | {split} | {pm(e['total_rel'])}% | "
              f"{pm(e['moment_m_rel'])}% | {pm(e['moment_m_diff'], 1.0, '+.0f')} | "
              f"{pm(e['east_m_diff'], 1.0, '+.0f')}, {pm(e['north_m_diff'], 1.0, '+.0f')} | "
              f"{pm(e['near_share_rel'])}% | {e['cells_90pct']} | "
              f"{e['cell_rms_rel'] * 100:.2f} / {e['cell_rms_noise'] * 100:.2f} / "
              f"{e['cell_rms_systematic'] * 100:.2f}% |")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["recip", "realmet"])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--max-age-h", type=float, default=None,
                    help="realmet: only the ages below this (per-age maps)")  # fmt: skip
    a = ap.parse_args()
    if a.kind == "recip":
        table = recip(a.dirs[0])
        print_recip(table)
        pred = predict(a.dirs[0])
        print_predict(pred)
        table = {"pairs": table, "predicted_from_mirror": pred}
    else:
        table = realmet(a.dirs[-1], a.max_age_h)
        print_realmet(table)
    if a.json is not None:
        a.json.write_text(json.dumps(table, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
