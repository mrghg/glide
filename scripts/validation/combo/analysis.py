"""Tables of task COMBO (docs/validation/options-and-step-order.md), one command per table.

    python scripts/validation/combo/analysis.py pairing REAL
    python scripts/validation/combo/analysis.py change REAL [--arm on4|on3] [--json OUT]
    python scripts/validation/combo/analysis.py sources REAL [--arm on4|on3] [--json OUT]
    python scripts/validation/combo/analysis.py interaction REAL [--arm on4|on3] [--json OUT]
    python scripts/validation/combo/analysis.py isources REAL [--arm on4|on3] [--json OUT]
    python scripts/validation/combo/analysis.py convorder REAL [--json OUT]
    python scripts/validation/combo/analysis.py substeps REAL [--json OUT]
    python scripts/validation/combo/analysis.py recip RECIP [--json OUT]
    python scripts/validation/combo/analysis.py straddle RECIP [--json OUT]
    python scripts/validation/combo/analysis.py cost COST_DIR/*.json
    python scripts/validation/combo/analysis.py confighash REAL
    python scripts/validation/combo/analysis.py runs RUN_A RUN_B [RUN_C RUN_D ...]
    python scripts/validation/combo/analysis.py shiftpred RECORD.json --site S --delta-km D
    python scripts/validation/combo/analysis.py nearrec REAL --case C --seed S --hours H [--radius-km 50]
    python scripts/validation/combo/analysis.py osmasks MASKS.json          # task OUTERSTEP, and
    python scripts/validation/combo/analysis.py ospower MASKS.json          # outerstep_tables.py
    python scripts/validation/combo/analysis.py outerstep REAL --masks MASKS.json [--cases ...]
    python scripts/validation/combo/analysis.py osreport TABLE.json         # markdown
    python scripts/validation/combo/analysis.py osstreams REAL --masks MASKS.json
    python scripts/validation/combo/analysis.py oscolumn COLUMN_DIR [--json OUT]

REAL holds the records of ``runner.py realmet`` (``realmet_*_combo_<case>_<arm>_<AV|SYM>.json``);
their maps (``[release, age, lat, lon]`` 0-40 m footprints) are read from each record's
``observables.combo.map_npz``. Every comparison is within a case, between arms that share its
seed, paired by member; ± is the jackknife over the 16 members (a statistic of several runs:
one joint jackknife over the member index, deleting member k from every run at once).
Relative changes are ratios of member sums (B/A - 1), not means of per-member ratios.

- ``pairing``: per receptor-case, the correlation over members of the 0-40 m totals of the
  two step orders, and the first convection call at which their draw counts differ.
- ``change``: SYM - AV (all four on, or on3): 0-40 m, 40-1,000 m and 1-5 km totals; the 0-40 m
  total per age band (0-3, 3-6, 6-12, 12-24, 24-48 h); the first moment along the
  footprint's main axis and the mean distance (km); the per-cell rms change over the cells
  holding 90% of the AV footprint, split into member noise and a systematic part, with a
  bootstrap SD over members.
- ``sources``: the localized-source test: the 0-40 m enhancement from synthetic compact
  sources (a 3 x 3-cell Gaussian patch of unit emission, and the single centre cell), at the
  receptor and 75 km and 400 km upwind along the main axis, per age band and in total;
  SYM/AV - 1 with its paired error; then the distribution over cases.
- ``interaction``: I = (SYM/AV - 1)_arm - (SYM/AV - 1)_off for the step-order study's cases
  (jan17, jan25n; its post-fix options-off records), joint jackknife over the four runs.
- ``convorder``: (SYM/AV - 1)_on4 - (SYM/AV - 1)_on3 per case (the convection option x order).
- ``substeps``: (32/128 - 1) per order and D = r_SYM - r_AV, joint jackknife.
- ``recip`` / ``straddle``: the reciprocity records of ``runner.py recip``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0
SITES = {
    "MHD": (-9.9046, 53.3267),
    "MHD10": (-9.9046, 53.3267),
    "TACd": (1.1387, 52.5176),
    "TACn": (1.1387, 52.5176),
    "TAC10": (1.1387, 52.5176),
    "TAC185": (1.1387, 52.5176),
}
BANDS_H = ((0, 3), (3, 6), (6, 12), (12, 24), (24, 48))
SOURCE_KM = {"receptor": 0.0, "75km": 75.0, "400km": 400.0}
SPLITORDER_REAL = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/SPLITORDER")
SPLITORDER_MAPS = Path("/scratch/u6za/chxmr.u6za/SPLITORDER/realmet_fix1/maps")
_REC = re.compile(r"realmet_L40_dt060_n(?P<n>\d+)_p\d+x\d+_h(?P<h>\d+)_\w+?_s(?P<seed>\d+)_combo_"
                  r"(?P<case>[a-z0-9]+)_(?P<arm>on4|on3|off)_(?P<split>AV|SYM|TF)(?P<dec>_dec)?$")  # fmt: skip


# ----------------------------------------------------------------------------- helpers


def jackknife(fn, *arrays) -> tuple[float, float]:
    """``fn(*arrays)`` and its jackknife SE over axis 0 (the member index), deleting member k
    from every array at once."""

    n = arrays[0].shape[0]
    full = float(fn(*arrays))
    loo = np.array([fn(*(np.delete(x, k, axis=0) for x in arrays)) for k in range(n)])
    se = float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
    return full, se


def _is_km(key: str) -> bool:
    return "moment" in key or "distance" in key


def rel(b, a):
    return b.sum() / a.sum() - 1.0


def fmt(v: tuple[float, float], scale: float = 100.0, unit: str = "%", nd: int = 2) -> str:
    m, s = v
    z = m / s if s > 0 else float("nan")
    flag = " **" if abs(z) > 3 else ""
    return f"{m * scale:+.{nd}f} ± {s * scale:.{nd}f}{unit} ({z:+.1f}){flag}"


def load_records(real: Path) -> dict[tuple, dict]:
    runs = {}
    for p in sorted(real.glob("realmet_*_combo_*.json")):
        m = _REC.match(p.stem)
        if not m:
            continue
        key = (m["case"], m["arm"], m["split"], int(m["n"]), bool(m["dec"]))
        # The follow-up's 24-h runs of a 48-h case (other seeds, outer steps) are read by
        # ``nearrec`` only; the part-3 tables keep the longer run.
        if key in runs and runs[key]["hours"] >= int(m["h"]):
            continue
        runs[key] = {"path": p, "seed": int(m["seed"]), "hours": int(m["h"])}
    return runs


class Run:
    """One run: its record and maps, by receptor site."""

    def __init__(self, record: Path, maps: Path | None = None):
        self.rec = json.loads(record.read_text())
        obs = self.rec["observables"]
        self.names = [str(n) for n in obs["names"]]
        self.layers = np.asarray(obs["layers_s_m3_kg"], dtype=np.float64)  # [R, 3]
        if maps is None:
            maps = Path(obs["combo"]["map_npz"])
        self.maps_path = maps
        self._x = None

    @property
    def x(self):
        if self._x is None:
            self._x = np.load(self.maps_path)
        return self._x

    def sites(self) -> list[str]:
        return sorted({n.rsplit("_", 1)[0] for n in self.names})

    def idx(self, site: str) -> list[int]:
        return [i for i, n in enumerate(self.names) if n.rsplit("_", 1)[0] == site]

    def bins(self, site: str) -> np.ndarray:
        return self.x["sfc_bins"][self.idx(site)].astype(np.float64)  # [M, A, lat, lon]

    def age0(self) -> np.ndarray:
        return np.asarray(self.x["time_ago_start_h"], dtype=float)


def geometry(lon, lat, site):
    lon0, lat0 = SITES[site]
    lon2, lat2 = np.meshgrid(lon, lat)
    east = np.radians(lon2 - lon0) * EARTH_RADIUS_KM * np.cos(np.radians(lat0))
    north = np.radians(lat2 - lat0) * EARTH_RADIUS_KM
    p0, p1 = np.radians(lat0), np.radians(lat2)
    hav = (
        np.sin((p1 - p0) / 2) ** 2
        + np.cos(p0) * np.cos(p1) * np.sin(np.radians(lon2 - lon0) / 2) ** 2
    )
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(hav))
    return east, north, dist


def main_axis(f_mean: np.ndarray, east, north, dist) -> np.ndarray:
    """The footprint's main upwind axis: the unit vector of the footprint-weighted mean
    position over the cells 50-500 km from the receptor (the near field excluded so the
    receptor's own cells do not decide it)."""

    w = f_mean * ((dist > 50) & (dist < 500))
    v = np.array([(w * east).sum(), (w * north).sum()])
    return v / np.linalg.norm(v)


def band_masks(age0: np.ndarray) -> dict[str, np.ndarray]:
    out = {f"{a}-{b} h": (age0 >= a - 1e-9) & (age0 < b - 1e-9) for a, b in BANDS_H}
    out = {k: m for k, m in out.items() if m.any()}
    out["all ages"] = np.ones_like(age0, dtype=bool)
    return out


def cell_rms(a: np.ndarray, b: np.ndarray, n_boot: int = 200, seed: int = 7) -> dict:
    """Per-cell change over the cells holding 90% of the member-mean A footprint: the rms
    relative change of the member means, the rms expected from member noise (paired SE per
    cell), the systematic part sqrt(max(0, total^2 - noise^2)), and its bootstrap SD."""

    def systematic(aa, bb):
        ma, mb = aa.mean(0), bb.mean(0)
        order = np.argsort(ma.ravel())[::-1]
        cum = np.cumsum(ma.ravel()[order])
        keep = order[: int(np.searchsorted(cum, 0.9 * cum[-1])) + 1]
        fa = ma.ravel()[keep]
        r = (mb.ravel()[keep] - fa) / fa
        dd = (bb - aa).reshape(aa.shape[0], -1)[:, keep]
        se = dd.std(0, ddof=1) / np.sqrt(aa.shape[0]) / fa
        tot, noise = float(np.sqrt(np.mean(r**2))), float(np.sqrt(np.mean(se**2)))
        return tot, noise, float(np.sqrt(max(0.0, tot**2 - noise**2))), int(keep.size)

    tot, noise, sys_, ncell = systematic(a, b)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, a.shape[0], a.shape[0])
        boots.append(systematic(a[k], b[k])[2])
    return {"total": tot, "noise": noise, "systematic": sys_, "systematic_boot_sd":
            float(np.std(boots, ddof=1)), "cells": ncell}  # fmt: skip


# ----------------------------------------------------------------------------- change


def compare_site(ra: Run, rb: Run, site: str, cells: bool = True) -> dict:
    """B - A at one receptor of two runs paired by member (same case and seed)."""

    assert ra.names == rb.names, "member layout differs"
    idx = ra.idx(site)
    A, B = ra.bins(site), rb.bins(site)
    lon, lat = ra.x["lon"], ra.x["lat"]
    east, north, dist = geometry(lon, lat, site)
    axis = main_axis(A.sum(1).mean(0), east, north, dist)
    along = axis[0] * east + axis[1] * north
    a_all, b_all = A.sum(1), B.sum(1)  # [M, lat, lon]
    ta, tb = a_all.sum((1, 2)), b_all.sum((1, 2))
    out: dict = {"members": len(idx), "axis_east_north": axis.tolist()}
    out["r_member_total"] = float(np.corrcoef(ta, tb)[0, 1])
    la, lb = ra.layers[idx], rb.layers[idx]
    for k, name in enumerate(("0-40 m", "40-1000 m", "1-5 km")):
        out[f"total {name}"] = jackknife(rel, lb[:, k], la[:, k])
    for band, m in band_masks(ra.age0()).items():
        xa, xb = A[:, m].sum((1, 2, 3)), B[:, m].sum((1, 2, 3))
        out[f"0-40 m {band} share"] = float(xa.sum() / ta.sum())
        if (xa > 0).all():  # else too few members reach 0-40 m in the band
            out[f"0-40 m {band}"] = jackknife(rel, xb, xa)

    def moment(w):
        def fn(fa, fb):
            return (fb * w).sum() / fb.sum() - (fa * w).sum() / fa.sum()

        return fn

    out["moment along axis km"] = jackknife(moment(along), a_all, b_all)
    out["moment along axis AV km"] = float((a_all.sum(0) * along).sum() / a_all.sum())
    out["mean distance km"] = jackknife(moment(dist), a_all, b_all)
    out["mean distance AV km"] = float((a_all.sum(0) * dist).sum() / a_all.sum())
    if cells:
        out["cells 90%"] = cell_rms(a_all, b_all)
    return out


def pairs(runs: dict, arm: str, n: int = 32) -> list[tuple[str, dict, dict]]:
    out = []
    for (case, arm_, split, n_, dec), r in sorted(runs.items()):
        if arm_ == arm and split == "SYM" and n_ == n and not dec:
            a = runs.get((case, arm, "AV", n, False))
            if a is not None:
                out.append((case, a, r))
    return out


def cmd_change(real: Path, arm: str, js: Path | None) -> dict:
    runs = load_records(real)
    table = {}
    for case, a, b in pairs(runs, arm):
        if case.startswith("sub"):
            continue
        ra, rb = Run(a["path"]), Run(b["path"])
        for site in ra.sites():
            e = compare_site(ra, rb, site)
            e["seed"] = a["seed"]
            table[f"{case}|{site}"] = e
            print(f"\n{case} {site} (seed {a['seed']}, r = {e['r_member_total']:.3f})")
            for k, v in e.items():
                if isinstance(v, tuple):
                    unit = " km" if _is_km(k) else "%"
                    sc = 1.0 if _is_km(k) else 100.0
                    print(f"  {k:28s} {fmt(v, sc, unit)}")
            c = e["cells 90%"]
            print(f"  cells 90% ({c['cells']}): rms {100 * c['total']:.2f}%, noise "
                  f"{100 * c['noise']:.2f}%, systematic {100 * c['systematic']:.2f} ± "
                  f"{100 * c['systematic_boot_sd']:.2f}%")  # fmt: skip
    if js:
        js.write_text(json.dumps(table, indent=1) + "\n")
    return table


# ----------------------------------------------------------------------------- sources


def source_cells(lon, lat, site, axis, d_km):
    """The grid cell nearest the point ``d_km`` along ``axis`` from the receptor."""

    lon0, lat0 = SITES[site]
    e, nn = axis[0] * d_km, axis[1] * d_km
    plat = lat0 + np.degrees(nn / EARTH_RADIUS_KM)
    plon = lon0 + np.degrees(e / (EARTH_RADIUS_KM * np.cos(np.radians(lat0))))
    return int(np.argmin(np.abs(lat - plat))), int(np.argmin(np.abs(lon - plon)))


def emission(shape, iy, ix, kind):
    q = np.zeros(shape)
    if kind == "point":
        q[iy, ix] = 1.0
        return q
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            q[iy + dy, ix + dx] = np.exp(-0.5 * (dy * dy + dx * dx))
    return q


def site_sources(ra: Run, rb: Run, site: str) -> dict:
    A, B = ra.bins(site), rb.bins(site)
    lon, lat = ra.x["lon"], ra.x["lat"]
    east, north, dist = geometry(lon, lat, site)
    axis = main_axis(A.sum(1).mean(0), east, north, dist)
    out = {}
    for pos, d in SOURCE_KM.items():
        iy, ix = source_cells(lon, lat, site, axis, d)
        for kind in ("patch", "point"):
            q = emission(A.shape[2:], iy, ix, kind)
            ea = (A * q).sum((2, 3))  # [M, age]
            eb = (B * q).sum((2, 3))
            for band, m in band_masks(ra.age0()).items():
                # Every member must reach the source in the band, and an age band must hold
                # at least 10% of the source's enhancement (else it is a few particles).
                if not (ea[:, m].sum(1) > 0).all():
                    continue
                share = float(ea[:, m].sum() / ea.sum())
                if band != "all ages" and share < 0.1:
                    continue
                v = jackknife(rel, eb[:, m].sum(1), ea[:, m].sum(1))
                out[f"{pos}|{kind}|{band}"] = {"rel": v, "share_of_enhancement": share,
                                               "cell": [iy, ix]}  # fmt: skip
    return out


def cmd_sources(real: Path, arm: str, js: Path | None) -> dict:
    runs = load_records(real)
    table = {}
    for case, a, b in pairs(runs, arm):
        if case.startswith("sub") or case in ("jan17", "jan25n"):
            continue
        ra, rb = Run(a["path"]), Run(b["path"])
        for site in ra.sites():
            table[f"{case}|{site}"] = site_sources(ra, rb, site)
    keys = sorted({k for v in table.values() for k in v})
    print("source|kind|age: SYM/AV - 1 per case (% ± SE), then the distribution over cases")
    summary = {}
    for k in keys:
        vals = [(c, v[k]["rel"]) for c, v in table.items() if k in v]
        m = np.array([x[1][0] for x in vals])
        s = np.array([x[1][1] for x in vals])
        summary[k] = {"cases": len(vals), "median": float(np.median(m)),
                      "median_abs": float(np.median(np.abs(m))), "max_abs": float(np.max(np.abs(m))),
                      "n_gt_3se": int(np.sum(np.abs(m) > 3 * s)),
                      "n_gt_1pct": int(np.sum(np.abs(m) > 0.01)),
                      "n_gt_1pct_3se": int(np.sum((np.abs(m) > 0.01) & (np.abs(m) > 3 * s)))}  # fmt: skip
        cells = "; ".join(f"{c.split('|')[0]} {100 * v[0]:+.2f}±{100 * v[1]:.2f}" for c, v in vals)
        print(
            f"{k:28s} med {100 * summary[k]['median']:+.2f}% max|.| "
            f"{100 * summary[k]['max_abs']:.2f}% >3SE {summary[k]['n_gt_3se']} :: {cells}"
        )
    if js:
        js.write_text(json.dumps({"per_case": table, "distribution": summary}, indent=1) + "\n")
    return table


# ----------------------------------------------------------------------------- interaction


SPLITORDER_CASES = {
    "jan17": ("realmet_L40_dt060_n032_p20000x16_h24_cuda_s42_jan17", "realmet", "realmet_fix1"),
    "jan25n": ("realmet_L40_dt060_n032_p20000x16_h24_cuda_s42_jan25n", "realmet", "realmet_fix1"),
}


def off_runs(case: str) -> tuple[Run, Run]:
    stem, av_dir, sym_dir = SPLITORDER_CASES[case]
    av = Run(SPLITORDER_REAL / av_dir / f"{stem}_AV.json", SPLITORDER_MAPS / f"{stem}_AV.npz")
    sym = Run(SPLITORDER_REAL / sym_dir / f"{stem}_SYM.json", SPLITORDER_MAPS / f"{stem}_SYM.npz")
    return av, sym


def interaction_site(oa: Run, ob: Run, fa: Run, fb: Run, site: str) -> dict:
    """I = (ob/oa - 1) - (fb/fa - 1): o the arm with options, f the options-off runs."""

    for r in (ob, fa, fb):
        assert r.names == oa.names, "member layout differs"
    idx = oa.idx(site)
    out = {}

    def inter(xa, xb, ya, yb):
        return rel(xb, xa) - rel(yb, ya)

    for k, name in enumerate(("0-40 m", "40-1000 m", "1-5 km")):
        arrs = [r.layers[idx, k] for r in (oa, ob, fa, fb)]
        out[f"I total {name}"] = jackknife(inter, *arrs)
        out[f"on {name}"] = jackknife(rel, arrs[1], arrs[0])
        out[f"off {name}"] = jackknife(rel, arrs[3], arrs[2])
    bins = [r.bins(site) for r in (oa, ob, fa, fb)]
    for band, m in band_masks(oa.age0()).items():
        if band == "all ages":
            continue
        arrs = [b[:, m].sum((1, 2, 3)) for b in bins]
        if arrs[2].sum() < 0.02 * fa.layers[idx, 0].sum() or not all((x > 0).all() for x in arrs):
            continue  # under 2% of the 0-40 m total, or a member never reaches 0-40 m
        out[f"I 0-40 m {band}"] = jackknife(inter, *arrs)
    lon, lat = oa.x["lon"], oa.x["lat"]
    east, north, dist = geometry(lon, lat, site)
    maps = [b.sum(1) for b in bins]
    axis = main_axis(maps[2].mean(0), east, north, dist)
    along = axis[0] * east + axis[1] * north

    def mom_inter(w):
        def mom(f):
            return (f * w).sum() / f.sum()

        def fn(xa, xb, ya, yb):
            return (mom(xb) - mom(xa)) - (mom(yb) - mom(ya))

        return fn

    out["I moment along axis km"] = jackknife(mom_inter(along), *maps)
    out["I mean distance km"] = jackknife(mom_inter(dist), *maps)
    # Per-cell: rms of the cell-wise interaction over the cells holding 90% of the off-AV map.
    ma = [m.mean(0) for m in maps]
    order = np.argsort(ma[2].ravel())[::-1]
    cum = np.cumsum(ma[2].ravel()[order])
    keep = order[: int(np.searchsorted(cum, 0.9 * cum[-1])) + 1]
    flat = [m.reshape(m.shape[0], -1)[:, keep] for m in maps]
    ic = (flat[1].sum(0) / flat[0].sum(0)) - (flat[3].sum(0) / flat[2].sum(0))
    n = flat[0].shape[0]
    loo = np.array([((np.delete(flat[1], k, 0).sum(0) / np.delete(flat[0], k, 0).sum(0))
                     - (np.delete(flat[3], k, 0).sum(0) / np.delete(flat[2], k, 0).sum(0)))
                    for k in range(n)])  # fmt: skip
    se = np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0))
    tot, noise = float(np.sqrt(np.mean(ic**2))), float(np.sqrt(np.mean(se**2)))

    def beyond(fl):
        icb = (fl[1].sum(0) / fl[0].sum(0)) - (fl[3].sum(0) / fl[2].sum(0))
        m = fl[0].shape[0]
        lo = np.array([((np.delete(fl[1], k, 0).sum(0) / np.delete(fl[0], k, 0).sum(0))
                        - (np.delete(fl[3], k, 0).sum(0) / np.delete(fl[2], k, 0).sum(0)))
                       for k in range(m)])  # fmt: skip
        sb = np.sqrt((m - 1) / m * ((lo - lo.mean(0)) ** 2).sum(0))
        return float(np.sqrt(max(0.0, np.mean(icb**2) - np.mean(sb**2))))

    rng = np.random.default_rng(11)
    boots = []
    for _ in range(100):  # members resampled jointly in the four runs
        k = rng.integers(0, n, n)
        boots.append(beyond([f[k] for f in flat]))
    out["I cells 90%"] = {"cells": int(keep.size), "rms": tot, "noise": noise,
                          "beyond_noise": float(np.sqrt(max(0.0, tot**2 - noise**2))),
                          # Resampled members repeat, which shrinks the noise term, so the
                          # replicates are biased up: the SD is a spread only, not an interval.
                          "beyond_noise_boot_sd": float(np.std(boots, ddof=1)),
                          "z2_mean": float(np.mean((ic / se) ** 2))}  # fmt: skip
    return out


def mean_interaction(runs: dict, arm: str) -> dict:
    """The mean of I (0-40 m total) over the five receptor-cases, with one joint jackknife
    over the member index (member k deleted from every run and every receptor at once: the
    receptor-cases share seed 42, so they are not independent)."""

    cols = []
    for case in SPLITORDER_CASES:
        a, b = runs.get((case, arm, "AV", 32, False)), runs.get((case, arm, "SYM", 32, False))
        if a is None or b is None:
            continue
        r = [Run(a["path"]), Run(b["path"]), *off_runs(case)]
        for site in r[0].sites():
            idx = r[0].idx(site)
            cols.append([x.layers[idx, 0] for x in r])
    if not cols:
        return {}
    arr = np.stack([np.stack(c, axis=1) for c in cols], axis=2)  # [member, run(4), receptor]

    def mean_i(x):
        s = x.sum(0)  # [4, receptor]
        return float(np.mean((s[1] / s[0] - 1.0) - (s[3] / s[2] - 1.0)))

    v = jackknife(mean_i, arr)
    print(f"\nmean I over {arr.shape[2]} receptor-cases (0-40 m): {fmt(v)}")
    return {"receptor_cases": int(arr.shape[2]), "mean_I_0_40m": v}


def cmd_interaction(real: Path, arm: str, js: Path | None) -> dict:
    runs = load_records(real)
    table = {}
    for case in SPLITORDER_CASES:
        a, b = runs.get((case, arm, "AV", 32, False)), runs.get((case, arm, "SYM", 32, False))
        if a is None or b is None:
            print(f"{case}: {arm} runs missing")
            continue
        oa, ob = Run(a["path"]), Run(b["path"])
        fa, fb = off_runs(case)
        for site in oa.sites():
            e = interaction_site(oa, ob, fa, fb, site)
            table[f"{case}|{site}"] = e
            print(f"\n{case} {site}: I = (SYM/AV - 1)_{arm} - (SYM/AV - 1)_off")
            for k, v in e.items():
                if isinstance(v, tuple):
                    unit, sc = (" km", 1.0) if _is_km(k) else ("%", 100.0)
                    print(f"  {k:28s} {fmt(v, sc, unit)}")
            c = e["I cells 90%"]
            print(
                f"  I cells 90% ({c['cells']}): rms {100 * c['rms']:.2f}%, noise "
                f"{100 * c['noise']:.2f}%, beyond noise {100 * c['beyond_noise']:.2f}% "
                f"(bootstrap SD {100 * c['beyond_noise_boot_sd']:.2f}%; replicates biased up)"
            )
    table["mean over receptor-cases"] = mean_interaction(runs, arm)
    if js:
        js.write_text(json.dumps(table, indent=1) + "\n")
    return table


def cmd_isources(real: Path, arm: str, js: Path | None) -> dict:
    """The localized-source change SYM/AV - 1 on the interaction replicas (jan17, jan25n), with
    the options (``arm``) and without (the step-order study's records), and their difference
    I with one joint jackknife over the four runs. Source cells from the options-off AV map's
    main axis, the same for all four runs; all ages."""

    runs = load_records(real)
    table = {}
    for case in SPLITORDER_CASES:
        a, b = runs.get((case, arm, "AV", 32, False)), runs.get((case, arm, "SYM", 32, False))
        if a is None or b is None:
            continue
        r = [Run(a["path"]), Run(b["path"]), *off_runs(case)]
        for site in r[0].sites():
            bins = [x.bins(site).sum(1) for x in r]  # [M, lat, lon]
            lon, lat = r[0].x["lon"], r[0].x["lat"]
            east, north, dist = geometry(lon, lat, site)
            axis = main_axis(bins[2].mean(0), east, north, dist)
            for pos, d in SOURCE_KM.items():
                iy, ix = source_cells(lon, lat, site, axis, d)
                for kind in ("patch", "point"):
                    q = emission(bins[0].shape[1:], iy, ix, kind)
                    e = [(x * q).sum((1, 2)) for x in bins]
                    if not all((x > 0).all() for x in e):
                        continue

                    def inter(xa, xb, ya, yb):
                        return rel(xb, xa) - rel(yb, ya)

                    ent = {"on": jackknife(rel, e[1], e[0]), "off": jackknife(rel, e[3], e[2]),
                           "I": jackknife(inter, *e)}  # fmt: skip
                    table[f"{case}|{site}|{pos}|{kind}"] = ent
                    print(
                        f"{case:7s} {site:5s} {pos:8s} {kind:5s} {arm} {fmt(ent['on'])}; "
                        f"off {fmt(ent['off'])}; I {fmt(ent['I'])}"
                    )
    if js:
        js.write_text(json.dumps(table, indent=1) + "\n")
    return table


def cmd_convorder(real: Path, js: Path | None) -> dict:
    """(SYM/AV - 1)_on4 - (SYM/AV - 1)_on3, joint jackknife (the four runs share the seed)."""

    runs = load_records(real)
    table = {}
    for case, a4, b4 in pairs(runs, "on4"):
        a3, b3 = runs.get((case, "on3", "AV", 32, False)), runs.get((case, "on3", "SYM", 32, False))
        if a3 is None or b3 is None:
            continue
        r = [Run(x["path"]) for x in (a4, b4, a3, b3)]
        for site in r[0].sites():
            e = interaction_site(*r, site)
            table[f"{case}|{site}"] = e
            print(f"\n{case} {site}: (SYM/AV - 1)_on4 - (SYM/AV - 1)_on3")
            for k, v in e.items():
                if isinstance(v, tuple) and (k.startswith("I ") or k.startswith("on ")):
                    unit, sc = (" km", 1.0) if _is_km(k) else ("%", 100.0)
                    print(f"  {k:28s} {fmt(v, sc, unit)}")
    if js:
        js.write_text(json.dumps(table, indent=1) + "\n")
    return table


# ----------------------------------------------------------------------------- pairing


def cmd_pairing(real: Path) -> None:
    runs = load_records(real)
    for (case, arm, split, n, dec), b in sorted(runs.items()):
        if split != "SYM":
            continue
        a = runs.get((case, arm, "AV", n, dec))
        if a is None:
            continue
        ra, rb = Run(a["path"]), Run(b["path"])
        ca = ra.rec["observables"]["combo"]["conv_calls"]
        cb = rb.rec["observables"]["combo"]["conv_calls"]
        first = next((i for i, (x, y) in enumerate(zip(ca, cb, strict=False))
                      if x["default_draws"] != y["default_draws"]), None)  # fmt: skip
        if first is None and len(ca) != len(cb):
            first = min(len(ca), len(cb))
        for site in ra.sites():
            idx = ra.idx(site)
            r = float(np.corrcoef(ra.layers[idx, 0], rb.layers[idx, 0])[0, 1])
            bins = ra.bins(site), rb.bins(site)
            by_band = []
            for band, m in band_masks(ra.age0()).items():
                if band == "all ages":
                    continue
                x, y = bins[0][:, m].sum((1, 2, 3)), bins[1][:, m].sum((1, 2, 3))
                if x.std() > 0 and y.std() > 0:
                    by_band.append(f"{band} {np.corrcoef(x, y)[0, 1]:.2f}")
            print(
                f"{case:8s} {arm} n{n}{' dec' if dec else ''} {site:6s} r(0-40 m) = {r:.3f}; "
                f"conv calls {len(ca)}/{len(cb)}, first differing draw count: "
                f"{first if first is not None else 'none'}; by age: {', '.join(by_band)}"
            )


# ----------------------------------------------------------------------------- sub-steps


def cmd_substeps(real: Path, js: Path | None) -> dict:
    runs = load_records(real)
    table = {}
    for case in ("sub17n", "sub17d"):
        keys = {
            (s, n): runs.get((case, "on4", s, n, False)) for s in ("AV", "SYM") for n in (32, 128)
        }
        if any(v is None for v in keys.values()):
            print(f"{case}: runs missing: {[k for k, v in keys.items() if v is None]}")
            continue
        r = {k: Run(v["path"]) for k, v in keys.items()}
        for site in r[("AV", 32)].sites():
            idx = r[("AV", 32)].idx(site)
            arr = {k: v.layers[idx, 0] for k, v in r.items()}
            e = {}
            for s in ("AV", "SYM"):
                e[f"32/128 - 1 {s}"] = jackknife(rel, arr[(s, 32)], arr[(s, 128)])
                e[f"r_member {s}"] = float(np.corrcoef(arr[(s, 32)], arr[(s, 128)])[0, 1])

            def d(a32, a128, s32, s128):
                return rel(s32, s128) - rel(a32, a128)

            e["D = r_SYM - r_AV"] = jackknife(d, arr[("AV", 32)], arr[("AV", 128)],
                                              arr[("SYM", 32)], arr[("SYM", 128)])  # fmt: skip
            e["SYM - AV at 128"] = jackknife(rel, arr[("SYM", 128)], arr[("AV", 128)])
            e["SYM - AV at 32"] = jackknife(rel, arr[("SYM", 32)], arr[("AV", 32)])
            table[f"{case}|{site}"] = e
            print(f"\n{case} {site} (seed {keys[('AV', 32)]['seed']})")
            for k, v in e.items():
                print(f"  {k:22s} {fmt(v) if isinstance(v, tuple) else f'{v:.3f}'}")
    if js:
        js.write_text(json.dumps(table, indent=1) + "\n")
    return table


# ----------------------------------------------------------------------------- reciprocity

GROUPS = {"rows 0-2": slice(0, 3), "rows 3-6": slice(3, 7), "rows 7-12": slice(7, 13)}
K_MIN = -2
NEAR, FAR = [0 - K_MIN, 1 - K_MIN], [10 - K_MIN, 11 - K_MIN, 12 - K_MIN]
_RECIP = re.compile(r"^(?P<case>[a-z_]+)_s(?P<seed>\d+)_b(?P<b>x?[A-Z]+)_f(?P<f>x?[A-Z]+)$")


def _bf(b, f, t, rows=slice(None), ks=None) -> float:
    tt, bb, ff = t[rows], b[rows], f[rows]
    if ks is not None:
        tt, bb, ff = tt[:, ks], bb[:, ks], ff[:, ks]
    fs = np.where(tt, ff, 0).sum()
    return float(np.where(tt, bb, 0).sum() / fs) if fs > 0 else float("nan")


def recip_load(d: Path) -> dict:
    out = {}
    for p in sorted(d.glob("*.json")):
        m = _RECIP.match(p.stem)
        if not m:
            continue
        rec = json.loads(p.read_text())
        x = np.load(p.with_suffix(".npz"))
        b, f, t = x["backward"], x["forward"], x["tested"]
        e = {"frac_agree": rec["frac_agree"], "sum_ratio": rec["sum_ratio"],
             "n_tested": rec["n_tested"], "verdict": rec["verdict"],
             "excluded_fraction": rec.get("excluded_fraction"),
             "drift": rec.get("drift_displacement_built")}  # fmt: skip
        for g, rows in GROUPS.items():
            e[f"{g} near"] = _bf(b, f, t, rows, NEAR) - 1
            e[f"{g} far"] = _bf(b, f, t, rows, FAR) - 1
        e["all near"] = _bf(b, f, t, slice(None), NEAR) - 1
        e["all far"] = _bf(b, f, t, slice(None), FAR) - 1
        out[(m["case"], int(m["seed"]), f"{m['b']}:{m['f']}")] = e
    return out


def _ms(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return (
        float(v.mean()),
        float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"),
        int(v.size),
    )


def cmd_recip(d: Path, js: Path | None) -> dict:
    recs = recip_load(d)
    table = {}
    for case in sorted({k[0] for k in recs}):
        for pair in sorted({k[2] for k in recs if k[0] == case}):
            rows = [v for k, v in recs.items() if k[0] == case and k[2] == pair]
            seeds = sorted(k[1] for k in recs if k[0] == case and k[2] == pair)
            e = {"seeds": seeds, "verdicts": [r["verdict"] for r in rows]}
            for key in ("frac_agree", "sum_ratio", "n_tested", "rows 0-2 far", "rows 7-12 near",
                        "rows 7-12 far", "all near", "all far"):  # fmt: skip
                e[key] = _ms([r[key] for r in rows])
            table[f"{case}|{pair}"] = e
            print(f"{case:20s} {pair:9s} seeds {seeds} agree {e['frac_agree'][0]:.3f} ± "
                  f"{e['frac_agree'][1]:.3f}; sum {e['sum_ratio'][0]:.4f} ± {e['sum_ratio'][1]:.4f};"
                  f" n_tested {e['n_tested'][0]:.0f}; near {100 * e['all near'][0]:+.1f} ± "
                  f"{100 * e['all near'][1]:.1f}%, far {100 * e['all far'][0]:+.1f} ± "
                  f"{100 * e['all far'][1]:.1f}%; rows 0-2 far {100 * e['rows 0-2 far'][0]:+.1f}"
                  f" ± {100 * e['rows 0-2 far'][1]:.1f}%; verdicts {e['verdicts']}")  # fmt: skip
    if js:
        js.write_text(json.dumps(table, indent=1, default=str) + "\n")
    return table


def cmd_straddle(d: Path, js: Path | None) -> dict:
    """Where the planted fault shows (convective_above_h). Per seed and ordering, with the
    correct pair (bX:fY), the fault in both directions (bxX:fxY, the test's setting) and the
    fault backward only (bxX:fY): the fault's change of the backward and forward maps
    (faulty/correct - 1) in the cells the faulty comparison scores and in the cells only the
    correct comparison scores; the shares of each map's sensitivity there; the coverage
    check's excluded fraction (backward-selected cells only) and the same fraction computed
    on the forward side (forward-selected cells the comparison leaves untested)."""

    table = {}
    for p in sorted(d.glob("convective_above_h_s*_bx*_fx*.npz")):
        m = _RECIP.match(p.stem)
        seed, bx, fx = int(m["seed"]), m["b"][1:], m["f"][1:]
        ok = d / f"convective_above_h_s{seed}_b{bx}_f{fx}.npz"
        bo = d / f"convective_above_h_s{seed}_bx{bx}_f{fx}.json"
        if not ok.exists():
            continue
        xf, xo = np.load(p), np.load(ok)
        t_f, t_o = xf["tested"], xo["tested"]
        e = {"tested_correct": int(t_o.sum()), "tested_fault": int(t_f.sum()),
             "tested_fault_rows": sorted({int(r) for r in np.nonzero(t_f)[0]})}  # fmt: skip
        for name, mask in (("scored with the fault", t_f), ("scored only without", t_o & ~t_f)):
            for k in ("backward", "forward"):
                c, f = xo[k][mask].sum(), xf[k][mask].sum()
                e[f"{k} change, {name}"] = float(f / c - 1.0) if c > 0 else None
                e[f"{k} share of correct map, {name}"] = float(c / xo[k].sum())
                e[f"{k} share of faulty map, {name}"] = float(f / xf[k].sum())
        sel_f = xf["tested_forward"]
        tot = xf["forward"][sel_f].sum()
        e["excluded fraction, backward side (the test's)"] = float(
            xf["backward"][xf["tested_backward"] & ~t_f].sum()
            / max(xf["backward"][xf["tested_backward"]].sum(), 1e-300)
        )
        e["excluded fraction, forward side (not in the test)"] = float(
            xf["forward"][sel_f & ~t_f].sum() / tot
        )
        for tag, path in (("fault both", p.with_suffix(".json")), ("fault backward only", bo),
                          ("correct", ok.with_suffix(".json"))):  # fmt: skip
            if path.exists():
                rr = json.loads(path.read_text())
                e[f"verdict {tag}"] = [rr["verdict"], rr["frac_agree"], rr["sum_ratio"],
                                       rr["n_tested"]]  # fmt: skip
        table[f"s{seed}|{bx}:{fx}"] = e
        print(f"s{seed} {bx}:{fx}: " + json.dumps(e, default=str))
    if js:
        js.write_text(json.dumps(table, indent=1, default=str) + "\n")
    return table


# ----------------------------------------------------------------------------- cost


_LOGNAME = re.compile(r"(?P<mode>eager|compiled)_(?P<arm>on4|off)_(?P<split>AV|SYM)_s(?P<seed>\d+)")
_STEPLINE = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) INFO __main__: batch=\d+ step=(?P<step>\d+) "
)


def steady_seconds_per_step(log: Path, first: int = 100, last: int = 400) -> float | None:
    """Wall seconds per step between the log lines of steps ``first`` and ``last`` (after
    the first step's compile or cache load; met fetches and convection included)."""

    from datetime import datetime as _dt

    ts = {}
    for line in log.read_text(errors="replace").splitlines():
        m = _STEPLINE.match(line)
        if m:
            ts[int(m["step"])] = _dt.strptime(m["ts"], "%Y-%m-%d %H:%M:%S,%f")
    if first in ts and last in ts:
        return (ts[last] - ts[first]).total_seconds() / (last - first)
    return None


def cmd_cost(paths: list[Path]) -> None:
    """Cost, SYM against AV, from ``scripts/agent/benchmark.py --json`` records named
    ``{eager,compiled}_on4_{AV,SYM}_s<seed>.json``: the step phase (synchronised phase
    timers; for compiled runs it includes the first step's cache load) and the steady wall
    per step between steps 100 and 400 from the run's log. Per seed the ratio SYM/AV - 1,
    then the mean over seeds with the SE over seeds (the runs were interleaved in one hold)."""

    rows = {}
    for pth in paths:
        m = _LOGNAME.search(pth.name)
        if not m or pth.suffix != ".json":
            continue
        rec = json.loads(pth.read_text())
        ph = {q["phase"]: q["total_s"] for q in rec["phase_table"]["phases"]}
        log = Path(rec["log"])
        steady = steady_seconds_per_step(log) if log.exists() else None
        key = (m["mode"], m["arm"], int(m["seed"]), m["split"])
        rows[key] = {"step_s": ph.get("step"), "wall_s": rec["process_wall_s"],
                     "steps": rec["steps"], "steady_s_per_step": steady}  # fmt: skip
        print(
            f"{pth.name}: step phase {ph.get('step')} s over {rec['steps']} steps; process "
            f"wall {rec['process_wall_s']} s; steady {steady} s/step"
        )
    for mode in ("eager", "compiled"):
        for metric in ("step_s", "steady_s_per_step"):
            ratios = []
            for (mo, ar, seed, split), v in sorted(rows.items()):
                other = rows.get((mo, ar, seed, "AV"))
                if mo == mode and split == "SYM" and other and v[metric] and other[metric]:
                    ratios.append(v[metric] / other[metric] - 1.0)
            if ratios:
                r = np.asarray(ratios)
                se = r.std(ddof=1) / np.sqrt(r.size) if r.size > 1 else float("nan")
                print(f"{mode} {metric}: SYM/AV - 1 per seed "
                      f"{', '.join(f'{100 * x:+.1f}%' for x in r)}; mean {100 * r.mean():+.2f} "
                      f"± {100 * se:.2f}% (SE over {r.size} seeds)")  # fmt: skip


def _rebuild(
    case: str,
    split: str,
    arm: str,
    seed: int,
    hours: int,
    out: Path,
    store: str,
    tag: str,
    n_substeps: int = 32,
) -> dict:
    """The resolved configuration ``run_realmet`` builds for a run, as in its record."""

    import sys

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "convergence"))
    sys.path.insert(0, str(here.parent / "allon"))
    sys.path.insert(0, str(here))
    import importlib.util

    spec = importlib.util.spec_from_file_location("combo_runner", here / "runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    import run_allon
    import run_realmet as rm

    from lpdm.config import RunConfig

    rm.CASE = runner.CASES[case][0]
    rm.STORE = store
    ns = argparse.Namespace(levels="40", dt=60, n_substeps=n_substeps, n_particles=20000,
                            members=16, hours=hours, seed=seed, device="cuda")  # fmt: skip
    name = f"realmet_L40_dt060_n{n_substeps:03d}_p20000x16_h{hours}_cuda_s{seed}_{tag}"
    cfg = rm.build_config(ns, out / f"run_{name}")
    cfg = run_allon.apply_arm(cfg, runner.ARMS[arm])
    cfg["simulation"]["step_splitting"] = split
    return RunConfig.model_validate(cfg).model_dump(mode="json")


def _flat(d, p=""):
    o = {}
    for k, v in d.items():
        kk = f"{p}.{k}" if p else k
        o.update(_flat(v, kk) if isinstance(v, dict) else {kk: v})
    return o


def cmd_confighash(real: Path) -> None:
    """Field by field: the interaction replicas' resolved configurations against the step-order
    study's records. Each configuration is rebuilt with ``run_realmet.build_config`` and checked
    against its record's ``config_hash``; then the two are compared key by key."""

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "convergence"))
    import common

    runs = load_records(real)
    full = {"AV": "advect_first", "SYM": "symmetric"}
    main_store = ("/home/u6za/chxmr.u6za/code/glide/data/era5-arco/"
                  "EUROPE_20240101-20240131_ERA5-ARCO.zarr")  # fmt: skip
    for case in SPLITORDER_CASES:
        for split in ("AV", "SYM"):
            r = runs.get((case, "on4", split, 32, False))
            off = off_runs(case)[0 if split == "AV" else 1].rec
            cmd = off["provenance"]["command"].split()
            out = Path(cmd[cmd.index("realmet") + 1])
            theirs = _rebuild(case, full[split], "off", 42, 24, out, main_store,
                              f"{case}_{split}")  # fmt: skip
            ok_t = common.config_hash(theirs) == off["provenance"]["config_hash"]
            line = f"{case} {split}: step-order study's record rebuilt, hash matches: {ok_t}"
            if r is not None:
                rec = json.loads(r["path"].read_text())
                cmd = rec["provenance"]["command"].split()
                out = Path(cmd[cmd.index("realmet") + 1])
                jan_store = str(
                    Path(__file__).resolve().parents[3] / "data/era5-arco/"
                    "EUROPE_20240101-20240131_ERA5-ARCO.zarr"
                )
                mine = _rebuild(case, full[split], "on4", 42, 24, out, jan_store,
                                f"combo_{case}_on4_{split}")  # fmt: skip
                ok_m = common.config_hash(mine) == rec["provenance"]["config_hash"]
                fm, ft = _flat(mine), _flat(theirs)
                diff = {k: (ft.get(k), fm.get(k)) for k in sorted(set(fm) | set(ft))
                        if fm.get(k) != ft.get(k)}  # fmt: skip
                line += f"; this task's rebuilt, hash matches: {ok_m}; keys differing: {diff}"
            print(line)


def cmd_runs(dirs: list[Path]) -> None:
    """Pairs of smoke run directories (A B [C D ...]): per layer, B/A - 1 of the release-0
    footprint total, and the cell-wise L1 difference of the lowest layer over its total
    (the measure of scripts/validation/cpu_gpu_parity.py). Used for compiled against eager
    (same seed) beside two seeds on one path (seed noise)."""

    import xarray as xr

    def load(d):
        fp = xr.open_zarr(d / "footprints.zarr")["footprint"]
        return fp.isel(release=0).sum("time_ago").load().values.astype(np.float64)

    for a, b in zip(dirs[::2], dirs[1::2], strict=True):
        fa, fb = load(a), load(b)
        lay = [float(fb[k].sum() / fa[k].sum() - 1.0) for k in range(fa.shape[0])]
        l1 = float(np.abs(fb[0] - fa[0]).sum() / fa[0].sum())
        print(
            f"{a.name} -> {b.name}: layers {', '.join(f'{100 * x:+.3f}%' for x in lay)}; "
            f"total {100 * (fb.sum() / fa.sum() - 1):+.3f}%; lowest-layer L1 {l1:.4f}"
        )


_REC_ANY = re.compile(r"realmet_L40_dt(?P<dt>\d+)_n(?P<n>\d+)_p\d+x\d+_h(?P<h>\d+)_\w+?_s(?P<seed>\d+)"
                      r"_combo_(?P<case>[a-z0-9]+)_(?P<arm>on4|on3|off)_(?P<split>AV|SYM|TF)$")  # fmt: skip


def near_quantities(run: Run, site: str, radius_km: float, max_h: float) -> dict:
    """Per member: 0-40 m footprint within ``radius_km`` of the receptor (cell centres) at
    0-3 h and at all ages below ``max_h``, and the whole-domain 0-40 m totals likewise."""

    b = run.bins(site)  # [M, A, lat, lon]
    age = run.age0()
    _, _, dist = geometry(run.x["lon"], run.x["lat"], site)
    near = dist <= radius_km
    a03 = age < 3.0
    aall = age < max_h
    return {
        "near 0-3 h": b[:, a03][:, :, near].sum(axis=(1, 2)),
        "near all ages": b[:, aall][:, :, near].sum(axis=(1, 2)),
        "total 0-3 h": b[:, a03].sum(axis=(1, 2, 3)),
        "total all ages": b[:, aall].sum(axis=(1, 2, 3)),
    }


def cmd_nearrec(real: Path, case: str, seed: int, hours: int, radius_km: float,
                js: Path | None) -> dict:  # fmt: skip
    """Follow-up (a): near-receptor sensitivity under each order at each outer step, one
    case and seed. Within one outer step, orders are paired by member (same seed); across
    outer steps the member index is still used jointly (jackknife deleting member k from
    every run), which is valid whether or not members pair. D = SYM/AV - 1. Also the
    Richardson value of a first-order order, 2 X(30) - X(60), and X(60) against it."""

    runs = {}
    for p in sorted(real.glob(f"realmet_*_h{hours:02d}_*_s{seed}_combo_{case}_on4_*.json")):
        m = _REC_ANY.match(p.stem)
        if m and int(m["h"]) == hours:
            runs[(m["split"], int(m["dt"]))] = Run(p)
    out: dict = {"case": case, "seed": seed, "hours": hours, "radius_km": radius_km,
                 "runs": sorted(f"{k[0]}{k[1]}" for k in runs)}  # fmt: skip
    if not runs:
        print("no runs")
        return out
    first = next(iter(runs.values()))
    for site in first.sites():
        q = {k: near_quantities(r, site, radius_km, hours) for k, r in runs.items()}
        print(f"\n{case} {site} seed {seed}, {hours} h, within {radius_km:.0f} km "
              f"(runs: {', '.join(out['runs'])})")  # fmt: skip
        res: dict = {}
        for name in ("near 0-3 h", "near all ages", "total 0-3 h", "total all ages"):
            v = {k: x[name] for k, x in q.items()}
            print(
                f"  {name}: values "
                + ", ".join(f"{k[0]}{k[1]} {x.mean():.4g}" for k, x in sorted(v.items()))
            )
            ent: dict = {}

            def ratio(b, a, v=v, ent=ent):
                if b in v and a in v:
                    r = jackknife(lambda bb, aa: bb.mean() / aa.mean() - 1.0, v[b], v[a])
                    rr = float(np.corrcoef(v[b], v[a])[0, 1])
                    lab = f"{b[0]}{b[1]}/{a[0]}{a[1]} - 1"
                    ent[lab] = (*r, rr)
                    print(f"    {lab:22s} {fmt(r)}  r {rr:+.2f}")

            for dt in (60, 30):
                ratio(("SYM", dt), ("AV", dt))
                ratio(("SYM", dt), ("TF", dt))
                ratio(("TF", dt), ("AV", dt))
            for sp in ("AV", "SYM", "TF"):
                ratio((sp, 30), (sp, 60))
            ratio(("SYM", 30), ("AV", 60))
            if all(k in v for k in (("AV", 30), ("SYM", 30), ("AV", 60), ("SYM", 60))):
                arr = [v[("AV", 30)], v[("SYM", 30)], v[("AV", 60)], v[("SYM", 60)]]

                def d30(a3, s3, a6, s6):
                    return s3.mean() / a3.mean() - 1.0

                def d60(a3, s3, a6, s6):
                    return s6.mean() / a6.mean() - 1.0

                dd = jackknife(lambda *x: d30(*x) - 0.5 * d60(*x), *arr)
                diff = jackknife(lambda *x: d60(*x) - d30(*x), *arr)
                rat = jackknife(lambda *x: d30(*x) / d60(*x), *arr)
                # First-order Richardson value from AV alone, and production (AV, 60 s)
                # against it; and SYM at 30 s against it.
                prod = jackknife(
                    lambda a3, s3, a6, s6: a6.mean() / (2 * a3.mean() - a6.mean()) - 1.0, *arr
                )
                symr = jackknife(
                    lambda a3, s3, a6, s6: s3.mean() / (2 * a3.mean() - a6.mean()) - 1.0, *arr
                )
                ent.update({"D30 - D60/2": dd, "D60 - D30": diff, "D30/D60": rat,
                            "AV60 / (2 AV30 - AV60) - 1": prod,
                            "SYM30 / (2 AV30 - AV60) - 1": symr})  # fmt: skip
                print(f"    {'D30 - D60/2':22s} {fmt(dd)}")
                print(f"    {'D60 - D30':22s} {fmt(diff)}")
                print(f"    {'D30/D60':22s} {rat[0]:+.2f} ± {rat[1]:.2f}")
                print(f"    {'AV60/Richardson(AV)-1':22s} {fmt(prod)}")
                print(f"    {'SYM30/Richardson(AV)-1':22s} {fmt(symr)}")
            res[name] = ent
        out[site] = res
    if js:
        js.write_text(json.dumps(out, indent=1, default=float))
    return out


def cmd_shiftpred(record: Path, site: str, delta_km: float, radius_km: float) -> None:
    """Follow-up (c), derived: the change of the near-receptor sum (cells with centres within
    ``radius_km``) if the member-mean map of ``record`` is moved by ``delta_km`` toward the
    receptor along the footprint's upwind axis (the horizontal boundary term of the
    one-sided orders, step-splitting.md section 2: `advect_first` nodes that came down from
    an elevated inlet sit 1/2 dt [U(z_inlet) - U(z_node)] further upwind). Mass crossing the
    region's edge = density at the edge x displacement . outward normal x edge length; the
    whole-domain total does not change."""

    run = Run(record)
    b = run.bins(site).mean(axis=0)  # [A, lat, lon]
    age = run.age0()
    lon, lat = run.x["lon"], run.x["lat"]
    east, north, dist = geometry(lon, lat, site)
    full = np.ones((lat.size, lon.size))
    dx = np.radians(np.diff(lon).mean()) * EARTH_RADIUS_KM * np.cos(np.radians(lat))[:, None] * full
    dy = np.radians(np.diff(lat).mean()) * EARTH_RADIUS_KM * full
    area = dx * dy
    inside = dist <= radius_km
    for label, m in (("0-3 h", age < 3.0), ("all ages", age < 1e9)):
        f = b[m].sum(axis=0)
        for axname, axis in (("axis 50-500 km", main_axis(b.sum(axis=0), east, north, dist)),
                             ("axis 0-3 h, 10-100 km", main_axis_near(b[age < 3.0].sum(axis=0),
                                                                      east, north, dist))):  # fmt: skip
            shift = -delta_km * axis  # toward the receptor (downwind)
            rho = f / area
            d_s = 0.0
            # east-west edges: between (i, j) and (i, j+1); outward normal +east if (i, j) inside
            e_in, e_out = inside[:, :-1], inside[:, 1:]
            rho_e = 0.5 * (rho[:, :-1] + rho[:, 1:])
            len_e = 0.5 * (dy[:, :-1] + dy[:, 1:])
            d_s -= np.sum(rho_e * len_e * shift[0] * (e_in & ~e_out))
            d_s -= np.sum(rho_e * len_e * (-shift[0]) * (~e_in & e_out))
            n_in, n_out = inside[:-1, :], inside[1:, :]
            rho_n = 0.5 * (rho[:-1, :] + rho[1:, :])
            len_n = 0.5 * (dx[:-1, :] + dx[1:, :])
            d_s -= np.sum(rho_n * len_n * shift[1] * (n_in & ~n_out))
            d_s -= np.sum(rho_n * len_n * (-shift[1]) * (~n_in & n_out))
            s0 = f[inside].sum()
            print(f"{record.stem} {site} {label}, {axname} ({np.degrees(np.arctan2(axis[0], axis[1])) % 360:.0f} deg "
                  f"from north): shift {delta_km * 1000:.0f} m toward the receptor changes the "
                  f"sum within {radius_km:.0f} km by {100 * d_s / s0:+.3f}% (whole domain 0)")  # fmt: skip


def main_axis_near(f_mean: np.ndarray, east, north, dist) -> np.ndarray:
    w = f_mean * ((dist > 10) & (dist < 100))
    v = np.array([(w * east).sum(), (w * north).sum()])
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------- NEARREC

MET_CACHES = (
    Path("/scratch/u6za/chxmr.u6za/NEARREC/metcache"),
    Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache"),
    Path("/scratch/u6za/chxmr.u6za/CONVFIX/metcache"),
    Path("/scratch/u6za/chxmr.u6za/HALFKICK/met"),
    Path("/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/met"),
    Path("/scratch/u6za/chxmr.u6za/CONVDAYS/metcache"),
    Path("/scratch/u6za/chxmr.u6za/COMBO/metcache"),
)
TAC_LONLAT = (1.1387, 52.5176)


def _window(start):
    """A cached 40-level hourly window starting at ``start`` (datetime), from any cache."""

    import torch

    for d in MET_CACHES:
        hits = sorted(d.glob(f"L40_{start:%Y%m%dT%H%M}_*.pt"))
        if hits:
            return torch.load(hits[0], weights_only=False)
    raise FileNotFoundError(f"no cached L40 window starting {start:%Y-%m-%d %H:%M}")


def path_predictor(day: int, z_m: float = 185.0, dt: float = 60.0, hours: float = 3.0,
                   radius_km: float = 50.0) -> dict:  # fmt: skip
    """NEARREC predictor, from ERA5 alone: the backward mean-wind path at ``z_m`` from
    Tacolneston at 06 UTC on ``day`` January 2024 for ``hours``, and along it the
    leading leg's change of the gap g = h - z per full step, dg = -dt (U.grad h - w)
    (backward), whose half is the gap difference between `advect_first` and `symmetric`
    when the turbulence acts (H1 + H2, page section 2). Means over the path within
    ``radius_km`` of the receptor and over the whole ``hours``; h and g at the receptor."""

    from datetime import UTC, datetime, timedelta

    t06 = datetime(2024, 1, day, 6, tzinfo=UTC)
    wins = {}
    for k in range(int(np.ceil(hours)) + 1):
        st = t06 - timedelta(hours=k + 1)
        wins[st] = _window(st)
    w0 = next(iter(wins.values()))
    md = w0.metadata
    lon = np.asarray(md.lon, float)
    lat = np.asarray(md.lat, float)
    lev = np.asarray(md.level, float)
    names = list(w0.channel_names)
    k1 = int(np.searchsorted(lev, z_m))
    fz = (z_m - lev[k1 - 1]) / (lev[k1] - lev[k1 - 1])
    # a box around the receptor, to keep the arrays small
    ix = np.flatnonzero((lon > TAC_LONLAT[0] - 6) & (lon < TAC_LONLAT[0] + 6))
    iy = np.flatnonzero((lat > TAC_LONLAT[1] - 4) & (lat < TAC_LONLAT[1] + 4))
    lo, la = lon[ix], lat[iy]

    def fields(win, which):
        arr = (win.hour_start if which == 0 else win.hour_end).numpy()
        out = {}
        for c in ("u", "v", "w"):
            a = arr[names.index(c)][:, iy][:, :, ix]
            out[c] = (1 - fz) * a[k1 - 1] + fz * a[k1]
        out["blh"] = arr[names.index("blh")][0][iy][:, ix]
        return out

    cache = {}

    def at(t, x, y):
        st = t.replace(minute=0, second=0, microsecond=0)
        if t == st:
            st = st - timedelta(hours=1)
        alpha = (t - st).total_seconds() / 3600.0
        if st not in cache:
            cache[st] = (fields(wins[st], 0), fields(wins[st], 1))
        a, b = cache[st]
        f = {k: (1 - alpha) * a[k] + alpha * b[k] for k in a}
        km_x = np.radians(np.gradient(lo)) * EARTH_RADIUS_KM * np.cos(np.radians(la))[:, None]
        km_y = np.radians(np.gradient(la)) * EARTH_RADIUS_KM
        dhdx = np.gradient(f["blh"], axis=1) / km_x  # m per km
        dhdy = np.gradient(f["blh"], axis=0) / km_y[:, None]
        from scipy.interpolate import RegularGridInterpolator as RGI

        ordr = np.argsort(la)
        val = {}
        for k, g in (("u", f["u"]), ("v", f["v"]), ("w", f["w"]), ("h", f["blh"]),
                     ("dhdx", dhdx), ("dhdy", dhdy)):  # fmt: skip
            val[k] = float(RGI((la[ordr], lo), g[ordr])((y, x)))
        return val

    x, y = TAC_LONLAT
    t = t06
    rows = []
    capture: dict = {}
    for _ in range(int(round(hours * 3600 / dt))):
        v = at(t, x, y)
        ugh = (v["u"] * v["dhdx"] + v["v"] * v["dhdy"]) / 1000.0  # m s-1
        dist = float(geometry(np.array([x]), np.array([y]), "TACn")[2][0, 0])
        rows.append((dist, ugh, v["w"], v["h"], -dt * (ugh - v["w"])))
        x -= dt * v["u"] / (np.radians(1) * EARTH_RADIUS_KM * 1000 * np.cos(np.radians(y)))
        y -= dt * v["v"] / (np.radians(1) * EARTH_RADIUS_KM * 1000)
        t = t - timedelta(seconds=dt)
    r = np.asarray(rows)
    near = r[:, 0] <= radius_km
    # Capture proxy (page section 5): the time the inlet height spends below the path's h,
    # smoothed by a spread sigma of the particles' heights about it, within radius_km;
    # `advect_first` sees h lower by dg_leg/2 at every step (H2 + H1), `symmetric` not:
    # D_capture = R(0) / R(dg_leg / 2) - 1.
    from scipy.stats import norm

    for sig in (5.0, 10.0, 20.0):
        r_sym = norm.cdf((r[near, 3] - z_m) / sig).sum()
        r_av = norm.cdf((r[near, 3] + 0.5 * r[near, 4] - z_m) / sig).sum()
        key = f"D_capture sigma{sig:.0f}"
        rows_out = r_sym / r_av - 1.0 if r_av > 0 else float("nan")
        capture[key] = float(rows_out)
        capture[f"R_capture sigma{sig:.0f} (steps)"] = float(r_sym)
    # Mixing proxy (page section 5): with the inlet inside a stable boundary layer the rate
    # of mixing down scales with K = sigma_w^2 T_Lw at the inlet, prop. to z^0.8 h^0.2 (1 - z/h)
    # (Hanna's stable profiles), so d ln K / d h = 0.2/h + z / (h (h - z)); `advect_first`
    # sees h + dg_leg/2: D_mix = -(dg_leg/2) d ln K/dh, averaged over the near steps with
    # g > 5 m (fraction of near steps used: mix_frac).
    inside = near & (r[:, 3] > z_m + 5.0)
    if inside.any():
        hh = r[inside, 3]
        dlnk = 0.2 / hh + z_m / (hh * (hh - z_m))
        capture["D_mix"] = float(np.mean(-0.5 * r[inside, 4] * dlnk))
    else:
        capture["D_mix"] = float("nan")
    capture["mix_frac"] = float(inside.sum() / max(near.sum(), 1))
    out = {**capture, "day": day, "h_receptor_06": float(r[0, 3]), "g_receptor_06": float(r[0, 3] - z_m),
           "h_path_mean": float(r[:, 3].mean()), "end_distance_km": float(r[-1, 0]),
           "near_steps": int(near.sum())}  # fmt: skip
    for lab, m in (("near", near), ("3h", np.ones_like(near))):
        out[f"U.grad h {lab} (m/s)"] = float(r[m, 1].mean())
        out[f"w {lab} (m/s)"] = float(r[m, 2].mean())
        out[f"dg_leg {lab} (m)"] = float(r[m, 4].mean())
        out[f"h {lab} (m)"] = float(r[m, 3].mean())
        out[f"frac g>0 {lab}"] = float((r[m, 3] > z_m).mean())
    return out


def cmd_predictor(days: list[int], js: Path | None, s_per_m: float | None) -> dict:
    """NEARREC section 5: the predictor for each night (``path_predictor``); with
    ``s_per_m`` (17 January's measured d ln R / d g, per metre) also
    D_pred = -s * dg_leg / 2 (the `advect_first` gap is dg_leg/2 below `symmetric`'s)."""

    out = {}
    for d in days:
        p = path_predictor(d)
        if s_per_m is not None:
            for lab in ("near", "3h"):
                p[f"D_pred {lab}"] = -s_per_m * 0.5 * p[f"dg_leg {lab} (m)"]
        out[str(d)] = p
        keys = ("g_receptor_06", "h near (m)", "frac g>0 near", "U.grad h near (m/s)",
                "w near (m/s)", "dg_leg near (m)", "dg_leg 3h (m)", "D_pred near", "D_pred 3h",
                "R_capture sigma10 (steps)", "D_capture sigma5", "D_capture sigma10",
                "D_capture sigma20", "D_mix", "mix_frac")  # fmt: skip
        print(f"{d:2d} Jan: " + ", ".join(f"{k} {p[k]:+.4g}" for k in keys if k in p), flush=True)
    if js:
        js.write_text(json.dumps(out, indent=1))
    return out


_REC_NR = re.compile(r"realmet_L40_dt(?P<dt>\d+)_n(?P<n>\d+)_p\d+x\d+_h(?P<h>\d+)_\w+?_s(?P<seed>\d+)"
                     r"_combo_(?P<case>[a-z0-9]+)_(?P<arm>on4|on3|off)_(?P<split>AV|SYM|TF)"
                     r"(?:_nr(?P<var>[A-Za-z0-9]+))?_nrw$")  # fmt: skip
COMBO_REAL = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/COMBO/real")


def nr_runs(real: Path, case: str, seed: int, dt: int = 60) -> dict:
    """NEARREC's wrapped runs of one case and seed: variant -> Run."""

    runs = {}
    for p in sorted(real.glob(f"realmet_*_s{seed}_combo_{case}_*_nrw.json")):
        m = _REC_NR.match(p.stem)
        if m and int(m["dt"]) == dt:
            runs[m["var"] or m["split"]] = Run(p)
    return runs


def cmd_nrvariants(real: Path, case: str, seed: int, radius_km: float, js: Path | None,
                   dt: int = 60) -> dict:  # fmt: skip
    """NEARREC 2b/2c: every variant against AV and SYM (paired by member, same seed), on
    the near-receptor 0-40 m footprint at 0-3 h and the whole-domain 0-40 m total at 0-3 h;
    and the wrapped orders against COMBO's unwrapped 24-h runs of the same seed (the
    0-3 h band; identical if the wrapper and the shorter run change nothing)."""

    runs = nr_runs(real, case, seed, dt)
    out: dict = {"case": case, "seed": seed, "variants": sorted(runs)}
    site = "TACn"
    q = {k: near_quantities(r, site, radius_km, 3.0) for k, r in runs.items()}
    print(f"{case} {site} seed {seed}, {dt} s: variants {', '.join(sorted(runs))}")
    for name in ("near 0-3 h", "total 0-3 h"):
        ent: dict = {}
        print(f"  {name}:")
        for k in sorted(q):
            x = q[k][name]
            row = {"mean": float(x.mean())}
            line = f"    {k:8s} {x.mean():9.4g}"
            for ref in ("AV", "SYM", "TF"):
                if ref in q and ref != k:
                    r = jackknife(lambda b, a: b.mean() / a.mean() - 1.0, x, q[ref][name])
                    row[f"/{ref} - 1"] = r
                    line += f"   /{ref}-1 {fmt(r)}"
            if "AV" in q and "SYM" in q and k not in ("AV", "SYM"):
                # share of the SYM - AV gap this variant closes, paired
                f = jackknife(lambda v, a, s_: (v.mean() - a.mean()) / (s_.mean() - a.mean()),
                              x, q["AV"][name], q["SYM"][name])  # fmt: skip
                row["share of SYM-AV"] = f
                line += f"   share of SYM-AV {f[0]:+.2f} ± {f[1]:.2f}"
            ent[k] = row
            print(line)
        if all(k in q for k in ("AV", "SYM", "AVcm", "AVzs")):
            # what neither the column read (AVcm) nor SYM's half of the w term (AVzs)
            # accounts for: as a share of SYM - AV and relative to AV (joint jackknife)
            args = [q[k][name] for k in ("AVcm", "AVzs", "AV", "SYM")]

            def _rem_share(c, z, a, s_):
                return 1.0 - (c.mean() + z.mean() - 2.0 * a.mean()) / (s_.mean() - a.mean())

            def _rem_rel(c, z, a, s_):
                return (s_.mean() - c.mean() - z.mean() + a.mean()) / a.mean()

            rs, rr = jackknife(_rem_share, *args), jackknife(_rem_rel, *args)
            ent["remainder 1 - AVcm - AVzs"] = {"share": rs, "relative to AV": rr}
            print(f"    remainder 1 - AVcm - AVzs: {rs[0]:+.2f} ± {rs[1]:.2f} of SYM-AV, {fmt(rr)}")
        out[name] = ent
    # against COMBO's own (unwrapped) runs of the same case and seed, 0-3 h band
    for k in ("AV", "SYM", "TF"):
        if k not in runs:
            continue
        hits = sorted(
            COMBO_REAL.glob(f"realmet_L40_dt{dt:03d}_n*_h24_*_s{seed}_combo_{case}_on4_{k}.json")
        )
        if hits:
            c = near_quantities(Run(hits[0]), site, radius_km, 3.0)
            for name in ("near 0-3 h", "total 0-3 h"):
                a, b = c[name], q[k][name]
                d = float(np.max(np.abs(b / a - 1.0)))
                out.setdefault("vs COMBO", {})[f"{k} {name}"] = d
                print(
                    f"  wrapped 4 h vs COMBO 24 h, {k} {name}: largest member |ratio - 1| {d:.2e}"
                )
    if js:
        js.write_text(json.dumps(out, indent=1, default=float))
    return out


def cmd_nrdiag(paths: list[Path], js: Path | None, dt: float = 60.0) -> dict:
    """NEARREC 2b: the per-step diagnostics (``nearrec.DIAG_KEYS``) of wrapped runs, by
    age band of the step (from the batch's start; releases span the first hour), summed
    over members; per member for the paired errors of the 0-40 m counts."""

    out = {}
    base = None
    for p in paths:
        z = np.load(p)
        rows, keys = z["rows"], [str(k) for k in z["keys"]]  # [steps, B, K]
        K = {k: i for i, k in enumerate(keys)}
        steps = rows.shape[0]
        age_h = (np.arange(steps) + 0.5) * dt / 3600.0
        ent = {}
        for lab, m in (("0-1 h", age_h < 1), ("1-2 h", (age_h >= 1) & (age_h < 2)),
                       ("2-3 h", (age_h >= 2) & (age_h < 3)), ("3-4 h", (age_h >= 3) & (age_h < 4)),
                       ("0-4 h", age_h < 4)):  # fmt: skip
            r = rows[m]
            tot = r.sum(axis=(0, 1))
            ne = max(tot[K["n_elev"]], 1.0)
            ent[lab] = {
                "node_le40 per member": (r[:, :, K["n_node_le40"]].sum(0)).tolist(),
                "node_le40": float(tot[K["n_node_le40"]]),
                "postT_le40": float(tot[K["n_postT_le40"]]),
                "elev": float(tot[K["n_elev"]]),
                "mean dh full leg (E)": float(tot[K["sum_E_dh_fullleg"]] / ne),
                "mean dz full leg (E)": float(tot[K["sum_E_dz_fullleg"]] / ne),
                "mean h_used - h_mid (E)": float(tot[K["sum_E_hused_minus_hmid"]] / ne),
                "frac above h_used at T (E)": float(tot[K["n_E_above_hused_at_T"]] / ne),
                "frac above h_mid at node (E)": float(tot[K["n_E_above_hmid_at_node"]] / ne),
                "frac below h_used after T (E)": float(tot[K["n_E_below_hused_postT"]] / ne),
                "mean h_used (E)": float(tot[K["sum_E_hused"]] / ne),
                "leg ground crossings": float(tot[K["n_leg_ground"]]),
                "down-crossings of 40 m": float(tot[K["n_cross_down_40"]]),
            }
        out[p.stem] = ent
        print(p.stem)
        for lab, e in ent.items():
            print(f"  {lab}: node<=40 {e['node_le40']:.0f}, postT<=40 {e['postT_le40']:.0f}, "
                  f"E {e['elev']:.0f}, dh_leg {e['mean dh full leg (E)']:+.3f} m, dz_leg "
                  f"{e['mean dz full leg (E)']:+.3f} m, h_used-h_mid {e['mean h_used - h_mid (E)']:+.3f} m, "
                  f"above h at T {e['frac above h_used at T (E)']:.4f}, h_used {e['mean h_used (E)']:.1f}, "
                  f"leg-ground {e['leg ground crossings']:.0f}")  # fmt: skip
        if base is None:
            base = (p.stem, rows)
    if js:
        js.write_text(json.dumps(out, indent=1, default=float))
    return out


def cmd_column(paths: list[Path], js: Path | None) -> dict:
    """NEARREC 2a: the idealised column records (``runner.py column``): 0-40 m residence at
    0-3 h per member, each variant against AV and SYM (paired by member, same seed)."""

    out = {}
    for p in paths:
        rec = json.loads(p.read_text())
        q = {k: np.asarray(v["res_by_hour"]).sum(1) for k, v in rec["runs"].items()}
        ent = {}
        line = [f"{p.stem}:"]
        for k, x in q.items():
            row = {"mean s/particle": float(x.mean())}
            for ref in ("AV", "SYM"):
                if ref in q and ref != k:
                    r = jackknife(lambda b, a: b.mean() / a.mean() - 1.0, x, q[ref])
                    row[f"/{ref} - 1"] = r
            ent[k] = row
            txt = f"{k} {x.mean():.3g}"
            if "/AV - 1" in row:
                txt += f" (/AV-1 {fmt(row['/AV - 1'])})"
            line.append(txt)
        out[p.stem] = ent
        print("  ".join(line))
    if js:
        js.write_text(json.dumps(out, indent=1, default=float))
    return out


NIGHT_SEEDS = {
    # night: (seed, records directory kind) -- COMBO's three nights, then NEARREC's eight
    17: (3001, "combo"), 29: (3801, "combo"), 31: (3901, "combo"),
    5: (6001, "nr"), 11: (6101, "nr"), 14: (6201, "nr"), 16: (6301, "nr"),
    18: (6401, "nr"), 19: (6501, "nr"), 27: (6601, "nr"), 28: (6701, "nr"),
}  # fmt: skip


def cmd_nrnights(real: Path, predictor: Path | None, js: Path | None) -> dict:
    """NEARREC section 5: SYM/AV - 1 at 60 s on every qualifying night (24 h, own seed per
    night, paired by member), near-receptor and whole-domain 0-40 m, 0-3 h and all ages,
    at both inlets; against the committed predictions; and the distribution over nights."""

    pred = json.loads(predictor.read_text()) if predictor else {}
    out: dict = {}
    for night, (seed, kind) in sorted(NIGHT_SEEDS.items()):
        case = f"tacn{night:02d}"
        if kind == "combo":
            pa = sorted(
                COMBO_REAL.glob(f"realmet_L40_dt060_n032_*_h24_*_s{seed}_combo_{case}_on4_AV.json")
            )
            pb = sorted(
                COMBO_REAL.glob(f"realmet_L40_dt060_n032_*_h24_*_s{seed}_combo_{case}_on4_SYM.json")
            )
        else:
            pa = sorted(
                real.glob(f"realmet_L40_dt060_n032_*_h24_*_s{seed}_combo_{case}_on4_AV_nrw.json")
            )
            pb = sorted(
                real.glob(f"realmet_L40_dt060_n032_*_h24_*_s{seed}_combo_{case}_on4_SYM_nrw.json")
            )
        if not (pa and pb):
            continue
        ra, rb = Run(pa[0]), Run(pb[0])
        ent: dict = {"seed": seed}
        for site in ra.sites():
            qa = near_quantities(ra, site, 50.0, 24.0)
            qb = near_quantities(rb, site, 50.0, 24.0)
            e = {}
            for name in ("near 0-3 h", "near all ages", "total 0-3 h", "total all ages"):
                a, b = qa[name], qb[name]
                if a.sum() <= 0:
                    e[name] = None
                    continue
                e[name] = (*jackknife(lambda x, y: x.mean() / y.mean() - 1.0, b, a),
                           float(a.mean()))  # fmt: skip
            ent[site] = e
        p = pred.get(str(night), {})
        ent["predicted D_mix"] = p.get("D_mix")
        ent["dg_leg near (m)"] = p.get("dg_leg near (m)")
        ent["g_receptor_06"] = p.get("g_receptor_06")
        out[str(night)] = ent
        t = ent.get("TACn", {})

        def f(v):
            return "—" if v is None else f"{100 * v[0]:+.2f} ± {100 * v[1]:.2f}%"

        dm = ent["predicted D_mix"]
        print(f"{night:2d} Jan (s{seed}): TACn near 0-3 h {f(t.get('near 0-3 h'))}, all ages "
              f"{f(t.get('near all ages'))}, total 0-3 h {f(t.get('total 0-3 h'))}, total "
              f"{f(t.get('total all ages'))}; TAC10 near 0-3 h "
              f"{f(ent.get('TAC10', {}).get('near 0-3 h'))}; predicted "
              f"{'—' if dm is None or dm != dm else f'{100 * dm:+.2f}%'} "
              f"(dg_leg {ent['dg_leg near (m)']})")  # fmt: skip
    # distribution over nights (cases are the unit: one seed each)
    vals = [
        (n, e["TACn"]["near 0-3 h"]) for n, e in out.items() if e.get("TACn", {}).get("near 0-3 h")
    ]
    if vals:
        d = np.array([v[1][0] for v in vals])
        se = np.array([v[1][1] for v in vals])
        out["distribution"] = {
            "nights": len(d),
            "median": float(np.median(d)),
            "above 1% (beyond 2 SE)": int(np.sum((np.abs(d) > 0.01) & (np.abs(d) > 2 * se))),
            "negative beyond 3 SE": int(np.sum((d < 0) & (np.abs(d) > 3 * se))),
            "positive beyond 3 SE": int(np.sum((d > 0) & (np.abs(d) > 3 * se))),
        }
        print("distribution over nights (near 0-3 h):", out["distribution"])
    if js:
        js.write_text(json.dumps(out, indent=1, default=float))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--arm", default="on4")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--case", default="tacn17")
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--radius-km", type=float, default=50.0)
    ap.add_argument("--site", default="TACn")
    ap.add_argument("--delta-km", type=float, default=0.135)
    ap.add_argument("--s-per-m", type=float, default=None)
    ap.add_argument("--dt", type=int, default=60)
    ap.add_argument("--predictor", type=Path, default=None)
    ap.add_argument("--masks", type=Path, default=None, help="osmasks output (task OUTERSTEP)")
    ap.add_argument("--cases", nargs="+", default=["os17", "tacn29", "mhd25d", "tac10d18"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--suffix", default="_crn")
    a = ap.parse_args()
    p = a.paths[0]
    if a.cmd in ("osmasks", "ospower", "outerstep", "osstreams", "osreport", "oscolumn"):
        import outerstep_tables as ot

        if a.cmd == "osmasks":
            ot.cmd_masks(p)
        elif a.cmd == "ospower":
            ot.cmd_power(p)
        elif a.cmd == "outerstep":
            ot.cmd_outerstep(p, a.masks, a.cases, a.json, a.suffix, a.seeds)
        elif a.cmd == "osstreams":
            ot.cmd_streams(p, a.masks, a.json)
        elif a.cmd == "osreport":
            ot.cmd_report(p)
        else:
            ot.cmd_oscolumn(p, a.json)
        return 0
    if a.cmd == "change":
        cmd_change(p, a.arm, a.json)
    elif a.cmd == "sources":
        cmd_sources(p, a.arm, a.json)
    elif a.cmd == "interaction":
        cmd_interaction(p, a.arm, a.json)
    elif a.cmd == "isources":
        cmd_isources(p, a.arm, a.json)
    elif a.cmd == "convorder":
        cmd_convorder(p, a.json)
    elif a.cmd == "pairing":
        cmd_pairing(p)
    elif a.cmd == "substeps":
        cmd_substeps(p, a.json)
    elif a.cmd == "recip":
        cmd_recip(p, a.json)
    elif a.cmd == "straddle":
        cmd_straddle(p, a.json)
    elif a.cmd == "shiftpred":
        cmd_shiftpred(p, a.site, a.delta_km, a.radius_km)
    elif a.cmd == "nearrec":
        cmd_nearrec(p, a.case, a.seed, a.hours, a.radius_km, a.json)
    elif a.cmd == "runs":
        cmd_runs(a.paths)
    elif a.cmd == "cost":
        cmd_cost(a.paths)
    elif a.cmd == "nrvariants":
        cmd_nrvariants(p, a.case, a.seed, a.radius_km, a.json, a.dt)
    elif a.cmd == "nrnights":
        cmd_nrnights(p, a.predictor, a.json)
    elif a.cmd == "column":
        cmd_column(a.paths, a.json)
    elif a.cmd == "nrdiag":
        cmd_nrdiag(a.paths, a.json, float(a.dt))
    elif a.cmd == "predictor":
        cmd_predictor([int(str(x)) for x in a.paths], a.json, a.s_per_m)
    elif a.cmd == "confighash":
        cmd_confighash(p)
    else:
        raise SystemExit(f"unknown command {a.cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
