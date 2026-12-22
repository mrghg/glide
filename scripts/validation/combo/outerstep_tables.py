"""Tables of task OUTERSTEP (docs/validation/outer-step-convergence.md), used by
``analysis.py osmasks | ospower | outerstep | osreport | osstreams
| oscolumn``.

Units and errors. Within a case the unit is a member of a seed: S independent seeds of 16
independent members, one joint jackknife over the 16 S units, deleting a unit from every run
of its seed at once (so runs that pair keep the benefit and runs that do not are treated as
unpaired). The same statistic per seed gives a second, seed-based error where there are
three seeds or more. Cases are never pooled.

Every mask (the along-wind axis, the source cells, the cells holding 90% of the footprint,
the age windows) is computed once per receptor-case from one named record (``MASK_RUNS``,
runs of task COMBO at 60 s) and is the same for every outer step, order and seed.
"""

# Every closure below is called within the loop pass that defines it.
# ruff: noqa: B023
from __future__ import annotations

import json
import re
from pathlib import Path

import analysis as an
import numpy as np

COMBO = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/COMBO/real")
_P = "realmet_L40_dt060_n032_p20000x16_h{h}_cuda_s{s}_combo_{c}_on4_AV.json"
# case: (record defining the masks; its site label is the case's own)
MASK_RUNS = {
    "os17": {"TACn": _P.format(h=48, s=3001, c="tacn17"), "TAC10": None},
    "tacn29": {"TACn": _P.format(h=24, s=3801, c="tacn29"),
               "TAC10": _P.format(h=24, s=3801, c="tacn29")},
    "mhd25d": {"MHD": _P.format(h=48, s=3501, c="mhd25d")},
    "tac10d18": {"TAC10": _P.format(h=48, s=3401, c="tac10d18")},
}  # fmt: skip
WINDOWS = {"0-3 h": (0.0, 3.0), "3-12 h": (3.0, 12.0), "12-24 h": (12.0, 24.0)}
NEAR_KM = 50.0
TOL = 0.01
_REC = re.compile(r"realmet_L40_dt(?P<dt>\d+)_n(?P<n>\d+)_p\d+x\d+_h(?P<h>\d+)_\w+?_s(?P<seed>\d+)"
                  r"_combo_(?P<case>[a-z0-9]+)_on4_(?P<split>AV|SYM|TF)(?P<suffix>_crn|_prod|_nrw)?$")  # fmt: skip


# ----------------------------------------------------------------------------- masks


def make_mask(rec: Path, site: str) -> dict:
    r = an.Run(rec)
    age = r.age0()
    b = r.bins(site)[:, age < 24.0]  # [M, age, lat, lon]
    age = age[age < 24.0]
    lon, lat = r.x["lon"], r.x["lat"]
    east, north, dist = an.geometry(lon, lat, site)
    f = b.sum(1)
    axis = an.main_axis(f.mean(0), east, north, dist)
    m = f.mean(0).ravel()
    order = np.argsort(m)[::-1]
    cum = np.cumsum(m[order])
    keep = order[: int(np.searchsorted(cum, 0.9 * cum[-1])) + 1]
    src = {}
    for pos, d in an.SOURCE_KM.items():
        iy, ix = an.source_cells(lon, lat, site, axis, d)
        for kind in ("patch", "point"):
            q = an.emission(f.shape[1:], iy, ix, kind)
            e = (b * q).sum((2, 3))  # [M, age]
            tot = e.sum(1)
            wins = {}
            for w, (lo, hi) in WINDOWS.items():
                m_ = (age >= lo) & (age < hi)
                share = float(e[:, m_].sum() / max(e.sum(), 1e-300))
                wins[w] = {"share": share, "all members": bool((e[:, m_].sum(1) > 0).all())}
            src[f"{pos} {kind}"] = {
                "iy": iy, "ix": ix, "all members": bool((tot > 0).all()),
                "member rel. se": float(tot.std(ddof=1) / tot.mean() / 4) if tot.sum() else None,
                "windows": wins}  # fmt: skip
    return {"record": rec.name, "site": site, "axis_east_north": axis.tolist(),
            "cells_90": np.sort(keep).tolist(), "sources": src}  # fmt: skip


def cmd_masks(out: Path) -> dict:
    masks = {}
    for case, sites in MASK_RUNS.items():
        for site, name in sites.items():
            if name:
                masks[f"{case}|{site}"] = make_mask(COMBO / name, site)
    # 17 January at 10 m, 06 UTC: the only earlier record is COMBO's 12-h run.
    masks["os17|TAC10"] = make_mask(
        COMBO / _P.format(h=12, s=3601, c="sub17n"), "TAC10"
    )  # fmt: skip
    out.write_text(json.dumps(masks, indent=1) + "\n")
    for k, m in masks.items():
        el = [s for s, v in m["sources"].items() if v["all members"]]
        print(f"{k}: {m['record']}; axis {np.round(m['axis_east_north'], 3)}; "
              f"{len(m['cells_90'])} cells; sources reached by every member: {', '.join(el)}")  # fmt: skip
    return masks


# ----------------------------------------------------------------------------- quantities


def quantities(run: an.Run, site: str, mask: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per member (numerator, denominator); the value is a ratio of sums (denominator the
    number of members for a plain mean)."""

    b, age = run.bins(site), run.age0()
    lon, lat = run.x["lon"], run.x["lat"]
    east, north, dist = an.geometry(lon, lat, site)
    ax = mask["axis_east_north"]
    along = ax[0] * east + ax[1] * north
    idx = run.idx(site)
    one = np.ones(len(idx))
    q = {}
    for k, name in enumerate(("0-40 m", "40-1000 m", "1-5 km")):
        q[f"total {name}"] = (run.layers[idx, k], one)
    y = age < 3.0
    q["near (50 km) 0-3 h"] = (b[:, y][:, :, dist <= NEAR_KM].sum((1, 2)), one)
    for w, (lo, hi) in WINDOWS.items():
        q[f"0-40 m {w}"] = (b[:, (age >= lo) & (age < hi)].sum((1, 2, 3)), one)
    f = b.sum(1)
    q["along-wind moment"] = ((f * along).sum((1, 2)), f.sum((1, 2)))
    for name, s in mask["sources"].items():
        if not s["all members"]:
            continue
        e = (b * an.emission(f.shape[1:], s["iy"], s["ix"], name.split()[1])).sum((2, 3))
        q[f"source {name}"] = (e.sum(1), one)
        for w, (lo, hi) in WINDOWS.items():
            v = s["windows"][w]
            if v["all members"] and 0.1 <= v["share"] < 0.98:
                q[f"source {name} {w}"] = (e[:, (age >= lo) & (age < hi)].sum(1), one)
    return q


def val(x, keep):
    return x[0][keep].sum() / x[1][keep].sum()


def jack(fn, n: int) -> tuple[float, float]:
    """fn(keep) over the units and its jackknife SE."""

    full = fn(np.ones(n, bool))
    loo = np.empty(n)
    for k in range(n):
        keep = np.ones(n, bool)
        keep[k] = False
        loo[k] = fn(keep)
    return float(full), float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def load(real: Path, case: str, suffix: str = "_crn") -> dict[tuple[str, int, int], an.Run]:
    out = {}
    for p in sorted(real.glob(f"realmet_*_combo_{case}_on4_*{suffix}.json")):
        m = _REC.match(p.stem)
        if m and (m["suffix"] or "") == suffix:
            out[(m["split"], int(m["dt"]), int(m["seed"]))] = an.Run(p)
    return out


def order_interval(d1: np.ndarray, d2: np.ndarray, zc: float = 2.0) -> dict:
    """The observed order p = log2(D1/D2), D1 = Q60 - Q30, D2 = Q30 - Q15, with a Fieller
    interval: the p for which D1 - 2^p D2 is within ``zc`` SE of zero. ``d1``, ``d2`` are
    (value, leave-one-out values)."""

    ps = np.linspace(-2.0, 6.0, 801)
    n = d1[1].size
    ok = []
    for p in ps:
        f = d1[0] - 2.0**p * d2[0]
        lo = d1[1] - 2.0**p * d2[1]
        se = np.sqrt((n - 1) / n * np.sum((lo - lo.mean()) ** 2))
        ok.append(abs(f) <= zc * se)
    ok = np.asarray(ok)
    r = d1[0] / d2[0] if d2[0] != 0 else np.nan
    return {"p": float(np.log2(r)) if r > 0 else None,
            "lo": float(ps[ok].min()) if ok.any() else None,
            "hi": float(ps[ok].max()) if ok.any() else None,
            "resolved": bool(ok.any() and not ok[0] and not ok[-1])}  # fmt: skip


def verdict(e60, ref, cons) -> str:
    """The committed criterion (page, section 2), from E60 = Q60/Q15 - 1, ref = Q30/Q15 - 1 and
    cons = Q60/(2 Q15 - Q30) - 1, each (value, SE)."""

    a = abs(e60[0])
    if a - 2 * e60[1] > TOL and a > 3 * e60[1]:
        return "not adequate"
    ok_ref = abs(ref[0]) + 2 * ref[1] < TOL
    if ok_ref and a + 2 * e60[1] < TOL and abs(cons[0]) < TOL:
        return "adequate"
    return "unresolved"


def cells(a: np.ndarray, b: np.ndarray, keep: np.ndarray, n_boot: int = 200) -> dict:
    """Systematic rms of b/a - 1 over the fixed cells ``keep``, noise removed, units paired."""

    fa, fb = (x.reshape(x.shape[0], -1)[:, keep] for x in (a, b))

    def sysrms(xa, xb):
        ma, mb = xa.mean(0), xb.mean(0)
        g = ma > 0
        r = mb[g] / ma[g] - 1.0
        se = (xb - xa * (mb / np.where(g, ma, 1.0)))[:, g].std(0, ddof=1) / np.sqrt(len(xa)) / ma[g]
        t2, n2 = np.mean(r**2), np.mean(se**2)
        return np.sqrt(t2), np.sqrt(n2), t2 - n2

    tot, noise, s2 = sysrms(fa, fb)
    rng = np.random.default_rng(7)
    boots = []
    for _ in range(n_boot):
        k = rng.integers(0, len(fa), len(fa))
        boots.append(sysrms(fa[k], fb[k])[2])
    # A resample repeats units, which adds one more noise variance to the replicate: the SD of
    # the difference s2 is used, not its mean. ``upper``: sqrt(s2 + 2 SD).
    sd = float(np.std(boots, ddof=1))
    return {"total": float(tot), "noise": float(noise), "s2": float(s2), "s2_sd": sd,
            "systematic": float(np.sqrt(max(0.0, s2))),
            "upper": float(np.sqrt(max(0.0, s2 + 2 * sd))), "cells": int(keep.size)}  # fmt: skip


# ----------------------------------------------------------------------------- the table


def cmd_outerstep(real: Path, masks_path: Path, cases: list[str], js: Path | None,
                  suffix: str = "_crn", seeds: list[int] | None = None) -> dict:  # fmt: skip
    masks = json.loads(masks_path.read_text())
    out: dict = {}
    for case in cases:
        runs = load(real, case, suffix)
        if not runs:
            print(f"{case}: no runs")
            continue
        for site in next(iter(runs.values())).sites():
            mask = masks[f"{case}|{site}"]
            ent: dict = {"mask": mask["record"]}
            q = {k: quantities(r, site, mask) for k, r in runs.items()}
            maps = {k: r.bins(site).sum(1) for k, r in runs.items()}
            sets = {
                "SYM": [("SYM", 60), ("SYM", 30), ("SYM", 15)],
                "AV60": [("AV", 60), ("SYM", 30), ("SYM", 15)],
                "AV": [("AV", 60), ("AV", 30), ("AV", 15), ("SYM", 30), ("SYM", 15)],
            }
            all_seeds = sorted({k[2] for k in runs})
            for label, need in sets.items():
                sd = [s for s in all_seeds if all((*n, s) in runs for n in need)
                      and (seeds is None or s in seeds)]  # fmt: skip
                if not sd:
                    continue
                res: dict = {"seeds": sd}
                m = len(next(iter(q.values()))["total 0-40 m"][0])
                n = m * len(sd)
                print(f"\n== {case} {site} {label}: seeds {sd}")
                names = list(q[(*need[0], sd[0])])
                for name in names:
                    x = {k: tuple(np.concatenate([q[(*k, s)][name][i] for s in sd])
                                  for i in (0, 1)) for k in need}  # fmt: skip
                    if any((v[0] <= 0).any() for v in x.values()) and "moment" not in name:
                        res[name] = {"skipped": "a member has no residence there"}
                        continue
                    k60, k30, k15 = need[0], need[-2], need[-1]
                    if label == "AV":
                        k30, k15 = ("AV", 30), ("AV", 15)

                    def rel(a, b, x=x):
                        return lambda kp: val(x[a], kp) / val(x[b], kp) - 1.0

                    def err(fn):
                        """Member jackknife; with four seeds or more, the larger of it and the
                        error from the scatter between seeds (page, section 1)."""

                        v, se = jack(fn, n)
                        if len(sd) >= 4:
                            per = [fn(np.arange(n) // m == j) for j in range(len(sd))]
                            se = max(se, float(np.std(per, ddof=1) / np.sqrt(len(sd))))
                        return v, se

                    S15, S30 = ("SYM", 15), ("SYM", 30)
                    e: dict = {"value at SYM 15 s": val(x[S15], np.ones(n, bool)),
                               "E60": err(rel(k60, S15)), "ref": err(rel(S30, S15)),
                               "d60_30": err(rel(k60, k30)), "d30_15": err(rel(k30, k15)),
                               "cons": err(lambda kp, x=x: val(x[k60], kp) / (2 * val(x[S15], kp)
                                            - val(x[S30], kp)) - 1.0),
                               "rich2": err(lambda kp, x=x: val(x[k60], kp) / ((4 * val(x[S15], kp)
                                             - val(x[S30], kp)) / 3) - 1.0)}  # fmt: skip
                    if label == "AV":
                        e["E30"] = err(rel(("AV", 30), S15))
                        e["E15"] = err(rel(("AV", 15), S15))
                        # AV's own first-order limit against SYM at 15 s.
                        e["AV limit"] = err(lambda kp, x=x: (2 * val(x[("AV", 15)], kp)
                                             - val(x[("AV", 30)], kp)) / val(x[S15], kp) - 1.0)  # fmt: skip
                    e["r(60,15)"] = float(np.corrcoef(x[k60][0] / x[k60][1],
                                                      x[S15][0] / x[S15][1])[0, 1])  # fmt: skip

                    def loo(a, b, x=x):
                        full = val(x[a], np.ones(n, bool)) - val(x[b], np.ones(n, bool))
                        ls = []
                        for k in range(n):
                            kp = np.ones(n, bool)
                            kp[k] = False
                            ls.append(val(x[a], kp) - val(x[b], kp))
                        return full, np.asarray(ls)

                    if label != "AV60":
                        e["order"] = order_interval(loo(k60, k30), loo(k30, k15))
                    per = []
                    for j in range(len(sd)):
                        kp = np.zeros(n, bool)
                        kp[j * m : (j + 1) * m] = True
                        per.append(float(rel(k60, S15)(kp)))
                    e["E60 per seed"] = per
                    if len(sd) >= 3:
                        e["E60 seed SE"] = float(np.std(per, ddof=1) / np.sqrt(len(sd)))
                    e["verdict"] = verdict(e["E60"], e["ref"], e["cons"])
                    res[name] = e
                    o = e.get("order", {})
                    p_txt = ("" if not o else f" p {o['p']:.1f} [{o['lo']}, {o['hi']}]"
                             if o["resolved"] and o["p"] is not None else " p n.r.")  # fmt: skip
                    print(f"  {name:32s} 60/30 {an.fmt(e['d60_30'])}  30/15 {an.fmt(e['d30_15'])}"
                          f"  E60 {an.fmt(e['E60'])}  cons {100 * e['cons'][0]:+.2f}±"
                          f"{100 * e['cons'][1]:.2f}  r {e['r(60,15)']:+.2f}{p_txt}  "
                          f"[{e['verdict']}]"
                          + (f"  AV30 {an.fmt(e['E30'])}  AV15 {an.fmt(e['E15'])}  AV limit "
                             f"{an.fmt(e['AV limit'])}" if label == "AV" else ""))  # fmt: skip
                keep = np.asarray(mask["cells_90"])
                mp = {k: np.concatenate([maps[(*k, s)] for s in sd]) for k in need}
                S15 = ("SYM", 15)
                res["cells"] = {
                    f"{k[0]}{k[1]}": cells(mp[S15], mp[k], keep) for k in need if k != S15
                }
                for k, c in res["cells"].items():
                    c["verdict"] = ("adequate" if c["upper"] < TOL else "not adequate" if
                                    c["s2"] - 2 * c["s2_sd"] > TOL**2 else "unresolved")  # fmt: skip
                    print(f"  cells {k} vs SYM15 ({c['cells']}): rms {100 * c['total']:.2f}% noise "
                          f"{100 * c['noise']:.2f}% systematic {100 * c['systematic']:.2f}% "
                          f"(2-SD upper {100 * c['upper']:.2f}%) [{c['verdict']}]")  # fmt: skip
                if len(sd) >= 2:
                    fl = [cells(maps[(*S15, s)], maps[(*S15, t)], keep)
                          for s, t in zip(sd[::2], sd[1::2], strict=False)]  # fmt: skip
                    res["cells floor (seed vs seed, SYM 15 s)"] = fl
                    print("  floor, seed against seed at SYM 15 s: "
                          + "; ".join(f"rms {100 * c['total']:.2f}% noise {100 * c['noise']:.2f}% "
                                      f"systematic {100 * c['systematic']:.2f}%" for c in fl))  # fmt: skip
                ent[label] = res
            out[f"{case}|{site}"] = ent
    if js:
        js.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def cmd_power(masks_path: Path) -> None:
    """Unpaired 2- and 3-SE of a relative difference of two runs (one seed, and S seeds),
    from the member scatter of the mask records, per quantity."""

    masks = json.loads(masks_path.read_text())
    for key, mask in masks.items():
        site = key.split("|")[1]
        q = quantities(an.Run(COMBO / mask["record"]), site, mask)
        txt = []
        for name, (a, b) in q.items():
            if (a <= 0).any() and "moment" not in name:
                continue
            n = a.size
            v, se = jack(lambda kp, a=a, b=b: a[kp].sum() / b[kp].sum(), n)
            s = np.sqrt(2) * se / abs(v) * 100
            txt.append(f"{name}: {2 * s:.2f}/{3 * s:.2f}")
        print(f"{key}: 2 SE/3 SE of an unpaired difference, one seed (%): " + "; ".join(txt))


# ----------------------------------------------------------------------------- column


def cmd_oscolumn(d: Path, js: Path | None) -> dict:
    """The idealised column: each quantity's error against the finest symmetric step, and the
    observed order between successive halvings, joint jackknife over the members."""

    recs: dict = {}
    for p in sorted(d.glob("oscolumn_*.json")):
        r = json.loads(p.read_text())
        recs.setdefault((r["case"], r["seed"]), {})[(r["split"], r["dt"])] = r["run"]
    out: dict = {}
    for (case, seed), runs in recs.items():
        ref = min(dt for s, dt in runs if s == "SYM")
        r0 = runs[("SYM", ref)]
        print(f"\n== {case} (seed {seed}); reference SYM {ref} s; touched 10 m "
              f"{r0['share_touched_10m']:.3f}, crossed h {r0['share_crossed_h']:.3f}")  # fmt: skip
        qs = {}
        for b in r0["residence_s"]:
            qs[f"residence 0-{b} m"] = lambda r, b=b: (r["residence_s"][b], None)
            qs[f"moment 0-{b} m"] = lambda r, b=b: (r["moment_num"][b], r["residence_s"][b])
        qs["mean x at the end"] = lambda r: (r["x_end_km"], None)
        qs["mean z at the end"] = lambda r: (r["z_end_m"], None)
        for name, fn in qs.items():
            for split in ("SYM", "AV"):
                dts = sorted((dt for s, dt in runs if s == split), reverse=True)
                x = {}
                for dt in dts:
                    num, den = fn(runs[(split, dt)])
                    x[dt] = (np.asarray(num), np.ones(len(num)) if den is None else np.asarray(den))
                num, den = fn(r0)
                xr = (np.asarray(num), np.ones(len(num)) if den is None else np.asarray(den))
                n = xr[0].size
                err = {dt: jack(lambda kp, dt=dt: val(x[dt], kp) / val(xr, kp) - 1.0, n)
                       for dt in dts if not (split == "SYM" and dt == ref)}  # fmt: skip
                orders = {}
                for a, b, c in zip(dts, dts[1:], dts[2:], strict=False):

                    def d_(u, v):
                        full = val(x[u], np.ones(n, bool)) - val(x[v], np.ones(n, bool))
                        ls = [val(x[u], np.arange(n) != k) - val(x[v], np.arange(n) != k)
                              for k in range(n)]  # fmt: skip
                        return full, np.asarray(ls)

                    orders[f"{a:g}/{b:g}/{c:g}"] = order_interval(d_(a, b), d_(b, c))
                out[f"{case}|{seed}|{name}|{split}"] = {"error": {f"{k:g}": v for k, v in err.items()},
                                                        "order": orders, "ref_s": ref}  # fmt: skip
                e_txt = "  ".join(
                    f"{dt:g}s {100 * v[0]:+.3f}±{100 * v[1]:.3f}%" for dt, v in err.items()
                )
                p_txt = "  ".join(f"{k}: " + (f"{o['p']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}]"
                                  if o["resolved"] and o["p"] is not None else "n.r.")
                                  for k, o in orders.items())  # fmt: skip
                print(f"  {name:20s} {split:3s} {e_txt} | order {p_txt}")
    if js:
        js.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


# ----------------------------------------------------------------------------- stream check

# Production-stream records of the same configuration (task COMBO; all four options on).
PRODUCTION = {
    ("os17", "TACn"): [("tacn17", 24, 3001, 60), ("tacn17", 24, 3001, 30), ("tacn17", 24, 3051, 30),
                       ("jan17", 24, 42, 60)],
    ("tacn29", "TACn"): [("tacn29", 24, 3801, 60)],
    ("tacn29", "TAC10"): [("tacn29", 24, 3801, 60)],
    ("mhd25d", "MHD"): [("mhd25d", 48, 3501, 60)],
    ("tac10d18", "TAC10"): [("tac10d18", 48, 3401, 60)],
}  # fmt: skip


def cmd_streams(real: Path, masks_path: Path, js: Path | None) -> dict:
    """Common-stream runs against production-stream records of the same configuration, order
    and outer step, other seeds: unpaired difference in each core quantity (ages under 24 h)
    over its error. If the hook changed any expected value, the z would not be N(0, 1)."""

    masks = json.loads(masks_path.read_text())
    out, zs = {}, []
    for (case, site), recs in PRODUCTION.items():
        runs = load(real, case)
        mask = masks[f"{case}|{site}"]
        for split in ("SYM", "AV"):
            for dt in (60, 30):
                mine = [quantities(r, site, mask) for (s, d, _), r in runs.items()
                        if (s, d) == (split, dt)]  # fmt: skip
                theirs = []
                for c, h, sd, d in recs:
                    p = COMBO / (f"realmet_L40_dt{d:03d}_n{d * 32 // 60:03d}_p20000x16_h{h}_cuda_s{sd}"
                                 f"_combo_{c}_on4_{split}.json")  # fmt: skip
                    if d == dt and p.exists():
                        theirs.append(quantities(an.Run(p), site, mask))
                if not mine or not theirs:
                    continue
                line = []
                for name in ("near (50 km) 0-3 h", "0-40 m 0-3 h", "0-40 m 3-12 h",
                             "0-40 m 12-24 h", "source receptor patch", "source 75km patch"):  # fmt: skip
                    a, b = (np.concatenate([x[name][0] for x in g]) for g in (mine, theirs))
                    d = a.mean() / b.mean() - 1.0
                    se = np.hypot(a.std(ddof=1) / np.sqrt(a.size) / a.mean(),
                                  b.std(ddof=1) / np.sqrt(b.size) / b.mean())  # fmt: skip
                    zs.append(d / se)
                    out[f"{case}|{site}|{split}|{dt}|{name}"] = (float(d), float(se))
                    line.append(f"{name} {100 * d:+.2f}±{100 * se:.2f} ({d / se:+.1f})")
                print(f"{case} {site} {split} {dt} s ({len(mine)} common, {len(theirs)} production "
                      f"seeds): " + "; ".join(line))  # fmt: skip
    z = np.asarray(zs)
    if z.size:
        print(f"{z.size} entries (correlated): mean z {z.mean():+.2f}, rms {np.sqrt(np.mean(z**2)):.2f}, "
              f"largest |z| {np.abs(z).max():.1f}")  # fmt: skip
    if js:
        js.write_text(json.dumps(out, indent=1) + "\n")
    return out


CORE = ("total 0-40 m", "near (50 km) 0-3 h", "0-40 m 0-3 h", "0-40 m 3-12 h", "0-40 m 12-24 h",
        "along-wind moment", "source receptor patch", "source receptor point",
        "source 75km patch")  # fmt: skip


def cmd_report(table: Path) -> None:
    """Markdown tables from ``outerstep --json``: E60 +/- SE (verdict letter) per quantity and
    receptor-case, for SYM and AV at 60 s against SYM at 15 s; 30/15 - 1; the counts of verdicts;
    and the entries beyond 3 SE and above 0.5% with their signs."""

    t = json.loads(table.read_text())
    keys = list(t)
    letter = {"adequate": "A", "not adequate": "**N**", "unresolved": "U"}
    names: list[str] = []
    for k in keys:
        names += [n for n in t[k]["SYM"] if n not in names and n not in ("seeds", "cells")
                  and not n.startswith("cells")]  # fmt: skip
    names = list(CORE) + [n for n in names if n not in CORE]
    for label in ("SYM", "AV60"):
        for field in ("E60", "ref") if label == "SYM" else ("E60",):
            print(f"\n{label} {field} (seeds: "
                  + ", ".join(f"{k} {len(t[k][label]['seeds'])}" for k in keys) + ")\n")  # fmt: skip
            print("| quantity | " + " | ".join(k.replace("|", " ") for k in keys) + " |")
            print("| --- |" + " ---: |" * len(keys))
            for n in names:
                row = []
                for k in keys:
                    e = t[k][label].get(n)
                    if not e or "skipped" in e:
                        row.append("—")
                        continue
                    m, s = e[field]
                    tail = f" {letter[e['verdict']]}" if field == "E60" else ""
                    row.append(f"{100 * m:+.2f} ± {100 * s:.2f}{tail}")
                print(f"| {n}{'' if n in CORE else ' (s)'} | " + " | ".join(row) + " |")
        cnt: dict = {}
        big: dict = {}
        for k in keys:
            for n in names:
                e = t[k][label].get(n)
                if not e or "skipped" in e:
                    continue
                g = "core" if n in CORE else "supplementary"
                cnt[(g, e["verdict"])] = cnt.get((g, e["verdict"]), 0) + 1
                m, s = e["E60"]
                if abs(m) > 3 * s and abs(m) > 0.005:
                    big.setdefault((n, "+" if m > 0 else "-"), []).append(f"{k} {100 * m:+.2f}")
                if e["verdict"] != "adequate" and n in CORE:
                    print(f"  {label} {k} {n}: {e['verdict']}, |E60| + 2 SE = "
                          f"{100 * (abs(m) + 2 * s):.2f}%")  # fmt: skip
        print(f"  {label} verdicts: {cnt}")
        print(f"  {label} beyond 3 SE and above 0.5%: {big or 'none'}")
        print(f"  {label} cells: " + "; ".join(
            f"{k} {100 * c['systematic']:.2f}% (upper {100 * c['upper']:.2f}%, noise "
            f"{100 * c['noise']:.2f}%) {c['verdict']}"
            for k in keys for c in [t[k][label]["cells"][f"{label[:3].rstrip('6')}60"]]))  # fmt: skip
