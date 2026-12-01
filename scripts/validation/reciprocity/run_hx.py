"""Run the horizontal-h-change reciprocity case (task HXREC) at one sub-step count.

    PYTHONPATH=src python scripts/validation/reciprocity/run_hx.py OUT_DIR \
        --n-substeps N --seed S [--n-back N_PER_MEMBER --members K] [--n-fwd N] \
        [--device cpu|cuda] [--shift M] [--fwd-shift M] [--boxes 500,1000,2000] \
        [--chunk N] [--start production|zero] [--no-backward] [--no-forward] [--tag TAG]
    PYTHONPATH=src python scripts/validation/reciprocity/run_hx.py --table [--ref N] \
        [--start production|zero] DIR [DIR ...]
    PYTHONPATH=src python scripts/validation/reciprocity/run_hx.py --summary [--ref N] DIR [DIR ...]

The backward run goes through the production run path (``lpdm.main._run``) and
writes ``OUT_DIR/bwd_<name>/footprints.zarr``; ``--shift`` plants the
shifted-column fault in it (CPU only). The steady prediction per patch is read
from that store (``tests/test_reciprocity_hx.py::predict_steady``). The forward
runs are ``forward_steady``, one per patch; ``--fwd-shift`` shifts the column
the forward turbulence reads. ``--start`` is how the backward releases start
(``test_reciprocity_hx.release_start``): ``production``, the real initializer
(decision 0037), or ``zero``, the historical control. Writes
``OUT_DIR/<name>.json``, ``<name>`` = ``n<N>_s<S>[_<TAG>]``, with the source SHA,
the physics revision and the conventions, the start among them
(``provenance.py``); ``--table`` and ``--summary`` select runs by their recorded
start, label the columns with it, and refuse records without one (made before
FREEZE2) or with a different physics revision.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_hx as hx  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402

# Table labels of the backward starts (``--start``, ``hx.release_start``).
START_LABELS = {
    "production": "production start (Eulerian Gaussian, decision 0037)",
    "zero": "zero start (u′ = v′ = w′ = 0, historical control)",
}


def _pool(values, ses, weights) -> tuple[float, float]:
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    return float(np.dot(w, values)), float(np.sqrt(np.sum((w * np.asarray(ses)) ** 2)))


def _backward_start(path: Path, r: dict) -> str:
    """The recorded backward start. Records made before it was recorded (#90's)
    are refused: there ``eulerian_release`` False meant a zero start before #91 and
    the production start after it, so the record cannot say which it was."""

    conv = r.get("provenance", {}).get("conventions", {})
    if "backward_start" not in conv:
        raise ValueError(
            f"{path}: no recorded start convention (made before FREEZE2); tabulate it "
            "with the run_hx.py of the revision that made it"
        )
    return conv["backward_start"]


def _load(dirs: list[Path], start: str = "production") -> list[dict]:
    """Every run under ``dirs`` whose backward releases had ``start``, checked to
    share one physics revision and set of conventions."""

    out = []
    for d in dirs:
        for p in sorted(d.glob("n*_s*.json")):
            r = json.loads(p.read_text())
            if _backward_start(p, r) == start:
                out.append((p, r))
    provenance.check_poolable(out)
    return [r for _, r in out]


def _case_of(runs: list[dict]) -> hx.HxCase:
    """The case the runs were made for (runs from before ``--case`` existed are ``far``)."""

    names = {r["args"].get("case", "far") for r in runs}
    if len(names) != 1:
        raise ValueError(f"runs from several cases mixed: {sorted(names)}")
    return hx.CASES[names.pop()]


def pooled(runs: list[dict], side: str, patch: str, box: str) -> dict | None:
    """Pool the backward (side 'backward') or forward (side 'forward', receptor box
    ``box`` m, a key of the run's forward record) estimates over ``runs``, weighted
    by particle count, as independent runs."""

    vals, ses, ws = [], [], []
    for r in runs:
        if side == "backward" and "backward" in r:
            e = r["backward"][patch]
            n = r["args"]["n_back"] * r["args"]["members"]
        elif side == "forward" and "forward" in r and box in r["forward"][patch]:
            e = r["forward"][patch][box]
            n = r["args"]["n_fwd"]
        else:
            continue
        vals.append(e["mean"])
        ses.append(e["se"])
        ws.append(n)
    if not vals:
        return None
    m, se = _pool(vals, ses, ws)
    return {"mean": m, "se": se, "n": int(sum(ws)), "runs": len(vals)}


def paired_change(runs: list[dict], patch: str, n: int, ref: int) -> dict:
    """The change of the backward prediction for ``patch`` at ``n`` sub-steps
    against ``ref``, from runs paired by (device, seed): the same seed on one
    device gives both counts the same releases and the same initial noise
    stream, so the two estimates are correlated and an unpaired standard error
    is wrong (as ``run_pulse.py``'s ``paired_change``, PR #92).

    Per device d with matched seeds i = 1..m_d: the ratio estimator
    R_d = Σ B_n,i / Σ B_ref,i, with s.e. sqrt(var_i(B_n,i − R_d B_ref,i) / m_d) / mean_i B_ref,i.
    Devices are combined weighted by their matched backward particles; the 95%
    interval is Student's t with Welch–Satterthwaite degrees of freedom. Left out,
    and counted in the text: runs without a partner at the other count, and the
    pairs of a device with only one pair (no variance across seeds)."""

    from scipy.stats import t as student_t

    def key(r: dict) -> tuple[str, int]:
        return r["args"]["device"], int(r["args"]["seed"])

    def b(r: dict) -> float:
        return float(r["backward"][patch]["mean"])

    with_b = [r for r in runs if "backward" in r]
    a = {key(r): r for r in with_b if int(r["args"]["n_substeps"]) == n}
    c = {key(r): r for r in with_b if int(r["args"]["n_substeps"]) == ref}
    matched = sorted(set(a) & set(c))
    unmatched = len(a) + len(c) - 2 * len(matched)
    lone_pairs = 0
    parts = []
    for dev in sorted({k[0] for k in matched}):
        ks = [k for k in matched if k[0] == dev]
        m = len(ks)
        if m < 2:
            lone_pairs += m
            continue
        bn = np.array([b(a[k]) for k in ks])
        br = np.array([b(c[k]) for k in ks])
        r_d = bn.sum() / br.sum()
        se = np.sqrt(np.var(bn - r_d * br, ddof=1) / m) / br.mean()
        weight = sum(
            int(x["args"]["n_back"]) * int(x["args"]["members"]) for k in ks for x in (a[k], c[k])
        )
        parts.append((dev, m, r_d, se, weight))
    if not parts:
        return {"text": f"{patch}, {n} vs {ref}: no device with two or more matched seeds"}
    w = np.array([p[4] for p in parts], dtype=float)
    w /= w.sum()
    ratio = float(np.dot(w, [p[2] for p in parts]))
    var_terms = np.array([(wi * p[3]) ** 2 for wi, p in zip(w, parts, strict=True)])
    se = float(np.sqrt(var_terms.sum()))
    dof = float(
        var_terms.sum() ** 2 / sum(v**2 / (p[1] - 1) for v, p in zip(var_terms, parts, strict=True))
    )
    q = float(student_t.ppf(0.975, dof))
    per_dev = ", ".join(f"{p[0]} {p[1]} pairs {p[2] - 1:+.3%} ± {p[3]:.3%}" for p in parts)
    lo, hi = ratio - 1 - q * se, ratio - 1 + q * se
    text = (
        f"{patch}, {n} vs {ref} (paired): {ratio - 1:+.3%} ± {se:.3%}, 95% interval "
        f"{lo:+.3%} to {hi:+.3%} (t, {dof:.1f} d.o.f.; {per_dev}; left out: {unmatched} "
        f"unmatched runs, {lone_pairs} pairs on a device with one pair)"
    )
    return {"change": ratio - 1, "se": se, "dof": dof, "lo": lo, "hi": hi,
            "unmatched": unmatched, "lone_pairs": lone_pairs, "text": text}  # fmt: skip


def _paired_lines(runs: list[dict], patches, ref: int, label: str) -> list[str]:
    counts = sorted({int(r["args"]["n_substeps"]) for r in runs if "backward" in r} - {ref})
    out = [f"Backward change against {ref} sub-steps, {label}, paired by (device, seed):", ""]
    for patch in patches:
        out += [f"- {paired_change(runs, patch, n, ref)['text']}" for n in counts]
    return out + [""]


def table(dirs: list[Path], ref: int = 64, start: str = "production") -> str:
    runs = _load(dirs, start)
    case = _case_of(runs)
    box = f"{case.box_m:g}"
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        a = r["args"]
        key = (int(a["n_substeps"]), float(a.get("shift", 0.0)), float(a.get("fwd_shift", 0.0)))
        groups.setdefault(key, []).append(r)
    lines = [
        f"Forward receptor box: {box} m (the case default). Unpaired columns treat runs"
        " as independent; the paired changes below are the ones to use.",
        "",
    ]
    for patch in case.patches:
        lines += [
            f"### {patch} patch",
            "",
            "| sub-steps | backward shift (m) | backward particles | forward particles "
            "| backward (ppb) | forward (ppb) | (B − F)/F | backward vs "
            f"{ref} | forward vs {ref} |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        # backward estimates per (n, shift) pooled over every forward-shift group; forward
        # estimates (production forward, fwd_shift 0) per n.
        bwd: dict[tuple, dict] = {}
        fwd: dict[int, dict] = {}
        for (n, s, fs), rs in groups.items():
            pb = pooled(rs, "backward", patch, box)
            if pb is not None:
                prev = bwd.get((n, s))
                bwd[(n, s)] = pb if prev is None else _merge(prev, pb)
            if fs == 0.0:
                pf = pooled(rs, "forward", patch, box)
                if pf is not None:
                    prev = fwd.get(n)
                    fwd[n] = pf if prev is None else _merge(prev, pf)
        for (n, s), b in sorted(bwd.items()):
            f = fwd.get(n)
            cols = [str(n), f"{s:g}", f"{b['n']:,}", f"{f['n']:,}" if f else "—",
                    f"{b['mean'] * 1e9:.4f} ± {b['se'] * 1e9:.4f}",
                    f"{f['mean'] * 1e9:.4f} ± {f['se'] * 1e9:.4f}" if f else "—"]  # fmt: skip
            if f:
                d = b["mean"] / f["mean"] - 1
                dse = (1 + d) * np.hypot(b["se"] / b["mean"], f["se"] / f["mean"])
                cols.append(f"{d:+.2%} ± {dse:.2%}")
            else:
                cols.append("—")
            for side, ref_e, e in (("b", bwd.get((ref, 0.0)), b), ("f", fwd.get(ref), f)):
                if ref_e is None or e is None or n == ref or (side == "b" and s != 0.0):
                    cols.append("—")
                    continue
                c = e["mean"] / ref_e["mean"] - 1
                cse = (1 + c) * np.hypot(e["se"] / e["mean"], ref_e["se"] / ref_e["mean"])
                cols.append(f"{c:+.2%} ± {cse:.2%}")
            lines.append("| " + " | ".join(cols) + " |")
        lines.append("")
    # forward variants (column shift, box width) against the production forward
    lines += [
        "### forward variants",
        "",
        "| patch | sub-steps | forward column shift (m) | box (m) | forward particles "
        f"| forward (ppb) | vs production forward, {box} m box |",
        "|---|---|---|---|---|---|---|",
    ]
    for patch in case.patches:
        for (n, _s, fs), rs in sorted(groups.items()):
            boxes = sorted(
                {b for r in rs if "forward" in r for b in r["forward"][patch]}, key=float
            )
            for bx in boxes:
                if fs == 0.0 and bx == box:
                    continue
                f = pooled(rs, "forward", patch, bx)
                ref_f = None
                for (n2, _s2, fs2), rs2 in groups.items():
                    if n2 == n and fs2 == 0.0:
                        p = pooled(rs2, "forward", patch, box)
                        ref_f = p if ref_f is None else _merge(ref_f, p) if p else ref_f
                if f is None:
                    continue
                c = "—"
                if ref_f is not None:
                    d = f["mean"] / ref_f["mean"] - 1
                    dse = (1 + d) * np.hypot(f["se"] / f["mean"], ref_f["se"] / ref_f["mean"])
                    c = f"{d:+.2%} ± {dse:.2%}"
                lines.append(f"| {patch} | {n} | {fs:g} | {bx} | {f['n']:,} | "
                             f"{f['mean'] * 1e9:.4f} ± {f['se'] * 1e9:.4f} | {c} |")  # fmt: skip
    lines.append("")
    prod = [r for r in runs if not r["args"].get("shift") and not r["args"].get("fwd_shift")]
    lines += _paired_lines(prod, case.patches, ref, START_LABELS[start])
    return "\n".join(lines)


def summary(dirs: list[Path], ref: int = 64, box: str | None = None) -> str:
    """Per patch and sub-step count: the backward prediction with the zero-start
    control (u' = v' = w' = 0) and with the production start (decision 0037), the
    forward (column at each particle, ``box`` m receptor box, the case default if
    None), their relative differences, and each against ``ref`` sub-steps. The
    start of each run is the one its record states (``--start``); both groups
    must share one physics revision."""

    zero, prod = _load(dirs, "zero"), _load(dirs, "production")
    revisions = {json.dumps(r["provenance"]["physics_revision"]) for r in zero + prod}
    if len(revisions) > 1:
        raise ValueError(f"runs from several physics revisions: {sorted(revisions)}")
    zero = [r for r in zero if not r["args"].get("shift") and not r["args"].get("fwd_shift")]
    prod = [r for r in prod if not r["args"].get("shift") and not r["args"].get("fwd_shift")]
    case = _case_of(prod + zero)
    box = box or f"{case.box_m:g}"
    counts = sorted({int(r["args"]["n_substeps"]) for r in prod + zero})

    def by_n(runs, side, patch, n):
        return pooled([r for r in runs if int(r["args"]["n_substeps"]) == n], side, patch, box)

    def rel(a, b):
        if a is None or b is None:
            return "—"
        d = a["mean"] / b["mean"] - 1
        return f"{d:+.2%} ± {(1 + d) * np.hypot(a['se'] / a['mean'], b['se'] / b['mean']):.2%}"

    def ppb(e):
        if e is None:
            return "—"
        return f"{e['mean'] * 1e9:.3f} ± {e['se'] * 1e9:.3f} ({e['n'] / 1e6:.1f} M)"

    lines = [
        f"Forward receptor box: {box} m. The 'vs {ref}' columns treat runs as independent;"
        " use the paired changes below. B_z: backward, "
        f"{START_LABELS['zero']}; B_p: backward, {START_LABELS['production']}.",
        "",
    ]
    for patch in case.patches:
        lines += [
            f"### {patch} patch",
            "",
            "| sub-steps | backward, zero start (ppb) | backward, production start (ppb) "
            "| forward (ppb) | (B_z − F)/F | (B_p − F)/F | B_z vs "
            f"{ref} | B_p vs {ref} | F vs {ref} |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        r0 = {
            "bz": by_n(zero, "backward", patch, ref),
            "bp": by_n(prod, "backward", patch, ref),
            "f": by_n(zero + prod, "forward", patch, ref),
        }
        for n in counts:
            bz = by_n(zero, "backward", patch, n)
            bp = by_n(prod, "backward", patch, n)
            f = by_n(zero + prod, "forward", patch, n)
            cols = [str(n), ppb(bz), ppb(bp), ppb(f), rel(bz, f), rel(bp, f)]
            for e, k in ((bz, "bz"), (bp, "bp"), (f, "f")):
                cols.append("—" if n == ref else rel(e, r0[k]))
            lines.append("| " + " | ".join(cols) + " |")
        lines.append("")
    lines += _paired_lines(zero, case.patches, ref, START_LABELS["zero"])
    lines += _paired_lines(prod, case.patches, ref, START_LABELS["production"])
    return "\n".join(lines)


def _merge(a: dict, b: dict) -> dict:
    m, se = _pool([a["mean"], b["mean"]], [a["se"], b["se"]], [a["n"], b["n"]])
    return {"mean": m, "se": se, "n": a["n"] + b["n"], "runs": a["runs"] + b["runs"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dt", type=int, default=0, help="outer step (s), default the case's")
    ap.add_argument("--ref", type=int, default=64)
    ap.add_argument("--n-substeps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-back", type=int, default=25_000)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--n-fwd", type=int, default=200_000)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--case", choices=sorted(hx.CASES), default="near")
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--fwd-shift", type=float, default=0.0)
    ap.add_argument(
        "--boxes", default=None, help="comma-separated box widths (m); default the case's"
    )
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--no-forward", action="store_true")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument(
        "--start",
        choices=hx.BACKWARD_STARTS,
        default="production",
        help="backward release start: production (decision 0037) or zero (historical control)",
    )
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    if args.summary:
        print(summary(args.dirs, args.ref))
        return 0
    if args.table:
        print(table(args.dirs, args.ref, args.start))
        return 0
    logging.basicConfig(level=logging.WARNING)
    out = args.dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    name = f"n{args.n_substeps}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    import lpdm

    conventions = {
        "backward_release": "nearest node of the global step grid (decision 0036)",
        "backward_start": args.start,
        "forward_start": "Eulerian Gaussian (forward_steady)",
    }
    rec: dict = {"args": vars(args) | {"dirs": [str(d) for d in args.dirs]},
                 "lpdm": lpdm.__file__,
                 "provenance": provenance.provenance(lpdm.__file__, conventions)}  # fmt: skip
    case = hx.CASES[args.case]
    if args.dt:
        case = hx.replace(case, dt_s=args.dt)
    if not args.no_backward:
        t0 = time.time()
        store = hx.backward_run(
            case, out / f"bwd_{name}", n_particles=args.n_back, n_members=args.members,
            seed=1000 * args.seed + 1, n_substeps=args.n_substeps, column_shift_m=args.shift,
            start=args.start, device=args.device,
        )  # fmt: skip
        rec["backward"] = {}
        for pname, patch in case.patches.items():
            p = hx.predict_steady(store, case, patch)
            rec["backward"][pname] = {"mean": p.mean, "se": p.se, "tail": p.tail,
                                      "members": p.members.tolist(), "by_age": p.by_age.tolist()}  # fmt: skip
        rec["backward_s"] = time.time() - t0
        if not args.keep_store:
            shutil.rmtree(out / f"bwd_{name}", ignore_errors=True)
        print(name, "backward", json.dumps({k: v["mean"] for k, v in rec["backward"].items()}),
              f"{rec['backward_s']:.0f}s", flush=True)  # fmt: skip
    if not args.no_forward:
        boxes = tuple(float(b) for b in (args.boxes or f"{case.box_m:g}").split(","))
        rec["forward"] = {}
        t0 = time.time()
        for i, (pname, patch) in enumerate(case.patches.items()):
            res = hx.forward_steady(
                case, patch, n_particles=args.n_fwd, n_substeps=args.n_substeps,
                seed=1000 * args.seed + 2 + i, device=args.device,
                column_shift_m=args.fwd_shift, boxes_m=boxes, chunk=args.chunk,
            )  # fmt: skip
            rec["forward"][pname] = {f"{b:g}": {"mean": r.mean, "se": r.se,
                                                "n_reaching": r.n_reaching, "n_steps": r.n_steps}
                                     for b, r in res.items()}  # fmt: skip
        rec["forward_s"] = time.time() - t0
        print(name, "forward", json.dumps({k: v[f"{boxes[0]:g}"]["mean"]
                                           for k, v in rec["forward"].items()}),
              f"{rec['forward_s']:.0f}s", flush=True)  # fmt: skip
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    if "backward" in rec and "forward" in rec:
        for pname in case.patches:
            b, f = rec["backward"][pname], rec["forward"][pname][f"{boxes[0]:g}"]
            if not (f["mean"] > 0 and b["mean"] > 0):  # no arrivals: no ratio to print
                print(f"{name} {pname}: B {b['mean'] * 1e9:.4f} F {f['mean'] * 1e9:.4f} ppb "
                      f"(no ratio) reach {f['n_reaching']}", flush=True)  # fmt: skip
                continue
            d = b["mean"] / f["mean"] - 1
            dse = (1 + d) * np.hypot(b["se"] / b["mean"], f["se"] / f["mean"])
            print(f"{name} {pname}: B {b['mean'] * 1e9:.4f} F {f['mean'] * 1e9:.4f} ppb "
                  f"(B-F)/F {d:+.2%} ± {dse:.2%} reach {f['n_reaching']} tail {b['tail']:.4f}",
                  flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
