"""Run the horizontal-h-change reciprocity case (task HXREC) at one sub-step count.

    PYTHONPATH=src python scripts/validation/reciprocity/run_hx.py OUT_DIR \
        --n-substeps N --seed S [--n-back N_PER_MEMBER --members K] [--n-fwd N] \
        [--device cpu|cuda] [--shift M] [--fwd-shift M] [--boxes 500,1000,2000] \
        [--chunk N] [--no-backward] [--no-forward] [--tag TAG]
    PYTHONPATH=src python scripts/validation/reciprocity/run_hx.py --table [--ref N] DIR [DIR ...]
    PYTHONPATH=src python scripts/validation/reciprocity/run_hx.py --summary [--ref N] DIR [DIR ...]

The backward run goes through the production run path (``lpdm.main._run``) and
writes ``OUT_DIR/bwd_<name>/footprints.zarr``; ``--shift`` plants the
shifted-column fault in it (CPU only). The steady prediction per patch is read
from that store (``tests/test_reciprocity_hx.py::predict_steady``). The forward
runs are ``forward_steady``, one per patch; ``--fwd-shift`` shifts the column
the forward turbulence reads. Writes ``OUT_DIR/<name>.json``,
``<name>`` = ``n<N>_s<S>[_<TAG>]``.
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


def _pool(values, ses, weights) -> tuple[float, float]:
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    return float(np.dot(w, values)), float(np.sqrt(np.sum((w * np.asarray(ses)) ** 2)))


def _load(dirs: list[Path], eulerian: bool = False) -> list[dict]:
    """Every run under ``dirs``; with ``eulerian``, only those whose backward
    releases started from the Eulerian Gaussian (else only production starts)."""

    out = []
    for d in dirs:
        for p in sorted(d.glob("n*_s*.json")):
            r = json.loads(p.read_text())
            if bool(r["args"].get("eulerian_release", False)) == eulerian:
                out.append(r)
    return out


def pooled(runs: list[dict], side: str, patch: str, box: str = "1000") -> dict | None:
    """Pool the backward (side 'backward', keyed by the run's backward shift) or
    forward (side 'forward', keyed by the forward shift and box) estimates."""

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


def table(dirs: list[Path], ref: int = 64, eulerian: bool = False) -> str:
    runs = _load(dirs, eulerian)
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        a = r["args"]
        key = (int(a["n_substeps"]), float(a.get("shift", 0.0)), float(a.get("fwd_shift", 0.0)))
        groups.setdefault(key, []).append(r)
    lines = []
    for patch in hx.HX.patches:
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
            pb = pooled(rs, "backward", patch)
            if pb is not None:
                prev = bwd.get((n, s))
                bwd[(n, s)] = pb if prev is None else _merge(prev, pb)
            if fs == 0.0:
                pf = pooled(rs, "forward", patch)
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
        "| forward (ppb) | vs production forward, 1 km box |",
        "|---|---|---|---|---|---|---|",
    ]
    for patch in hx.HX.patches:
        for (n, _s, fs), rs in sorted(groups.items()):
            boxes = sorted(
                {b for r in rs if "forward" in r for b in r["forward"][patch]}, key=float
            )
            for box in boxes:
                if fs == 0.0 and box == "1000":
                    continue
                f = pooled(rs, "forward", patch, box)
                ref_f = None
                for (n2, _s2, fs2), rs2 in groups.items():
                    if n2 == n and fs2 == 0.0:
                        p = pooled(rs2, "forward", patch)
                        ref_f = p if ref_f is None else _merge(ref_f, p) if p else ref_f
                if f is None:
                    continue
                c = "—"
                if ref_f is not None:
                    d = f["mean"] / ref_f["mean"] - 1
                    dse = (1 + d) * np.hypot(f["se"] / f["mean"], ref_f["se"] / ref_f["mean"])
                    c = f"{d:+.2%} ± {dse:.2%}"
                lines.append(f"| {patch} | {n} | {fs:g} | {box} | {f['n']:,} | "
                             f"{f['mean'] * 1e9:.4f} ± {f['se'] * 1e9:.4f} | {c} |")  # fmt: skip
    return "\n".join(lines)


def summary(dirs: list[Path], ref: int = 64, box: str | None = None) -> str:
    """Per patch and sub-step count: the backward prediction with production
    releases (u' = v' = w' = 0) and with Eulerian releases, the production forward
    (column at each particle, ``box`` m receptor box, the case default if None),
    their relative differences, and each against ``ref`` sub-steps."""

    prod, eul = _load(dirs, False), _load(dirs, True)
    prod = [r for r in prod if not r["args"].get("shift") and not r["args"].get("fwd_shift")]
    case = hx.CASES[(prod or eul)[0]["args"].get("case", "far")]
    box = box or f"{case.box_m:g}"
    counts = sorted({int(r["args"]["n_substeps"]) for r in prod + eul})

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

    lines = []
    for patch in case.patches:
        lines += [
            f"### {patch} patch",
            "",
            "| sub-steps | backward, w′=0 release (ppb) | backward, Eulerian release (ppb) "
            "| forward (ppb) | (B₀ − F)/F | (B_E − F)/F | B₀ vs "
            f"{ref} | B_E vs {ref} | F vs {ref} |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        r0 = {
            "b0": by_n(prod, "backward", patch, ref),
            "be": by_n(eul, "backward", patch, ref),
            "f": by_n(prod, "forward", patch, ref),
        }
        for n in counts:
            b0 = by_n(prod, "backward", patch, n)
            be = by_n(eul, "backward", patch, n)
            f = by_n(prod, "forward", patch, n)
            cols = [str(n), ppb(b0), ppb(be), ppb(f), rel(b0, f), rel(be, f)]
            for e, k in ((b0, "b0"), (be, "be"), (f, "f")):
                cols.append("—" if n == ref else rel(e, r0[k]))
            lines.append("| " + " | ".join(cols) + " |")
        lines.append("")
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
    ap.add_argument("--eulerian-release", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    if args.summary:
        print(summary(args.dirs, args.ref))
        return 0
    if args.table:
        print(table(args.dirs, args.ref, args.eulerian_release))
        return 0
    logging.basicConfig(level=logging.WARNING)
    out = args.dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    name = f"n{args.n_substeps}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    import lpdm

    rec: dict = {"args": vars(args) | {"dirs": [str(d) for d in args.dirs]},
                 "lpdm": lpdm.__file__}  # fmt: skip
    case = hx.CASES[args.case]
    if args.dt:
        case = hx.replace(case, dt_s=args.dt)
    if not args.no_backward:
        t0 = time.time()
        store = hx.backward_run(
            case, out / f"bwd_{name}", n_particles=args.n_back, n_members=args.members,
            seed=1000 * args.seed + 1, n_substeps=args.n_substeps, column_shift_m=args.shift,
            eulerian=args.eulerian_release, device=args.device,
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
            d = b["mean"] / f["mean"] - 1
            dse = (1 + d) * np.hypot(b["se"] / b["mean"], f["se"] / f["mean"])
            print(f"{name} {pname}: B {b['mean'] * 1e9:.4f} F {f['mean'] * 1e9:.4f} ppb "
                  f"(B-F)/F {d:+.2%} ± {dse:.2%} reach {f['n_reaching']} tail {b['tail']:.4f}",
                  flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
