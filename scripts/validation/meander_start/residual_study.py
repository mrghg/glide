"""Where the no-meander forward/backward residual of the meander harness comes from
(task MEANDERFIX, sub-task "residual").

    PYTHONPATH=src:tests python scripts/validation/meander_start/residual_study.py fwd \
        OUT --case near --n-fwd N --seed S [--n-substeps 32] [--shifts 0 -300] \
        [--bands upwind downwind] [--device cpu|cuda] [--save-dir DIR]
    PYTHONPATH=src:tests python scripts/validation/meander_start/residual_study.py bwd \
        OUT --case near --n-back N --members K --seed S [--n-substeps 32] [--device ...]
    python scripts/validation/meander_start/residual_study.py table \
        --bwd B.json [B2.json ...] --fwd F.json [F2.json ...] [--shift -300] [--label TEXT]

``fwd`` runs ``forward_rows`` (σ_m = 0) once per forward column shift with the same
seed, so the shifts are paired particle by particle, and writes per-row means and
the paired relative change against the first shift (standard error from the
per-particle paired differences). ``bwd`` runs the backward prediction (σ_m = 0,
production start) and writes the per-member predictions of every source. Cases are
those of ``test_reciprocity_meander`` plus horizontally uniform variants of
``near`` and ``low`` (h = 1,000 m everywhere): ``near_uniform``, ``low_uniform``.

``table`` prints (B − F)/F per source from ``fwd``/``bwd`` records and/or
``run_synthetic.py`` records: backward members pooled over the ``--bwd`` files (a
``run_synthetic`` record contributes its zero-start members); forward means pooled
over the ``--fwd`` files weighted by particle count (a ``fwd`` record contributes
the column shift ``--shift``; a ``run_synthetic`` record its only forward). The
standard error treats B (over members) and F (over particles) as independent.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import test_reciprocity_meander as mnd

CASES = dict(mnd.CASES)
CASES["near_uniform"] = replace(mnd.MND_NEAR, h_mid=1000.0, h_amp=0.0)
CASES["low_uniform"] = replace(mnd.MND_LOW, h_mid=1000.0, h_amp=0.0)
# The elevated inlet at other heights in the uniform 1,000 m layer (does the common
# offset of ``near_uniform`` depend on the inlet's distance from h?).
CASES["mid_uniform"] = replace(CASES["near_uniform"], receptor_z=(300.0, 400.0))
CASES["top_uniform"] = replace(CASES["near_uniform"], receptor_z=(900.0, 1000.0))


def _check_lpdm() -> str:
    import lpdm

    here = Path(__file__).resolve().parents[3]
    assert Path(lpdm.__file__).resolve().is_relative_to(here), (lpdm.__file__, here)
    return lpdm.__file__


def paired_rel(a_new: np.ndarray, a_ref: np.ndarray) -> tuple[float, float]:
    r = a_new.sum() / a_ref.sum()
    se = np.sqrt(np.var(a_new - r * a_ref, ddof=1) / a_ref.size) / a_ref.mean()
    return float(r - 1.0), float(se)


def _case(args):
    case = CASES[args.case]
    if args.dt:
        case = replace(case, dt_s=args.dt)
    return replace(case, box_m=args.box_m) if args.box_m else case


def run_fwd(args) -> dict:
    import torch

    torch.set_num_threads(args.threads)
    case = _case(args)
    rec = {"kind": "fwd", "args": vars(args) | {"out": str(args.out)}, "lpdm": _check_lpdm(),
           "case": asdict(case), "bands": {}}  # fmt: skip
    for i, band in enumerate(args.bands):
        res = {}
        for shift in args.shifts:
            t0 = time.time()
            res[shift] = mnd.forward_rows(
                case, band, sigma_m=0.0, n_particles=args.n_fwd, n_substeps=args.n_substeps,
                seed=1000 * args.seed + 2 + i, device=args.device, chunk=args.chunk,
                column_shift_m=shift,
            )  # fmt: skip
            print(args.case, band, "shift", shift, f"{time.time() - t0:.0f}s",
                  {r: f"{v.mean * 1e9:.4f}" for r, v in res[shift].items()}, flush=True)  # fmt: skip
        out = {}
        ref = args.shifts[0]
        for shift, rows in res.items():
            out[str(shift)] = {
                r: {"mean": v.mean, "se": v.se, "n": int(v.a.size), "n_reaching": v.n_reaching,
                    "n_steps": v.n_steps,
                    "paired_vs_first": paired_rel(v.a, res[ref][r].a) if shift != ref else None}
                for r, v in rows.items()
            }  # fmt: skip
            if args.save_dir:
                np.savez_compressed(
                    Path(args.save_dir) / f"mfr_{args.case}_{band}_sh{shift:g}_s{args.seed}"
                    f"_n{args.n_substeps}.npz", **{r: v.a for r, v in rows.items()})  # fmt: skip
        rec["bands"][band] = out
    return rec


def run_bwd(args) -> dict:
    import torch

    torch.set_num_threads(args.threads)
    case = _case(args)
    rec = {"kind": "bwd", "args": vars(args) | {"out": str(args.out)}, "lpdm": _check_lpdm(),
           "case": asdict(case)}  # fmt: skip
    scratch = Path(args.save_dir or args.out.parent)
    store_dir = scratch / f"mfr_bwd_{args.case}_s{args.seed}_n{args.n_substeps}_{time.time_ns()}"
    t0 = time.time()
    store = mnd.backward_run(case, store_dir, sigma_m=0.0, start="zero", n_particles=args.n_back,
                             n_members=args.members, seed=1000 * args.seed + 1,
                             n_substeps=args.n_substeps, device=args.device,
                             release_width_m=args.release_width)  # fmt: skip
    rec["sources"] = {}
    for band, row in mnd.SOURCES:
        p = mnd.predict_source(store, case, band, row)
        rec["sources"][f"{band}/{row}"] = {"members": p.members.tolist(), "tail": p.tail}
    if args.keep_store:
        rec["store"] = str(store)
    else:
        shutil.rmtree(store_dir, ignore_errors=True)
    rec["seconds"] = time.time() - t0
    print(args.case, "backward", f"{rec['seconds']:.0f}s",
          {k: f"{np.mean(v['members']) * 1e9:.4f}" for k, v in rec["sources"].items()}, flush=True)  # fmt: skip
    return rec


SOURCES = [f"{b}/{r}" for b in ("upwind", "downwind") for r in ("wide", "axis", "flank")]


def bwd_members(paths: list[Path]) -> dict[str, np.ndarray]:
    out: dict[str, list] = {k: [] for k in SOURCES}
    for p in paths:
        r = json.loads(p.read_text())
        src = r["sources"] if r.get("kind") == "bwd" else r["backward"]["zero"]["sources"]
        for k in SOURCES:
            out[k] += src[k]["members"]
    return {k: np.asarray(v) for k, v in out.items()}


def fwd_rows(paths: list[Path], shift: float) -> dict[str, tuple[float, float, int]]:
    acc: dict[str, list] = {k: [] for k in SOURCES}
    for p in paths:
        r = json.loads(p.read_text())
        if r.get("kind") == "fwd":
            for band, by_shift in r["bands"].items():
                for row, v in by_shift[str(float(shift))].items():
                    acc[f"{band}/{row}"].append((v["mean"], v["se"], v["n"]))
        else:
            for k in SOURCES:
                v = r["forward"][k]
                acc[k].append((v["mean"], v["se"], v["n"]))
    out = {}
    for k, vals in acc.items():
        if not vals:
            continue
        n = np.array([v[2] for v in vals], float)
        w = n / n.sum()
        out[k] = (
            float(np.dot(w, [v[0] for v in vals])),
            float(np.sqrt(np.sum((w * np.array([v[1] for v in vals])) ** 2))),
            int(n.sum()),
        )
    return out


def rel(b: np.ndarray, f: tuple[float, float, int]) -> tuple[float, float]:
    bm, bse = b.mean(), b.std(ddof=1) / np.sqrt(b.size)
    fm, fse = f[0], f[1]
    d = bm / fm - 1
    return float(d), float((1 + d) * np.hypot(bse / bm, fse / fm))


def table(a: argparse.Namespace) -> int:
    b = bwd_members(a.bwd)
    f = fwd_rows(a.fwd, a.shift)
    k0 = next(k for k in SOURCES if k in f)
    print(f"{a.label} (shift {a.shift:g} m; {b[k0].size} members; "
          f"forward {f[k0][2]:,} per band)")  # fmt: skip
    print("| source | B (ppb) | F (ppb) | (B − F)/F |")
    print("|---|---|---|---|")
    for k in SOURCES:
        if k not in f or f[k][0] <= 0 or b[k].mean() <= 0:
            continue
        d, se = rel(b[k], f[k])
        bse = b[k].std(ddof=1) / np.sqrt(b[k].size)
        print(f"| {k} | {b[k].mean() * 1e9:.4f} ± {bse * 1e9:.4f} "
              f"| {f[k][0] * 1e9:.4f} ± {f[k][1] * 1e9:.4f} | {d:+.2%} ± {se:.2%} |")  # fmt: skip
    return 0


def main(argv=None) -> int:
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if argv and argv[0] == "table":
        tp = argparse.ArgumentParser(prog="residual_study.py table")
        tp.add_argument("--bwd", type=Path, nargs="+", required=True)
        tp.add_argument("--fwd", type=Path, nargs="+", required=True)
        tp.add_argument("--shift", type=float, default=0.0)
        tp.add_argument("--label", default="")
        return table(tp.parse_args(argv[1:]))
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["fwd", "bwd"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--case", choices=sorted(CASES), default="near")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-substeps", type=int, default=32)
    ap.add_argument("--n-fwd", type=int, default=200_000)
    ap.add_argument("--n-back", type=int, default=25_000)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0])
    ap.add_argument("--bands", nargs="+", default=list(mnd.BANDS))
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--box-m", type=float, default=None, help="forward box along x (m)")
    ap.add_argument("--dt", type=int, default=None, help="outer step (s); default the case's")
    ap.add_argument(
        "--release-width", type=float, default=0.0, help="backward release spread along x (m)"
    )
    args = ap.parse_args(argv)
    if args.kind == "fwd":
        rec = run_fwd(args)
    else:
        rec = run_bwd(args)
        # The release start in the store's run: σ_m = 0, so "zero" is the production run.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
