"""Synthetic forward/backward check of the meander start (task MEANDER).

    PYTHONPATH=src python scripts/validation/meander_start/run_synthetic.py OUT_DIR \
        --case near|low|stable_low --sigma SIGMA_M --seed S \
        [--n-back N_PER_MEMBER --members K] [--n-fwd N] [--n-substeps 32] \
        [--device cpu|cuda] [--chunk N] [--no-backward] [--no-forward]
    PYTHONPATH=src python scripts/validation/meander_start/run_synthetic.py --table DIR [DIR ...]
    PYTHONPATH=src python scripts/validation/meander_start/run_synthetic.py OUT_DIR \
        --analytic stable_low|unstable_uniform --sigma SIGMA_M --n-back N [--seed S]

One run (``tests/test_reciprocity_meander.py``): the backward prediction through
the production run path twice from the same seed, with the meander velocities
started at zero (the default) and from N(0, σ_m²) (the option
``turbulence.meander.stationary_start``), and the steady forward tracer whose
meander starts from N(0, σ_m²), for each band of longitude. σ_m is prescribed,
uniform, in both directions. Writes ``OUT_DIR/<case>_sm<σ>_n<N>_s<S>.json`` with
the per-member predictions of both starts for every source, the forward
estimates, the source SHA and the physics revision.

``--table`` pools the runs of each (case, σ_m, sub-step count) and prints, per
source: the forward F and both backward predictions (ppb), (B − F)/F for each
start, and the paired change (B_stationary − B_zero)/B_zero. The two backward
runs of a seed share their releases, release velocities and step noise, so their
difference is taken member by member (a member is one release sample of
``--n-back`` particles; members are independent): with d_i = B_s,i − R·B_z,i and
R = ΣB_s/ΣB_z, the standard error of R is sqrt(var(d)/n)/mean(B_z). The
standard errors of (B − F)/F treat B (over members) and F (over particles) as
independent.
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
sys.path.insert(0, str(REPO / "scripts" / "validation" / "reciprocity"))

import provenance  # noqa: E402
import test_meander_start as mst  # noqa: E402
import test_reciprocity_meander as mnd  # noqa: E402

CONVENTIONS = {
    "backward_release": "nearest node of the global step grid (decision 0036)",
    "backward_start": "production (Eulerian Gaussian u', v', w', decision 0037)",
    "backward_meander_start": "zero and stationary, same seed (test_reciprocity_meander)",
    "forward_start": "Eulerian Gaussian; meander from N(0, sigma_m^2) (forward_rows)",
    "sigma_m": "prescribed, uniform, both directions",
    # Task MEANDERFIX: the two directions read the column at the same place and see
    # the same receptor (records before it hold neither key and do not pool with these).
    "forward_column_read": "moved back by U*dt, where the backward step reads it",
    "receptor": "segment 2*U*dt along x: forward box, backward releases spread over it",
}


def _key(band: str, row: str) -> str:
    return f"{band}/{row}"


def run(args: argparse.Namespace) -> int:
    import lpdm

    assert Path(lpdm.__file__).resolve().is_relative_to(REPO), (lpdm.__file__, REPO)
    logging.basicConfig(level=logging.WARNING)
    out = args.dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    case = mnd.CASES[args.case]
    name = f"{args.case}_sm{args.sigma:g}_n{args.n_substeps}_s{args.seed}"
    rec: dict = {
        "args": vars(args) | {"dirs": [str(d) for d in args.dirs]},
        "lpdm": lpdm.__file__,
        "provenance": provenance.provenance(lpdm.__file__, CONVENTIONS),
    }
    if not args.no_backward:
        rec["backward"] = {}
        for start in mnd.MEANDER_STARTS:
            t0 = time.time()
            seen: dict = {}
            store = mnd.backward_run(
                case, out / f"bwd_{name}_{start}", sigma_m=args.sigma, start=start, seen=seen,
                n_particles=args.n_back, n_members=args.members, seed=1000 * args.seed + 1,
                n_substeps=args.n_substeps, device=args.device,
            )  # fmt: skip
            by_source = {}
            for band, row in mnd.SOURCES:
                p = mnd.predict_source(store, case, band, row)
                by_source[_key(band, row)] = {"members": p.members.tolist(), "tail": p.tail}
            rec["backward"][start] = {
                "sources": by_source,
                "seconds": time.time() - t0,
                "first_step_checked": seen["checked"],
                "timescale_s": seen["timescale_s"],
            }
            shutil.rmtree(out / f"bwd_{name}_{start}", ignore_errors=True)
            print(name, "backward", start, f"{time.time() - t0:.0f}s",
                  {k: f"{np.mean(v['members']) * 1e9:.4f}" for k, v in by_source.items()},
                  flush=True)  # fmt: skip
    if not args.no_forward:
        rec["forward"] = {}
        t0 = time.time()
        for i, band in enumerate(mnd.BANDS):
            res = mnd.forward_rows(
                case, band, sigma_m=args.sigma, n_particles=args.n_fwd,
                n_substeps=args.n_substeps, seed=1000 * args.seed + 2 + i, device=args.device,
                chunk=args.chunk,
            )  # fmt: skip
            for row, r in res.items():
                rec["forward"][_key(band, row)] = {
                    "mean": r.mean, "se": r.se, "n": int(r.a.size),
                    "n_reaching": r.n_reaching, "n_steps": r.n_steps,
                }  # fmt: skip
        rec["forward_seconds"] = time.time() - t0
        print(name, "forward", f"{rec['forward_seconds']:.0f}s",
              {k: f"{v['mean'] * 1e9:.4f}" for k, v in rec["forward"].items()}, flush=True)  # fmt: skip
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0


def paired_ratio(b_new: np.ndarray, b_ref: np.ndarray) -> tuple[float, float]:
    """R − 1 and its standard error for R = Σb_new/Σb_ref over paired members."""

    r = b_new.sum() / b_ref.sum()
    se = np.sqrt(np.var(b_new - r * b_ref, ddof=1) / b_ref.size) / b_ref.mean()
    return float(r - 1.0), float(se)


def pooled_rows(dirs: list[Path]) -> list[dict]:
    """One dict per (case, σ_m, sub-steps, source), pooled over the runs found."""

    found = [(p, json.loads(p.read_text())) for d in dirs for p in sorted(d.glob("*_sm*_s*.json"))]
    provenance.check_poolable(found)
    groups: dict[tuple, list[dict]] = {}
    for _, r in found:
        a = r["args"]
        groups.setdefault((a["case"], float(a["sigma"]), int(a["n_substeps"])), []).append(r)
    rows = []
    for (case, sigma, nsub), runs in sorted(groups.items()):
        for band, row in mnd.SOURCES:
            k = _key(band, row)
            bz, bs, tails = [], [], []
            for r in runs:
                if "backward" not in r:
                    continue
                z, s = (r["backward"][st]["sources"][k] for st in mnd.MEANDER_STARTS)
                bz += z["members"]
                bs += s["members"]
                tails += [z["tail"], s["tail"]]
            bz_a, bs_a = np.asarray(bz), np.asarray(bs)
            fw = [r["forward"][k] for r in runs if "forward" in r]
            n_f = np.array([f["n"] for f in fw], dtype=float)
            w = n_f / n_f.sum() if fw else n_f
            f_mean = float(np.dot(w, [f["mean"] for f in fw])) if fw else float("nan")
            f_se = float(np.sqrt(np.sum((w * np.array([f["se"] for f in fw])) ** 2))) if fw else 0.0
            n_back = sum(
                r["args"]["n_back"] * r["args"]["members"] for r in runs if "backward" in r
            )
            rows.append({
                "case": case, "sigma": sigma, "n_substeps": nsub, "source": k,
                "runs": len(runs), "pairs": int(bz_a.size), "n_back": int(n_back),
                "n_fwd": int(n_f.sum()), "n_reaching": int(sum(f["n_reaching"] for f in fw)),
                "f": f_mean, "f_se": f_se,
                "bz": float(bz_a.mean()), "bz_se": float(bz_a.std(ddof=1) / np.sqrt(bz_a.size)),
                "bs": float(bs_a.mean()), "bs_se": float(bs_a.std(ddof=1) / np.sqrt(bs_a.size)),
                "paired": paired_ratio(bs_a, bz_a) if bz_a.sum() > 0 else (float("nan"),) * 2,
                "tail": float(np.nanmax(tails)),
            })  # fmt: skip
    return rows


def _rel(b: float, b_se: float, f: float, f_se: float) -> str:
    if not (f > 0 and b > 0):
        return "—"
    d = b / f - 1
    return f"{d:+.2%} ± {(1 + d) * np.hypot(b_se / b, f_se / f):.2%}"


def table(dirs: list[Path]) -> str:
    rows = pooled_rows(dirs)
    lines = []
    for case, sigma, nsub in sorted({(r["case"], r["sigma"], r["n_substeps"]) for r in rows}):
        sel = [r for r in rows if (r["case"], r["sigma"], r["n_substeps"]) == (case, sigma, nsub)]
        r0 = sel[0]
        lines += [
            f"### {case}, σ_m = {sigma:g} m/s, {nsub} sub-steps",
            "",
            f"{r0['runs']} runs; backward {r0['n_back']:,} particles per start in {r0['pairs']} "
            f"members; forward {r0['n_fwd']:,} particles per band. ppb for a flux of "
            "1e-6 mol m⁻² s⁻¹.",
            "",
            "| source | forward F | backward, zero start B_z | backward, stationary B_s "
            "| (B_z − F)/F | (B_s − F)/F | (B_s − B_z)/B_z, paired | forward arrivals "
            "| oldest-bin share |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sel:
            p, pse = r["paired"]
            lines.append(
                f"| {r['source']} | {r['f'] * 1e9:.4f} ± {r['f_se'] * 1e9:.4f} "
                f"| {r['bz'] * 1e9:.4f} ± {r['bz_se'] * 1e9:.4f} "
                f"| {r['bs'] * 1e9:.4f} ± {r['bs_se'] * 1e9:.4f} "
                f"| {_rel(r['bz'], r['bz_se'], r['f'], r['f_se'])} "
                f"| {_rel(r['bs'], r['bs_se'], r['f'], r['f_se'])} "
                f"| {'—' if not np.isfinite(p) else f'{p:+.2%} ± {pse:.2%}'} "
                f"| {r['n_reaching']:,} | {r['tail']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def analytic(args: argparse.Namespace) -> int:
    """The meander displacement of the production run path against the discrete OU
    variance, option on and off (``test_meander_start.paired_meander_displacements``;
    task MEANDERFIX). Writes ``OUT_DIR/analytic_<case>_sm<σ>_n<N>_s<S>.json``."""

    import tempfile

    import lpdm

    out = args.dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        res = mst.paired_meander_displacements(
            args.analytic, tmp, n=args.n_back, sigma=args.sigma, seed=args.seed,
            n_substeps=args.n_substeps, device=args.device,
        )  # fmt: skip
    name = f"analytic_{args.analytic}_sm{args.sigma:g}_n{args.n_back}_s{args.seed}"
    rec = {
        "args": vars(args) | {"dirs": [str(d) for d in args.dirs]},
        "provenance": provenance.provenance(lpdm.__file__, {"k_steps": mst.K_STEPS}),
        "seconds": time.time() - t0,
        "result": res,
    }
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("| start | release | n | var / expected − 1 | 4 s.e. | var / other start − 1 | corr_y |")
    print("|---|---|---|---|---|---|---|")
    for start, by_rel in res.items():
        for r, m in by_rel.items():
            print(
                f"| {start} | {r} | {m['n']:,} | {m['var'] / m['expected'] - 1:+.2%} | "
                f"{4 / np.sqrt(m['n']):.2%} | {m['var'] / m['other'] - 1:+.1%} | "
                f"{m['corr_y']:+.4f} |"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--case", choices=sorted(mnd.CASES), default="near")
    ap.add_argument("--sigma", type=float, default=0.1, help="prescribed σ_m (m/s)")
    ap.add_argument("--n-substeps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-back", type=int, default=25_000)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--n-fwd", type=int, default=200_000)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--no-forward", action="store_true")
    ap.add_argument(
        "--analytic",
        choices=["stable_low", "unstable_uniform"],
        default=None,
        help="the analytic meander displacement test instead (uses --sigma, --n-back, --seed)",
    )
    args = ap.parse_args(argv)
    if args.analytic:
        return analytic(args)
    if args.table:
        print(table(args.dirs))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
