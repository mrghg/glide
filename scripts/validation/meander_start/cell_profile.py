"""Along-wind profile of a synthetic backward footprint, cell by cell (task MEANDER).

    PYTHONPATH=src python scripts/validation/meander_start/cell_profile.py OUT_DIR \
        --case stable_low --sigma 0.45 --start zero|stationary [--seed 7] \
        [--n-back 100000 --members 4] [--device cpu|cuda]
    PYTHONPATH=src python scripts/validation/meander_start/cell_profile.py --compare A.json B.json

A diagnostic for ``run_synthetic.py``: one backward run of
``tests/test_reciprocity_meander.py``, its 0–40 m footprint summed across the
wind and over all age bins, per column of cells along the wind
(``OUT_DIR/<case>_sm<σ>_<start>_s<S>.json``). ``--compare`` prints B/A − 1 per
column.

Why it exists. The backward particles leave a point receptor at step boundaries
(decision 0036) into a steady uniform wind, so at every step boundary they all
stand near multiples of U·Δt (300 m) from the receptor, and the trapezoid
deposit counts half of each step at each of its ends (decision 0029). Where the
horizontal turbulence is weak the cell edges then alias against those positions
(docs/physics.md, "Known limitations": single crossings). A horizontal velocity
that differs from particle to particle from the first step (a stationary meander
of a few tenths of a m/s) removes the pattern; the zero start does not until the
meander has grown. This script shows which columns that moves footprint between. It
keeps production's point release (``release_width_m=0``); ``run_synthetic.py`` spreads
the releases over the forward's 600 m receptor segment, which removes the pattern from
the forward/backward comparison (task MEANDERFIX).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))


def run(args: argparse.Namespace) -> int:
    import test_reciprocity_meander as mnd
    import xarray as xr
    from test_reciprocity import M_PER_DEG_LON

    case = mnd.CASES[args.case]
    out = args.paths[0]
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.case}_sm{args.sigma:g}_{args.start}_s{args.seed}"
    store = mnd.backward_run(
        case, out / f"run_{name}", sigma_m=args.sigma, start=args.start,
        n_particles=args.n_back, n_members=args.members, seed=args.seed,
        n_substeps=args.n_substeps, device=args.device, release_width_m=0.0,
    )  # fmt: skip
    ds = xr.open_zarr(store)
    fp = ds["footprint"].isel(z_bin=0).transpose("release", "time_ago", "latitude", "longitude")
    per_lon = fp.values.astype(np.float64).sum(axis=(1, 2))  # [member, column]
    edges_km = (case.receptor_lon - ds["longitude_edge"].values) * M_PER_DEG_LON / 1000.0
    rec = {
        "args": vars(args) | {"paths": [str(p) for p in args.paths]},
        "step_km": case.wind_m_s * case.dt_s / 1000.0,
        "upwind_edges_km": edges_km.tolist(),
        "mean": per_lon.mean(axis=0).tolist(),
        "se": (per_lon.std(axis=0, ddof=1) / np.sqrt(per_lon.shape[0])).tolist(),
    }
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    shutil.rmtree(out / f"run_{name}", ignore_errors=True)
    print(name, "written", flush=True)
    return 0


def compare(a_path: Path, b_path: Path) -> str:
    a, b = (json.loads(p.read_text()) for p in (a_path, b_path))
    assert a["upwind_edges_km"] == b["upwind_edges_km"]
    lines = [
        f"A = {a_path.stem}, B = {b_path.stem}; footprint per column of cells, summed across "
        "the wind and over ages (footprint units); ± one standard error over members",
        "",
        "| km upwind of the receptor | A | B | B/A − 1 |",
        "|---|---|---|---|",
    ]
    e = a["upwind_edges_km"]
    order = np.argsort([min(e[i], e[i + 1]) for i in range(len(a["mean"]))])
    tot = [0.0, 0.0]
    for i in order:
        lo, hi = sorted((e[i], e[i + 1]))
        ma, mb = a["mean"][i], b["mean"][i]
        if ma <= 0:
            continue
        tot[0] += ma
        tot[1] += mb
        se = (mb / ma) * np.hypot(a["se"][i] / ma, b["se"][i] / mb)
        lines.append(
            f"| {lo:.2f} to {hi:.2f} | {ma:.2f} | {mb:.2f} | {mb / ma - 1:+.2%} ± {se:.2%} |"
        )
    lines.append(f"| all | {tot[0]:.2f} | {tot[1]:.2f} | {tot[1] / tot[0] - 1:+.2%} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--case", default="stable_low")
    ap.add_argument("--sigma", type=float, default=0.45)
    ap.add_argument("--start", choices=("zero", "stationary"), default="zero")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-back", type=int, default=100_000)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--n-substeps", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.compare:
        print(compare(*args.paths))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
