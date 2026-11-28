"""Row-to-row transfer symmetry across h (down/up ratio) vs sub-step count.

Reuses ``transfer_ratio`` from tests/test_sigma_floor_gradient.py (the decision
0030 gate procedure: five rows, four below h and one above, Eulerian Gaussian
velocities, 2 h backward through the production step at 60 s). Only
``n_substeps`` (and, for shallow columns, the row width) changes.

Usage: transfer.py COLUMN NSUB SEED [--per-row N] [--row-m M] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

import lpdm  # noqa: E402
import test_sigma_floor_gradient as SF  # noqa: E402
from lpdm.turbulence import HannaScheme  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("column", choices=sorted(SF.COLUMNS))
    ap.add_argument("nsub", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("--per-row", type=int, default=20_000)
    ap.add_argument("--row-m", type=float, default=40.0)
    ap.add_argument("--out", default="outputs/agents/BLTOP/transfer")
    a = ap.parse_args()
    SF.ROW_M = a.row_m  # rows h - 4·ROW_M … h and h … h + ROW_M
    scheme = HannaScheme(meander_enabled=False, static_substeps=False, n_substeps=a.nsub)
    t0 = time.time()
    r, se = SF.transfer_ratio(scheme, a.per_row, seed=a.seed, column=a.column)
    res = {
        "column": a.column, "col": SF.COLUMNS[a.column], "n_substeps": a.nsub,
        "seed": a.seed, "per_row": a.per_row, "row_m": a.row_m,
        "ratio_down_up": r, "se": se, "wall_s": time.time() - t0,
        "lpdm_file": lpdm.__file__,
    }  # fmt: skip
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.column}_n{a.nsub}_s{a.seed}_row{a.row_m:g}.json").write_text(json.dumps(res))
    print(f"{a.column} n{a.nsub} s{a.seed} row{a.row_m:g}: {r:.3f} ± {se:.3f} "
          f"({res['wall_s']:.0f}s)", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
