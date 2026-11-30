"""How many backward particles reach the PULSE source in the pulse.

    PYTHONPATH=src python scripts/validation/reciprocity/pulse_coverage.py OUT_DIR \
        [--n-substeps N] [--n-back N] [--members K]

Runs the PULSE backward case through ``lpdm.main._run`` with
``lpdm.main._deposit_step`` wrapped (for the run only) to flag every particle
whose position at the end of a step lies in the source patch's 0–40 m cells
while the step's ages overlap the pulse. Prints the number and fraction of
backward particles so flagged (the forward count is in ``run_pulse.py``'s
``forward_n_reaching``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_pulse as tp  # noqa: E402

import lpdm.main as lm  # noqa: E402

_ORIGINAL = lm._deposit_step
FLAGS: dict[str, torch.Tensor] = {}


def _flagging(*args, **kw):
    case = tp.PULSE
    xyz, active, engine = kw["end_xyz"], kw["active_mask"], kw["engine"]
    lon = engine.frame.lon_from_x(xyz[:, 0])
    lat = engine.frame.lat_from_y(xyz[:, 1])
    e = kw["elapsed_s"]
    # The pulse in ages from the receptor window's end (all releases end together).
    a0 = case.receptor_t[1] - case.emission_t[1]
    a1 = case.receptor_t[1] - case.emission_t[0]
    hit = (
        active
        & (xyz[:, 2] >= 0.0) & (xyz[:, 2] < 40.0)
        & (lon >= case.source_lon[0]) & (lon < case.source_lon[1])
        & (lat >= case.source_lat[0]) & (lat < case.source_lat[1])
        & (e + kw["delta_s"] > a0) & (e < a1)
    )  # fmt: skip
    FLAGS["hit"] = FLAGS["hit"] | hit if "hit" in FLAGS else hit.clone()
    return _ORIGINAL(*args, **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-substeps", type=int, default=16)
    ap.add_argument("--n-back", type=int, default=25_000)
    ap.add_argument("--members", type=int, default=4)
    args = ap.parse_args(argv)
    lm._deposit_step = _flagging
    try:
        tp.backward_run(tp.PULSE, args.out / f"bwd_n{args.n_substeps}", n_particles=args.n_back,
                        n_members=args.members, seed=77, n_substeps=args.n_substeps)  # fmt: skip
    finally:
        lm._deposit_step = _ORIGINAL
    n = args.n_back * args.members
    k = int(FLAGS["hit"].sum())
    row = {"n_substeps": args.n_substeps, "backward_particles": n, "reaching_source": k,
           "fraction": k / n}  # fmt: skip
    print(json.dumps(row), flush=True)
    (args.out / f"coverage_n{args.n_substeps}.json").write_text(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
