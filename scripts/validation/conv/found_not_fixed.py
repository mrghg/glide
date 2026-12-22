"""Minimal reproductions of two behaviours of convection on ``main``, found by the independent
review of task WMPART and not fixed there. CPU, no met store. From the worktree root:

    PYTHONPATH=src python scripts/validation/conv/found_not_fixed.py batch
    PYTHONPATH=src python scripts/validation/conv/found_not_fixed.py zero-draw

``batch``: an hour's convection event is applied once, at the batch's first step in that
met hour, to the particles already released by then. A 12:30 release run alone gets the
whole 12-13 event; batched with a 13:00 release, whose first step has used that event up,
it gets none until the cursor crosses 12:00. So its footprint depends on its batch. (With
``--duration 600`` alone, only the particles of the window's last minute get the event.)

``zero-draw``: a uniform draw of exactly 0 (2^-24 of float32 draws) sends a particle to
level 0 from any height, whatever its row of the transition matrix.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import particle_well_mixed as pwm  # noqa: E402

DAY = "2024-01-20T"


def off_the_hour(
    with_on_the_hour: bool, args, turbulence: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    """``args.releases`` identical 12:30 releases over a frozen real column, no wind,
    followed ``args.minutes`` back; optionally one 13:00 release in the same batch.
    Residence (s) of each 12:30 release per height bin [R, B], the share of its particles
    that convection has moved at the end [R] (no turbulence), and the number of events."""

    import pandas as pd
    import xarray as xr

    from lpdm.config import RunConfig
    from lpdm.main import _run

    cols = pwm.load_columns(pwm.FIXTURE, "L40")[args.column : args.column + 1]
    names = [f"half{k:02d}" for k in range(args.releases)]
    times = dict.fromkeys(names, "12:30:00Z")
    if with_on_the_hour:
        times = {"hour": "13:00:00Z", **times}
    out = Path(tempfile.mkdtemp(prefix="wmpart_batch_"))
    cfg = {
        "io": {"zarr_store": "frozen://window", "output_uri": str(out / "run")},
        "simulation": {
            "start_time": DAY + next(iter(times.values())),
            "length_seconds": args.minutes * 60,
            "dt_seconds": 60,
            # legacy streams couple release 0's times with the first draws on CPU (0039)
            "rng_streams": "independent",
            "device": "cpu",
        },
        "release": {
            "kind": "samples",
            "samples": [
                {"name": n, "lon": 1.0, "lat": 52.0, "start_time": DAY + t,
                 "duration_seconds": args.duration, "alt_min_agl_m": args.height, "alt_max_agl_m": args.height}
                for n, t in times.items()
            ],
            "n_particles_per_release": args.n,
            "seed": args.seed + 1000 * with_on_the_hour,
        },
        "batch": {"max_releases_per_batch": len(times)},
        "turbulence": {"scheme": "hanna_1982"},
        "convection": {
            "scheme": "emanuel_reduced",
            "emanuel": {"mass_consistent_layers": args.option},
        },
        "output_grid": {
            "lon_bounds": (-0.5, 2.5), "lat_bounds": (50.5, 53.5), "n_x": 1, "n_y": 1,
            "z_edges_m": pwm.EDGES, "n_time_bins": 1, "time_bin_seconds": args.minutes * 60,
            "density_weighting": "none",
        },
        "met_domain": {"lon_bounds": (0.0, 2.0), "lat_bounds": (51.0, 53.0),
                       "alt_max_m": pwm.Z_TOP, "vertical_levels": 40},
        "memory": {"log_every_steps": 0, "gc_every_steps": 0},
    }  # fmt: skip
    kw = {} if turbulence else {"scheme": pwm.NoTurbulence()}
    reader = pwm.FrozenReader(pwm.block_window(cols))
    meta = _run(RunConfig.model_validate(cfg), reader=reader, **kw)
    f = xr.open_zarr(out / "run" / "footprints.zarr")["footprint"]
    res = f.transpose("release", "z_bin", ...).values.astype(np.float64)
    res = res.reshape(len(times), len(pwm.BINS), -1).sum(axis=-1)
    ends = pd.read_parquet(out / "run" / "endpoint_particles.parquet")
    z = ends[next(k for k in ends.columns if k.startswith("alt") or k == "z")].to_numpy()
    moved = (np.abs(z.reshape(len(times), -1) - args.height) > 1e-3).mean(axis=1)
    shutil.rmtree(out)
    skip = int(with_on_the_hour)  # releases stay in the order given
    return res[skip:], moved[skip:], meta["runtime"]["convection"]["exponential_events"]


def cmd_batch(args) -> None:
    for turbulence in (False, True):
        alone, moved_a, ev_a = off_the_hour(False, args, turbulence)
        batched, moved_b, ev_b = off_the_hour(True, args, turbulence)
        print(f"column {args.column}, release at {args.height} m, {args.minutes} min back")
        print(f"turbulence {'on' if turbulence else 'off'}; mass_consistent_layers {args.option}")
        print(f"  events in the run: 12:30 releases alone {ev_a}, with a 13:00 release {ev_b}")
        if not turbulence:
            print(
                f"  share of a 12:30 release moved by convection: alone {moved_a.mean():.4f}, "
                f"batched {moved_b.mean():.4f}"
            )
        layers = {n: [k] for k, n in enumerate(pwm.BIN_NAMES)} | {"0-40 m": [0, 1]}
        for name, k in layers.items():
            a, b = alone[:, k].sum(axis=1), batched[:, k].sum(axis=1)
            if a.mean() + b.mean() == 0.0:
                continue
            se = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / a.size)
            rel = 100.0 / b.mean() if b.mean() > 0 else math.nan
            print(
                f"  residence {name:>10}: alone {a.mean():9.2f} s, batched {b.mean():9.2f} s, "
                f"alone - batched {a.mean() - b.mean():+8.2f} +- {se:.2f} s "
                f"({rel * (a.mean() - b.mean()):+.2f} +- {rel * se:.2f}%)"
            )


def cmd_zero_draw(args) -> None:
    from lpdm.gpu_engine import GPUEngine

    row = torch.tensor([[0.0, 0.0, 1.0]])  # certain to stay at level 2
    print(
        "searchsorted(cumsum([0, 0, 1]), 0) =",
        int(torch.searchsorted(row.cumsum(dim=1), torch.zeros(1, 1))),
        "(the row allows only 2)",
    )
    cols = [pwm.synthetic_column(40)]
    window, n = pwm.block_window(cols), 4_000_000
    for option in (False, True):
        scheme = pwm.DirectedConvection(cloud=pwm.CLOUDS["shallow"], mass_consistent_layers=option)
        g = torch.Generator().manual_seed(args.seed)
        z = []
        for _ in range(args.events):
            p = torch.tensor([1.0, 52.0, 8000.0, 1.0]).repeat(n, 1)
            q, _ = scheme.maybe_convect(
                p, {}, window, t_alpha=0.5, dt_seconds=60.0,
                active_mask=torch.ones(n, dtype=torch.bool),
                engine=GPUEngine(device="cpu"), generator=g,
            )  # fmt: skip
            z += q[q[:, 2] != 8000.0, 2].tolist()
        total = n * args.events
        print(
            f"mass_consistent_layers {option}: {len(z)} of {total:.2g} particles at 8 km, above a "
            f"cloud with its top at 1.6 km, were moved (2^-24 of them: {total * 2**-24:.1f}); "
            f"heights {min(z, default=math.nan):.2f} to {max(z, default=math.nan):.2f} m"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("batch")
    # The defaults are the column and level of the test's fixture with the largest chance of a
    # move to below 100 m in one event (0.31): the height of a tall tower's inlet.
    p.add_argument("--column", type=int, default=7, help="of the eight in the test's fixture")
    p.add_argument("--height", type=float, default=136.7, help="release height (m)")
    p.add_argument(
        "--duration", type=int, default=1, help="release window (s); 1: all released at 12:30"
    )
    p.add_argument("--n", type=int, default=5_000, help="particles per release")
    p.add_argument("--releases", type=int, default=16)
    p.add_argument("--minutes", type=int, default=60)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--option", action="store_true", help="mass_consistent_layers: true")
    p.set_defaults(func=cmd_batch)
    p = sub.add_parser("zero-draw")
    p.add_argument("--events", type=int, default=30)
    p.add_argument("--seed", type=int, default=4242)
    p.set_defaults(func=cmd_zero_draw)
    args = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    args.func(args)


if __name__ == "__main__":
    main()
