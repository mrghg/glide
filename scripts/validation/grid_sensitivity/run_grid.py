"""One run of the A5A-GRID study: A5's real-meteorology grid run
(``scripts/validation/convergence/run_realmet.py``, unchanged) with a
free-troposphere variant and the January 2024 store only.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/run_grid.py OUT_DIR \
        --variant closure|ref40|const|noconv|cellconv [--levels N | --levels-file F --grid-name G] [run_realmet options]

- ``closure``: production (the hook is not installed);
- ``ref40``: the closure's fields from the 40-level grid, interpolated to the run's grid;
- ``const``: K = 0.1 m2 s-1, T_L = 100 s above the boundary layer;
- ``noconv``: production with ``convection.scheme: none`` (step 4);
- ``cellconv``: convection movers placed between the half levels around their
  destination level (``EmanuelReducedConvection._place_in_mass_cell``; step 4).

The met windows come from A5's cache (read only); a window not there is read from
the store and saved under ``--own-cache`` (never into A5's directory). The
variant, the reference windows used and the store are added to the record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "convergence"))
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import ft_variants  # noqa: E402
import run_realmet  # noqa: E402

A5_CACHE = Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache")
OWN_CACHE = Path("/scratch/u6za/chxmr.u6za/glide-A5A-GRID-cache")
JAN_STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"


def install_two_level_cache(a5: Path, own: Path) -> dict:
    """``run_realmet.install_met_cache`` with A5's directory read only: the same key,
    looked up in A5's cache first, then in ours; misses are written to ours."""

    import torch

    from lpdm.met_reader import ArcoEra5ZarrReader

    own.mkdir(parents=True, exist_ok=True)
    original = ArcoEra5ZarrReader.fetch_hourly_window
    stats = {"hits_a5": 0, "hits_own": 0, "misses": 0}

    def cached(self, request):
        levels = np.asarray(self.agl_levels_m, dtype="float64")
        ident = repr((request.spatial, tuple(self.channel_names), levels.tobytes().hex(),
                      str(request.time.end)))  # fmt: skip
        key = hashlib.sha256(ident.encode()).hexdigest()[:12]
        name = f"L{levels.size}_{request.time.start:%Y%m%dT%H%M}_{key}.pt"
        if (a5 / name).exists():
            stats["hits_a5"] += 1
            return torch.load(a5 / name, weights_only=False)
        if (own / name).exists():
            stats["hits_own"] += 1
            return torch.load(own / name, weights_only=False)
        stats["misses"] += 1
        window = original(self, request)
        tmp = (own / name).with_suffix(f".tmp{id(window)}")
        torch.save(window, tmp)
        tmp.replace(own / name)
        return window

    ArcoEra5ZarrReader.fetch_hourly_window = cached
    return stats


TAGS = {"closure": "", "ref40": "ftref40", "const": "ftconst", "noconv": "noconv",
        "cellconv": "cellconv", "convfix": "convfix"}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--variant", choices=tuple(TAGS), required=True)
    ap.add_argument("--own-cache", type=Path, default=OWN_CACHE)
    ap.add_argument("--levels-file", type=Path, default=None,
                    help="JSON list of AGL heights (m): an explicit grid, named by --grid-name")  # fmt: skip
    ap.add_argument("--grid-name", default=None)
    args, rest = ap.parse_known_args(argv)
    common.assert_worktree_lpdm()
    run_realmet.STORE = JAN_STORE
    stats = install_two_level_cache(A5_CACHE, args.own_cache)
    run_realmet.install_met_cache = lambda d: stats  # the two-level cache above
    used: list[str] = []
    if args.variant in ("ref40", "const"):
        from lpdm.turbulence.hanna import HannaScheme

        if args.variant == "ref40":
            HannaScheme._ft_fields_override = ft_variants.reference_grid_override(
                [A5_CACHE, args.own_cache], 40, used
            )
        else:
            HannaScheme._ft_fields_override = ft_variants.constant_override(0.1, 100.0)
    if args.levels_file is not None:
        heights = [float(v) for v in json.loads(args.levels_file.read_text())]
        orig_build = run_realmet.build_config

        def build_config(a, out):
            name, a.levels = a.levels, "40"  # run_realmet parses ints or "ladder23" only
            try:
                cfg = orig_build(a, out)
            finally:
                a.levels = name
            cfg["met_domain"]["vertical_levels"] = heights
            return cfg

        run_realmet.build_config = build_config
        rest = [*rest, "--levels", args.grid_name or "custom"]
    if args.variant == "cellconv":  # placement-only switch, removed by task CONVFIX
        raise SystemExit(
            "variant cellconv needs the private switch EmanuelReducedConvection."
            "_place_in_mass_cell, which task CONVFIX replaced by the option "
            "convection.emanuel.mass_consistent_layers (variant convfix); run it from "
            "main at 0d98143"
        )
    if args.variant == "convfix":  # task CONVFIX: convection.emanuel.mass_consistent_layers on
        prev_fix = run_realmet.build_config

        def build_config_convfix(a, out):
            cfg = prev_fix(a, out)
            cfg["convection"] = {"scheme": "emanuel_reduced",
                                 "emanuel": {"mass_consistent_layers": True}}  # fmt: skip
            return cfg

        run_realmet.build_config = build_config_convfix
    if args.variant == "noconv":  # production otherwise; the configuration's own switch
        prev_build = run_realmet.build_config

        def build_config_noconv(a, out):
            cfg = prev_build(a, out)
            cfg["convection"] = {"scheme": "none"}
            return cfg

        run_realmet.build_config = build_config_noconv
    seen: dict = {}
    last_build = run_realmet.build_config

    def build_config_seen(a, out):
        cfg = last_build(a, out)
        seen["convection"] = cfg["convection"]
        seen["vertical_levels"] = cfg["met_domain"]["vertical_levels"]
        return cfg

    run_realmet.build_config = build_config_seen
    tag = TAGS[args.variant]
    if tag:
        rest = [*rest, "--tag", tag]
    rest = [*rest, "--met-cache", str(args.own_cache)]
    out = Path(rest[0])
    rc = run_realmet.main(rest)
    if rc == 0 and "--prefetch" not in rest:
        recs = sorted(out.glob("realmet_*.json"), key=lambda p: p.stat().st_mtime)
        rec_path = recs[-1]
        rec = json.loads(rec_path.read_text())
        rec["a5a_grid"] = {"variant": args.variant, "store": JAN_STORE,
                           "met_cache": stats, "reference_windows": sorted(set(used)),
                           "levels_file": str(args.levels_file) if args.levels_file else None,
                           "convection": seen.get("convection"),
                           "vertical_levels": seen.get("vertical_levels")}  # fmt: skip
        common.write_record(rec_path, rec)
        print(
            f"{rec_path.name}: variant {args.variant}, cache {stats}, "
            f"{len(set(used))} reference windows",
            flush=True,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
