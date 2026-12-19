"""The particle runs of the vertical-grid studies (tasks A5A-GRID and CONVFIX): A5's
real-meteorology grid run (``scripts/validation/convergence/run_realmet.py``,
unchanged) with one variant, on the January 2024 store only. One run, or a sweep of
runs, each in its own hold of the shared GPU lock. Analysis: ``analysis.py``.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/run_grid.py OUT_DIR \
        --variant V [--levels N | --levels-file F --grid-name G] [--case jan17|jan19] \
        [--own-cache DIR] [run_realmet options, e.g. --prefetch]
    PYTHONPATH=src python scripts/validation/grid_sensitivity/run_grid.py sweep OUT_DIR LOG_DIR \
        [--case C] [--own-cache DIR] V:LEVELS [V:file=GRID.json ...]

Variants:

- ``closure``: production;
- ``ref40``: the free-troposphere closure's fields from the 40-level grid,
  interpolated to the run's grid (private hook ``HannaScheme._ft_fields_override``);
- ``const``: K = 0.1 m2 s-1, T_L = 100 s above the boundary layer (same hook);
- ``noconv``: production with ``convection.scheme: none``;
- ``convfix``: production with ``convection.emanuel.mass_consistent_layers: true``
  (task CONVFIX);
- ``cellconv``: placement only (task A5A-GRID's private switch, removed by task
  CONVFIX; its records stay, and the run needs main at 0d98143).

``--case jan19`` moves the three releases to 19 January 2024 (task CONVFIX's extra
case) and adds ``_jan19`` to the record name.

The met windows come from A5's cache (read only); a window not there is read from
the store and saved under ``--own-cache`` (never into A5's directory). The variant,
the case, the reference windows used and the store are added to the record.

A sweep runs each job as ``flock <lock> timeout -k 30 1500 run_grid.py ...`` (one run
per hold, under 25 minutes), skips a job whose record exists, and appends every
hold's start and end to ``LOG_DIR/holds.log`` (formerly ``sweep.sh``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "convergence"))
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import run_realmet  # noqa: E402

A5_CACHE = Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache")
OWN_CACHE = Path("/scratch/u6za/chxmr.u6za/glide-A5A-GRID-cache")
JAN_STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"


# Free-troposphere variants (task A5A-GRID; formerly ft_variants.py), installed through the
# private test-only hook ``HannaScheme._ft_fields_override`` (no configuration key).


def interp_levels(
    stack: torch.Tensor, src_levels: np.ndarray, dst_levels: np.ndarray
) -> torch.Tensor:
    """``[C, Zs, Y, X]`` on ``src_levels`` -> ``[C, Zd, Y, X]`` on ``dst_levels``,
    linear in height, constant beyond the ends."""

    src = np.asarray(src_levels, dtype=np.float64)
    dst = np.asarray(dst_levels, dtype=np.float64)
    if src.shape == dst.shape and np.array_equal(src, dst):
        return stack
    i = np.clip(np.searchsorted(src, dst) - 1, 0, src.size - 2)
    f = np.clip((dst - src[i]) / (src[i + 1] - src[i]), 0.0, 1.0)
    lo = stack[:, torch.as_tensor(i, device=stack.device)]
    hi = stack[:, torch.as_tensor(i + 1, device=stack.device)]
    w = torch.as_tensor(f, device=stack.device, dtype=stack.dtype)[None, :, None, None]
    return lo + (hi - lo) * w


def find_window(cache_dirs: list[Path], levels: int, time_start) -> Path:
    stamp = f"{time_start:%Y%m%dT%H%M}"
    for d in cache_dirs:
        hits = sorted(d.glob(f"L{levels}_{stamp}_*.pt"))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise RuntimeError(f"ambiguous reference windows {hits}")
    raise FileNotFoundError(f"no L{levels} window at {stamp} in {cache_dirs}")


def reference_grid_override(cache_dirs: list[Path], levels: int, log: list | None = None):
    from lpdm.turbulence.hanna import HannaScheme

    def override(scheme, met_window, device, dtype):
        path = find_window(cache_dirs, levels, met_window.metadata.time_start)
        ref_window = torch.load(path, weights_only=False)
        if (np.asarray(ref_window.metadata.lon).shape != np.asarray(met_window.metadata.lon).shape
                or not np.allclose(ref_window.metadata.lon, met_window.metadata.lon)
                or not np.allclose(ref_window.metadata.lat, met_window.metadata.lat)
                or ref_window.metadata.time_start != met_window.metadata.time_start):  # fmt: skip
            raise RuntimeError(f"reference window {path} does not match the run's window")
        ref = HannaScheme()
        ref._ft_fields_override = None  # the closure itself on the reference window
        ref._grid_bounds = lambda w, f: None  # no frame needed for the stack
        stack, _ = ref._free_trop_fields(ref_window, device, dtype, None)
        out = interp_levels(stack, ref_window.metadata.level, met_window.metadata.level)
        if log is not None:
            log.append(path.name)
        return out.contiguous()

    return override


def constant_override(k_m2_s: float = 0.1, t_l_s: float = 100.0):
    sigma = math.sqrt(k_m2_s / t_l_s)

    def override(scheme, met_window, device, dtype):
        shape = met_window.height_agl_m.shape
        s = torch.full(shape, sigma, device=device, dtype=dtype)
        t = torch.full(shape, t_l_s, device=device, dtype=dtype)
        return torch.stack([s, s, t, t], dim=0)

    return override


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


# Release hours per receptor (A5's CASE has 2024-01-17); jan19 is the extra case of task
# CONVFIX, chosen by the rule in dev/agent/progress/CONVFIX.md (``analysis.py pick-case``).
CASES = {
    "jan17": {"MHD": "2024-01-17T13:00:00Z", "TACd": "2024-01-17T13:00:00Z", "TACn": "2024-01-17T06:00:00Z"},
    "jan19": {"MHD": "2024-01-19T13:00:00Z", "TACd": "2024-01-19T13:00:00Z", "TACn": "2024-01-19T06:00:00Z"},
}  # fmt: skip
TAGS = {"closure": "", "ref40": "ftref40", "const": "ftconst", "noconv": "noconv",
        "cellconv": "cellconv", "convfix": "convfix"}  # fmt: skip


LOCK = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock"
VENV_PY = "/home/u6za/chxmr.u6za/code/glide/.venv/bin/python"


def record_name(variant: str, levels: str, case: str = "jan17") -> str:
    name = f"L{Path(levels[5:]).stem}" if levels.startswith("file=") else f"L{levels}"
    tag = TAGS[variant]
    if case != "jan17":
        tag = f"{tag}_{case}" if tag else case
    return f"realmet_{name}_dt060_n032_p20000x16_h48_cuda_s42{'_' + tag if tag else ''}.json"


def sweep(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="a sweep of runs, one per GPU hold")
    ap.add_argument("out", type=Path)
    ap.add_argument("logs", type=Path)
    ap.add_argument("jobs", nargs="+", help="VARIANT:LEVELS or VARIANT:file=GRID.json")
    ap.add_argument("--case", choices=tuple(CASES), default="jan17")
    ap.add_argument("--own-cache", type=Path, default=OWN_CACHE)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        raise SystemExit(
            "sweep: the GPU is hidden (CUDA_VISIBLE_DEVICES is empty); the runs need it"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    repo = HERE.parents[2]
    holds = args.logs / "holds.log"
    for job in args.jobs:
        variant, levels = job.split(":", 1)
        rec = args.out / record_name(variant, levels, args.case)
        if rec.exists():
            print(f"skip {rec}", flush=True)
            continue
        if levels.startswith("file="):
            f = Path(levels[5:])
            extra = f"--levels-file {f} --grid-name {f.stem}"
            label = f"L{f.stem}"
        else:
            extra = f"--levels {levels}"
            label = f"L{levels}"
        label += "" if args.case == "jan17" else f"_{args.case}"
        log = args.logs / f"run_{variant}_{label}.log"
        cmd = (
            f"cd {repo} && PYTHONPATH={repo}/src OMP_NUM_THREADS={args.threads} "
            f"timeout -k 30 1500 {VENV_PY} {HERE / 'run_grid.py'} {args.out} --variant {variant} "
            f"{extra} --case {args.case} --own-cache {args.own_cache} > {log} 2>&1"
        )
        inner = (
            f'echo "$(date -u +%FT%TZ) hold start: {variant} {label}" >> {holds}; {cmd}; rc=$?; '
            f'echo "$(date -u +%FT%TZ) hold end: {variant} {label} rc=$rc" >> {holds}'
        )
        with holds.open("a") as fh:
            fh.write(f"{subprocess.check_output(['date', '-u', '+%FT%TZ'], text=True).strip()} "
                     f"waiting for lock: {variant} {label}\n")  # fmt: skip
        subprocess.run(["flock", LOCK, "bash", "-c", inner], check=False)
    with holds.open("a") as fh:
        fh.write(
            f"{subprocess.check_output(['date', '-u', '+%FT%TZ'], text=True).strip()} sweep done\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "sweep":
        return sweep(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--variant", choices=tuple(TAGS), required=True)
    ap.add_argument("--own-cache", type=Path, default=OWN_CACHE)
    ap.add_argument("--levels-file", type=Path, default=None,
                    help="JSON list of AGL heights (m): an explicit grid, named by --grid-name")  # fmt: skip
    ap.add_argument("--grid-name", default=None)
    ap.add_argument("--case", choices=tuple(CASES), default="jan17",
                    help="receptor dates: jan17 (the study) or jan19 (task CONVFIX's extra case)")  # fmt: skip
    args, rest = ap.parse_known_args(argv)
    common.assert_worktree_lpdm()
    run_realmet.STORE = JAN_STORE
    stats = install_two_level_cache(A5_CACHE, args.own_cache)
    run_realmet.install_met_cache = lambda d: stats  # the two-level cache above
    used: list[str] = []
    if args.variant in ("ref40", "const"):
        from lpdm.turbulence.hanna import HannaScheme

        if args.variant == "ref40":
            HannaScheme._ft_fields_override = reference_grid_override(
                [A5_CACHE, args.own_cache], 40, used
            )
        else:
            HannaScheme._ft_fields_override = constant_override(0.1, 100.0)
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
    if args.case != "jan17":
        run_realmet.CASE = {
            k: dict(v, start=CASES[args.case][k]) for k, v in run_realmet.CASE.items()
        }
        tag = f"{tag}_{args.case}" if tag else args.case
    if tag:
        rest = [*rest, "--tag", tag]
    rest = [*rest, "--met-cache", str(args.own_cache)]
    out = Path(rest[0])
    rc = run_realmet.main(rest)
    if rc == 0 and "--prefetch" not in rest:
        recs = sorted(out.glob("realmet_*.json"), key=lambda p: p.stat().st_mtime)
        rec_path = recs[-1]
        rec = json.loads(rec_path.read_text())
        rec["a5a_grid"] = {"variant": args.variant, "store": JAN_STORE, "case": args.case,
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
