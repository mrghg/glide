"""The real-meteorology runs of task ALLON: the four proposed options together, one at a
time, or none, through the earlier studies' runners (imported, not copied).

    PYTHONPATH=src python scripts/validation/allon/run_allon.py grid OUT --arm ARM \
        [--levels 40] [--case jan17|jan19] [--seed 42]
    PYTHONPATH=src python scripts/validation/allon/run_allon.py night OUT --arm ARM \
        --day YYYY-MM-DD --hour H --n-substeps N [--hours 12] [--seed 42]
    PYTHONPATH=src python scripts/validation/allon/run_allon.py hold OUT JOB [JOB ...] \
        [--timeout 1440] [--threads 2]

Arms (``ARMS``): ``off`` (today's defaults), ``on`` (all four), and one option alone:
``rng`` (``simulation.rng_streams: independent``), ``meander``
(``turbulence.meander.stationary_start: true``), ``conv``
(``convection.emanuel.mass_consistent_layers: true``), ``half``
(``turbulence.drift_displacement: half``).

- ``grid``: the vertical-grid studies' case (tasks A5, A5A-GRID, CONVFIX:
  ``scripts/validation/grid_sensitivity/run_grid.py`` and
  ``scripts/validation/convergence/run_realmet.py``): Mace Head 10 m and Tacolneston
  185 m at 13 UTC and Tacolneston 185 m at 06 UTC of 17 (or 19) January 2024, 16
  members of 20,000 particles each, 48 h back, 60 s step, 32 sub-steps.
- ``night``: the sub-step studies' case (tasks A5A-SUB, HALFKICK:
  ``scripts/validation/substep/runner.py night``): Tacolneston 185 m and 10 m and Mace
  Head 10 m released for an hour from ``--hour`` UTC, 16 × 20,000, 12 h back.
- ``hold``: one hold of the shared GPU lock (``flock`` + ``timeout``); the jobs run
  together, eager, each in its own process; start and end appended to
  ``OUT/gpu_holds.log``. A job is ``grid:ARM:LEVELS:CASE[:SEED]`` or
  ``night:ARM:DAY:HOUR:N``; a job whose record exists is skipped.

Each record is the earlier runner's record (same observables) plus ``allon``: the arm,
the options as the run's ``run_metadata.json`` and resolved configuration report them
(so a record proves its options were on), a 9 × 9 box of 0–40 m cells (summed over
time) around each release's receptor, and regional 0–40 m sums. The time-summed 0–40 m
map of every release is kept as ``.npz`` under ``/scratch`` (``MAPS``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "convergence"))
sys.path.insert(0, str(HERE.parent / "grid_sensitivity"))
sys.path.insert(0, str(HERE.parent / "substep"))

PY = "/home/u6za/chxmr.u6za/code/glide/.venv/bin/python"
LOCK = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock"
# The main checkout's link to the January 2024 store (absolute, so that this worktree
# needs no data link while its test suite runs without data).
JAN_STORE = (
    "/home/u6za/chxmr.u6za/code/glide/data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
)
SCRATCH = Path("/scratch/u6za/chxmr.u6za/ALLON")
OWN_CACHE = SCRATCH / "metcache"
MAPS = SCRATCH / "maps"
# Met windows other tasks saved, read only (same key: start, box, channels, levels, end).
READ_CACHES = [
    Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache"),
    Path("/scratch/u6za/chxmr.u6za/CONVFIX/metcache"),
    Path("/scratch/u6za/chxmr.u6za/HALFKICK/met"),
    Path("/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/met"),
    Path("/scratch/u6za/chxmr.u6za/CONVDAYS/metcache"),
]

ARMS = ("off", "on", "rng", "meander", "conv", "half")
OPTIONS = {
    "rng": ("simulation", "rng_streams", "independent"),
    "meander": ("turbulence.meander", "stationary_start", True),
    "conv": ("convection.emanuel", "mass_consistent_layers", True),
    "half": ("turbulence", "drift_displacement", "half"),
}
# Regional 0-40 m sums (lon_min, lon_max, lat_min, lat_max).
REGIONS = {
    "british_isles": (-11.0, 2.0, 49.5, 61.0),
    "nw_europe": (-15.0, 15.0, 42.0, 62.0),
}
BOX = 4  # half-width of the near-receptor box, cells (9 x 9; the grid is ~0.35 x 0.23 deg)


def _arm(arm: str) -> str:
    arm_options(arm)
    return arm


def arm_options(arm: str) -> tuple[str, ...]:
    if arm == "on":
        return tuple(OPTIONS)
    if arm == "off":
        return ()
    if arm in OPTIONS:
        return (arm,)
    parts = tuple(arm.split("+"))
    if len(parts) > 1 and all(p in OPTIONS for p in parts) and len(set(parts)) == len(parts):
        return parts  # a combination, e.g. half+meander (to locate an interaction)
    raise SystemExit(f"unknown arm {arm!r}; one of {ARMS} or options joined by '+'")


def apply_arm(cfg: dict, arm: str) -> dict:
    """The arm's options set explicitly in a run_realmet configuration dict."""

    for opt in arm_options(arm):
        path, key, value = OPTIONS[opt]
        node = cfg
        for part in path.split("."):
            if part == "emanuel" and "emanuel" not in node:
                node["emanuel"] = {}
            node = node.setdefault(part, {})
        node[key] = value
    if "conv" in arm_options(arm):
        assert cfg["convection"]["scheme"] == "emanuel_reduced", cfg["convection"]
    return cfg


def install_cache() -> dict:
    """``run_realmet.install_met_cache`` with other tasks' caches read only: the same key,
    looked up in ``READ_CACHES`` first, then in ours; misses are written to ours."""

    import torch

    from lpdm.met_reader import ArcoEra5ZarrReader

    OWN_CACHE.mkdir(parents=True, exist_ok=True)
    original = ArcoEra5ZarrReader.fetch_hourly_window
    stats = {"hits_read_only": 0, "hits_own": 0, "misses": 0}

    def cached(self, request):
        levels = np.asarray(self.agl_levels_m, dtype="float64")
        ident = repr((request.spatial, tuple(self.channel_names), levels.tobytes().hex(),
                      str(request.time.end)))  # fmt: skip
        key = hashlib.sha256(ident.encode()).hexdigest()[:12]
        name = f"L{levels.size}_{request.time.start:%Y%m%dT%H%M}_{key}.pt"
        for d in READ_CACHES:
            if (d / name).exists():
                stats["hits_read_only"] += 1
                return torch.load(d / name, weights_only=False)
        if (OWN_CACHE / name).exists():
            stats["hits_own"] += 1
            return torch.load(OWN_CACHE / name, weights_only=False)
        stats["misses"] += 1
        window = original(self, request)
        tmp = (OWN_CACHE / name).with_suffix(f".tmp{os.getpid()}")
        torch.save(window, tmp)
        tmp.replace(OWN_CACHE / name)
        return window

    ArcoEra5ZarrReader.fetch_hourly_window = cached
    return stats


def install_extras(run_realmet, arm: str, seen: dict) -> None:
    """Wrap ``run_realmet.observables`` to add the ``allon`` block (module docstring)."""

    base = run_realmet.observables

    def observables(store: Path) -> dict:
        import xarray as xr

        out = base(store)
        meta = json.loads((Path(store).parent / "run_metadata.json").read_text())
        ds = xr.open_zarr(store)
        f = ds["footprint"].transpose("release", "time_ago", "z_bin", "latitude", "longitude")
        k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
        sfc = f.isel(z_bin=k0).sum("time_ago").values.astype(np.float64)  # [R, lat, lon]
        lon, lat = ds["longitude"].values, ds["latitude"].values
        names = out["names"]
        boxes, centre = [], []
        for r, name in enumerate(names):
            site = run_realmet.CASE[name.rsplit("_", 1)[0]]
            iy = int(np.argmin(np.abs(lat - site["lat"])))
            ix = int(np.argmin(np.abs(lon - site["lon"])))
            boxes.append(sfc[r, iy - BOX : iy + BOX + 1, ix - BOX : ix + BOX + 1].tolist())
            centre.append([iy, ix])
        regional = {}
        for reg, (x0, x1, y0, y1) in REGIONS.items():
            mx = (lon >= x0) & (lon <= x1)
            my = (lat >= y0) & (lat <= y1)
            regional[reg] = sfc[:, my][:, :, mx].sum(axis=(1, 2)).tolist()
        MAPS.mkdir(parents=True, exist_ok=True)
        map_path = MAPS / f"{Path(store).parent.name}.npz"
        np.savez_compressed(map_path, sfc=sfc.astype(np.float32), lon=lon, lat=lat,
                            names=np.array(names))  # fmt: skip
        rt = meta.get("runtime", {})
        cfg = meta.get("config", meta.get("resolved_config", {}))
        out["allon"] = {
            "arm": arm,
            "options_requested": list(arm_options(arm)),
            "metadata_turbulence": {k: v for k, v in _flatten(rt).items()
                                    if any(s in k for s in ("drift_displacement",
                                                            "stationary_start",
                                                            "mass_consistent_layers",
                                                            "rng_streams"))},
            "config_options": _options_of(cfg) if cfg else seen.get("options"),
            "box_half_width": BOX,
            "box_centre_iy_ix": centre,
            "box_0_40m": boxes,
            "regional_0_40m": regional,
            "regions": REGIONS,
            "map_npz": str(map_path),
        }  # fmt: skip
        return out

    run_realmet.observables = observables


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _options_of(cfg: dict) -> dict:
    out = {}
    for opt, (path, key, _value) in OPTIONS.items():
        node = cfg
        for part in path.split("."):
            node = node.get(part, {}) if isinstance(node, dict) else {}
        out[opt] = node.get(key) if isinstance(node, dict) else None
    return out


def wrap_build(run_realmet, arm: str, seen: dict) -> None:
    prev = run_realmet.build_config

    def build(a, out):
        cfg = apply_arm(prev(a, out), arm)
        from lpdm.config import RunConfig

        resolved = RunConfig.model_validate(cfg).model_dump(mode="json")
        seen["options"] = _options_of(resolved)
        for opt in arm_options(arm):  # the arm's options must be on in the resolved config
            assert seen["options"][opt] == OPTIONS[opt][2], (opt, seen["options"])
        for opt in set(OPTIONS) - set(arm_options(arm)):  # and the others at their default
            assert seen["options"][opt] in ("legacy", False, "full"), (opt, seen["options"])
        return cfg

    run_realmet.build_config = build


def grid_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="run_allon.py grid")
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", type=_arm, required=True)
    ap.add_argument("--levels", default="40")
    ap.add_argument("--case", choices=("jan17", "jan19"), default="jan17")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--trial", action="store_true", help="plumbing check: 1 member, 200 particles, 3 h"
    )
    a = ap.parse_args(argv)
    import run_grid  # noqa: F401  (CASES)
    import run_realmet

    run_realmet.common.assert_worktree_lpdm()
    run_realmet.STORE = JAN_STORE
    stats = install_cache()
    run_realmet.install_met_cache = lambda d: stats
    if a.case != "jan17":
        run_realmet.CASE = {
            k: dict(v, start=run_grid.CASES[a.case][k]) for k, v in run_realmet.CASE.items()
        }
    seen: dict = {}
    wrap_build(run_realmet, a.arm, seen)
    install_extras(run_realmet, a.arm, seen)
    tag = f"allon_{a.arm}" + ("" if a.case == "jan17" else f"_{a.case}")
    rest = [str(a.out), "--levels", a.levels, "--seed", str(a.seed), "--tag", tag,
            "--met-cache", str(OWN_CACHE), "--device", a.device]  # fmt: skip
    if a.trial:
        rest += ["--members", "1", "--n-particles", "200", "--hours", "3"]
    rc = run_realmet.main(rest)
    _stamp(a.out, tag, stats, {"case": a.case, "runner": "grid"})
    return rc


def night_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="run_allon.py night")
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", type=_arm, required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--hour", type=int, required=True)
    ap.add_argument("--n-substeps", type=int, required=True)
    ap.add_argument("--hours", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    import run_realmet
    import runner  # scripts/validation/substep/runner.py

    runner.assert_worktree_lpdm()
    runner.STORE = JAN_STORE
    stats = install_cache()
    run_realmet.install_met_cache = lambda d: stats
    seen: dict = {}
    wrap_build(run_realmet, a.arm, seen)  # runner.night wraps this build again (option off)
    install_extras(run_realmet, a.arm, seen)
    tag = f"allon_{a.arm}_{a.day.replace('-', '')}h{a.hour:02d}"
    rest = ["--night", a.day, "--release-hour", str(a.hour), "--drift-displacement", "full",
            str(a.out), "--n-substeps", str(a.n_substeps), "--hours", str(a.hours),
            "--seed", str(a.seed), "--device", "cuda", "--tag", tag,
            "--met-cache", str(OWN_CACHE)]  # fmt: skip
    rc = runner.night(rest)
    _stamp(a.out, tag, stats, {"day": a.day, "hour": a.hour, "runner": "night"})
    return rc


def _stamp(out: Path, tag: str, stats: dict, extra: dict) -> None:
    recs = sorted(out.glob(f"realmet_*_{tag}.json"), key=lambda p: p.stat().st_mtime)
    if not recs:
        return
    rec = json.loads(recs[-1].read_text())
    rec.setdefault("observables", {}).setdefault("allon", {}).update(
        {"met_cache": stats, "store": JAN_STORE, **extra}
    )
    recs[-1].write_text(json.dumps(rec, indent=1, default=str) + "\n")


def record_path(out: Path, job: str) -> Path:
    kind, arm, *rest = job.split(":")
    if kind == "grid":
        levels, case, *seed = rest  # an optional seed (a replicate), default 42
        tag = f"allon_{arm}" + ("" if case == "jan17" else f"_{case}")
        s = seed[0] if seed else "42"
        return out / f"realmet_L{levels}_dt060_n032_p20000x16_h48_cuda_s{s}_{tag}.json"
    day, hour, n = rest
    tag = f"allon_{arm}_{day.replace('-', '')}h{int(hour):02d}"
    return out / f"realmet_L40_dt060_n{int(n):03d}_p20000x16_h12_cuda_s42_{tag}.json"


def hold_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="run_allon.py hold")
    ap.add_argument("out", type=Path)
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--timeout", type=int, default=1440)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        raise SystemExit("hold: the GPU is hidden (CUDA_VISIBLE_DEVICES is empty)")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "logs").mkdir(exist_ok=True)
    log = a.out / "gpu_holds.log"
    todo = [j for j in a.jobs if not record_path(a.out, j).exists()]
    if not todo:
        print("all records exist", flush=True)
        return 0
    what = " ".join(todo)
    lines = [f'echo "$(date -u +%FT%TZ) hold start: {what}" >> {log}', "pids=()"]
    for j in todo:
        kind, arm, *rest = j.split(":")
        if kind == "grid":
            args = f"grid {a.out} --arm {arm} --levels {rest[0]} --case {rest[1]}"
            if len(rest) > 2:
                args += f" --seed {rest[2]}"
        else:
            args = (f"night {a.out} --arm {arm} --day {rest[0]} --hour {rest[1]} "
                    f"--n-substeps {rest[2]}")  # fmt: skip
        jl = a.out / "logs" / f"run_{j.replace(':', '_')}.log"
        lines.append(f"{PY} {Path(__file__).resolve()} {args} > {jl} 2>&1 & pids+=($!)")
    # Each job's own exit status, captured before anything else runs (a "$(date) ... $?" in
    # one echo would record the status of the date substitution, not of the job).
    jobs_words = " ".join(todo)
    lines += [
        f"jobs_=({jobs_words}); worst=0",
        'for i in "${!pids[@]}"; do wait "${pids[$i]}"; rc=$?; [ $rc -gt $worst ] && worst=$rc',
        f'  echo "$(date -u +%FT%TZ) job ${{jobs_[$i]}} rc=$rc" >> {log}; done',
        f'echo "$(date -u +%FT%TZ) hold end: {what}" >> {log}',
        "exit $worst",
    ]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), OMP_NUM_THREADS=str(a.threads))
    env.pop("GLIDE_COMPILE", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC):%FT%TZ} waiting for lock: {what}\n")
    rc = subprocess.run(["flock", LOCK, "timeout", "-k", "30", str(a.timeout), "bash", "-c",
                         "\n".join(lines)], env=env, cwd=REPO).returncode  # fmt: skip
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC):%FT%TZ} released (rc {rc}): {what}\n")
    return rc


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "grid":
        return grid_main(rest)
    if cmd == "night":
        return night_main(rest)
    if cmd == "hold":
        return hold_main(rest)
    raise SystemExit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
