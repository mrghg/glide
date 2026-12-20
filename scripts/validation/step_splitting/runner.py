"""Runs of the step-splitting study (task SPLITORDER; docs/validation/step-splitting.md).

One runner for the two kinds of run, reusing the existing harnesses unchanged; the tables
come from ``analysis.py`` beside it.

    PYTHONPATH=src python scripts/validation/step_splitting/runner.py recip OUT \
        --case convective_surface --seed 1 [--pairs AV:AV,AV:TF,TF:AV,TF:TF,SYM:SYM] \
        [--dt 30] [--drift half|full] [--threads 4] [--check-va DIR]
    PYTHONPATH=src python scripts/validation/step_splitting/runner.py realmet OUT \
        --split advect_first|turbulence_first|symmetric [--case jan17|jan25n] \
        [run_realmet options: --dt, --hours, --members, --n-particles, --device ...] \
        [--maps DIR] [--own-cache DIR]
    PYTHONPATH=src python scripts/validation/step_splitting/runner.py gpu OUT LOG \
        case:split:dt:hours[:seed[:w0]] [...]

``recip``: the steady reciprocity cases of ``tests/test_reciprocity.py`` through the
test's own procedure (``tr.reciprocity``: selection runs, bootstrap, verdict), with the
backward map under one arrangement and the forward map under another (``--pairs``,
backward:forward; AV advect first, TF turbulence first, SYM symmetric). The arrangement
reaches the harness through the scheme's ``step_splitting`` (``tr.run_particles`` applies
it as the runtime's dynamic path does); the forward runs of a variant are computed once
per process and shared by the pairs. Each pair writes ``<name>.json`` (summary, pair,
provenance) and ``<name>.npz`` (both maps, tested cells, 95% ranges) to OUT, as
``scripts/validation/reciprocity/run_cases.py`` does (that file is not changed: another
task edits it). ``--check-va DIR`` compares the forward TF map at the receptor row with
the A6TABLE review's ``cf_VA_<case>_s<seed>_<drift>.npy`` (its hand-reordered forward
run), bit for bit.

``realmet``: A5's real-meteorology run (``scripts/validation/convergence/run_realmet.py``,
imported: its configuration, receptors, observables) with ``simulation.step_splitting``
set, ``--case jan17`` (its three receptor-hours on 17 January 2024) or ``jan25n`` (a
stable night at TAC: Mace Head 10 m and Tacolneston 185 m, 06:00-07:00 UTC 25 January 2024).
Besides the record it saves each member's 0-40 m footprint summed over ages, ``[member,
lat, lon]``, and per age bin, ``[member, age, lat, lon]``, to ``--maps`` (scratch). Met windows are read from the read-only caches in
``READ_CACHES`` when there, else from the store into ``--own-cache``.

``gpu``: several realmet runs side by side in one hold of the shared GPU lock (``flock``
+ ``timeout``, the hold under 25 minutes), each run's end appended to LOG.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ABBREV = {"AV": "advect_first", "TF": "turbulence_first", "SYM": "symmetric"}
GPU_LOCK = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock")
READ_CACHES = (
    Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache"),
    Path("/scratch/u6za/chxmr.u6za/CONVDAYS/metcache"),
)
OWN_CACHE = Path("/scratch/u6za/chxmr.u6za/SPLITORDER/metcache")
JAN_STORE = (
    "/home/u6za/chxmr.u6za/code/glide/data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
)


def _assert_worktree_lpdm() -> str:
    import lpdm

    path = str(Path(lpdm.__file__).resolve())
    if not path.startswith(str(REPO / "src") + "/"):
        raise SystemExit(f"lpdm imported from {path}, not from {REPO / 'src'}")
    return path


def _git_rev() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


# --------------------------------------------------------------------------- reciprocity


def recip(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="runner.py recip")
    ap.add_argument("out", type=Path)
    ap.add_argument("--case", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pairs", default="AV:AV,AV:TF,TF:AV,TF:TF,SYM:SYM")
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--drift", choices=["full", "half"], default="half")
    ap.add_argument("--n-substeps", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check-va", type=Path, default=None)
    a = ap.parse_args(argv)

    import torch

    torch.set_num_threads(a.threads)
    lpdm_path = _assert_worktree_lpdm()
    sys.path.insert(0, str(REPO / "tests"))
    import test_reciprocity as tr

    from lpdm.turbulence import HannaScheme

    a.out.mkdir(parents=True, exist_ok=True)
    case = dataclasses.replace(tr.CASES[a.case], seed=a.seed)
    if a.n_substeps is not None:
        case = dataclasses.replace(case, n_substeps=a.n_substeps)
    if a.dt is not None:
        n_steps = round(case.n_steps * case.dt / a.dt)
        if abs(n_steps * a.dt - case.n_steps * case.dt) > 1e-6:
            raise SystemExit(f"--dt {a.dt} does not divide the case's {case.n_steps * case.dt} s")
        case = dataclasses.replace(case, dt=a.dt, n_steps=n_steps)
    for abbrev, split in ABBREV.items():
        tr.VARIANTS[f"split_{abbrev}"] = partial(
            HannaScheme, drift_displacement=a.drift, step_splitting=split
        )
    suffix = f"{a.drift}" + ("" if a.dt is None else f"_dt{a.dt:g}")
    if a.n_substeps is not None:
        suffix += f"_n{a.n_substeps}"
    rr = case.receptor_row
    for pair in a.pairs.split(","):
        b, f = pair.split(":")
        name = f"{a.case}_s{a.seed}_{suffix}_b{b}_f{f}"
        if (a.out / f"{name}.json").exists():
            print(f"{name}: exists, skipped", flush=True)
            continue
        t0 = time.time()
        res = tr.reciprocity(case, backward_variant=f"split_{b}", forward_variant=f"split_{f}")
        extra = {
            "pair": pair,
            "backward_split": ABBREV[b],
            "forward_split": ABBREV[f],
            "drift_displacement": a.drift,
            "seconds": round(time.time() - t0, 1),
            "lpdm": lpdm_path,
            "git_rev": _git_rev(),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if a.check_va is not None and f == "TF":
            va = a.check_va / f"cf_VA_{a.case}_s{a.seed}_{a.drift}.npy"
            if va.exists() and a.dt is None and a.n_substeps is None:
                cf = tr.forward_contributions(case, f"split_{f}")[:, :, rr, :].numpy()
                extra["forward_TF_equals_review_cf_VA"] = bool(np.array_equal(cf, np.load(va)))
        summary = {**res.summary(), "passes": tr._passes(res), **extra}
        summary["case"] = dataclasses.asdict(res.case)
        (a.out / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
        np.savez_compressed(
            a.out / f"{name}.npz", backward=res.backward, forward=res.forward,
            tested=res.tested, tested_backward=res.tested_backward,
            tested_forward=res.tested_forward, lo=res.lo, hi=res.hi, sum_lo=res.sum_lo,
            sum_hi=res.sum_hi, z_edges=np.asarray(res.case.grid.z_edges),
        )  # fmt: skip
        keys = ("verdict", "frac_agree", "sum_ratio", "n_tested", "seconds")
        print(name, json.dumps({k: summary.get(k) for k in keys}), flush=True)
        if "forward_TF_equals_review_cf_VA" in extra:
            print(f"  forward TF == review cf_VA: {extra['forward_TF_equals_review_cf_VA']}")
    return 0


# --------------------------------------------------------------------------- real met

CASE_JAN25N = {
    "MHD": {"lon": -9.9046, "lat": 53.3267, "z": 10.0, "start": "2024-01-25T06:00:00Z"},
    "TACn": {"lon": 1.1387, "lat": 52.5176, "z": 185.0, "start": "2024-01-25T06:00:00Z"},
}


def install_layered_cache(read_dirs: tuple[Path, ...], own: Path) -> dict:
    """``run_realmet.install_met_cache`` with read-only directories searched first: a
    window is keyed exactly as there (start time, box, channels, vertical grid), read from
    the first directory that holds it, else from the store and saved under ``own``."""

    import hashlib

    import torch

    from lpdm.met_reader import ArcoEra5ZarrReader

    own.mkdir(parents=True, exist_ok=True)
    original = ArcoEra5ZarrReader.fetch_hourly_window
    stats = {"hits": 0, "misses": 0, "read_from": {}}

    def cached(self, request):
        levels = np.asarray(self.agl_levels_m, dtype="float64")
        ident = repr((request.spatial, tuple(self.channel_names), levels.tobytes().hex(),
                      str(request.time.end)))  # fmt: skip
        key = hashlib.sha256(ident.encode()).hexdigest()[:12]
        fname = f"L{levels.size}_{request.time.start:%Y%m%dT%H%M}_{key}.pt"
        for d in (*read_dirs, own):
            if (d / fname).exists():
                stats["hits"] += 1
                stats["read_from"][str(d)] = stats["read_from"].get(str(d), 0) + 1
                return torch.load(d / fname, weights_only=False)
        stats["misses"] += 1
        window = original(self, request)
        tmp = (own / fname).with_suffix(f".tmp{id(window)}")
        torch.save(window, tmp)
        tmp.replace(own / fname)
        return window

    ArcoEra5ZarrReader.fetch_hourly_window = cached
    return stats


def realmet(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="runner.py realmet")
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=list(ABBREV.values()), required=True)
    ap.add_argument("--case", choices=["jan17", "jan25n"], default="jan17")
    ap.add_argument("--maps", type=Path, default=Path("/scratch/u6za/chxmr.u6za/SPLITORDER/maps"))
    ap.add_argument("--own-cache", type=Path, default=OWN_CACHE)
    ap.add_argument("--zero-w", action="store_true",
                    help="set the resolved vertical wind to zero in every met window "
                    "read (after the cache, which keeps the true windows)")  # fmt: skip
    a, rest = ap.parse_known_args(argv)

    lpdm_path = _assert_worktree_lpdm()
    sys.path.insert(0, str(REPO / "scripts" / "validation" / "convergence"))
    import run_realmet as rm

    rm.STORE = (
        JAN_STORE  # the January 2024 store only (absolute: the data are in the main checkout)
    )
    if a.case == "jan25n":
        rm.CASE = CASE_JAN25N
    split = a.split
    tag = {"advect_first": "AV", "turbulence_first": "TF", "symmetric": "SYM"}[split]
    tag = f"{a.case}_{tag}"
    orig_build = rm.build_config

    def build_config(args, out):
        cfg = orig_build(args, out)
        cfg["simulation"]["step_splitting"] = split
        return cfg

    rm.build_config = build_config

    def install_met_cache(_dir):
        stats = install_layered_cache(READ_CACHES, a.own_cache)
        if a.zero_w:
            from dataclasses import replace

            from lpdm.met_reader import ArcoEra5ZarrReader

            layered = ArcoEra5ZarrReader.fetch_hourly_window

            def zero_w(self, request):
                window = layered(self, request)
                i = window.channel_names.index("w")
                start, end = window.hour_start.clone(), window.hour_end.clone()
                start[i] = 0.0
                end[i] = 0.0
                return replace(window, hour_start=start, hour_end=end)

            ArcoEra5ZarrReader.fetch_hourly_window = zero_w
        return stats

    rm.install_met_cache = install_met_cache
    orig_observables = rm.observables
    a.maps.mkdir(parents=True, exist_ok=True)

    def observables(store: Path) -> dict:
        import xarray as xr

        ds = xr.open_zarr(store)
        fp = ds["footprint"].transpose("release", "time_ago", "z_bin", "latitude", "longitude")
        k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
        bins = fp.isel(z_bin=k0).values.astype(np.float32)  # [release, time_ago, lat, lon]
        sfc = bins.astype(np.float64).sum(axis=1)
        names = [str(n) for n in ds["site"].values]
        out = orig_observables(store)
        out["lpdm"] = lpdm_path
        out["step_splitting"] = split
        out["zero_w"] = bool(a.zero_w)
        stem = store.parent.name.removeprefix("run_")
        np.savez_compressed(
            a.maps / f"{stem}.npz", sfc=sfc.astype(np.float32), sfc_bins=bins,
            time_ago_start_h=ds["time_ago_start_hours"].values, names=np.asarray(names),
            lon=ds["longitude"].values, lat=ds["latitude"].values,
        )  # fmt: skip
        return out

    rm.observables = observables
    if "--met-cache" not in rest:
        rest += ["--met-cache", str(a.own_cache)]
    if "--tag" not in rest:
        rest += ["--tag", tag]
    return rm.main([str(a.out), *rest])


def gpu(argv: list[str]) -> int:
    """Several realmet runs, one after another, in ONE hold of the shared GPU lock
    (``flock`` + ``timeout -k 30 1440``: the whole hold under 25 minutes), each run's
    start and end appended to LOG. A spec is ``case:split:dt:hours``."""

    if len(argv) < 3:
        raise SystemExit("usage: runner.py gpu OUT LOG case:split:dt:hours [...]")
    out, log, specs = Path(argv[0]), Path(argv[1]), argv[2:]
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} requested: {specs}\n")
    cmd = ["flock", str(GPU_LOCK), "timeout", "-k", "30", "1440", sys.executable, __file__,
           "hold-inner", str(out), str(log), *specs]  # fmt: skip
    rc = subprocess.run(cmd, env=env).returncode
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} hold end rc={rc}: {specs}\n")
    return rc


def hold_inner(argv: list[str]) -> int:
    """The runs of one hold, all at once (the eager GPU step is launch-bound, so runs
    side by side share the device well), one CPU thread each."""

    out, log, specs = Path(argv[0]), Path(argv[1]), argv[2:]
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} hold start\n")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    procs = []
    for spec in specs:
        # case:split:dt:hours[:seed[:w0]]; a seed or the w0 variant gets its own maps
        case, split, dt, hours, *more = spec.split(":")
        maps = "maps" + "".join(f"_s{m}" if k == 0 else f"_{m}" for k, m in enumerate(more))
        cmd = [sys.executable, __file__, "realmet", str(out), "--case", case, "--split", split,
               "--dt", dt, "--hours", hours, "--device", "cuda",
               "--maps", str(out / maps)]  # fmt: skip
        if more:
            cmd += ["--seed", more[0]]
        if more[1:] == ["w0"]:
            # the run name does not carry the variant: give w0 runs a seed of their own
            cmd += ["--zero-w"]
        elif more[1:]:
            raise SystemExit(f"unknown variant in {spec!r}")
        procs.append((spec, time.time(), subprocess.Popen(cmd, env=env)))
    rc_all = 0
    for spec, t0, proc in procs:
        rc = proc.wait()
        rc_all = rc_all or rc
        with log.open("a") as fh:
            fh.write(f"{datetime.now(UTC).isoformat(timespec='seconds')}   run {spec} rc={rc} "
                     f"{time.time() - t0:.0f} s\n")  # fmt: skip
    return rc_all


# --------------------------------------------------------------------------- cost


def cost(argv: list[str]) -> int:
    """Wall time of the production step (Hanna, 32 sub-steps, static path, CPU) per
    arrangement, in the reciprocity column, the arrangements interleaved, repeated."""

    ap = argparse.ArgumentParser(prog="runner.py cost")
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--static", choices=["on", "off"], default="on")
    a = ap.parse_args(argv)

    import torch

    torch.set_num_threads(a.threads)
    lpdm_path = _assert_worktree_lpdm()
    sys.path.insert(0, str(REPO / "tests"))
    import test_step_splitting as ts

    from lpdm.turbulence import HannaScheme

    gen = torch.Generator().manual_seed(5)
    p0 = ts._start(a.n, gen)
    times: dict[str, list[float]] = {k: [] for k in ABBREV}
    for rep in range(a.repeats + 1):  # the first round warms up and is dropped
        for abbrev, split in ABBREV.items():
            scheme = HannaScheme(n_substeps=32, drift_displacement="half", step_splitting=split)
            torch.manual_seed(7)
            t0 = time.perf_counter()
            ts._run(scheme, p0, a.steps, 60.0, forward=False, static=a.static == "on")
            if rep:
                times[abbrev].append((time.perf_counter() - t0) / a.steps)
    rec = {
        "n_particles": a.n, "steps": a.steps, "repeats": a.repeats, "threads": a.threads,
        "static": a.static, "seconds_per_step": times,
        "mean": {k: float(np.mean(v)) for k, v in times.items()},
        "se": {k: float(np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in times.items()},
        "ratio_to_AV": {k: float(np.mean(np.array(v) / np.array(times["AV"])))
                        for k, v in times.items()},
        "lpdm": lpdm_path, "git_rev": _git_rev(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in ("mean", "se", "ratio_to_AV")}))
    return 0


def main() -> int:
    cmds = {"recip": recip, "realmet": realmet, "gpu": gpu, "hold-inner": hold_inner,
            "cost": cost}  # fmt: skip
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        return 2
    return cmds[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
