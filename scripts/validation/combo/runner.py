"""Runs of task COMBO: the four proposed options (decision 0043) with the current and the
symmetric step order (``simulation.step_splitting``, decision 0044), through the earlier
studies' runners (imported, not copied). A study: nothing under ``src/`` changes.

    PYTHONPATH=src python scripts/validation/combo/runner.py realmet OUT --case CASE \
        --arm on4|on3|off --split advect_first|symmetric|turbulence_first --seed S \
        [--hours H] [--dt 60] [--n-substeps N] [--members 16] [--n-particles 20000] [--device cuda] \
        [--prefetch] [--conv-stream production|decoupled]
    PYTHONPATH=src python scripts/validation/combo/runner.py hold OUT NAME JOBFILE [--timeout 1440]
    PYTHONPATH=src python scripts/validation/combo/runner.py smoke-config OUT.yaml --arm A \
        --split S --seed N --output DIR [--bench]
    ALLON_OPTIONS=all PYTHONPATH=src python scripts/validation/allon/allon_plugin.py run \
        scripts/validation/combo/runner.py recip OUT --seed S --cases C[=PAIRS] [...] \
        --pairs AV:TF,SYM:SYM[,xAV:xTF,xAV:TF,...] [--threads 2]

    PYTHONPATH=src python scripts/validation/combo/runner.py outerstep OUT --case C --split S \
        --dt 60|30|15 --seed S [--hours 24] [--stream common|production]     # task OUTERSTEP
    PYTHONPATH=src python scripts/validation/combo/runner.py oscolumn OUT [--cases ...]

``realmet``: A5's real-meteorology runner (``scripts/validation/convergence/run_realmet.py``:
40 levels, 60 s, 32 sub-steps, 16 releases of 20,000 particles, Hanna with the meander,
Emanuel convection, dry-air weighting, trapezoid counting) on the January 2024 store,
with one case of ``CASES`` (one or more receptor-times released together), the arm's
options set explicitly (``on4``: the four; ``on3``: all but the convection option;
``off``: none; ``run_allon.apply_arm``, which also checks the resolved configuration) and
``simulation.step_splitting``. Besides ``run_realmet``'s record it saves each release's
0-40 m footprint per 3-h age bin, ``[release, age, lat, lon]``, to ``--maps`` (scratch),
and records every call of the convection's particle redistribution: how many particles
were eligible, how many moved and how many uniforms it drew from torch's default
generator (0, N or 2N: the only draw on the static path whose count depends on where the
particles are, so a difference between two arms is where their member pairing can be
lost). ``--conv-stream decoupled`` (a study device, off by default; not used unless the
progress file says so) gives the convection its own generator, reseeded at every call from
the run seed and the call's index, so its draws neither depend on nor shift the turbulence
stream; the uniforms are still independent U(0, 1), so no expected value changes.

``hold``: one GPU hold through ``outputs/agents/gpu_hold.sh`` (queue, lock, ``timeout -k 30``); JOBFILE has one
job per line, ``NAME<TAB>COMMAND`` (a shell command, run from the worktree with its
``src`` on ``PYTHONPATH`` and the GPU visible), all started together. Each job's own exit
status is written to ``OUT/gpu_holds.log`` as it ends (captured from ``wait`` on its PID,
before anything else runs); the log also has the hold's start, end and the lock's wait.

``smoke-config``: the CUDA smoke configuration (``configs/smoke_mhd_single_release.yaml``)
with the arm's options and the step order set explicitly, for the compiled runs, the
CPU/CUDA parity and the cost (``--bench``: the benchmark configuration of tasks HALFKICK
and ALLON, ``ab_multisite_perf`` cut to 12 h).

``recip``: the steady reciprocity cases of ``tests/test_reciprocity.py`` through the
test's own procedure (``tr.reciprocity``), backward:forward pairs of arrangements (AV
advect first, TF turbulence first, SYM symmetric; an ``x`` prefix is the planted
``StraddlingStencil`` fault with that arrangement). Run through ``allon_plugin.py run``
with ``ALLON_OPTIONS=all``: the harness builds ``HannaScheme`` directly, so the plugin's
defaults apply (``drift_displacement`` half; the harness has no meander, release streams or
convection, and the plugin's counts show it). One process per seed shares the forward runs
of a regime between its cases. Records as ``step_splitting/runner.py recip``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "allon"))
sys.path.insert(0, str(HERE.parent / "convergence"))

PY = "/home/u6za/chxmr.u6za/code/glide/.venv/bin/python"
GPU_HOLD = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu_hold.sh"
LOCK = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock"
# The January 2024 store, linked individually into this worktree (task rules).
JAN_STORE = str(REPO / "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr")
SMOKE_STORE = str(REPO / "data/era5-arco/EUROPE_*_ERA5-ARCO.zarr")
SCRATCH = Path("/scratch/u6za/chxmr.u6za/COMBO")
OWN_CACHE = SCRATCH / "metcache"
MAPS = SCRATCH / "maps"
READ_CACHES = (
    Path("/scratch/u6za/chxmr.u6za/glide-A5-metcache"),
    Path("/scratch/u6za/chxmr.u6za/CONVFIX/metcache"),
    Path("/scratch/u6za/chxmr.u6za/HALFKICK/met"),
    Path("/scratch/u6za/chxmr.u6za/glide-A5A-SUB-cache/met"),
    Path("/scratch/u6za/chxmr.u6za/CONVDAYS/metcache"),
    Path("/scratch/u6za/chxmr.u6za/SPLITORDER/metcache"),
    Path("/scratch/u6za/chxmr.u6za/ALLON/metcache"),
)

MHD = {"lon": -9.9046, "lat": 53.3267}
TAC = {"lon": 1.1387, "lat": 52.5176}


def _site(where: dict, z: float, start: str) -> dict:
    return {**where, "z": z, "start": start}


# Each case: receptor-times released together in one run (run_realmet.CASE), and its hours.
CASES: dict[str, tuple[dict, int]] = {
    # Part 3: one receptor-time per case, 48 h, each case its own seed.
    "tacn17": ({"TACn": _site(TAC, 185.0, "2024-01-17T06:00:00Z")}, 48),
    "tacn25": ({"TACn": _site(TAC, 185.0, "2024-01-25T06:00:00Z")}, 48),
    "mhd19": ({"MHD": _site(MHD, 10.0, "2024-01-19T13:00:00Z")}, 48),
    "mhd15": ({"MHD": _site(MHD, 10.0, "2024-01-15T13:00:00Z")}, 48),
    "tac10d18": ({"TAC10": _site(TAC, 10.0, "2024-01-18T13:00:00Z")}, 48),
    "mhd25d": ({"MHD": _site(MHD, 10.0, "2024-01-25T13:00:00Z")}, 48),
    # Follow-up (b): stable nights at Tacolneston chosen by a meteorology-only rule (ERA5 at
    # the receptor, 03-06 UTC: sensible heat flux downward at every hour, mean boundary-layer
    # height between the inlet's 185 m and 400 m; of the qualifying nights other than 17 and
    # 25 January, the two with the mean nearest 17 January's 217 m), both inlets, 24 h.
    "tacn29": (
        {
            "TACn": _site(TAC, 185.0, "2024-01-29T06:00:00Z"),
            "TAC10": _site(TAC, 10.0, "2024-01-29T06:00:00Z"),
        },
        24,
    ),  # fmt: skip
    "tacn31": (
        {
            "TACn": _site(TAC, 185.0, "2024-01-31T06:00:00Z"),
            "TAC10": _site(TAC, 10.0, "2024-01-31T06:00:00Z"),
        },
        24,
    ),  # fmt: skip
    # Task NEARREC: the other qualifying nights of COMBO's rule (options-and-step-order.md
    # 4.9b), both inlets released together at 06 UTC, 24 h.
    **{
        f"tacn{d:02d}": (
            {
                "TACn": _site(TAC, 185.0, f"2024-01-{d:02d}T06:00:00Z"),
                "TAC10": _site(TAC, 10.0, f"2024-01-{d:02d}T06:00:00Z"),
            },
            24,
        )
        for d in (5, 11, 14, 16, 18, 19, 27, 28)
    },
    # Task OUTERSTEP: 17 January's night with both inlets, 24 h ("tacn17" has the 185 m one only).
    "os17": (
        {
            "TACn": _site(TAC, 185.0, "2024-01-17T06:00:00Z"),
            "TAC10": _site(TAC, 10.0, "2024-01-17T06:00:00Z"),
        },
        24,
    ),
    # The step-order study's cases, field by field (scripts/validation/step_splitting/
    # runner.py realmet: run_realmet.CASE and CASE_JAN25N, 24 h), for the interaction test
    # against its records.
    "jan17": (
        {
            "MHD": _site(MHD, 10.0, "2024-01-17T13:00:00Z"),
            "TACd": _site(TAC, 185.0, "2024-01-17T13:00:00Z"),
            "TACn": _site(TAC, 185.0, "2024-01-17T06:00:00Z"),
        },
        24,
    ),
    "jan25n": (
        {
            "MHD": _site(MHD, 10.0, "2024-01-25T06:00:00Z"),
            "TACn": _site(TAC, 185.0, "2024-01-25T06:00:00Z"),
        },
        24,
    ),
    # Part 4: the sub-step studies' three receptors (substep/runner.py night), 12 h.
    "sub17n": (
        {
            "TAC185": _site(TAC, 185.0, "2024-01-17T06:00:00Z"),
            "TAC10": _site(TAC, 10.0, "2024-01-17T06:00:00Z"),
            "MHD10": _site(MHD, 10.0, "2024-01-17T06:00:00Z"),
        },
        12,
    ),
    "sub17d": (
        {
            "TAC185": _site(TAC, 185.0, "2024-01-17T12:00:00Z"),
            "TAC10": _site(TAC, 10.0, "2024-01-17T12:00:00Z"),
            "MHD10": _site(MHD, 10.0, "2024-01-17T12:00:00Z"),
        },
        12,
    ),
}
ARMS = {"on4": "on", "on3": "rng+meander+half", "off": "off"}
ABBREV = {"advect_first": "AV", "turbulence_first": "TF", "symmetric": "SYM"}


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


def install_cache(stats: dict) -> None:
    """``run_realmet.install_met_cache`` with the other tasks' caches read only (the same
    key: start time, box, channels, vertical grid, end), then ours; misses go to ours."""

    import torch

    from lpdm.met_reader import ArcoEra5ZarrReader

    OWN_CACHE.mkdir(parents=True, exist_ok=True)
    original = ArcoEra5ZarrReader.fetch_hourly_window
    stats.update({"hits_read_only": 0, "hits_own": 0, "misses": 0, "read_from": {}})

    def cached(self, request):
        levels = np.asarray(self.agl_levels_m, dtype="float64")
        ident = repr((request.spatial, tuple(self.channel_names), levels.tobytes().hex(),
                      str(request.time.end)))  # fmt: skip
        key = hashlib.sha256(ident.encode()).hexdigest()[:12]
        name = f"L{levels.size}_{request.time.start:%Y%m%dT%H%M}_{key}.pt"
        for d in READ_CACHES:
            if (d / name).exists():
                stats["hits_read_only"] += 1
                stats["read_from"][d.name] = stats["read_from"].get(d.name, 0) + 1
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


def install_conv_probe(calls: list, seed: int, decoupled: bool) -> None:
    """Record each call of ``EmanuelReducedConvection._redistribute_particles`` (eligible,
    moved, uniforms drawn from the default generator) and, with ``decoupled``, give it its
    own generator reseeded per call (module docstring)."""

    import torch

    from lpdm.convection import emanuel as E

    orig = E.EmanuelReducedConvection._redistribute_particles

    def probe(*, particles, eligible, generator=None, device=None, **kw):
        n = int(particles.shape[0])
        n_elig = int(eligible.sum().item())
        if decoupled:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed) * 100_003 + 7919 * (len(calls) + 1))
        out, n_moved = orig(
            particles=particles, eligible=eligible, generator=generator, device=device, **kw
        )
        drawn = 0 if n_elig == 0 else (n if n_moved == 0 else 2 * n)
        calls.append({"eligible": n_elig, "moved": int(n_moved),
                      "default_draws": 0 if decoupled else drawn})  # fmt: skip
        return out, n_moved

    E.EmanuelReducedConvection._redistribute_particles = staticmethod(probe)


def realmet(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="runner.py realmet")
    ap.add_argument("out", type=Path)
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--split", choices=list(ABBREV), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hours", type=int, default=None)
    ap.add_argument("--n-substeps", type=int, default=32)
    ap.add_argument("--dt", type=int, default=60, help="outer step, seconds")
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--n-particles", type=int, default=20_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--maps", type=Path, default=MAPS)
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--conv-stream", choices=["production", "decoupled"], default="production")
    ap.add_argument("--tag-suffix", default="", help="appended to the run name (NEARREC)")
    a = ap.parse_args(argv)

    lpdm_path = _assert_worktree_lpdm()
    import run_allon
    import run_realmet as rm

    sites, hours = CASES[a.case]
    hours = a.hours or hours
    rm.STORE = JAN_STORE
    rm.CASE = sites
    arm = ARMS[a.arm]
    stats: dict = {}
    install_cache(stats)
    rm.install_met_cache = lambda _d: stats
    calls: list = []
    install_conv_probe(calls, a.seed, a.conv_stream == "decoupled")
    seen: dict = {}
    run_allon.wrap_build(rm, arm, seen)
    inner_build = rm.build_config

    def build(args, out):
        cfg = inner_build(args, out)
        cfg["simulation"]["step_splitting"] = a.split
        from lpdm.config import RunConfig

        resolved = RunConfig.model_validate(cfg).model_dump(mode="json")
        assert resolved["simulation"]["step_splitting"] == a.split
        seen["resolved"] = resolved
        return cfg

    rm.build_config = build
    base_obs = rm.observables
    tag = (
        f"combo_{a.case}_{a.arm}_{ABBREV[a.split]}"
        + ("" if a.conv_stream == "production" else "_dec")
        + a.tag_suffix
    )

    def observables(store: Path) -> dict:
        import xarray as xr

        out = base_obs(store)
        ds = xr.open_zarr(store)
        fp = ds["footprint"].transpose("release", "time_ago", "z_bin", "latitude", "longitude")
        k0 = int(np.flatnonzero(ds["z_bottom_m"].values == 0.0)[0])
        bins = fp.isel(z_bin=k0).values.astype(np.float32)  # [release, age, lat, lon]
        names = [str(n) for n in ds["site"].values]
        a.maps.mkdir(parents=True, exist_ok=True)
        stem = Path(store).parent.name.removeprefix("run_")
        np.savez_compressed(
            a.maps / f"{stem}.npz", sfc=bins.astype(np.float64).sum(axis=1).astype(np.float32),
            sfc_bins=bins, time_ago_start_h=ds["time_ago_start_hours"].values,
            names=np.asarray(names), lon=ds["longitude"].values, lat=ds["latitude"].values,
        )  # fmt: skip
        res = seen.get("resolved", {})
        out["combo"] = {
            "case": a.case, "arm": a.arm, "split": a.split, "conv_stream": a.conv_stream,
            "options": run_allon._options_of(res),
            "step_splitting": res.get("simulation", {}).get("step_splitting"),
            "sites": sites, "lpdm": lpdm_path, "git_rev": _git_rev(),
            "map_npz": str(a.maps / f"{stem}.npz"), "conv_calls": calls,
            "met_cache": stats,
        }  # fmt: skip
        return out

    rm.observables = observables
    rest = [str(a.out), "--levels", "40", "--seed", str(a.seed), "--hours", str(hours),
            "--dt", str(a.dt), "--n-substeps", str(a.n_substeps), "--members", str(a.members),
            "--n-particles", str(a.n_particles), "--device", a.device, "--tag", tag,
            "--met-cache", str(OWN_CACHE)]  # fmt: skip
    if a.prefetch:
        rest.append("--prefetch")
    t0 = time.time()
    rc = rm.main(rest)
    if a.prefetch:
        print(f"prefetch {a.case}: {stats} in {time.time() - t0:.0f} s", flush=True)
    return rc


def hold(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="runner.py hold")
    ap.add_argument("out", type=Path)
    ap.add_argument("name")
    ap.add_argument("jobfile", type=Path)
    ap.add_argument("--timeout", type=int, default=1440)
    ap.add_argument("--task", default="COMBO", help="label prefix in the shared hold log")
    a = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        raise SystemExit("hold: the GPU is hidden (CUDA_VISIBLE_DEVICES is empty)")
    if a.timeout > 1470:  # the wrapper allows 1500 s; 30 s left for the kill
        raise SystemExit("hold: a hold must stay under 25 minutes")
    jobs = []
    for line in a.jobfile.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, cmd = line.split("\t", 1)
            jobs.append((name.strip(), cmd.strip()))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "logs").mkdir(exist_ok=True)
    log = a.out / "gpu_holds.log"
    names = " ".join(n for n, _ in jobs)
    lines = [f'echo "$(date -u +%FT%TZ) hold {a.name} start: {names}" >> {log}', "pids=()"]
    for name, cmd in jobs:
        jl = a.out / "logs" / f"{a.name}_{name}.log"
        lines.append(f"( {cmd} ) > {jl} 2>&1 & pids+=($!)")
    lines += [
        f"names_=({names})",
        # Each job's own status, from `wait` on its PID, captured before anything else runs.
        'for i in "${!pids[@]}"; do wait "${pids[$i]}"; rc=$?',
        f'  echo "$(date -u +%FT%TZ) hold {a.name} job ${{names_[$i]}} rc=$rc" >> {log}; done',
        f'echo "$(date -u +%FT%TZ) hold {a.name} end" >> {log}',
    ]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC):%FT%TZ} hold {a.name} waiting for lock: {names}\n")
    # Since 21 Dec 16:40 UTC through the shared wrapper (fair node-local queue, then the NFS
    # lock, timeout -k 30, its own log); H1-H3 used flock on the NFS lock directly.
    rc = subprocess.run([GPU_HOLD, str(a.timeout), f"{a.task}-{a.name}", "bash", "-c",
                         "\n".join(lines)], env=env, cwd=REPO).returncode  # fmt: skip
    with log.open("a") as fh:
        fh.write(f"{datetime.now(UTC):%FT%TZ} hold {a.name} released (wrapper rc {rc})\n")
    return rc


def smoke_config(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="runner.py smoke-config")
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--split", choices=list(ABBREV), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args(argv)
    import run_allon
    import yaml

    if a.bench:
        src = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/ALLON/bench/bench_off.yaml")
    else:
        src = REPO / "configs/smoke_mhd_single_release.yaml"
    cfg = yaml.safe_load(src.read_text())
    cfg["io"]["zarr_store"] = SMOKE_STORE
    cfg["io"]["output_uri"] = str(a.output)
    cfg["release"]["seed"] = a.seed
    run_allon.apply_arm(cfg, ARMS[a.arm])
    if a.split != "advect_first":
        cfg["simulation"]["step_splitting"] = a.split
    from lpdm.config import RunConfig

    resolved = RunConfig.model_validate(cfg).model_dump(mode="json")
    opts = run_allon._options_of(resolved)
    want = run_allon.arm_options(ARMS[a.arm])
    for opt, (_p, _k, value) in run_allon.OPTIONS.items():
        assert (opts[opt] == value) == (opt in want), (opt, opts)
    assert resolved["simulation"]["step_splitting"] == a.split
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(f"# task COMBO: {src.name}, arm {a.arm}, {a.split}, seed {a.seed}\n"
                     + yaml.safe_dump(cfg, sort_keys=False))  # fmt: skip
    print(a.out, opts, a.split)
    return 0


def recip(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="runner.py recip")
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--pairs", default="AV:TF,SYM:SYM")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)

    import dataclasses

    import torch

    torch.set_num_threads(a.threads)
    lpdm_path = _assert_worktree_lpdm()
    sys.path.insert(0, str(REPO / "tests"))
    import test_reciprocity as tr

    from lpdm.turbulence import HannaScheme

    for split, ab in ABBREV.items():
        # No drift_displacement here: the plugin's default (half, all four on) applies.
        tr.VARIANTS[f"split_{ab}"] = partial(HannaScheme, step_splitting=split)
        tr.VARIANTS[f"split_x{ab}"] = partial(tr.StraddlingStencil, step_splitting=split)
    a.out.mkdir(parents=True, exist_ok=True)
    for item in a.cases:
        # CASE or CASE=PAIRS (pairs for that case only; else --pairs)
        name, _, own = item.partition("=")
        case = dataclasses.replace(tr.CASES[name], seed=a.seed)
        for pair in (own or a.pairs).split(","):
            b, f = pair.split(":")
            stem = f"{name}_s{a.seed}_b{b}_f{f}"
            if (a.out / f"{stem}.json").exists():
                print(f"{stem}: exists, skipped", flush=True)
                continue
            t0 = time.time()
            res = tr.reciprocity(case, backward_variant=f"split_{b}", forward_variant=f"split_{f}")
            probe = tr.VARIANTS[f"split_{b}"](n_substeps=4)
            extra = {
                "pair": pair, "backward": b, "forward": f,
                "drift_displacement_built": probe.drift_displacement,
                "seconds": round(time.time() - t0, 1), "lpdm": lpdm_path,
                "git_rev": _git_rev(), "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "allon_options": os.environ.get("ALLON_OPTIONS", ""),
                "detects_fault": bool(res.detects_fault),
                "excluded_fraction": float(res.excluded_fraction),
            }  # fmt: skip
            summary = {**res.summary(), "passes": tr._passes(res), **extra}
            summary["case"] = dataclasses.asdict(res.case)
            (a.out / f"{stem}.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
            np.savez_compressed(
                a.out / f"{stem}.npz", backward=res.backward, forward=res.forward,
                tested=res.tested, tested_backward=res.tested_backward,
                tested_forward=res.tested_forward, lo=res.lo, hi=res.hi, sum_lo=res.sum_lo,
                sum_hi=res.sum_hi, z_edges=np.asarray(res.case.grid.z_edges),
            )  # fmt: skip
            keys = ("verdict", "frac_agree", "sum_ratio", "n_tested", "seconds")
            print(stem, json.dumps({k: summary.get(k) for k in keys}), flush=True)
    return 0


NEARREC_OUT = Path("/home/u6za/chxmr.u6za/code/glide/outputs/agents/NEARREC")
NEARREC_SCRATCH = Path("/scratch/u6za/chxmr.u6za/NEARREC")

# Task NEARREC, idealised column cases (``nearrec.column_met`` keywords; release height).
COLUMN_CASES: dict[str, tuple[dict, float]] = {
    "uniform": (dict(h0=217.0), 185.0),
    "uniform_noshear": (dict(h0=217.0, shear=False), 185.0),
    "w_down": (dict(h0=217.0, w0=-0.01), 185.0),
    "w_up": (dict(h0=217.0, w0=0.01), 185.0),
    "grad_up": (dict(h0=217.0, grad_m_per_km=1.0), 185.0),  # h rises downwind
    "grad_down": (dict(h0=217.0, grad_m_per_km=-1.0), 185.0),
    "grad_up_noshear": (dict(h0=217.0, grad_m_per_km=1.0, shear=False), 185.0),
    "h_time": (dict(h0=277.0, h_end=168.0), 185.0),  # 17 Jan's 03 -> 06 UTC at the receptor
    "above_grad_up": (dict(h0=170.0, grad_m_per_km=1.0), 185.0),
    "grad_up_10m": (dict(h0=217.0, grad_m_per_km=1.0), 10.0),
    "grad_up_w_down": (dict(h0=217.0, grad_m_per_km=1.0, w0=-0.01), 185.0),
    # 17 January's regime: the inlet above h at the release (168 m at 06 UTC), h rising
    # backward in time (277 m at 03 UTC, here 4 h earlier at the window start); with h
    # rising downwind (1.3 m per km, about 17 January's U.grad h / U near the path), or
    # with subsidence instead.
    "jan17like": (dict(h0=277.0, h_end=168.0, grad_m_per_km=1.3), 185.0),
    "jan17like_nograd": (dict(h0=277.0, h_end=168.0), 185.0),
    "jan17like_w_down": (dict(h0=277.0, h_end=168.0, w0=-0.005), 185.0),
    # the same with the θ inversion (and the top of the wind ramp) at the lowest h, 168 m,
    # so that the air above h is stably stratified at every time (in the three cases above
    # it is neutral up to 277 m, an unrealistic free troposphere)
    "jan17s": (dict(h0=277.0, h_end=168.0, grad_m_per_km=1.3, theta_h=168.0), 185.0),
    "jan17s_nograd": (dict(h0=277.0, h_end=168.0, theta_h=168.0), 185.0),
    "jan17s_w_down": (dict(h0=277.0, h_end=168.0, w0=-0.005, theta_h=168.0), 185.0),
    "jan17s_grad_down": (dict(h0=277.0, h_end=168.0, grad_m_per_km=-1.3, theta_h=168.0), 185.0),
}


def column(argv: list[str]) -> int:
    """Task NEARREC (2a): the idealised column on the CPU static path, every order (and
    wrapper variants) at 60 s / 32 and 30 s / 16 sub-steps (the same sub-step length),
    paired by seed; ``--check`` compares the wrapper with the unwrapped core bit for bit."""

    ap = argparse.ArgumentParser(prog="runner.py column")
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", nargs="+", default=list(COLUMN_CASES))
    ap.add_argument("--variants", default="AV,SYM,TF")
    ap.add_argument("--steps", default="60:32,30:16")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--n-per", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=5001)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)
    lpdm_path = _assert_worktree_lpdm()
    import nearrec as nr

    a.out.mkdir(parents=True, exist_ok=True)
    if a.check:
        met = nr.column_met(217.0, grad_m_per_km=1.0, w0=-0.01)
        worst = {}
        for var in ("AV", "SYM", "TF"):
            split = nr.BASE_SPLIT[var]
            kw = dict(split=split, dt=60.0, n_substeps=32, hours=0.5, z0=185.0, members=2,
                      n_per=1000, seed=a.seed, trace=1)  # fmt: skip
            x = nr.column_run(met, **kw)["final"]
            y = nr.column_run(met, variant=var, **kw)["final"]
            worst[var] = float(np.abs(x - y).max())
        print("wrapper vs core, largest |difference| after 30 steps:", worst, flush=True)
        (a.out / "check.json").write_text(json.dumps({"worst": worst, "lpdm": lpdm_path,
                                                      "git_rev": _git_rev()}, indent=1))  # fmt: skip
        return 0 if all(v == 0.0 for v in worst.values()) else 1
    for case in a.cases:
        kw_met, z0 = COLUMN_CASES[case]
        met = nr.column_met(**kw_met)
        for spec in a.steps.split(","):
            dt, nsub = (int(s) for s in spec.split(":"))
            stem = f"column_{case}_dt{dt:03d}_n{nsub:03d}_s{a.seed}"
            if (a.out / f"{stem}.json").exists():
                print(stem, "exists, skipped", flush=True)
                continue
            rec = {"case": case, "met": kw_met, "z0": z0, "dt": dt, "n_substeps": nsub,
                   "hours": a.hours, "members": a.members, "n_per": a.n_per, "seed": a.seed,
                   "lpdm": lpdm_path, "git_rev": _git_rev(), "runs": {}}  # fmt: skip
            for var in a.variants.split(","):
                t0 = time.time()
                order = nr.VARIANTS[var]["order"]
                r = nr.column_run(met, split=nr.BASE_SPLIT[order], dt=dt, n_substeps=nsub,
                                  hours=a.hours, z0=z0, members=a.members, n_per=a.n_per,
                                  seed=a.seed, variant=None if var in nr.ORDERS else var)  # fmt: skip
                r.pop("final")
                rec["runs"][var] = r
                tot = np.asarray(r["res_by_hour"]).sum(1).mean()
                print(f"{stem} {var}: 0-40 m residence {tot:.2f} s/particle, mean z end "
                      f"{r['mean_z_end']:.1f} m ({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
            rec["created"] = datetime.now(UTC).isoformat(timespec="seconds")
            (a.out / f"{stem}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0


def nearrec_run(argv: list[str]) -> int:
    """Task NEARREC (2b, 2c): a real-meteorology run (``realmet``) with the step core
    wrapped by ``nearrec.install`` (variant, per-step diagnostics). Records under
    ``NEARREC_OUT/real``, maps and diagnostics under ``NEARREC_SCRATCH``."""

    ap = argparse.ArgumentParser(prog="runner.py nearrec")
    ap.add_argument("out", type=Path)
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hours", type=int, default=4)
    ap.add_argument("--dt", type=int, default=60)
    ap.add_argument("--n-substeps", type=int, default=32)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--n-particles", type=int, default=20_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arm", choices=list(ARMS), default="on4")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--prefetch", action="store_true", help="only fill the met cache (CPU)")
    a = ap.parse_args(argv)
    _assert_worktree_lpdm()
    import nearrec as nr

    # Misses go to this task's cache; COMBO's is read only.
    global OWN_CACHE, READ_CACHES
    READ_CACHES = (*READ_CACHES, OWN_CACHE)
    OWN_CACHE = NEARREC_SCRATCH / "metcache"
    if a.prefetch:
        return realmet([str(a.out), "--case", a.case, "--arm", a.arm, "--split", "advect_first",
                        "--seed", str(a.seed), "--hours", str(a.hours), "--maps",
                        str(NEARREC_SCRATCH / "maps_prefetch"), "--prefetch"])  # fmt: skip
    nr.install(a.variant, diag=a.diag, block=a.n_particles, subset=a.subset)
    split = nr.BASE_SPLIT[nr.VARIANTS[a.variant]["order"]]
    suffix = "" if a.variant in nr.ORDERS else f"_nr{a.variant}"
    maps = NEARREC_SCRATCH / "maps"
    rc = realmet([str(a.out), "--case", a.case, "--arm", a.arm, "--split", split,
                  "--seed", str(a.seed), "--hours", str(a.hours), "--dt", str(a.dt),
                  "--n-substeps", str(a.n_substeps), "--members", str(a.members),
                  "--n-particles", str(a.n_particles), "--device", a.device,
                  "--maps", str(maps), "--tag-suffix", suffix + "_nrw"])  # fmt: skip
    name = (f"realmet_L40_dt{a.dt:03d}_n{a.n_substeps:03d}_p{a.n_particles}x{a.members}"
            f"_h{a.hours}_{a.device}_s{a.seed}_combo_{a.case}_{a.arm}_{ABBREV[split]}"
            f"{suffix}_nrw")  # fmt: skip
    if a.diag:
        (NEARREC_SCRATCH / "diag").mkdir(parents=True, exist_ok=True)
        summary = nr.save(NEARREC_SCRATCH / "diag" / f"{name}.npz")
        print("diagnostics:", summary, flush=True)
    rec_path = a.out / f"{name}.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())
        rec["nearrec"] = {"variant": a.variant, "spec": nr.VARIANTS[a.variant],
                          "diag": a.diag, "wrapper_calls": nr.STATE["calls"]}  # fmt: skip
        rec_path.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    return rc


OUTERSTEP_SCRATCH = Path("/scratch/u6za/chxmr.u6za/OUTERSTEP")


def outerstep_run(argv: list[str]) -> int:
    """Task OUTERSTEP: a real-meteorology run (``realmet``, all four options on) at an outer
    step with sub-steps of 1.875 s, with common random numbers across outer steps
    (``outerstep.install_common_noise``) or, with ``--stream production``, the default
    generator. Runs whose record exists are skipped."""

    ap = argparse.ArgumentParser(prog="runner.py outerstep")
    ap.add_argument("out", type=Path)
    ap.add_argument("--case", choices=list(CASES), required=True)
    ap.add_argument("--split", choices=list(ABBREV), required=True)
    ap.add_argument("--dt", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--n-particles", type=int, default=20_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stream", choices=["common", "production"], default="common")
    ap.add_argument("--prefetch", action="store_true", help="only fill the met cache (CPU)")
    ap.add_argument("--tag-suffix", default="")
    a = ap.parse_args(argv)
    _assert_worktree_lpdm()
    import outerstep as osx

    n_sub = a.dt / osx.SUBSTEP_S
    if n_sub != int(n_sub):
        raise SystemExit(f"--dt {a.dt}: not a whole number of {osx.SUBSTEP_S} s sub-steps")
    # Misses go to this task's cache; the earlier tasks' are read only.
    global OWN_CACHE, READ_CACHES
    READ_CACHES = (*READ_CACHES, OWN_CACHE, NEARREC_SCRATCH / "metcache")
    OWN_CACHE = OUTERSTEP_SCRATCH / "metcache"
    suffix = ("_crn" if a.stream == "common" else "_prod") + a.tag_suffix
    name = (f"realmet_L40_dt{a.dt:03d}_n{int(n_sub):03d}_p{a.n_particles}x{a.members}"
            f"_h{a.hours}_{a.device}_s{a.seed}_combo_{a.case}_on4_{ABBREV[a.split]}"
            f"{suffix}")  # fmt: skip
    path = a.out / f"{name}.json"
    if path.exists():
        print(f"{name}: exists, skipped", flush=True)
        return 0
    if a.stream == "common" and not a.prefetch:
        osx.install_common_noise(a.seed)
        if a.device != "cuda":
            raise SystemExit("the common stream wraps the static (CUDA) step core only")
    rest = [str(a.out), "--case", a.case, "--arm", "on4", "--split", a.split, "--seed",
            str(a.seed), "--hours", str(a.hours), "--dt", str(a.dt), "--n-substeps",
            str(int(n_sub)), "--members", str(a.members), "--n-particles", str(a.n_particles),
            "--device", a.device, "--maps", str(OUTERSTEP_SCRATCH / "maps"),
            "--tag-suffix", suffix]  # fmt: skip
    rc = realmet(rest + (["--prefetch"] if a.prefetch else []))
    if path.exists():
        rec = json.loads(path.read_text())
        if a.stream == "common":  # every step went through the hook
            assert osx.STATE["steps"] == rec["runtime"]["steps"], osx.STATE["steps"]
        rec["outerstep"] = {"stream": a.stream, "hooked_steps": osx.STATE["steps"]}
        path.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    return rc


def oscolumn(argv: list[str]) -> int:
    """Task OUTERSTEP: the idealised column cases (``outerstep.COLUMN_CASES``) on the CPU,
    each order at each outer step, sub-steps of 1.875 s, common random numbers."""

    ap = argparse.ArgumentParser(prog="runner.py oscolumn")
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", nargs="+", default=None)
    ap.add_argument("--splits", default="SYM,AV")
    ap.add_argument("--steps", default="120,60,30,15,7.5,3.75")
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--n-per", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=9901)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--check", action="store_true", help="only check the meander combination")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)
    lpdm_path = _assert_worktree_lpdm()
    import nearrec as nr
    import outerstep as osx

    full = {v: k for k, v in ABBREV.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    if a.check:
        res = osx.check_meander()
        print(json.dumps(res, indent=1), flush=True)
        (a.out / "check_meander.json").write_text(json.dumps(res, indent=1) + "\n")
        return 0
    for case in a.cases or list(osx.COLUMN_CASES):
        kw_met, z0, hours, below = osx.COLUMN_CASES[case]
        met = nr.column_met(**kw_met)
        for ab in a.splits.split(","):
            for dt in (float(x) for x in a.steps.split(",")):
                stem = f"oscolumn_{case}_{ab}_dt{dt:06.2f}_s{a.seed}"
                if (a.out / f"{stem}.json").exists():
                    continue
                r = osx.column_run(met, split=full[ab], dt=dt, hours=hours, z0=z0, below=below,
                                   members=a.members, n_per=a.n_per, seed=a.seed)  # fmt: skip
                rec = {"case": case, "split": ab, "dt": dt, "met": kw_met, "z0": z0,
                       "hours": hours, "below": below, "members": a.members, "n_per": a.n_per,
                       "seed": a.seed, "lpdm": lpdm_path, "git_rev": _git_rev(), "run": r}  # fmt: skip
                (a.out / f"{stem}.json").write_text(json.dumps(rec, indent=1) + "\n")
                means = {b: round(float(np.mean(v)), 3) for b, v in r["residence_s"].items()}
                print(f"{stem}: residence (s) {means}, touched 10 m "
                      f"{r['share_touched_10m']:.3f}, crossed h {r['share_crossed_h']:.3f} "
                      f"({r['seconds']} s)", flush=True)  # fmt: skip
    return 0


def main() -> int:
    cmds = {"realmet": realmet, "hold": hold, "smoke-config": smoke_config, "recip": recip,
            "column": column, "nearrec": nearrec_run, "outerstep": outerstep_run,
            "oscolumn": oscolumn}  # fmt: skip
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        return 2
    return cmds[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
