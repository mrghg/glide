"""The particle runs of the vertical-grid studies (tasks A5A-GRID and CONVFIX): A5's
real-meteorology grid run (``scripts/validation/convergence/run_realmet.py``,
unchanged) with one variant, on the January 2024 store only. One run, or a sweep of
runs, each in its own hold of the shared GPU lock. Analysis: ``analysis.py``.

    PYTHONPATH=src python scripts/validation/grid_sensitivity/run_grid.py OUT_DIR \
        --variant V [--levels N | --levels-file F --grid-name G] [--case janDD] \
        [--seed S] [--own-cache DIR] [run_realmet options, e.g. --prefetch]
    PYTHONPATH=src python scripts/validation/grid_sensitivity/run_grid.py sweep OUT_DIR LOG_DIR \
        [--case C] [--seed S] [--own-cache DIR] V:LEVELS[+V:LEVELS ...] [V:file=GRID.json ...]

Variants:

- ``closure``: production;
- ``ref40``: the free-troposphere closure's fields from the 40-level grid,
  interpolated to the run's grid (private hook ``HannaScheme._ft_fields_override``);
- ``const``: K = 0.1 m2 s-1, T_L = 100 s above the boundary layer (same hook);
- ``noconv``: production with ``convection.scheme: none``;
- ``convfix``: production with ``convection.emanuel.mass_consistent_layers: true``
  (task CONVFIX);
- ``diag240``: ``convfix`` with the per-column cloud diagnosis (fires, m_b, cloud base and
  top) taken from the matching 240-level window, base and top at the nearest level
  (task CONVDAYS's diagnosis swap, ``reference_diagnosis_column_state``; test-only
  wrapper, no configuration key); ``diag240rule``: the same values with the scheme's own
  first-level-above rule; ``diag240mb``: the run's own diagnosis with the 240-level m_b;
- ``cloudht``: ``convfix`` with ``convection.emanuel.cloud_level_assignment: interpolated``
  (task CLOUDHT: cloud base and top at their interpolated positions, partial cells);
  ``cloudhtskip``: the same with ``interpolated_skip`` (partial cells, the default's top
  search from the first level above the LCL level);
- ``cellconv``: placement only (task A5A-GRID's private switch, removed by task
  CONVFIX; its records stay, and the run needs main at 0d98143).

``--case janDD`` moves the three releases to DD January 2024 (same hours; ``jan19`` is
task CONVFIX's extra case, the others task CONVDAYS's) and adds ``_janDD`` to the record
name. ``--seed S`` (default 42) is passed to the run and replaces ``s42`` in the name.

In a sweep, jobs joined by ``+`` (``closure:40+convfix:40``) run at the same time in
one hold, each with ``--threads`` CPU threads (task CONVDAYS: 40-level runs only, for
host memory); a job may carry its own case and seed, ``noconv:40@jan15%1042``.

The met windows come from A5's cache (read only); a window not there is read from
the store and saved under ``--own-cache`` (never into A5's directory). ``--ro-cache DIR``
(repeatable; task CLOUDHT) adds other agents' caches, read only, looked up after A5's and
before ``--own-cache``. The variant, the case, the reference windows used and the store are
added to the record.

A sweep runs each job or ``+`` group as ``flock <lock> timeout -k 30 1500 run_grid.py ...``
(one hold per job or group, under 25 minutes), skips a job whose record exists, and appends every
hold's start and end to ``LOG_DIR/holds.log`` (formerly ``sweep.sh``). With ``--gpu-hold
SCRIPT`` (task CLOUDHT) each hold goes through that script instead
(``SCRIPT 1500 LABEL bash -c ...``, the shared node's fair queue) and no lock is taken here.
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
# Task CONVFIX's met cache (19 January), read only, for the diag240 reference windows.
CONVFIX_CACHES = [Path("/scratch/u6za/chxmr.u6za/CONVFIX/metcache")]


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


def reference_diagnosis_column_state(
    cache_dirs: list[Path], levels: int, stats: dict, mode: str = "nearest", load=None
):
    """A wrapper of ``EmanuelReducedConvection.column_state`` (task CONVDAYS): the run's
    own diagnosis with parts of the per-column cloud diagnosis taken from the matching
    ``levels``-level cached window (the same scheme configuration and ``t_alpha``).

    ``mode``:
    - ``"nearest"`` (variant ``diag240``): ``fires`` and ``m_b`` from the reference; its
      cloud base (LCL) and top (LNB) mapped to the run's *nearest* level by height. Where
      that puts the LNB at or below the LCL, the LNB goes one level above it. Note: this
      changes the level-assignment rule too (the scheme takes the first level above the
      LCL, and the first level above it with B <= 0; task CONVDAYS review 2).
    - ``"rule"`` (variant ``diag240rule``): ``fires`` and ``m_b`` from the reference, the
      scheme's own rule for base and top: the run's own LCL index (the LCL pressure is the
      same on both grids, the parcel being level 0 at 0 m) and, for the top, the first
      run level at or above the reference's buoyancy crossing (midpoint of its last
      buoyant level and its LNB; at least one level above the LCL).
    - ``"mb"`` (variant ``diag240mb``): the run's own ``fires``, LCL and LNB, with the
      reference m_b where both grids fire (the run's own m_b where only the run fires).

    CAPE, the buoyancy excess and the cloud depth are taken from the reference in the first
    two modes but nothing downstream uses them. The run's profiles, layer pressures,
    detrainment and placement are unchanged. ``load(time_start)`` returns the reference
    window (default: the cached window of ``levels`` levels). Test-only: no
    configuration key."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    if mode not in ("nearest", "rule", "mb"):
        raise ValueError(f"unknown mode {mode}")
    original = EmanuelReducedConvection.column_state
    held: dict = {}  # the last reference window by start time

    def default_load(t0):
        path = find_window(cache_dirs, levels, t0)
        stats["windows"].append(path.name)
        return torch.load(path, weights_only=False)

    loader = load or default_load

    def column_state(self, met_window, *, t_alpha, device, dtype):
        own = original(self, met_window, t_alpha=t_alpha, device=device, dtype=dtype)
        t0 = met_window.metadata.time_start
        if t0 not in held:
            ref_window = loader(t0)
            lon_r, lon_m = np.asarray(ref_window.metadata.lon), np.asarray(met_window.metadata.lon)
            lat_r, lat_m = np.asarray(ref_window.metadata.lat), np.asarray(met_window.metadata.lat)
            if (lon_r.shape != lon_m.shape or lat_r.shape != lat_m.shape
                    or not np.allclose(lon_r, lon_m) or not np.allclose(lat_r, lat_m)
                    or ref_window.metadata.time_end != met_window.metadata.time_end):  # fmt: skip
                raise RuntimeError("reference window does not match the run's window")
            held.clear()
            held[t0] = ref_window
        ref = original(self, held[t0], t_alpha=t_alpha, device=device, dtype=dtype)
        stats["calls"] += 1
        stats["fires_ref"] += int(ref.fires.sum())
        stats["fires_own"] += int(own.fires.sum())
        if mode == "mb":
            both = own.fires & ref.fires
            m_b = torch.where(both, ref.m_b.to(own.m_b.dtype), own.m_b)
            stats["mb_ratio_sum"] = stats.get("mb_ratio_sum", 0.0) + float(
                ref.m_b[both].sum() / own.m_b[both].sum().clamp(min=1e-30)
            )
            return own._replace(m_b=m_b)
        h_ref = ref.height_m.to(own.height_m.dtype)
        n_ref, n_own = h_ref.shape[1], own.height_m.shape[1]

        def ref_height(i_ref: torch.Tensor) -> torch.Tensor:
            return h_ref.gather(1, i_ref.clamp(0, n_ref - 1).unsqueeze(1))  # [C, 1]

        if mode == "nearest":

            def to_own(i_ref: torch.Tensor) -> torch.Tensor:
                i = (own.height_m - ref_height(i_ref)).abs().argmin(dim=1)
                return torch.where(i_ref >= 0, i, i_ref)

            i_lcl, i_lnb = to_own(ref.i_lcl), to_own(ref.i_lnb)
        else:  # "rule": the scheme's own first-level-above assignment
            i_lcl = own.i_lcl
            # The reference's B <= 0 crossing lies between its last buoyant level and its
            # LNB: take the midpoint, and the first run level at or above it.
            z_top = 0.5 * (ref_height(ref.i_lnb - 1) + ref_height(ref.i_lnb))
            above = own.height_m >= z_top - 1e-3  # [C, Z_own]
            first = torch.where(above.any(dim=1), above.float().argmax(dim=1),
                                torch.full_like(i_lcl, n_own - 1))  # fmt: skip
            i_lnb = torch.where(ref.i_lnb >= 0, first, ref.i_lnb)
        valid = i_lcl >= 0
        bump = ref.fires & valid & (i_lnb <= i_lcl)
        i_lnb = torch.where(bump, (i_lcl + 1).clamp(max=n_own - 1), i_lnb)
        fires = ref.fires & valid & (i_lnb > i_lcl)
        stats["lnb_bumped"] += int(bump.sum())
        stats["dropped"] += int((ref.fires & ~fires).sum())
        return own._replace(
            i_lcl=i_lcl,
            i_lnb=i_lnb,
            cape=ref.cape.to(own.cape.dtype),
            dtv_lcl_plus_1=ref.dtv_lcl_plus_1.to(own.dtv_lcl_plus_1.dtype),
            cloud_depth_m=ref.cloud_depth_m.to(own.cloud_depth_m.dtype),
            fires=fires,
            m_b=torch.where(fires, ref.m_b, torch.zeros_like(ref.m_b)).to(own.m_b.dtype),
        )

    return column_state


def install_two_level_cache(a5: Path, own: Path, read_only: list[Path] | None = None) -> dict:
    """``run_realmet.install_met_cache`` with A5's directory read only: the same key,
    looked up in A5's cache first, then in the ``read_only`` directories (task CLOUDHT), then
    in ours; misses are written to ours."""

    import torch

    from lpdm.met_reader import ArcoEra5ZarrReader

    own.mkdir(parents=True, exist_ok=True)
    original = ArcoEra5ZarrReader.fetch_hourly_window
    stats = {"hits_a5": 0, "hits_own": 0, "misses": 0}
    if read_only:
        stats["hits_ro"] = 0

    def cached(self, request):
        levels = np.asarray(self.agl_levels_m, dtype="float64")
        ident = repr((request.spatial, tuple(self.channel_names), levels.tobytes().hex(),
                      str(request.time.end)))  # fmt: skip
        key = hashlib.sha256(ident.encode()).hexdigest()[:12]
        name = f"L{levels.size}_{request.time.start:%Y%m%dT%H%M}_{key}.pt"
        if (a5 / name).exists():
            stats["hits_a5"] += 1
            return torch.load(a5 / name, weights_only=False)
        for ro in read_only or ():
            if (ro / name).exists():
                stats["hits_ro"] += 1
                return torch.load(ro / name, weights_only=False)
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
# CONVFIX, chosen by the rule in dev/agent/progress/CONVFIX.md (``analysis.py pick-case``);
# task CONVDAYS's days by the rule in dev/agent/progress/CONVDAYS.md (``pick-days``).
# Days 3-31 keep the 48 h back inside the January store.
CASES = {
    f"jan{d:02d}": {"MHD": f"2024-01-{d:02d}T13:00:00Z", "TACd": f"2024-01-{d:02d}T13:00:00Z",
                    "TACn": f"2024-01-{d:02d}T06:00:00Z"}
    for d in range(3, 32)
}  # fmt: skip
TAGS = {"closure": "", "ref40": "ftref40", "const": "ftconst", "noconv": "noconv",
        "cellconv": "cellconv", "convfix": "convfix", "diag240": "convfix_diag240",
        "diag240rule": "convfix_diag240rule", "diag240mb": "convfix_diag240mb",
        "cloudht": "convfix_cloudht", "cloudhtskip": "convfix_cloudhtskip"}  # fmt: skip


LOCK = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/gpu.lock"
VENV_PY = "/home/u6za/chxmr.u6za/code/glide/.venv/bin/python"


def record_name(variant: str, levels: str, case: str = "jan17", seed: int = 42) -> str:
    name = f"L{Path(levels[5:]).stem}" if levels.startswith("file=") else f"L{levels}"
    tag = TAGS[variant]
    if case != "jan17":
        tag = f"{tag}_{case}" if tag else case
    return f"realmet_{name}_dt060_n032_p20000x16_h48_cuda_s{seed}{'_' + tag if tag else ''}.json"


def sweep(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="a sweep of runs, one hold per job or job group")
    ap.add_argument("out", type=Path)
    ap.add_argument("logs", type=Path)
    ap.add_argument("jobs", nargs="+",
                    help="VARIANT:LEVELS or VARIANT:file=GRID.json; join with + to share a hold")  # fmt: skip
    ap.add_argument("--case", choices=tuple(CASES), default="jan17")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--own-cache", type=Path, default=OWN_CACHE)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ro-cache", type=Path, action="append", default=[],
                    help="read-only met cache, after A5's (repeatable; task CLOUDHT)")  # fmt: skip
    ap.add_argument("--gpu-hold", type=Path, default=None,
                    help="take each hold through this script (gpu_hold.sh), not flock")  # fmt: skip
    args = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        raise SystemExit(
            "sweep: the GPU is hidden (CUDA_VISIBLE_DEVICES is empty); the runs need it"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    repo = HERE.parents[2]
    holds = args.logs / "holds.log"
    for group in args.jobs:
        cmds, labels = [], []
        for job in group.split("+"):
            job, _, seed = job.partition("%")  # per-job seed: closure:40@jan15%1042
            job, _, case = job.partition("@")  # per-job case
            case, seed = case or args.case, int(seed) if seed else args.seed
            if case not in CASES:
                raise SystemExit(f"sweep: unknown case {case}")
            suffix = ("" if case == "jan17" else f"_{case}") + ("" if seed == 42 else f"_s{seed}")
            variant, levels = job.split(":", 1)
            rec = args.out / record_name(variant, levels, case, seed)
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
            label += suffix
            log = args.logs / f"run_{variant}_{label}.log"
            cmds.append(
                f"cd {repo} && PYTHONPATH={repo}/src OMP_NUM_THREADS={args.threads} "
                f"timeout -k 30 1500 {VENV_PY} {HERE / 'run_grid.py'} {args.out} "
                f"--variant {variant} {extra} --case {case} --seed {seed} "
                f"--own-cache {args.own_cache}"
                + "".join(f" --ro-cache {d}" for d in args.ro_cache)
                + f" > {log} 2>&1"
            )
            labels.append(f"{variant} {label}")
        if not cmds:
            continue
        what = " + ".join(labels)
        if len(cmds) == 1:
            body = f"{cmds[0]}; rc=$?"
        else:  # one hold, the runs side by side
            body = (
                " ".join(f"( {c} ) &" for c in cmds)
                + " rc=0; for j in $(jobs -p); do wait $j || rc=$?; done"
            )
        inner = (
            f'echo "$(date -u +%FT%TZ) hold start: {what}" >> {holds}; {body}; '
            f'echo "$(date -u +%FT%TZ) hold end: {what} rc=$rc" >> {holds}'
        )
        with holds.open("a") as fh:
            fh.write(f"{subprocess.check_output(['date', '-u', '+%FT%TZ'], text=True).strip()} "
                     f"waiting for lock: {what}\n")  # fmt: skip
        if args.gpu_hold is None:
            subprocess.run(["flock", LOCK, "bash", "-c", inner], check=False)
        else:  # the node's fair queue (task CLOUDHT); it logs to gpu_holds_all.log too
            label = "grid:" + "+".join(lab.replace(" ", "_") for lab in labels)
            subprocess.run([str(args.gpu_hold), "1500", label, "bash", "-c", inner], check=False)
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
    ap.add_argument("--ro-cache", type=Path, action="append", default=[],
                    help="read-only met cache, after A5's (repeatable; task CLOUDHT)")  # fmt: skip
    ap.add_argument("--levels-file", type=Path, default=None,
                    help="JSON list of AGL heights (m): an explicit grid, named by --grid-name")  # fmt: skip
    ap.add_argument("--grid-name", default=None)
    ap.add_argument("--case", choices=tuple(CASES), default="jan17",
                    help="receptor date janDD: jan17 (the study), jan19 (CONVFIX), others (CONVDAYS)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=42, help="the run's seed (release seeds seed + i)")
    args, rest = ap.parse_known_args(argv)
    rest = [*rest, "--seed", str(args.seed)]
    common.assert_worktree_lpdm()
    run_realmet.STORE = JAN_STORE
    stats = install_two_level_cache(A5_CACHE, args.own_cache, args.ro_cache)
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
    diag: dict = {}
    if args.variant.startswith(
        "diag240"
    ):  # task CONVDAYS: the option on, the 240-level cloud diagnosis
        from lpdm.convection.emanuel import EmanuelReducedConvection

        diag = {"windows": [], "calls": 0, "fires_ref": 0, "fires_own": 0, "lnb_bumped": 0,
                "dropped": 0}  # fmt: skip
        EmanuelReducedConvection.column_state = reference_diagnosis_column_state(
            [A5_CACHE, args.own_cache, *CONVFIX_CACHES],
            240,
            diag,
            mode={"diag240": "nearest", "diag240rule": "rule", "diag240mb": "mb"}[args.variant],
        )
    if args.variant in (
        "convfix",
        "diag240",
        "diag240rule",
        "diag240mb",
        "cloudht",
        "cloudhtskip",
    ):  # convection.emanuel.mass_consistent_layers on
        prev_fix = run_realmet.build_config
        emanuel = {"mass_consistent_layers": True}
        if args.variant == "cloudht":  # task CLOUDHT
            emanuel["cloud_level_assignment"] = "interpolated"
        if args.variant == "cloudhtskip":  # task CLOUDHT, the review's variant
            emanuel["cloud_level_assignment"] = "interpolated_skip"

        def build_config_convfix(a, out):
            cfg = prev_fix(a, out)
            cfg["convection"] = {"scheme": "emanuel_reduced", "emanuel": dict(emanuel)}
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
    written: list[Path] = []  # this run's record (not the newest file: runs may share OUT)
    write_record = common.write_record

    def write_record_seen(path, rec):
        written.append(Path(path))
        return write_record(path, rec)

    common.write_record = write_record_seen
    rc = run_realmet.main(rest)
    common.write_record = write_record
    if rc == 0 and "--prefetch" not in rest:
        rec_path = written[-1]
        rec = json.loads(rec_path.read_text())
        rec["a5a_grid"] = {"variant": args.variant, "store": JAN_STORE, "case": args.case,
                           "seed": args.seed,
                           "met_cache": stats, "reference_windows": sorted(set(used)),
                           "ro_caches": [str(d) for d in args.ro_cache],
                           "levels_file": str(args.levels_file) if args.levels_file else None,
                           "convection": seen.get("convection"),
                           "vertical_levels": seen.get("vertical_levels")}  # fmt: skip
        if diag:
            rec["a5a_grid"]["diagnosis_swap"] = dict(diag, windows=sorted(set(diag["windows"])))
        common.write_record(rec_path, rec)
        print(
            f"{rec_path.name}: variant {args.variant}, cache {stats}, "
            f"{len(set(used))} reference windows",
            flush=True,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
