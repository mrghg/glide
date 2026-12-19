"""Task SECHECK: seed replicates of the real-meteorology sub-step comparison, run in a pool.

    PYTHONPATH=src python scripts/validation/standard_errors/run_seeds.py OUT_DIR \\
        JOB [JOB ...] [--slots 3] [--met-cache DIR] [--checkout DIR] [--log FILE]

A JOB ``a5:LEVELS:SEED`` is instead one run of A5's own case (``run_realmet.py``, 17 Jan:
MHD and TAC 185 m at 13 UTC, TAC 185 m at 06 UTC) at 32 sub-steps, 12 h back, on the
``LEVELS`` grid, through ``realmet_on_device.py`` (met cache on the device; see there).

Each JOB is ``NIGHT:N_SUBSTEPS:SEED`` (for example ``2024-01-19:128:119100``) and is one run
of the existing runner ``scripts/validation/substep/run_nights.py`` (A5a item 4; itself
``scripts/validation/convergence/run_realmet.py`` with the three 06 UTC receptors TAC 185 m,
TAC 10 m and MHD 10 m, 16 members x 20,000 particles each, 40 levels, Δt = 60 s, 12 h back,
eager, on the GPU). Nothing about the run is changed here except ``--seed``: the configuration,
batch layout and observables are those of the seed-42 records it is compared with.

At most ``--slots`` runs at once (about 5 GB host memory each), longest first; a job whose
record already exists in OUT_DIR is skipped. Every run uses ``--checkout``'s ``src`` (default:
this checkout) through ``PYTHONPATH``, so a run of another branch (for example the half-kick
option) needs only that checkout. Meant to be called under the shared GPU lock, e.g.

    flock outputs/agents/gpu.lock timeout -k 30 1440 python .../run_seeds.py ...

Seeds. Release ``i`` of a run with seed ``s`` draws its release times from a generator seeded
with ``s + i`` (48 releases here), so two runs whose seeds differ by less than 48 share release
streams (seed 43 reuses 47 of seed 42's). Replicate seeds must differ from each other and from
42 by at least 48; ``seed_for`` gives this task's rule (distinct for every night and replicate,
so the cases of different nights share no random numbers either).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
N_RELEASES = 48  # 3 sites x 16 members


def seed_for(night: str, replicate: int) -> int:
    """This task's replicate seed: 100000 + 1000·day + 100·replicate (replicate 1-9).

    Seeds are 100 apart (> 48 releases), distinct across nights and replicates, and far from
    42, 43, 1042 and 2042 (the seeds of the earlier records)."""

    day = int(night[-2:])
    if not 1 <= replicate <= 9:
        raise ValueError("replicate must be 1-9")
    return 100_000 + 1000 * day + 100 * replicate


def record_name(night: str, n: int, seed: int, tag: str = "") -> str:
    t = "night" + night.replace("-", "") + tag
    return f"realmet_L40_dt060_n{n:03d}_p20000x16_h12_cuda_s{seed}_{t}"


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--met-cache", type=Path, default=None)
    ap.add_argument("--checkout", type=Path, default=REPO)
    ap.add_argument("--extra", default="", help="extra arguments for run_nights.py")
    ap.add_argument("--tag", default="", help="suffix of the record tag (e.g. hk)")
    ap.add_argument("--log", type=Path, default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    logf = a.log or a.out / "gpu_holds.log"

    def log(msg: str) -> None:
        line = f"{stamp()} {msg}"
        print(line, flush=True)
        with open(logf, "a") as fh:
            fh.write(line + "\n")

    todo = []
    for j in a.jobs:
        night, n, seed = j.split(":")
        seed = int(seed)
        if night == "a5":
            name = f"realmet_L{n}_dt060_n032_p20000x16_h12_cuda_s{seed}_a5dev"
            # grids: keep the command-line order (240, 40, 240, 40), so a 240-level run (about
            # 10 GB of host memory) runs beside a 40-level one, not beside another 240
            cost = 1_000_000 - len(todo)
        else:
            n = int(n)
            name = record_name(night, n, seed, a.tag)
            cost = n
        if (a.out / f"{name}.json").exists():
            log(f"skip {name} (record exists)")
            continue
        todo.append((night, n, seed, name, cost))
    todo.sort(key=lambda t: -t[4])  # longest first
    env = dict(os.environ, PYTHONPATH=str(a.checkout / "src"), OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2")  # fmt: skip
    env.pop("GLIDE_COMPILE", None)
    script = a.checkout / "scripts" / "validation" / "substep" / "run_nights.py"
    log(f"hold start: {len(todo)} runs, slots {a.slots}, checkout {a.checkout}")
    running: list[tuple[str, subprocess.Popen, float]] = []
    rc_all = 0
    while todo or running:
        while todo and len(running) < a.slots:
            # at most one fine-grid run at once (about 10 GB of host memory each)
            fine = any("_L240_" in r[0] or "_L160_" in r[0] for r in running)
            pick = next((i for i, t in enumerate(todo)
                         if not (fine and t[0] == "a5" and int(t[1]) >= 160)), None)  # fmt: skip
            if pick is None:
                break
            night, n, seed, name, _ = todo.pop(pick)
            if night == "a5":
                cmd = [sys.executable, str(HERE / "realmet_on_device.py"), str(a.out),
                       "--levels", str(n), "--n-substeps", "32", "--hours", "12",
                       "--device", "cuda", "--seed", str(seed), "--family", "secheck_grid"]  # fmt: skip
            else:
                cmd = [sys.executable, str(script), str(a.out), "--night", night,
                       "--n-substeps", str(n), "--hours", "12", "--device", "cuda",
                       "--seed", str(seed)]  # fmt: skip
            if a.met_cache:
                cmd += ["--met-cache", str(a.met_cache)]
            if a.extra:
                cmd += a.extra.split()
            logfh = open(a.out / f"{name}.log", "w")  # noqa: SIM115 (closed with the process)
            p = subprocess.Popen(cmd, stdout=logfh, stderr=subprocess.STDOUT, env=env,
                                 cwd=a.checkout)  # fmt: skip
            log(f"start {name} pid {p.pid}")
            running.append((name, p, time.time()))
        time.sleep(5)
        for item in list(running):
            name, p, t0 = item
            if p.poll() is not None:
                log(f"done {name} rc {p.returncode} after {time.time() - t0:.0f} s")
                rc_all = rc_all or p.returncode
                running.remove(item)
    log("hold end")
    return rc_all


if __name__ == "__main__":
    raise SystemExit(main())
