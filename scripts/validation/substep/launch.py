"""Run a JSONL file of ``column.RunSpec`` specs, ``--jobs`` at a time, one thread each.

    PYTHONPATH=src python scripts/validation/substep/launch.py SPECS.jsonl OUT_DIR PARTICLE_DIR \\
        [--jobs 20]

Each spec's name is ``name`` in its JSON line (removed before it reaches ``RunSpec``); the
summary goes to OUT_DIR/<name>.json and the per-particle arrays to PARTICLE_DIR/<name>.pt. A
spec whose summary already exists is skipped, so a launch can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def n_harness() -> int:
    """Harness processes of this checkout now running (every launch, not only this one)."""

    out = subprocess.run(["pgrep", "-f", str(HERE / "column.py")], capture_output=True, text=True)
    return len(out.stdout.split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("particles", type=Path)
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument(
        "--max-total",
        type=int,
        default=0,
        help="also wait while this many harness processes (any launch) run",
    )
    a = ap.parse_args()
    todo = []
    for line in a.specs.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        name = d.pop("name")
        if not (a.out / f"{name}.json").exists():
            todo.append((name, d))
    # Longest first (sub-steps x steps x particles), so the pool drains evenly.
    todo.sort(key=lambda t: -t[1]["n_substeps"] * t[1]["hours"] * t[1]["n_particles"])
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    running: list[tuple[str, subprocess.Popen]] = []
    a.out.mkdir(parents=True, exist_ok=True)
    logs = a.out / "logs"
    logs.mkdir(exist_ok=True)
    while todo or running:
        while todo and len(running) < a.jobs and (not a.max_total or n_harness() < a.max_total):
            name, d = todo.pop(0)
            log = open(logs / f"{name}.log", "w")  # noqa: SIM115 (closed with the process)
            p = subprocess.Popen([sys.executable, str(HERE / "column.py"), json.dumps(d),
                                  str(a.out / f"{name}.json"), str(a.particles / f"{name}.pt")],
                                 stdout=log, stderr=subprocess.STDOUT, env=env)  # fmt: skip
            print(f"start {name} pid {p.pid}", flush=True)
            running.append((name, p))
        time.sleep(5)
        for name, p in list(running):
            if p.poll() is not None:
                print(f"done {name} rc {p.returncode}", flush=True)
                running.remove((name, p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
