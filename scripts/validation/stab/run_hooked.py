"""Task STAB: one CPU run with the read-only stability hook (and optional fixed f).

    PYTHONPATH=<worktree>/src .venv/bin/python scripts/validation/stab/run_hooked.py \
        <config.yaml> <out dir> [--set key=value ...] [--fix-f 1e-4] [--no-hook]

Writes the effective config to ``<out dir>.yaml``, installs the hook (diagnostics to
``<out dir>/stab_hook/``), then runs ``lpdm.main`` in this process on the CPU. The run
refuses to start unless lpdm is imported from the first PYTHONPATH entry. ``--fix-f``
replaces the Coriolis parameter in the Hanna scheme by a constant (FLEXPART's 1e-4
s-1): a test-only switch for the paired f comparison; nothing else changes.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fix-f", type=float, default=None)
    ap.add_argument("--no-hook", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out.with_suffix(".yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    import lpdm

    src = os.environ.get("PYTHONPATH", "").split(os.pathsep)[0]
    assert src and lpdm.__file__.startswith(src), (lpdm.__file__, src)
    print(f"lpdm from {lpdm.__file__}; config {cfg_path}", flush=True)

    import stab_hook

    if not args.no_hook:
        stab_hook.install(out / "stab_hook")
    if args.fix_f is not None:
        stab_hook.fix_coriolis(args.fix_f)
        print(f"STAB: Coriolis parameter fixed at {args.fix_f} s-1", flush=True)
    sys.argv = ["lpdm.main", "--config", str(cfg_path), "--device", "cpu", "--output-uri", str(out)]
    runpy.run_module("lpdm.main", run_name="__main__")


if __name__ == "__main__":
    main()
