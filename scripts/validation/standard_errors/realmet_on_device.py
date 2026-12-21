"""A5's real-meteorology case (``run_realmet.py``, unchanged) with the met cache on the device.

    PYTHONPATH=src python scripts/validation/standard_errors/realmet_on_device.py OUT_DIR \\
        --levels 240 --hours 12 --seed S [run_realmet.py options]

Task SECHECK's vertical-grid replicates. A5's 240-level run peaked at 29.5 GB of host memory
(its record), above this task's 20 GB limit, because ``run_realmet.py`` keeps the met windows
in host memory (``memory.met_cache_on_host``). This wrapper sets ``met_cache_on_host: false``
(and so no prefetch thread) for every run it makes, at every grid, so all arms of the
comparison share the setting; it is a memory control, not physics. It also names the January
2024 store explicitly (the only store opened) and adds ``dev`` to the tag.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "convergence"))
import run_realmet  # noqa: E402

STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    original = run_realmet.build_config

    def build_config(args, out):
        cfg = original(args, out)
        cfg["memory"].update(met_cache_on_host=False, met_prefetch=False)
        return cfg

    run_realmet.build_config = build_config
    run_realmet.STORE = STORE
    if "--tag" not in argv:
        argv += ["--tag", "a5dev"]
    return run_realmet.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
