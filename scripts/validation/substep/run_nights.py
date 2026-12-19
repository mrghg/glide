"""Task A5a item 4: A5's real-meteorology sub-step comparison on other stable nights.

    PYTHONPATH=src python scripts/validation/substep/run_nights.py OUT_DIR --night 2024-01-25 \\
        [--n-substeps N] [--hours 12] [--members 16] [--seed 42] [--met-cache DIR [--prefetch]]

The physics, configuration and observables are those of
``scripts/validation/convergence/run_realmet.py`` (task A5; imported, not copied): the
January 2024 EUROPE ERA5 store (named explicitly, the only store opened), 40 levels,
Δt = 60 s, Hanna with meander, Emanuel convection, dry-air weighting, trapezoid counting,
``--members`` independent releases of 20,000 particles per site. Only the receptors differ:
three sites released 06:00-07:00 UTC on the given night (``SITES``), followed back
``--hours`` hours. The nights were chosen by the rule in dev/agent/progress/A5A-SUB.md
(fixed before any run).

``--half-kick`` (diagnostic only; eager runs) imports ``halfkick_plugin``, which patches
``GPUEngine`` for this process so that each sub-step moves the particle with w' − ½Δ·D
(both sub-step paths call the patched methods), and adds ``hk`` to the tag; the number of
adjusted displacement calls is printed at exit.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "convergence"))
sys.path.insert(0, str(HERE))
import run_realmet  # noqa: E402

SITES = {
    "TAC185": {"lon": 1.1387, "lat": 52.5176, "z": 185.0},
    "TAC10": {"lon": 1.1387, "lat": 52.5176, "z": 10.0},
    "MHD10": {"lon": -9.9046, "lat": 53.3267, "z": 10.0},
}
STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--night" not in argv:
        raise SystemExit("--night YYYY-MM-DD is required")
    i = argv.index("--night")
    night = argv[i + 1]
    del argv[i : i + 2]
    tag_extra = ""
    if "--half-kick" in argv:
        argv.remove("--half-kick")
        import atexit

        import halfkick_plugin

        atexit.register(
            lambda: print(f"half kick: adjusted {halfkick_plugin._count['adjusted']} calls")
        )
        tag_extra = "hk"
    run_realmet.STORE = STORE
    run_realmet.CASE = {k: {**v, "start": f"{night}T06:00:00Z"} for k, v in SITES.items()}
    if "--tag" not in argv:
        argv += ["--tag", "night" + night.replace("-", "") + tag_extra]
    if "--levels" not in argv:
        argv += ["--levels", "40"]
    return run_realmet.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
