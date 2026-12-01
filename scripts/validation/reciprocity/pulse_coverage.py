"""How many backward particles reach the PULSE source in the pulse.

    PYTHONPATH=src python scripts/validation/reciprocity/pulse_coverage.py OUT_DIR \
        [--n-substeps N] [--n-back N] [--members K]

Runs the PULSE backward case through ``lpdm.main._run`` with
``lpdm.main._deposit_trapezoid_node`` wrapped (for the run only), the deposit
the default ``trapezoid`` runtime makes once per step node. At each node a
particle is flagged when it is in the source patch's 0–40 m cells and a half
step it is active in there (the one before the node or the one after it) has
ages overlapping the pulse; the flags are a union by particle over the run.
Prints the number and fraction of backward particles so flagged (the forward
count is in ``run_pulse.py``'s ``forward_n_reaching``).

The hook counts the node deposits it sees, and the script stops if a run made
none (``endpoint`` deposition, or a renamed deposit function), so a hook that
was never called cannot read as zero particles reaching the source.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_pulse as tp  # noqa: E402

import lpdm.main as lm  # noqa: E402


class HookNotCalled(RuntimeError):
    """The run made no ``_deposit_trapezoid_node`` call, so nothing was counted."""


@dataclass
class _Tally:
    """Per target, the union of flagged particles of each batch (keyed by its
    gridder), and the node deposits intercepted."""

    targets: dict[str, tp.PulseCase]
    hits: dict[str, dict[int, torch.Tensor]] = field(default_factory=dict)
    calls: int = 0
    gridders: dict = field(default_factory=dict)

    def flag(self, case: tp.PulseCase, xyz, engine, before, after) -> torch.Tensor:
        """Particles in the case's source patch (0–40 m) at this node whose active
        half before or after the node overlaps the pulse in age (ages from the
        receptor window's end, which all members share)."""

        lon = engine.frame.lon_from_x(xyz[:, 0])
        lat = engine.frame.lat_from_y(xyz[:, 1])
        in_patch = (
            (xyz[:, 2] >= 0.0) & (xyz[:, 2] < 40.0)
            & (lon >= case.source_lon[0]) & (lon < case.source_lon[1])
            & (lat >= case.source_lat[0]) & (lat < case.source_lat[1])
        )  # fmt: skip
        a0 = case.receptor_t[1] - case.emission_t[1]
        a1 = case.receptor_t[1] - case.emission_t[0]
        in_pulse = torch.zeros_like(in_patch)
        for half in (before, after):
            if half is not None:
                in_pulse |= half.mask & (half.age_s < a1) & (half.age_s + half.half_s > a0)
        return in_patch & in_pulse

    def reaching(self) -> dict[str, int]:
        if self.calls == 0:
            raise HookNotCalled(
                "no _deposit_trapezoid_node call was intercepted: nothing was counted "
                "(is the run's deposition `trapezoid`?)"
            )
        return {
            name: sum(int(h.sum()) for h in self.hits.get(name, {}).values())
            for name in self.targets
        }


def run_coverage(
    out: Path,
    targets: dict[str, tp.PulseCase] | None = None,
    *,
    case: tp.PulseCase = tp.PULSE,
    **run_kw,
) -> dict[str, int]:
    """Run the backward case (``tp.backward_run`` keywords) with the node deposit
    wrapped, and return the number of particles reaching each target's source in
    its pulse (``targets`` default: the case itself). Raises ``HookNotCalled`` when
    the run made no node deposit."""

    tally = _Tally(targets or {"pulse": case})
    original = lm._deposit_trapezoid_node
    in_node = [False]

    def node(gridder, *args, **kw):
        # At a met-window-edge node the function calls itself (through the module
        # global, so this wrapper) once per half: count on the outer call only.
        if in_node[0]:
            return original(gridder, *args, **kw)
        tally.calls += 1
        tally.gridders[id(gridder)] = gridder  # held, so no later batch reuses its id
        for name, target in tally.targets.items():
            hit = tally.flag(target, kw["xyz"], kw["engine"], kw["before"], kw["after"])
            per_batch = tally.hits.setdefault(name, {})
            key = id(gridder)
            per_batch[key] = per_batch[key] | hit if key in per_batch else hit.clone()
        in_node[0] = True
        try:
            return original(gridder, *args, **kw)
        finally:
            in_node[0] = False

    lm._deposit_trapezoid_node = node
    try:
        tp.backward_run(case, out, **run_kw)
    finally:
        lm._deposit_trapezoid_node = original
    return tally.reaching()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-substeps", type=int, default=16)
    ap.add_argument("--n-back", type=int, default=25_000)
    ap.add_argument("--members", type=int, default=4)
    args = ap.parse_args(argv)
    counts = run_coverage(
        args.out / f"bwd_n{args.n_substeps}", n_particles=args.n_back,
        n_members=args.members, seed=77, n_substeps=args.n_substeps,
    )  # fmt: skip
    n = args.n_back * args.members
    k = counts["pulse"]
    row = {"n_substeps": args.n_substeps, "backward_particles": n, "reaching_source": k,
           "fraction": k / n, "lpdm": lm.__file__}  # fmt: skip
    print(json.dumps(row), flush=True)
    (args.out / f"coverage_n{args.n_substeps}.json").write_text(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
