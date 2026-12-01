"""Tables of task RERUN: the moving-h reciprocity runs and the HXREC near case,
new (v0-physics candidate) against old.

    python scripts/validation/reciprocity/rerun_tables.py a6 DIR[,DIR ...] [DIR[,DIR ...] ...]
    python scripts/validation/reciprocity/rerun_tables.py hx NEW_DIR --old OLD_DIR [OLD_DIR ...]

``a6`` reads the ``<case>_n<N>_s<S>.json`` summaries that ``run_moving_h.py``
writes (one table per argument, a comma-separated set of map directories) and prints the docs/VALIDATION.md §3 table (agree, sum with its 95% range,
verdict) and the mean surface-sum excess per sub-step count (moving, steady
control, pooled), with the noise of a mean from the per-run bootstrap ranges
(each run's 95% range read as ±1.96σ), for the new runs and for each old
directory. The PULSE tables come from ``run_pulse.py --table``.

``hx`` reads ``run_hx.py`` JSONs: the new runs (production start, i.e. decision
0037's random start) and, from the old directories, the runs with the zero start
(``eulerian_release`` false, made before 0037) and with the Eulerian-release
diagnostic; per patch and count, each backward against the forward of its own
directory set, and the new forward against the old, and the new backward change
against 64 paired by (device, seed) (``run_hx.paired_change``).

All these HX records predate the ``backward_start`` provenance field (FREEZE2),
which ``run_hx._load`` requires, so they are read here by ``_legacy_load`` and
labelled by where they came from: ``eulerian_release`` false means the zero start
in the old (pre-0037) directories and the production random start in the new
one (the RERUN runs went through ``lpdm.main._run`` at a73716b, which has 0037).
A record that does carry provenance is refused here: tabulate it with
``run_hx.py --table``.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tests"))

CASES = (
    ("moving_h_surface", "surface receptor"),
    ("moving_h_entrained", "entrained receptor"),
    ("steady_moving_h_surface", "control, met held steady: surface"),
)


def _a6_runs(dirs: list[Path]) -> dict[tuple[str, int, int], dict]:
    out = {}
    for case, _ in CASES:
        for p in sorted(q for d in dirs for q in d.glob(f"{case}_n*_s*.json")):
            n, s = p.stem[len(case) + 2 :].split("_s")
            out[(case, int(n), int(s))] = json.loads(p.read_text())
    return out


def _verdict(r: dict) -> str:
    if r["verdict"] == "pass":
        return "pass"
    if r["verdict"] != "fail":
        return r["verdict"]
    why = []
    if r["frac_agree"] < 0.9:
        why.append("cells")
    if not r["sum_ok"]:
        why.append("sum")
    return f"fail ({', '.join(why)})"


def a6_table(dirs: list[Path]) -> str:
    runs = _a6_runs(dirs)
    lines = ["| Run | Sub-steps | Seed | Agree | Sum (95% range) | Plan criteria |",
             "| --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for case, label in CASES:
        first = True
        for (c, n, s), r in sorted(runs.items()):
            if c != case:
                continue
            lo, hi = r["sum_range_rel"]
            rng = f"±{hi:.3f}" if abs(lo + hi) < 0.0015 else f"{lo:+.3f}, {hi:+.3f}"
            cells = "" if r["n_tested"] == 34 else f" ({r['n_tested']} cells)"
            lines.append(f"| {label if first else ''} | {n} | {s} | {r['frac_agree']:.3f}{cells} "
                         f"| {r['sum_ratio']:.3f} ({rng}) | {_verdict(r)} |")  # fmt: skip
            first = False
    lines += ["", "| Sub-steps | surface, moving | surface, steady | pooled | fails / runs |",
              "| --- | --- | --- | --- | --- |"]  # fmt: skip
    for n in sorted({k[1] for k in runs}):

        def excess(cases, n=n):
            rs = [r for (c, m, _), r in runs.items() if m == n and c in cases]
            if not rs:
                return "—"
            e = np.array([r["sum_ratio"] - 1 for r in rs])
            sig = np.array([(r["sum_range_rel"][1] - r["sum_range_rel"][0]) / 3.92 for r in rs])
            return f"{e.mean():+.2%} ± {np.sqrt((sig**2).sum()) / len(rs):.2%} ({len(rs)})"

        fails = [r for (c, m, _), r in runs.items() if m == n and r["verdict"] != "pass"]
        total = [r for (c, m, _), r in runs.items() if m == n]
        lines.append(
            f"| {n} | {excess({'moving_h_surface'})} | {excess({'steady_moving_h_surface'})} | "
            f"{excess({'moving_h_surface', 'steady_moving_h_surface'})} | {len(fails)} / {len(total)} |"
        )
    lines += ["", "Row ratios (backward/forward over each source row's tested cells, mean over seeds):",
              ""]  # fmt: skip
    for case, label in CASES:
        for n in sorted({k[1] for k in runs if k[0] == case}):
            rr = [r["row_ratios"] for (c, m, _), r in sorted(runs.items()) if c == case and m == n]
            arr = np.array([[np.nan if v is None else v for v in row] for row in rr], dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(arr, axis=0)
            vals = " ".join("—" if np.isnan(v) else f"{v:.3f}" for v in mean)
            lines.append(f"- {label}, {n}: {vals}")
    return "\n".join(lines)


def _legacy_load(dirs: list[Path], eulerian: bool) -> list[dict]:
    """The pre-provenance runs under ``dirs`` whose backward ``eulerian_release``
    flag is ``eulerian`` (module docstring for what the flag meant)."""

    out = []
    for d in dirs:
        for p in sorted(d.glob("n*_s*.json")):
            r = json.loads(p.read_text())
            if "provenance" in r:
                raise ValueError(f"{p}: has provenance; use run_hx.py --table")
            if bool(r["args"].get("eulerian_release", False)) == eulerian:
                out.append(r)
    return out


def hx_table(new: Path, old: list[Path]) -> str:
    import run_hx as rh

    def near(runs):
        return [r for r in runs if r["args"].get("case", "far") == "near"
                and not r["args"].get("shift") and not r["args"].get("fwd_shift")
                and not r["args"].get("dt")]  # fmt: skip

    new_runs = near(_legacy_load([new], False))
    old_zero, old_eul = near(_legacy_load(old, False)), near(_legacy_load(old, True))
    counts = sorted({int(r["args"]["n_substeps"]) for r in new_runs})

    def by_n(runs, side, patch, n):
        return rh.pooled([r for r in runs if int(r["args"]["n_substeps"]) == n], side, patch, "500")

    def rel(a, b):
        if a is None or b is None:
            return "—"
        d = a["mean"] / b["mean"] - 1
        return f"{d:+.2%} ± {(1 + d) * np.hypot(a['se'] / a['mean'], b['se'] / b['mean']):.2%}"

    def ppb(e):
        return (
            "—"
            if e is None
            else f"{e['mean'] * 1e9:.3f} ± {e['se'] * 1e9:.3f} ({e['n'] / 1e6:.1f} M)"
        )

    lines = []
    for patch in ("upwind", "downwind"):
        lines += [f"### {patch} patch", "",
                  "| sub-steps | B, random start (new) | F (new) | (B − F)/F new | F (old) "
                  "| F new vs old | (B₀ − F)/F old, zero start | (B_E − F)/F old, Eulerian start |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for n in counts:
            b, f = by_n(new_runs, "backward", patch, n), by_n(new_runs, "forward", patch, n)
            fo = by_n(old_zero, "forward", patch, n)
            b0, be = by_n(old_zero, "backward", patch, n), by_n(old_eul, "backward", patch, n)
            lines.append(f"| {n} | {ppb(b)} | {ppb(f)} | {rel(b, f)} | {ppb(fo)} | {rel(f, fo)} "
                         f"| {rel(b0, fo)} | {rel(be, fo)} |")  # fmt: skip
        if 64 in counts:
            for n in counts:
                if n == 64:
                    continue
                b, b64 = by_n(new_runs, "backward", patch, n), by_n(new_runs, "backward", patch, 64)
                lines.append(f"\nB {n} vs 64 (new, unpaired): {rel(b, b64)}")
                lines.append(f"\nB {rh.paired_change(new_runs, patch, n, 64)['text']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    kind, rest = argv[0], argv[1:]
    if kind == "a6":
        for d in rest:
            print(f"## {d}\n\n{a6_table([Path(p) for p in d.split(',')])}\n")
        return 0
    if kind == "hx":
        i = rest.index("--old")
        print(hx_table(Path(rest[0]), [Path(p) for p in rest[i + 1 :]]))
        return 0
    raise SystemExit(f"unknown table {kind}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
