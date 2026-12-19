"""Run the reciprocity cases and their companions and save the results.

    .venv/bin/python scripts/validation/reciprocity/run_cases.py OUT_DIR \
        [--cases NAME ...] [--teeth VARIANT ...] [--n-substeps N] [--seed S] \
        [--scheme-option KEY=VALUE ...] [--expect-src DIR]
    .venv/bin/python scripts/validation/reciprocity/run_cases.py --table DIR [DIR ...]
    .venv/bin/python scripts/validation/reciprocity/run_cases.py --paired BASE_DIR OTHER_DIR

Each case of ``tests/test_reciprocity.py::CASES`` is run through the test's own
procedure (``reciprocity``); each companion (``TEETH_CASES``) with its mutation.
For every run the script writes ``<name>.json`` (the summary the test asserts on,
the case, the timings, the ``lpdm`` that ran and its provenance) and
``<name>.npz`` (both maps, the tested cells and the 95% noise ranges) to OUT_DIR,
and prints one line per run. CPU only; about 5 minutes per case at the test's
counts on 8 threads (more on a loaded node).

``--scheme-option KEY=VALUE`` passes an extra ``HannaScheme`` constructor keyword
to every variant, in both directions (for an option that is off by default, e.g.
``drift_displacement=half``); it is recorded in the JSON. ``--expect-src`` refuses
to run unless ``lpdm`` is imported from under DIR (the shared venv is an editable
install of another checkout).

``--table`` reads the JSONs of one or more output directories and prints one row
per run (selected cells, tested, agree, sum with its 95% range, verdict) and, per
case, the seed-to-seed mean, standard deviation and range of the agreement
fraction and the sum ratio, and how many seeds pass. ``--paired`` matches the runs
of two directories by case and seed and prints the paired differences (OTHER −
BASE) of the agreement fraction and the sum ratio, with their mean, standard
deviation and standard error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity as tr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402

_RUN_NAME = re.compile(r"^(?P<case>.+?)(?:_n(?P<n>\d+))?(?:_s(?P<seed>\d+))?$")


def _save(out: Path, name: str, res: tr.Result, extra: dict) -> None:
    summary = {**res.summary(), "passes": tr._passes(res), **extra}
    summary["case"] = dataclasses.asdict(res.case)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    np.savez_compressed(
        out / f"{name}.npz", backward=res.backward, forward=res.forward, tested=res.tested,
        tested_backward=res.tested_backward, tested_forward=res.tested_forward, lo=res.lo, hi=res.hi, sum_lo=res.sum_lo, sum_hi=res.sum_hi,
        z_edges=np.asarray(res.case.grid.z_edges),
    )  # fmt: skip
    print(name, json.dumps({k: summary[k] for k in ("verdict", "frac_agree", "sum_ratio",
                                                    "sum_range_rel", "n_tested",
                                                    "n_selected_backward",
                                                    "n_selected_forward", "passes")}),
          flush=True)  # fmt: skip


def _parse_options(items: list[str]) -> dict[str, object]:
    opts: dict[str, object] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--scheme-option wants KEY=VALUE, got {item!r}")
        try:
            opts[key] = json.loads(value)
        except json.JSONDecodeError:
            opts[key] = value
    return opts


def _load(dirs: list[Path]) -> list[dict]:
    """Run records (``<name>.json``) of the directories, each with its case name,
    sub-step count and seed (read from the record) and its directory."""

    out = []
    for d in dirs:
        for p in sorted(d.glob("*.json")):
            r = json.loads(p.read_text())
            if "frac_agree" not in r or "case" not in r:
                continue
            m = _RUN_NAME.match(p.stem)
            r["_name"] = m.group("case") if m else p.stem
            r["_seed"] = int(r["case"].get("seed", 0))
            r["_n"] = int(r["case"].get("n_substeps", 0))
            r["_dir"] = str(d)
            out.append(r)
    return out


def _fmt_sum(r: dict) -> str:
    lo, hi = r["sum_range_rel"] or (float("nan"), float("nan"))
    return f"{r['sum_ratio']:.4f} ({lo:+.3f}, {hi:+.3f})"


def table(dirs: list[Path]) -> None:
    runs = _load(dirs)
    print("| Case | Sub-steps | Seed | Selected bwd / fwd | Tested | Agree | Sum (95% range) "
          "| Excluded | Verdict |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in sorted(runs, key=lambda r: (r["_name"], r["_n"], r["_seed"])):
        print(f"| {r['_name']} | {r['_n']} | {r['_seed']} | {r['n_selected_backward']} / "
              f"{r['n_selected_forward']} | {r['n_tested']} | {r['frac_agree']:.4f} | "
              f"{_fmt_sum(r)} | {r['excluded_fraction']:.3f} | {r['verdict']} |")  # fmt: skip
    print()
    print("| Case | Sub-steps | Seeds | Agree mean ± sd (min–max) | Sum ratio mean ± sd "
          "(min–max) | Mean sum half-range | Pass |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- |")
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["_name"], r["_n"]), []).append(r)
    for (name, n), rs in sorted(groups.items()):
        a = np.array([r["frac_agree"] for r in rs])
        s = np.array([r["sum_ratio"] for r in rs])
        half = np.mean([0.5 * (r["sum_range_rel"][1] - r["sum_range_rel"][0]) for r in rs])
        sd_a = a.std(ddof=1) if a.size > 1 else float("nan")
        sd_s = s.std(ddof=1) if s.size > 1 else float("nan")
        npass = sum(r["verdict"] == "pass" for r in rs)
        print(f"| {name} | {n} | {len(rs)} | {a.mean():.4f} ± {sd_a:.4f} ({a.min():.3f}–"
              f"{a.max():.3f}) | {s.mean():.4f} ± {sd_s:.4f} ({s.min():.4f}–{s.max():.4f}) | "
              f"±{half:.4f} | {npass}/{len(rs)} |")  # fmt: skip


def paired(base: Path, other: Path) -> None:
    b = {(r["_name"], r["_n"], r["_seed"]): r for r in _load([base])}
    o = {(r["_name"], r["_n"], r["_seed"]): r for r in _load([other])}
    keys = sorted(set(b) & set(o))
    print(f"paired: {other} minus {base}")
    print("| Case | Sub-steps | Seed | Agree base → other | Sum base → other | Δ agree | Δ sum |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    groups: dict[tuple, list[tuple[float, float]]] = {}
    for k in keys:
        rb, ro = b[k], o[k]
        da, ds = ro["frac_agree"] - rb["frac_agree"], ro["sum_ratio"] - rb["sum_ratio"]
        groups.setdefault(k[:2], []).append((da, ds))
        print(f"| {k[0]} | {k[1]} | {k[2]} | {rb['frac_agree']:.4f} ({rb['verdict']}) → "
              f"{ro['frac_agree']:.4f} ({ro['verdict']}) | {rb['sum_ratio']:.4f} → "
              f"{ro['sum_ratio']:.4f} | {da:+.4f} | {ds:+.4f} |")  # fmt: skip
    print()
    print("| Case | Sub-steps | Pairs | Δ agree mean ± sd (s.e.) | Δ sum mean ± sd (s.e.) |")
    print("| --- | --- | --- | --- | --- |")
    for (name, n), v in sorted(groups.items()):
        d = np.array(v)
        m = d.mean(0)
        sd = d.std(0, ddof=1) if len(d) > 1 else np.full(2, np.nan)
        se = sd / np.sqrt(len(d))
        print(f"| {name} | {n} | {len(d)} | {m[0]:+.4f} ± {sd[0]:.4f} ({se[0]:.4f}) | "
              f"{m[1]:+.4f} ± {sd[1]:.4f} ({se[1]:.4f}) |")  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--cases", nargs="*", default=list(tr.CASES))
    ap.add_argument("--teeth", nargs="*", default=list(tr.TEETH_CASES))
    ap.add_argument("--n-substeps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--scheme-option", action="append", default=[], metavar="KEY=VALUE",
                    help="extra HannaScheme keyword for every variant (both directions)")  # fmt: skip
    ap.add_argument("--expect-src", type=Path, default=None,
                    help="refuse to run unless lpdm is imported from under this directory")  # fmt: skip
    ap.add_argument("--table", nargs="+", type=Path, default=None,
                    help="tabulate the run records of these directories (no particles run)")  # fmt: skip
    ap.add_argument("--paired", nargs=2, type=Path, default=None, metavar=("BASE", "OTHER"),
                    help="paired differences OTHER − BASE by case and seed (no particles run)")  # fmt: skip
    ap.add_argument("--figure", type=Path, default=None,
                    help="also draw the Tier 0 reciprocity figure into this directory "
                    "(reuses this process's runs; default counts and seed only)")  # fmt: skip
    a = ap.parse_args(argv)
    if a.table is not None:
        table(a.table)
        return 0
    if a.paired is not None:
        paired(*a.paired)
        return 0
    if a.out is None:
        ap.error("OUT_DIR is required to run cases")

    import lpdm

    lpdm_file = str(Path(lpdm.__file__).resolve())
    if a.expect_src is not None and not lpdm_file.startswith(str(a.expect_src.resolve()) + "/"):
        raise SystemExit(f"lpdm imported from {lpdm_file}, not under {a.expect_src}")
    print("lpdm:", lpdm_file, flush=True)
    options = _parse_options(a.scheme_option)
    if options:
        for key, cls in list(tr.VARIANTS.items()):
            tr.VARIANTS[key] = partial(cls, **options)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    record = {
        "lpdm": lpdm_file,
        "scheme_options": options,
        "provenance": provenance.provenance(lpdm_file, {"scheme_options": options}),
    }

    def case(name: str) -> tr.Case:
        c = dataclasses.replace(tr.CASES[name], seed=a.seed)
        return c if a.n_substeps is None else dataclasses.replace(c, n_substeps=a.n_substeps)

    suffix = ("" if a.n_substeps is None else f"_n{a.n_substeps}") + (
        "" if a.seed == 0 else f"_s{a.seed}"
    )
    for name in a.cases:
        t0 = time.perf_counter()
        res = tr.reciprocity(case(name))
        _save(a.out, name + suffix, res, {"seconds": time.perf_counter() - t0, **record})
    for variant in a.teeth:
        name = tr.TEETH_CASES[variant]
        t0 = time.perf_counter()
        res = tr.reciprocity(case(name), backward_variant=variant)
        _save(a.out, f"teeth_{variant}_{name}{suffix}", res,
              {"seconds": time.perf_counter() - t0, "variant": variant, **record})  # fmt: skip
    if a.figure is not None:
        sys.path.insert(0, str(REPO / "scripts" / "validation"))
        from figures import tier0

        print("figure:", tier0.reciprocity(a.figure), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
