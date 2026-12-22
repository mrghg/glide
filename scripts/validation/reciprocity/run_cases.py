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

``--by-column`` pools the saved maps of each case over seeds and prints, by
along-wind column and by source row, the cells outside their range (above and
below) and backward over forward: a systematic error recurs across seeds, an
exact null is flat.

``--dt SECONDS`` changes the outer step and keeps the case's 2 h (run names gain
``_dt<SECONDS>``).

``--forward-order va`` runs every forward map (and the forward selection) with
each outer step in the order turbulence step, then advection with the wind at the
new height, instead of the test's (and production's) advection, then turbulence
step; the backward runs are unchanged. With the test's order in both directions
the forward chain is not the time reverse of the backward one: their along-wind
displacements differ by dt·[u(z_source) − u(z_receptor)]. With ``va`` forward it
is the exact reverse (run names gain ``_va``). A study of the test's reference,
not of a model change.

``--forward-split SPLIT`` (task RECIPGATE) runs every forward map (and the forward
selection) with the production option ``step_splitting`` set to SPLIT
(``advect_first``, ``turbulence_first`` or ``symmetric``; draft PR #114), the
backward runs keeping theirs: ``turbulence_first`` against the default backward
order is the true mirror through the model's own option rather than the
hand-written ``--forward-order va`` (whose forward maps it equals; PR #114). Run
names gain ``_f<SPLIT>``. Absent, nothing changes.

``--versus-null PROD NULL`` sets each case's production agreement against the
exact nulls (Welch, nominal and Holm-adjusted p; ``--reference`` adds t-values
against a perfect-model level).

``--null fwd bwd`` also scores, for each case, the same direction against itself
(an independent forward map, or an independent backward map) through the same
selection, bootstrap and verdict: the chance behaviour of the criterion as coded.

``--table`` reads the JSONs of one or more output directories (or ``.jsonl``
files of summaries, with ``--jsonl-substeps``; a run found twice is kept once and
the two compared, printed to stderr) and prints one row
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

_RUN_NAME = re.compile(
    r"^(?P<case>.+?)(?:_n(?P<n>\d+))?(?:_s(?P<seed>\d+))?$"
)  # "_dt30" and "_va" stay in the case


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


def _run_particles_forward_va(
    scheme, met, z0, *, forward, grid, n_steps, dt, seed, eulerian_start=True,
    _original=tr.run_particles,
):  # fmt: skip
    """``tr.run_particles`` with each forward outer step reordered: the turbulence
    step, then advection at the new height (``--forward-order va``). Backward runs
    and everything else (seeds, release, counting) are the test's."""
    if not forward:
        return _original(scheme, met, z0, forward=False, grid=grid, n_steps=n_steps,
                         dt=dt, seed=seed, eulerian_start=eulerian_start)  # fmt: skip
    from datetime import timedelta

    from lpdm.air_density import ParticleDryAirDensity
    from lpdm.gpu_engine import GPUEngine
    from lpdm.main import _advect_active_particles

    torch.manual_seed(seed)
    engine = GPUEngine(device="cpu", dtype=torch.float32)
    scheme._forward_in_time = True
    n = z0.numel()
    dlon = grid.dx_m / tr.M_PER_DEG_LON
    particles = torch.zeros(n, 4, dtype=torch.float32)
    particles[:, 0] = tr.LON0 + torch.rand(n) * dlon
    particles[:, 1] = tr.LAT0
    particles[:, 2] = z0
    particles[:, 3] = 1.0 / n
    state = scheme.initialize_state(n, device=torch.device("cpu"), dtype=torch.float32)
    if eulerian_start:
        sig = tr.eulerian_sigmas(scheme, met, particles[:, :3], engine)
        state["u_prime"] = sig[:, 0] * torch.randn(n)
        state["v_prime"] = sig[:, 1] * torch.randn(n)
        state["w_prime"] = sig[:, 2] * torch.randn(n)
        state["sigma_last"] = sig.clone()
    active = torch.ones(n, dtype=torch.bool)
    advect_met = tr._negated_wind(met)
    density = ParticleDryAirDensity("cpu")
    z_edges = torch.as_tensor(grid.z_edges, dtype=torch.float32)
    contrib = torch.zeros(n * grid.n_rows * grid.n_k, dtype=torch.float64)
    visited = torch.zeros(n * grid.n_rows * grid.n_k, dtype=torch.bool)
    pid = torch.arange(n)
    t_cursor = tr.T0 + timedelta(minutes=30)  # fixed, as in tr.run_particles
    _, t_alpha, _ = _advect_active_particles(
        engine, engine.device, particles.clone(), advect_met, t_cursor, dt, torch.float32
    )
    for _ in range(n_steps):
        particles, state = scheme.step(
            particles=particles, state=state, met_window=met, t_alpha=t_alpha,
            dt_seconds=dt, active_mask=active, engine=engine,
        )  # fmt: skip
        particles, _, _ = _advect_active_particles(
            engine, engine.device, particles, advect_met, t_cursor, dt, torch.float32
        )
        inv_rho = density.inverse_density(particles[:, :3], met, t_alpha, engine)
        z = particles[:, 2].contiguous()
        row = torch.bucketize(z, z_edges, right=True) - 1
        k = torch.floor((particles[:, 0] - tr.LON0) / dlon).to(torch.int64)
        ok = (row >= 0) & (row < grid.n_rows) & (k >= grid.k_min) & (k <= grid.k_max)
        flat = (pid[ok] * grid.n_rows + row[ok]) * grid.n_k + (k[ok] - grid.k_min)
        contrib.index_add_(0, flat, (dt * inv_rho[ok]).to(torch.float64))
        visited[flat] = True
    scheme._forward_in_time = False
    shape = (n, grid.n_rows, grid.n_k)
    return contrib.view(shape), visited.view(shape)


def _run_particles_forward_split(scheme, met, z0, *, forward, split, _original=tr.run_particles,
                                 **kw):  # fmt: skip
    """``tr.run_particles`` with the forward runs under ``step_splitting`` ``split``
    (``--forward-split``); backward runs unchanged."""
    if forward:
        scheme.step_splitting = split
    return _original(scheme, met, z0, forward=forward, **kw)


def null_reciprocity(case: tr.Case, kind: str, n_boot: int = 400) -> tr.Result:
    """An exact null through the test's procedure: the same direction against
    itself. ``kind`` "fwd" compares the forward map of the case's seed with an
    independent forward map (its seeds offset by 500); "bwd" the backward map with
    an independent backward map (seed offset 1000). The tested cells are chosen
    as in ``tr.reciprocity`` (the backward and forward selection runs of the
    case's seed), each map is bootstrapped over its own particles, and the result
    is scored with the same verdict. Reciprocity holds exactly, so every
    disagreement is particle noise: the agreement fraction and verdict this
    gives are the chance behaviour of the criterion as coded (production
    variant only)."""

    grid = case.grid
    met = tr.reciprocity_met(*tr.REGIMES[case.regime])
    rr = case.receptor_row

    def backward_run(seed: int):
        gen = torch.Generator().manual_seed(2000 + seed)
        z0 = tr._release_heights(grid.z_edges, range(rr, rr + 1), case.n_back, gen)
        return tr.run_particles(
            tr.VARIANTS["production"](n_substeps=case.n_substeps, static_substeps=False),
            met, z0, forward=False, grid=grid, n_steps=case.n_steps, dt=case.dt, seed=seed,
        )  # fmt: skip

    _, visited = backward_run(31 + case.seed)
    tested_backward = (visited.sum(0) >= 50).numpy()
    del visited
    tested_forward = tr.forward_selection(case, "production")[:, rr, :] >= 50
    tested = tested_backward & tested_forward
    scale = (grid.dz / grid.dz[rr])[:, None]
    rng = np.random.default_rng(7 + case.seed)
    if kind == "fwd":
        ca = tr.forward_contributions(case, "production")[:, :, rr, :]
        other = dataclasses.replace(case, seed=case.seed + 500)
        cb = tr.forward_contributions(other, "production")[:, :, rr, :]
        a = ca.double().mean(1).numpy() * scale
        b = cb.double().mean(1).numpy() * scale
        dev = np.zeros((n_boot, grid.n_rows, grid.n_k))
        for r in range(grid.n_rows):
            dev[:, r] = (tr._bootstrap_deviation(ca[r], n_boot, rng)
                         - tr._bootstrap_deviation(cb[r], n_boot, rng)) * scale[r]  # fmt: skip
    elif kind == "bwd":
        ca, _ = backward_run(21 + case.seed)
        cb, _ = backward_run(1021 + case.seed)
        a, b = ca.mean(0).numpy(), cb.mean(0).numpy()
        dev = tr._bootstrap_deviation(ca, n_boot, rng) - tr._bootstrap_deviation(cb, n_boot, rng)
    else:
        raise ValueError(f"null kind {kind!r}")
    lo, hi = np.percentile(dev, [2.5, 97.5], axis=0)
    sum_lo, sum_hi = np.percentile(dev[:, tested].sum(axis=1), [2.5, 97.5])
    return tr.Result(case, a, b, tested, lo, hi, float(sum_lo), float(sum_hi), n_boot,
                     tested_backward, tested_forward)  # fmt: skip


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


_COMPARED = ("n_tested", "n_selected_backward", "n_selected_forward", "frac_agree", "sum_ratio",
             "sum_range_rel", "verdict")  # fmt: skip


def _load(paths: list[Path], jsonl_substeps: int | None = None) -> list[dict]:
    """Run records, each with its case name, sub-step count, seed and source: the
    ``<name>.json`` files of a directory, or the lines of a ``.jsonl`` file (one
    summary per line with ``name`` and ``seed``, as an external review wrote them;
    its sub-step count is ``jsonl_substeps``). The same run (case, sub-steps,
    seed) found twice is kept once, and the duplicates are compared on the
    summary fields: the check that a rerun reproduces a record."""

    out: dict[tuple, dict] = {}
    same, differ = [], []

    def add(r: dict) -> None:
        key = (r["_name"], r["_n"], r["_seed"])
        if key not in out:
            out[key] = r
            return
        o = out[key]
        diffs = [f for f in _COMPARED if o.get(f) != r.get(f)]
        (differ if diffs else same).append((key, o["_src"], r["_src"], diffs))

    for path in paths:
        if path.suffix == ".jsonl":
            if jsonl_substeps is None:
                raise SystemExit(f"{path}: give --jsonl-substeps for .jsonl records")
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if "frac_agree" not in r or ":" in r["name"]:
                    continue
                r.update(_name=r["name"], _seed=int(r["seed"]), _n=jsonl_substeps, _src=str(path))
                if isinstance(r.get("sum_range_rel"), list):
                    r["sum_range_rel"] = list(r["sum_range_rel"])
                add(r)
            continue
        for p in sorted(path.glob("*.json")):
            r = json.loads(p.read_text())
            if "frac_agree" not in r or "case" not in r:
                continue
            # Records made before the coverage verdict (26 Nov 2026) carry "passes" only.
            r.setdefault("verdict", "pass" if r.get("passes") else "fail")
            r.setdefault("excluded_fraction", float("nan"))
            m = _RUN_NAME.match(p.stem)
            r["_name"] = m.group("case") if m else p.stem
            r["_seed"] = int(r["case"].get("seed", 0))
            r["_n"] = int(r["case"].get("n_substeps", 0))
            r["_src"] = str(p)
            add(r)
    for key, a, b, _ in same:
        print(f"reproduced: {key} ({a} = {b})", file=sys.stderr)
    for key, a, b, diffs in differ:
        print(f"DIFFERS: {key} ({a} vs {b}) in {diffs}", file=sys.stderr)
    return list(out.values())


def _fmt_sum(r: dict) -> str:
    lo, hi = r["sum_range_rel"] or (float("nan"), float("nan"))
    return f"{r['sum_ratio']:.4f} ({lo:+.3f}, {hi:+.3f})"


def table(dirs: list[Path], jsonl_substeps: int | None = None) -> None:
    runs = _load(dirs, jsonl_substeps)
    print("| Case | Sub-steps | Seed | Selected bwd / fwd | Tested | Agree | Sum (95% range) "
          "| Excluded | Verdict |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in sorted(runs, key=lambda r: (r["_name"], r["_n"], r["_seed"])):
        print(f"| {r['_name']} | {r['_n']} | {r['_seed']} | {r['n_selected_backward']} / "
              f"{r['n_selected_forward']} | {r['n_tested']} | {r['frac_agree']:.4f} | "
              f"{_fmt_sum(r)} | {r['excluded_fraction']:.3f} | {r['verdict']} |")  # fmt: skip
    print()
    print("| Case | Sub-steps | Seeds | Selected bwd / fwd | Tested | Agree mean ± sd (min–max) "
          "| Sum ratio mean ± sd (min–max) | Mean sum half-range | Fails: sum / cells / verdict "
          "| Pass |")  # fmt: skip
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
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
        n_sum = sum(not r["sum_ok"] for r in rs if "sum_ok" in r)
        n_cell = int((a < 0.90).sum())
        n_fail = sum(r["verdict"] != "pass" for r in rs)

        def span(key: str, rs: list[dict] = rs) -> str:
            v = [r[key] for r in rs]
            return f"{min(v)}–{max(v)}" if min(v) != max(v) else f"{v[0]}"

        print(f"| {name} | {n} | {len(rs)} | {span('n_selected_backward')} / "
              f"{span('n_selected_forward')} | {span('n_tested')} | {a.mean():.4f} ± {sd_a:.4f} "
              f"({a.min():.3f}–{a.max():.3f}) | {s.mean():.4f} ± {sd_s:.4f} ({s.min():.4f}–"
              f"{s.max():.4f}) | ±{half:.4f} | {n_sum} / {n_cell} / {n_fail} | "
              f"{npass}/{len(rs)} |")  # fmt: skip


def by_column(dirs: list[Path]) -> None:
    """Per case (the ``.npz`` maps of the directories, pooled over seeds): the
    tested cells outside their 95% range above (+) and below (−), and backward
    over forward summed over the tested cells, by along-wind column k and by
    source row. An exact null is flat in both; a systematic error shows as a
    pattern that recurs across seeds."""

    groups: dict[str, list] = {}
    for d in dirs:
        for p in sorted(d.glob("*.npz")):
            m = _RUN_NAME.match(p.stem)
            if m and not p.stem.startswith("teeth_"):
                groups.setdefault(f"{d.name}/{m.group('case')}", []).append(np.load(p))
    for name, maps in sorted(groups.items()):
        out = {}
        for axis, label in ((0, "k"), (1, "row")):
            plus = sum(
                (x["tested"] & (x["backward"] - x["forward"] > x["hi"])).sum(axis) for x in maps
            )
            minus = sum(
                (x["tested"] & (x["backward"] - x["forward"] < x["lo"])).sum(axis) for x in maps
            )
            n = sum(x["tested"].sum(axis) for x in maps)
            b = sum(np.where(x["tested"], x["backward"], 0.0).sum(axis) for x in maps)
            f = sum(np.where(x["tested"], x["forward"], 0.0).sum(axis) for x in maps)
            k0 = -int(tr.CASES["convective_surface"].k_min) if axis == 0 else 0
            # Seed-to-seed standard error of the per-run ratio (NaN with one run).
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.array([np.where(x["tested"], x["backward"], 0.0).sum(axis)
                                / np.where(x["tested"], x["forward"], 0.0).sum(axis) for x in maps])  # fmt: skip
                se = np.nanstd(per, axis=0, ddof=1) / np.sqrt(np.isfinite(per).sum(0))
            out[label] = " ".join(
                f"{i - k0}: +{plus[i]} −{minus[i]} /{n[i]} {b[i] / f[i]:.3f}±{se[i]:.3f}"
                for i in range(n.size) if n[i]
            )  # fmt: skip
        tot = sum(int(x["tested"].sum()) for x in maps)
        print(f"{name} ({len(maps)} runs, {tot} tested cells)")
        print(f"  by k (outside + −, tested, b/f ± seed s.e.): {out['k']}")
        print(f"  by source row: {out['row']}")
        # Near (k = 0-1) and far (k = 10-12) columns by source-row group: b/f − 1,
        # mean ± seed s.e. of the per-run ratios (a pattern in the elevated rows is
        # hidden in column totals dominated by the low rows).
        k0 = -int(tr.CASES["convective_surface"].k_min)
        parts = []
        for rows, rl in ((slice(0, 3), "0-2"), (slice(3, 7), "3-6"), (slice(7, 13), "7-12")):
            for ks, kl in (([0, 1], "near"), ([10, 11, 12], "far")):
                cols = [k + k0 for k in ks]
                v = []
                for x in maps:
                    t = x["tested"][rows][:, cols]
                    fsum = np.where(t, x["forward"][rows][:, cols], 0.0).sum()
                    if fsum > 0:
                        v.append(np.where(t, x["backward"][rows][:, cols], 0.0).sum() / fsum)
                if len(v) > 1:
                    v = np.array(v)
                    parts.append(f"rows {rl} {kl} {v.mean() - 1:+.3f}±{v.std(ddof=1) / np.sqrt(v.size):.3f} (n{v.size})")  # fmt: skip
        print(f"  by row group (b/f − 1, near k 0-1, far k 10-12): {'; '.join(parts)}")


def versus_null(
    prod: list[Path], null: list[Path], ref: float | None, jsonl_substeps: int | None = None
) -> None:
    """Per case: the production runs' agreement (mean ± s.e.) against the exact
    nulls' (forward and backward pooled, and each alone), Welch's t-test
    (nominal p, and Holm-adjusted over all the comparisons printed), and, with
    ``ref``, the t-value against a perfect-model agreement level."""
    from scipy import stats

    nulls = [r for r in _load(null, None) if r.get("null")]
    n_null = {r["_n"] for r in nulls}  # compare at the nulls' sub-step count only
    runs = [r for r in _load(prod, jsonl_substeps) if not r.get("null") and r["_n"] in n_null]
    rows = []
    for name in sorted({r["_name"] for r in runs if not r["_name"].startswith("teeth_")}):
        a = np.array([r["frac_agree"] for r in runs if r["_name"] == name])
        pools = {}
        for kind in ("fwd", "bwd"):
            pools[kind] = np.array([r["frac_agree"] for r in nulls
                                    if r["null"] == kind and r["_name"] == f"null_{kind}_{name}"])  # fmt: skip
        pools["both"] = np.concatenate([pools["fwd"], pools["bwd"]])
        if a.size < 2 or pools["both"].size < 2:
            continue
        p = {
            k: stats.ttest_ind(a, v, equal_var=False).pvalue for k, v in pools.items() if v.size > 1
        }
        rows.append((name, a, pools, p))
    nominal = [r[3]["both"] for r in rows]
    order = np.argsort(nominal)
    holm = np.empty(len(nominal))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(nominal) - rank) * nominal[i]))
        holm[i] = running
    print("| Case | Runs | Agree, mean ± s.e. | Null (fwd + bwd) | Diff | p nominal | p Holm | p fwd only | p bwd only |" + (" t vs perfect model |" if ref is not None else ""))  # fmt: skip
    for (name, a, pools, p), ph in zip(rows, holm, strict=True):
        se = a.std(ddof=1) / np.sqrt(a.size)
        nb = pools["both"]
        line = (f"| {name} | {a.size} | {a.mean():.3f} ± {se:.3f} | {nb.mean():.3f} ± "
                f"{nb.std(ddof=1) / np.sqrt(nb.size):.3f} (n {nb.size}) | {a.mean() - nb.mean():+.3f} | "
                f"{p['both']:.4f} | {ph:.3f} | {p.get('fwd', float('nan')):.3f} | {p.get('bwd', float('nan')):.3f} |")  # fmt: skip
        if ref is not None:
            line += f" {(a.mean() - ref) / se:+.1f} |"
        print(line)


def paired(base: list[Path], other: list[Path], jsonl_substeps: int | None = None) -> None:
    b = {(r["_name"], r["_n"], r["_seed"]): r for r in _load(base, jsonl_substeps)}
    o = {(r["_name"], r["_n"], r["_seed"]): r for r in _load(other, jsonl_substeps)}
    keys = sorted(set(b) & set(o))
    print(f"paired: {', '.join(map(str, other))} minus {', '.join(map(str, base))}")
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
    ap.add_argument("--dt", type=float, default=None,
                    help="outer step in seconds, keeping the case's duration (n_steps scaled)")  # fmt: skip
    ap.add_argument("--forward-order", choices=["av", "va"], default="av",
                    help="va: forward outer steps as turbulence then advection (study)")  # fmt: skip
    ap.add_argument("--forward-split", default=None,
                    choices=["advect_first", "turbulence_first", "symmetric"],
                    help="forward maps with this step_splitting, backward unchanged (RECIPGATE)")  # fmt: skip
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--scheme-option", action="append", default=[], metavar="KEY=VALUE",
                    help="extra HannaScheme keyword for every variant (both directions)")  # fmt: skip
    ap.add_argument("--expect-src", type=Path, default=None,
                    help="refuse to run unless lpdm is imported from under this directory")  # fmt: skip
    ap.add_argument("--null", nargs="*", default=[], choices=["fwd", "bwd"],
                    help="also run the exact null (same direction against itself) of each "
                    "case: null_<kind>_<case>.json (production variant)")  # fmt: skip
    ap.add_argument("--table", nargs="+", type=Path, default=None,
                    help="tabulate the run records of these directories (no particles run)")  # fmt: skip
    ap.add_argument("--paired", nargs=2, default=None, metavar=("BASE", "OTHER"),
                    help="paired differences OTHER − BASE by case and seed (no particles run); "
                    "each a comma-separated list of directories or .jsonl files")  # fmt: skip
    ap.add_argument("--by-column", nargs="+", type=Path, default=None,
                    help="cells outside their range and b/f by column and row, pooled over the "
                    "seeds of each case in these directories' maps (no particles run)")  # fmt: skip
    ap.add_argument("--versus-null", nargs=2, default=None, metavar=("PROD", "NULL"),
                    help="agreement of PROD runs against the exact nulls in NULL, Welch and Holm "
                    "(no particles run); each a comma-separated list of directories")  # fmt: skip
    ap.add_argument("--reference", type=float, default=None,
                    help="with --versus-null: a perfect-model agreement level for t-values")  # fmt: skip
    ap.add_argument("--jsonl-substeps", type=int, default=None,
                    help="sub-step count of .jsonl records (they do not carry it)")  # fmt: skip
    ap.add_argument("--figure", type=Path, default=None,
                    help="also draw the Tier 0 reciprocity figure into this directory "
                    "(reuses this process's runs; default counts and seed only)")  # fmt: skip
    a = ap.parse_args(argv)
    if a.table is not None:
        table(a.table, a.jsonl_substeps)
        return 0
    if a.by_column is not None:
        by_column(a.by_column)
        return 0
    if a.versus_null is not None:
        prod, null = ([Path(p) for p in x.split(",")] for x in a.versus_null)
        versus_null(prod, null, a.reference, a.jsonl_substeps)
        return 0
    if a.paired is not None:
        base, other = ([Path(p) for p in x.split(",")] for x in a.paired)
        paired(base, other, a.jsonl_substeps)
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
    if a.forward_order == "va":
        tr.run_particles = _run_particles_forward_va
    if a.forward_split is not None:
        if a.forward_order == "va":
            ap.error("--forward-split and --forward-order va are alternatives")
        tr.run_particles = partial(_run_particles_forward_split, split=a.forward_split)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    record = {
        "lpdm": lpdm_file,
        "scheme_options": options,
        "forward_order": a.forward_order,
        **({} if a.forward_split is None else {"forward_split": a.forward_split}),
        "provenance": provenance.provenance(lpdm_file, {"scheme_options": options}),
    }

    def case(name: str) -> tr.Case:
        c = dataclasses.replace(tr.CASES[name], seed=a.seed)
        if a.dt is not None:
            n_steps = round(c.n_steps * c.dt / a.dt)
            if abs(n_steps * a.dt - c.n_steps * c.dt) > 1e-6:
                raise SystemExit(f"--dt {a.dt} does not divide the case's {c.n_steps * c.dt} s")
            c = dataclasses.replace(c, dt=a.dt, n_steps=n_steps)
        return c if a.n_substeps is None else dataclasses.replace(c, n_substeps=a.n_substeps)

    suffix = (
        ("" if a.dt is None else f"_dt{a.dt:g}")
        + ("" if a.forward_order == "av" else f"_{a.forward_order}")
        + ("" if a.forward_split is None else f"_f{a.forward_split}")
        + ("" if a.n_substeps is None else f"_n{a.n_substeps}")
        + ("" if a.seed == 0 else f"_s{a.seed}")
    )
    for name in a.cases:
        t0 = time.perf_counter()
        res = tr.reciprocity(case(name))
        _save(a.out, name + suffix, res, {"seconds": time.perf_counter() - t0, **record})
    for kind in a.null:
        for name in a.cases:
            t0 = time.perf_counter()
            res = null_reciprocity(case(name), kind)
            _save(a.out, f"null_{kind}_{name}{suffix}", res,
                  {"seconds": time.perf_counter() - t0, "null": kind, **record})  # fmt: skip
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
