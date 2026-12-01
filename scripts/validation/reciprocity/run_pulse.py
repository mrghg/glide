"""Run the emission-pulse reciprocity case (task PULSE) at one sub-step count.

    PYTHONPATH=src python scripts/validation/reciprocity/run_pulse.py OUT_DIR \
        --n-substeps N --seed S [--n-back N_PER_MEMBER --members K] [--n-fwd N] \
        [--deposition trapezoid|endpoint] [--device cpu|cuda] [--zero-start] \
        [--no-backward] [--no-forward] [--tag TAG]
    PYTHONPATH=src python scripts/validation/reciprocity/run_pulse.py --table [--ref N] \
        [--legacy-forward left|trap] DIR [DIR ...]

The backward run goes through the production run path (``lpdm.main._run``)
and writes ``OUT_DIR/bwd_<name>/footprints.zarr``; the prediction is read from
that store (``tests/test_reciprocity_pulse.py::predict_from_store``), with the
planted faults alongside. The forward run is ``forward_run`` of the same file,
from the production start (decision 0037: the real ``initialize_state``, seeded
first) or, with ``--zero-start``, the historical control at u′ = v′ = w′ = 0
(the private zero-start mode). Its enhancement, reaching count and group means
all come from the trapezoid contributions (``a_trap``, decision 0036); the left
rule is kept only as a labelled diagnostic. Writes ``OUT_DIR/<name>.json``,
``<name>`` = ``n<N>_s<S>[_<TAG>]``, with the source SHA, the physics revision
and the conventions (``provenance.py``); ``--table`` refuses to pool records
whose conventions or physics revision differ or are unrecorded, or two records
of one (sub-steps, device, seed).

An archive made before provenance was recorded (only unrecorded records) is
tabulated on its own with ``--legacy-forward left|trap``, which declares the
receptor sampling whose forward estimate matches that archive's backward runs;
the table prints it. The record format cannot tell: the backward release rule
changed (decision 0036) while the format stayed the same, and so did what the
plain ``forward`` field held (the left rule before 3421946, the trapezoid after).
- PR #89 (``outputs/agents/PULSE/{cpu,gpu}``, release at the step boundary at or
  before the release time): ``--legacy-forward left``.
- RERUN (``outputs/agents/RERUN/pulse``, decision 0036's nearest boundary):
  ``--legacy-forward trap``.
``trap`` takes ``forward_trap``. ``left`` takes ``diagnostic_left_rule_forward``
if recorded, else ``forward`` only when ``forward_trap`` is recorded and differs
from it (so ``forward`` is not the trapezoid estimate); a record without the
estimate asked for is refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))

import test_reciprocity_pulse as tp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provenance  # noqa: E402


def _pool(values: list[float], ses: list[float], weights: list[float]) -> tuple[float, float]:
    """Mean of independent run estimates weighted by particle count, and its s.e."""

    w = np.asarray(weights, dtype=float) / np.sum(weights)
    return float(np.dot(w, values)), float(np.sqrt(np.sum((w * np.asarray(ses)) ** 2)))


def _forward_start(r: dict) -> str:
    conv = r.get("provenance", {}).get("conventions", {})
    if "forward_start" in conv:
        return conv["forward_start"]
    return "zero" if r["args"].get("zero_start") == "True" else provenance.UNRECORDED


def load_runs(dirs: list[Path], legacy_forward: str | None = None) -> list[tuple[Path, dict]]:
    """The untagged ``trapezoid`` runs under ``dirs`` with both sides and a
    production forward start (zero-start controls left out), checked before
    pooling: one record per (sub-steps, device, seed), and one physics revision
    and set of conventions (``provenance.check_poolable``: records made before
    these were recorded are refused, unless ``legacy_forward`` is given and every
    record is such, an old archive tabulated on its own with that forward
    sampling; module docstring)."""

    if legacy_forward not in (None, "left", "trap"):
        raise ValueError(f"legacy_forward must be 'left' or 'trap', not {legacy_forward!r}")

    out = []
    for d in dirs:
        for p in sorted(d.glob("n*_s*.json")):
            r = json.loads(p.read_text())
            a = r["args"]
            if a.get("tag") or "backward" not in r or "forward" not in r:
                continue
            if a.get("deposition", "trapezoid") != "trapezoid" or _forward_start(r) == "zero":
                continue
            out.append((p, r))
    provenance.check_unique(
        out, lambda r: (int(r["args"]["n_substeps"]), r["args"]["device"], int(r["args"]["seed"]))
    )
    provenance.check_poolable(out, allow_legacy=legacy_forward is not None)
    for p, r in out:
        if "provenance" not in r:
            _legacy_forward(p, r, legacy_forward)
    return out


LEGACY_FORWARD_LABELS = {
    "left": "legacy records, --legacy-forward left: left-rule receptor sampling "
    "(release at the step boundary at or before the release time, before decision 0036)",
    "trap": "legacy records, --legacy-forward trap: trapezoid receptor sampling "
    "(release at the nearest step boundary, decision 0036), from forward_trap",
}


def _legacy_forward(path: Path, r: dict, convention: str) -> None:
    """Set a pre-provenance record's ``forward``/``forward_se`` to the estimate of
    the declared receptor sampling (module docstring), or refuse it."""

    def has(*keys: str) -> bool:
        return all(k in r for k in keys)

    if convention == "trap":
        if not has("forward_trap", "forward_trap_se"):
            raise ValueError(f"{path}: legacy record without forward_trap; cannot take trap")
        m, se = r["forward_trap"], r["forward_trap_se"]
    elif has("diagnostic_left_rule_forward", "diagnostic_left_rule_forward_se"):
        m, se = r["diagnostic_left_rule_forward"], r["diagnostic_left_rule_forward_se"]
    elif has("forward", "forward_trap") and r["forward"] != r["forward_trap"]:
        m, se = r["forward"], r["forward_se"]
    else:
        raise ValueError(
            f"{path}: legacy record without a distinguishable left-rule forward (its "
            "'forward' may be the trapezoid estimate); cannot take left"
        )
    r["forward"], r["forward_se"] = m, se
    r["forward_source"] = LEGACY_FORWARD_LABELS[convention]


def table(
    dirs: list[Path], ref: int = 64, half_width: float = 0.005, legacy_forward: str | None = None
) -> str:
    """Pool every ``n<N>_s<S>.json`` (no tag) under ``dirs`` by sub-step count and
    print the forward–backward difference and the change against ``ref``. Also the
    backward particles per count for which the 95% half-width of the change
    against ``ref`` is ``half_width`` (from the measured per-particle spread)."""

    runs: dict[int, list[dict]] = {}
    sources = set()
    for _, r in load_runs(dirs, legacy_forward):
        runs.setdefault(int(r["args"]["n_substeps"]), []).append(r)
        sources.add(r.get("forward_source", "forward (trapezoid sampling, recorded)"))
    stats = {}
    for n, rs in sorted(runs.items()):
        nb = [int(r["args"]["n_back"]) * int(r["args"]["members"]) for r in rs]
        nf = [int(r["args"]["n_fwd"]) for r in rs]
        b, bse = _pool([r["backward"] for r in rs], [r["backward_se"] for r in rs], nb)
        f, fse = _pool([r["forward"] for r in rs], [r["forward_se"] for r in rs], nf)
        cv_b = bse / b * np.sqrt(sum(nb))  # per-particle relative spread
        stats[n] = dict(runs=len(rs), nb=sum(nb), nf=sum(nf), b=b, bse=bse, f=f, fse=fse, cv_b=cv_b)
    lines = [
        f"Forward: {'; '.join(sorted(sources))}.",
        "",
        "| sub-steps | runs | backward particles | forward particles | backward (ppb) | forward (ppb) "
        f"| (B − F)/F | backward vs {ref} | forward vs {ref} |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    r0 = stats.get(ref)
    for n, s in stats.items():
        d = s["b"] / s["f"] - 1
        dse = (1 + d) * np.hypot(s["bse"] / s["b"], s["fse"] / s["f"])
        cols = [f"{d:+.2%} ± {dse:.2%}"]
        for key, sek in (("b", "bse"), ("f", "fse")):
            if r0 is None or n == ref:
                cols.append("—")
                continue
            c = s[key] / r0[key] - 1
            cse = (1 + c) * np.hypot(s[sek] / s[key], r0[sek] / r0[key])
            cols.append(f"{c:+.2%} ± {cse:.2%}")
        lines.append(
            f"| {n} | {s['runs']} | {s['nb']:,} | {s['nf']:,} | {s['b'] * 1e9:.4f} ± "
            f"{s['bse'] * 1e9:.4f} | {s['f'] * 1e9:.4f} ± {s['fse'] * 1e9:.4f} | "
            + " | ".join(cols)
            + " |"
        )
    z = 1.959964
    for n, s in stats.items():
        if r0 is None or n == ref:
            continue
        need = 2 * (z * max(s["cv_b"], r0["cv_b"]) / half_width) ** 2
        lines.append(
            f"\n{n} vs {ref}: per-particle relative spread of the backward prediction "
            f"{s['cv_b']:.2f} ({ref}: {r0['cv_b']:.2f}); a 95% half-width of "
            f"{half_width:.1%} on the change needs about {need:,.0f} backward particles per count."
        )
    lines.append(
        f"\nPaired change of the backward prediction against {ref} (seeds matched within "
        "each device; the quadrature errors in the table ignore that pairing):"
    )
    for n in stats:
        if n != ref and ref in stats:
            lines.append("- " + paired_change(runs[n], runs[ref], n, ref)["text"])
    return "\n".join(lines)


def paired_change(runs_n: list[dict], runs_ref: list[dict], n: int, ref: int) -> dict:
    """The change of the backward prediction at ``n`` sub-steps against ``ref`` from
    runs paired by seed within each device (the same seed on one device gives both
    counts the same releases and the same initial noise stream, so the two
    estimates are correlated).

    Per device d with matched seeds i = 1..m_d: the ratio estimator
    R_d = Σ B_n,i / Σ B_ref,i, with s.e. sqrt(var_i(B_n,i − R_d B_ref,i) / m_d) / mean_i B_ref,i
    (the sample variance across matched seeds). Devices are combined weighted by
    their matched backward particles; the 95% interval is Welch's t with
    Welch–Satterthwaite degrees of freedom. Left out, and counted in the text:
    runs without a partner (same device and seed) at the other count, and the
    pairs of a device with only one pair (no variance across seeds)."""

    from scipy.stats import t as student_t

    def key(r: dict) -> tuple[str, int]:
        return r["args"]["device"], int(r["args"]["seed"])

    a = {key(r): r for r in runs_n}
    b = {key(r): r for r in runs_ref}
    matched = sorted(set(a) & set(b))
    unmatched = len(a) + len(b) - 2 * len(matched)
    lone_pairs = 0
    parts = []
    for dev in sorted({k[0] for k in matched}):
        ks = [k for k in matched if k[0] == dev]
        m = len(ks)
        if m < 2:  # no variance across seeds: left out, and counted
            lone_pairs += m
            continue
        bn = np.array([a[k]["backward"] for k in ks])
        br = np.array([b[k]["backward"] for k in ks])
        r_d = bn.sum() / br.sum()
        se = np.sqrt(np.var(bn - r_d * br, ddof=1) / m) / br.mean()
        weight = sum(
            int(a[k]["args"]["n_back"]) * int(a[k]["args"]["members"])
            + int(b[k]["args"]["n_back"]) * int(b[k]["args"]["members"])
            for k in ks
        )
        parts.append((dev, m, r_d, se, weight))
    if not parts:
        return {"text": f"{n} vs {ref}: no device with two or more matched seeds"}
    w = np.array([p[4] for p in parts], dtype=float)
    w /= w.sum()
    ratio = float(np.dot(w, [p[2] for p in parts]))
    var_terms = np.array([(wi * p[3]) ** 2 for wi, p in zip(w, parts, strict=True)])
    se = float(np.sqrt(var_terms.sum()))
    dof = float(
        var_terms.sum() ** 2 / sum(v**2 / (p[1] - 1) for v, p in zip(var_terms, parts, strict=True))
    )
    q = float(student_t.ppf(0.975, dof))
    per_dev = ", ".join(f"{p[0]} {p[1]} pairs {p[2] - 1:+.2%} ± {p[3]:.2%}" for p in parts)
    text = (
        f"{n} vs {ref}: {ratio - 1:+.2%} ± {se:.2%}, 95% interval {ratio - 1 - q * se:+.2%} to "
        f"{ratio - 1 + q * se:+.2%} (t, {dof:.1f} d.o.f.; {per_dev}; left out: {unmatched} "
        f"unmatched runs, {lone_pairs} pairs on a device with one pair)"
    )
    return {"change": ratio - 1, "se": se, "dof": dof, "lo": ratio - 1 - q * se,
            "hi": ratio - 1 + q * se, "unmatched": unmatched, "lone_pairs": lone_pairs,
            "text": text}  # fmt: skip


def forward_summary(f: tp.ForwardResult) -> dict:
    """The forward record's fields. The enhancement, its s.e., the reaching count
    and the 20 group means all come from one contribution array, the trapezoid
    sampling of the receptor window that the comparison uses (``f.mean`` is its
    mean); the left rule (production sampling before decision 0036) is kept only
    as a labelled diagnostic."""

    a = f.a_trap
    return {
        "forward": f.mean,
        "forward_se": f.se,
        "forward_n": int(a.size),
        "forward_n_reaching": int((a > 0).sum()),
        # 20 groups of particles, for pooling with other runs.
        "forward_groups": [float(g.mean()) for g in np.array_split(a, 20)],
        "diagnostic_left_rule_forward": float(f.a_left.mean()),
        "diagnostic_left_rule_forward_se": float(f.a_left.std(ddof=1) / np.sqrt(f.a_left.size)),
    }


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--table":
        rest = sys.argv[2:]
        ref, legacy = 64, None
        while rest[:1] in (["--ref"], ["--legacy-forward"], ["--allow-legacy"]):
            if rest[0] == "--allow-legacy":
                raise SystemExit("--allow-legacy is replaced by --legacy-forward left|trap")
            if rest[0] == "--ref":
                ref = int(rest[1])
            else:
                legacy = rest[1]
            rest = rest[2:]
        print(table([Path(p) for p in rest], ref=ref, legacy_forward=legacy))
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-substeps", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-back", type=int, default=50_000, help="particles per member")
    ap.add_argument("--members", type=int, default=20)
    ap.add_argument("--n-fwd", type=int, default=1_000_000)
    ap.add_argument("--deposition", default="trapezoid")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--zero-start",
        action="store_true",
        help="forward starts at u' = v' = w' = 0 (the private zero-start mode; a control)",
    )
    ap.add_argument("--no-backward", action="store_true")
    ap.add_argument("--no-forward", action="store_true")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    import lpdm

    print("lpdm", lpdm.__file__, "torch threads", torch.get_num_threads(), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"n{args.n_substeps}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    case = tp.PULSE
    forward_start = "zero" if args.zero_start else "random"
    conventions = {
        # Backward: the production release timing and start.
        "backward_release": "nearest node of the global step grid (decision 0036)",
        "backward_start": "random (decision 0037)",
        "deposition": args.deposition,
        # Forward: the receptor sampled by the trapezoid rule over the window's step
        # times (what 0036's release nodes sample), and the tracer's start.
        "forward_receptor_sampling": "trapezoid",
        "forward_start": forward_start,
    }
    rec: dict = {"name": name, "args": {k: str(v) for k, v in vars(args).items()},
                 "lpdm": lpdm.__file__, "case": repr(case),
                 "provenance": provenance.provenance(lpdm.__file__, conventions)}  # fmt: skip
    if not args.no_backward:
        store_dir = args.out / f"bwd_{name}"
        if store_dir.exists():
            shutil.rmtree(store_dir)
        t = time.perf_counter()
        store = tp.backward_run(
            case, store_dir, n_particles=args.n_back, n_members=args.members,
            seed=1000 * args.seed + 1, n_substeps=args.n_substeps,
            deposition=args.deposition, device=args.device,
        )  # fmt: skip
        rec["backward_seconds"] = time.perf_counter() - t
        pred = tp.predict_from_store(store, case)
        rec["backward_members"] = pred.members.tolist()
        rec["backward"], rec["backward_se"] = pred.mean, pred.se
        for label, kw in (("shift_plus1", {"age_bin_shift": 1}),
                          ("shift_minus1", {"age_bin_shift": -1}),
                          ("plain_seconds", {"treat_as_plain_seconds": True})):  # fmt: skip
            p = tp.predict_from_store(store, case, **kw)
            rec[f"fault_{label}"], rec[f"fault_{label}_se"] = p.mean, p.se
        if not args.keep_store:
            shutil.rmtree(store_dir)
        print(name, "backward", pred.mean, "+-", pred.se, f"({rec['backward_seconds']:.0f} s)",
              flush=True)  # fmt: skip
    if not args.no_forward:
        t = time.perf_counter()
        f = tp.forward_run(case, n_particles=args.n_fwd, n_substeps=args.n_substeps,
                           seed=1000 * args.seed + 2, start=forward_start,
                           device=args.device)  # fmt: skip
        rec["forward_seconds"] = time.perf_counter() - t
        rec.update(forward_summary(f))
        print(name, "forward", f.mean, "+-", f.se, f"({rec['forward_seconds']:.0f} s)",
              flush=True)  # fmt: skip
    (args.out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
