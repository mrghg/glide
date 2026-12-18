"""Figures of the A5 convergence study, from ``convergence-summary.json``.

    python scripts/validation/convergence/plots.py [--summary FILE] [--root docs/validation]

Error against each numerical setting on logarithmic axes, with the slope the
scheme's order predicts and the particle-noise band, drawn with the validation
figure library (``scripts/validation/figures``: its palette, title stamp and
JSON sidecars). The figures go to ``<root>/figures/<physics tag>/tier0/``. The
physics tag is that of the model source the runs were made with (the commit of
``main`` whose ``src/lpdm`` tree the records name), not of the commit that
draws them, so redrawing does not move them.

Every figure is drawn from the summary alone, which ``analyse.py`` builds from
the run records; nothing is computed here but the lines.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import grading  # noqa: E402
from figures import core, style  # noqa: E402

TIER = 0
SIG = grading.NOISE_SIGMAS


def physics_tag_of(src_tree: str) -> str:
    """``pre-freeze-<rev>`` of the newest commit on ``origin/main`` (or HEAD) whose
    ``src/lpdm`` tree is ``src_tree``; the library's tag when none is found."""

    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=core.REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip

    try:
        tagged = git("describe", "--tags", "--match", "*physics*")
        return tagged
    except subprocess.CalledProcessError:
        pass
    for ref in ("origin/main", "HEAD"):
        try:
            for rev in git("rev-list", "-n", "200", ref).split():
                if git("rev-parse", f"{rev}:src/lpdm") == src_tree:
                    return f"pre-freeze-{rev[:8]}"
        except subprocess.CalledProcessError:
            continue
    return core.physics_tag()


def _note(ax, values) -> None:
    """Remember the positive values drawn on a log axis, for :func:`frame`."""

    v = np.asarray(values, dtype=float)
    ax.__dict__.setdefault("_a5_values", []).extend(v[np.isfinite(v) & (v > 0)].tolist())


def signed(ax, x, e, color, marker, label, ls="-"):
    """|error| on log axes; open markers where the error is negative."""

    x, e = np.asarray(x, dtype=float), np.asarray(e, dtype=float)
    ax.loglog(x, np.abs(e), ls, color=color, label=label, lw=1.6)
    neg = e < 0
    ax.plot(x[~neg], np.abs(e[~neg]), marker, color=color, ls="none")
    ax.plot(x[neg], np.abs(e[neg]), marker, mfc=style.SURFACE, mec=color, mew=1.6, ls="none")
    _note(ax, np.abs(e))


def noise(ax, x, se, color, label=None):
    """The particle-noise band of a series: everything below 2 standard errors."""

    x, se = np.asarray(x, dtype=float), np.asarray(se, dtype=float)
    order = np.argsort(x)
    ax.fill_between(x[order], 1e-12, SIG * se[order], color=color, alpha=style.BAND_ALPHA, lw=0,
                    label=label)  # fmt: skip
    _note(ax, SIG * se)


def slope_line(ax, x, y_anchor, slope, label):
    """A guide of the predicted slope through ``y_anchor`` at the smallest ``x``."""

    x = np.asarray(sorted(x), dtype=float)
    ax.plot(x, y_anchor * (x / x[0]) ** slope, color=style.EXACT, ls="--", lw=1.2, label=label)


def frame(ax, legend: bool = True) -> None:
    """Limits from what was drawn (the noise bands reach down to nothing), the legend
    under the axes, where it covers no data, and the grid."""

    vals = ax.__dict__.get("_a5_values", [])
    if vals:
        hi = max(vals)
        lo = max(min(vals), hi * 1e-4)
        ax.set_ylim(lo / 2.5, hi * 2.5)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=6.8, frameon=False,
                  borderaxespad=0.0)  # fmt: skip
    core.recessive_grid(ax, "both")


def ticks(ax, values) -> None:
    ax.set_xticks(list(values))
    ax.set_xticklabels([f"{v:g}" for v in values])
    ax.minorticks_off()


def finish(fig, root: Path, tag: str, figure_id: str, title: str, caption: str, summary: dict,
           metrics: dict) -> Path:  # fmt: skip
    config = {"figure": figure_id, "src_tree": summary["provenance"]["src_tree"],
              "records": summary["provenance"]["n_records"]}  # fmt: skip
    prov = core.provenance(config) | {"physics_tag": tag}
    core.stamp(fig, title, prov, f"tier0/{figure_id}")
    return core.save(fig, root / "figures" / tag / "tier0", figure_id=figure_id, tier=TIER,
                     title=title, caption=caption, config=config, prov=prov, metrics=metrics,
                     source="scripts/validation/convergence (task A5)")  # fmt: skip


def _series(rows: list[dict], field: str):
    pts = [(r["dt"], r[field]["rel"], r[field]["se"]) for r in rows if field in r]
    return map(np.array, zip(*pts, strict=True))


def _verdict(g: dict) -> str:
    if not g:
        return "no data"
    if g["verdict"] == "cannot be evaluated":
        return "rate: cannot be evaluated"
    lo, hi = g["allowed"]
    # as in the report: a slope that rounds onto a bound is printed with a third decimal
    nd = 3 if min(abs(g["slope"] - lo), abs(g["slope"] - hi)) < 0.01 else 2
    return f"rate {g['slope']:+.{nd}f} ± {g['slope_se']:.{nd}f}: {g['verdict']}"


def time_step(summary: dict, root: Path, tag: str) -> Path:
    fig, axes = core.new_figure(4, width=4.0, height=5.0)
    a1, a2, a3, a4 = axes[0]
    metrics = {}
    # (a) analytic plume: the total residence, as designed and with centred nodes
    plume = summary.get("plume", {})
    all_x = []
    for key, suffix, col, mk, ls, lab in (
        ("dt_rows", "", style.MUTED, "s", ":", "nodes off-centre (as designed)"),
        ("centred_rows", "_centred", style.GLIDE, "o", "-", "nodes centred"),
    ):
        rows = plume.get(key, [])
        if not rows:
            continue
        x = np.array([r["dt"] for r in rows])
        e = np.array([r["total_rel"] for r in rows])
        sd = np.array([r["total_se"] for r in rows])
        noise(a1, x, sd, col)
        signed(a1, x, e, col, mk, f"{lab}: {_verdict(plume.get('rate_total' + suffix))}", ls)
        all_x += list(x)
        metrics[f"plume_total_rate{suffix}"] = (plume.get("rate_total" + suffix) or {}).get("slope")
    if all_x:
        xs = np.array(sorted(set(all_x)))
        # the derived error of the surface residence: −(Δt/T_L)²/24 to leading order
        a1.plot(xs, (xs / 100.0) ** 2 / 24.0, color=style.EXACT, ls="--", lw=1.2,
                label="derived: (Δt/T_L)²/24, slope 2")  # fmt: skip
        ticks(a1, [v for v in xs if v in (5, 10, 25, 50, 100, 200)])
    a1.set_xlabel("time step Δt (s); T_L = 100 s")
    a1.set_ylabel("|total surface residence against the exact solution|")
    a1.set_title("Analytic plume")
    # (b) pulse and (c) horizontal-h: backward against the finest step
    blocks = [(a2, "Emission pulse", summary.get("pulse", {}), [("", style.GLIDE)])]
    hx = summary.get("hx", {})
    for ax, title, block, _ in blocks:
        for fam, mk, ls, lab in (("S", "o", "-", "sub-step 1.875 s"), ("N", "s", ":", "32 sub-steps")):  # fmt: skip
            if fam not in block:
                continue
            x, e, s = _series(block[fam]["rows"], "vs_finest")
            col = style.GLIDE if fam == "S" else style.REFERENCE_MODEL
            noise(ax, x, s, col)
            g = block[fam]["backward_vs_finest"].get("grade", {})
            signed(ax, x, e, col, mk, f"{lab}: {_verdict(g)}", ls)
            metrics[f"pulse_{fam}_rate"] = g.get("slope")
        ax.set_title(title)
    if "S" in summary.get("pulse", {}):
        x, e, _ = _series(summary["pulse"]["S"]["rows"], "vs_finest")
        slope_line(
            a2,
            x,
            abs(e[np.argmax(x)]) * x.min() / x.max(),
            1,
            "predicted: slope 1 (through the largest step)",
        )
        ticks(a2, sorted(x))
    for patch, col, mk in (("upwind", style.GLIDE, "o"), ("downwind", style.ALT, "^")):
        block = hx.get(patch, {})
        for fam, ls in (("S", "-"), ("N", ":")):
            if fam not in block:
                continue
            x, e, s = _series(block[fam]["rows"], "vs_finest")
            g = block[fam]["backward_vs_finest"].get("grade", {})
            if fam == "S":
                noise(a3, x, s, col)
            lab = f"{patch}, {'1.875 s' if fam == 'S' else '32 sub-steps'}: {_verdict(g)}"
            signed(a3, x, e, col, mk, lab, ls)
            metrics[f"hx_{patch}_{fam}_rate"] = g.get("slope")
            if patch == "upwind" and fam == "S":
                slope_line(
                    a3,
                    x,
                    abs(e[np.argmax(x)]) * x.min() / x.max(),
                    1,
                    "predicted: slope 1 (through the largest step)",
                )
    if "S" in hx.get("upwind", {}):  # after the last log-axis call, which resets the ticks
        ticks(a3, sorted(next(iter(_series(hx["upwind"]["S"]["rows"], "vs_finest")))))
    a3.set_title("Horizontal change in h")
    for ax in (a2, a3):
        ax.set_xlabel("outer step Δt (s); shipped 60 s")
        ax.set_ylabel("|backward prediction against Δt = 15 s|")
    # (d) reciprocity gap against the step, linear axes
    for label, block, col, mk in (("pulse", summary.get("pulse", {}), style.GLIDE, "o"),
                                  ("h(x) upwind", hx.get("upwind", {}), style.REFERENCE_MODEL, "s"),
                                  ("h(x) downwind", hx.get("downwind", {}), style.ALT, "^")):  # fmt: skip
        if "S" not in block:
            continue
        x, g, s = _series(block["S"]["rows"], "gap")
        order = np.argsort(x)
        a4.errorbar(x[order], 100 * g[order], yerr=100 * SIG * s[order], color=col, marker=mk,
                    lw=1.2, capsize=2, label=label)  # fmt: skip
        fit = block["S"].get("gap_fit", {}).get("linear")
        if fit:
            xx = np.array([0.0, x.max()])
            a4.plot(xx, 100 * (fit["g0"] + fit["c"] * xx), color=col, ls="--", lw=1)
            metrics[f"gap_per_60s_{label}"] = 60 * fit["c"]
    a4.axhline(0, color=style.MUTED, lw=0.8)
    a4.set_xlabel("outer step Δt (s), sub-step 1.875 s")
    a4.set_ylabel("backward − forward (%) ± 2 s.e.")
    a4.set_title("Reciprocity gap")
    for ax in (a1, a2, a3):
        ax.axvline(60.0, color=style.MUTED, lw=1, ls=":") if ax is not a1 else None
        frame(ax)
    a4.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), fontsize=6.8, frameon=False)
    core.recessive_grid(a4, "y")
    fig.subplots_adjust(wspace=0.42, top=0.84, bottom=0.36, left=0.06, right=0.98)
    caption = (
        "Error against the time step on log axes, with the slope the scheme's order predicts "
        "(dashed) and each series' particle-noise band (shaded: below 2 standard errors); "
        "open markers are negative errors. (a) The analytic plume against its exact solution "
        "(homogeneous turbulence: second order). (b) The emission pulse and (c) the "
        "horizontal change in h: the backward prediction against the same case at Δt = 15 s, "
        "with the sub-step length held at 1.875 s (solid) and with the count held at 32 "
        "(dotted). (d) The backward prediction against the forward tracer at the same "
        "setting, with a straight-line fit (linear axes). The legends give the fitted rate "
        "and the grade of validation-plan §3."
    )
    return finish(fig, root, tag, "convergence_time_step", "Convergence: the time step", caption,
                  summary, metrics)  # fmt: skip


SITE_STYLE = {"MHD": (0, "o"), "TACd": (1, "s"), "TACn": (2, "^")}


def vertical_levels(summary: dict, root: Path, tag: str) -> Path | None:
    block = summary.get("realmet", {}).get("levels")
    if not block:
        return None
    labels = summary["realmet"]["site_labels"]
    fig, axes = core.new_figure(2, width=5.0, height=5.0)
    metrics = {}
    order = [k for k in block["order"] if k != block["reference"]]
    n_lev = [block["n_levels"][k] for k in order]
    for ax, name in zip(axes[0], ("0–40 m", "concentration"), strict=True):
        top = 0.0
        for site, (slot, mk) in SITE_STYLE.items():
            rows = {r["setting"]: r for r in block["table"][site][name]}
            e = np.array([rows[k]["vs_ref"]["rel"] for k in order])
            s = np.array([rows[k]["vs_ref"]["se"] for k in order])
            col = style.CATEGORICAL[slot]
            stretched = np.array([k != "ladder23" for k in order])
            x = np.array(n_lev, dtype=float)
            noise(ax, x[stretched], s[stretched], col)
            signed(ax, x[stretched], e[stretched], col, mk, labels[site])
            if (~stretched).any():  # the pre-A01 ladder: a different family, not joined
                ax.plot(x[~stretched], np.abs(e[~stretched]), mk, color=col, mfc=style.SURFACE
                        if e[~stretched][0] < 0 else col, mew=1.6, ms=9)  # fmt: skip
            cv = rows["40"]["member_cv"]
            ax.plot([x.min(), x.max()], [SIG * cv] * 2, color=col, ls=(0, (1, 2)), lw=1)
            top = max(top, float(np.abs(e).max()), SIG * cv)
            metrics[f"{site}_{name}_40_vs_finest"] = rows["40"]["vs_ref"]["rel"]
        ax.plot([], [], color=style.MUTED, ls=(0, (1, 2)), lw=1,
                label="2 s.e. of one release of 20,000 particles (site's colour)")  # fmt: skip
        ax.fill_between([], [], [], color=style.MUTED, alpha=style.BAND_ALPHA, lw=0,
                        label="shaded: below 2 s.e. of this study's paired difference")  # fmt: skip
        ax.axvline(40, color=style.MUTED, lw=1, ls=":")
        # the ladder's markers and the one-release lines are not drawn by `signed`, so the
        # frame's limits would not count them
        ax.__dict__.setdefault("_a5_values", []).append(top)
        ticks(ax, sorted(set(n_lev)))
        ax.set_xlabel(f"vertical levels to 15 km; reference {block['n_levels'][block['reference']]}"
                      "; default 40")  # fmt: skip
        ax.set_ylabel(f"|{name}: difference from the finest grid|")
        ax.set_title("0–40 m footprint" if name == "0–40 m" else "Footprint × synthetic emissions")
        frame(ax)
    fig.subplots_adjust(wspace=0.3, top=0.84, bottom=0.36, left=0.08, right=0.97)
    caption = (
        "Real meteorology (ERA5, 17 January 2024): difference from the finest vertical grid "
        "against the number of levels, paired by member, on log axes. Shaded: each series' "
        "particle-noise band in this study (below 2 standard errors of the paired "
        "difference). Dotted horizontal lines: 2 standard errors of one production release "
        "of 20,000 particles. The large separate marker is the 23-level ladder used before "
        "task A01. No rate is predicted for this setting; agreement with the finest grid "
        "bounds nothing beyond it."
    )
    return finish(fig, root, tag, "convergence_vertical_levels", "Convergence: the vertical grid",
                  caption, summary, metrics)  # fmt: skip


def particle_count(summary: dict, root: Path, tag: str) -> Path:
    fig, axes = core.new_figure(3, width=4.3, height=5.0)
    a1, a2, a3 = axes[0]
    metrics = {}
    plume = summary.get("plume", {})
    rows = plume.get("count_rows", [])
    if rows:
        x = np.array([r["n"] for r in rows], dtype=float)
        for key, col, mk, lab, gk in (("rms_total", style.GLIDE, "o", "total residence",
                                       "count_rate_total"),
                                      ("rms_cell", style.ALT, "s", "cells (L2)",
                                       "count_rate_cell")):  # fmt: skip
            y = np.array([r[key] for r in rows])
            g = plume[gk]["all_points"]
            core.log_band(
                a1, x, y, y * np.array([r["rms_se_fraction"] for r in rows]), color=col, label=None
            )
            a1.loglog(x, y, mk + "-", color=col, label=f"{lab}: {_verdict(g)}")
            metrics[f"plume_{key}_rate"] = g.get("slope")
        slope_line(a1, x, 1.7 * rows[0]["rms_total"], -0.5, "predicted: slope −½")
    a1.set_title("Analytic plume")
    cnt = summary.get("pulse", {}).get("count")
    if cnt:
        x = np.array([r["n"] for r in cnt["rows"]], dtype=float)
        for label, col, mk in (("forward", style.GLIDE, "o"), ("backward", style.ALT, "s")):
            y = np.array([r[f"rms_vs_{label}"] for r in cnt["rows"]])
            g = cnt["rates"][label]["all_points"]
            core.log_band(
                a2,
                x,
                y,
                y * np.array([r["rms_se_fraction"] for r in cnt["rows"]]),
                color=col,
                label=None,
            )
            a2.loglog(x, y, mk + "-", color=col, label=f"against {label}: {_verdict(g)}")
            metrics[f"pulse_vs_{label}_rate"] = g.get("slope")
        slope_line(a2, x, 1.7 * cnt["rows"][0]["rms_vs_forward"], -0.5, "predicted: slope −½")
    a2.set_title("Emission pulse")
    block = summary.get("realmet", {}).get("count")
    if block:
        labels = summary["realmet"]["site_labels"]
        for site, (slot, mk) in SITE_STYLE.items():
            t = block["table"][site]["0–40 m"]["rows"]
            x = np.array([r["n"] for r in t], dtype=float)
            y = np.array([r["rms"] for r in t])
            g = block["rates"][f"{site} / 0–40 m"]
            col = style.CATEGORICAL[slot]
            core.log_band(
                a3, x, y, y * np.array([r["rms_se_fraction"] for r in t]), color=col, label=None
            )
            a3.loglog(x, y, mk + "-", color=col, label=f"{labels[site]}: {_verdict(g)}")
            metrics[f"realmet_{site}_rate"] = g.get("slope")
        slope_line(a3, x, 1.7 * y[0], -0.5, "predicted: slope −½")
        ticks(a3, [float(v) for v in x])
    a3.set_title("Real meteorology, 0–40 m")
    for ax in (a1, a2, a3):
        ax.set_xlabel("particles N")
        ax.set_ylabel("RMS relative error of an N-particle estimate")
        frame(ax)
    fig.subplots_adjust(wspace=0.4, top=0.84, bottom=0.36, left=0.07, right=0.98)
    caption = (
        "RMS error of independent N-particle estimates against the reference, on log axes, "
        "with the predicted slope −½ (dashed); bands are ±2 standard errors of the RMS. "
        "(a) Analytic plume against the exact solution, Δt = 5 s. (b) Emission pulse: one "
        "backward release of N particles against the forward tracer and against the pooled "
        "backward prediction. (c) Real meteorology: one release of N particles against the "
        "mean of the largest-count members."
    )
    return finish(fig, root, tag, "convergence_particle_count", "Convergence: the particle count",
                  caption, summary, metrics)  # fmt: skip


def substeps_and_real_dt(summary: dict, root: Path, tag: str) -> Path:
    fig, axes = core.new_figure(3, width=4.3, height=5.0)
    a1, a2, a3 = axes[0]
    metrics = {}
    sub = summary.get("substeps_cited") or {}
    rows = [r for r in sub.get("rows", []) if "vs_finest" in r]
    if rows:
        x = np.array([r["n"] for r in rows], dtype=float)
        e = np.array([r["vs_finest"]["rel"] for r in rows])
        s = np.array([r["vs_finest"]["se"] for r in rows])
        noise(a1, x, s, style.GLIDE, "particle noise (2 s.e.)")
        signed(a1, x, e, style.GLIDE, "o", "emission pulse, Δt = 60 s (task RERUN)")
        slope_line(a1, x, 1.5 * abs(e[0]), -1, "guide: slope −1 (no rate is predicted)")
        a1.axvline(32, color=style.MUTED, lw=1, ls=":")
        ticks(a1, x)
        metrics["substeps_32_vs_finest"] = float(e[list(x).index(32.0)]) if 32.0 in x else None
    a1.set_xlabel("sub-steps per 60 s step; reference 128; default 32")
    a1.set_ylabel("|predicted enhancement against the finest count|")
    a1.set_title("Sub-step count (cited)")
    rm = summary.get("realmet", {})
    for ax, fam, title in ((a2, "S", "Real met: Δt at sub-step 1.875 s"),
                           (a3, "N", "Real met: Δt at 32 sub-steps")):  # fmt: skip
        block = rm.get(f"dt_{fam}")
        if block:
            order = [k for k in block["order"] if k != block["reference"]]
            for site, (slot, mk) in SITE_STYLE.items():
                rws = {r["setting"]: r for r in block["table"][site]["0–40 m"]}
                x = np.array(order, dtype=float)
                e = np.array([rws[k]["vs_ref"]["rel"] for k in order])
                s = np.array([rws[k]["vs_ref"]["se"] for k in order])
                col = style.CATEGORICAL[slot]
                noise(ax, x, s, col)
                g = block["rates"][f"{site} / 0–40 m"]
                signed(ax, x, e, col, mk, f"{rm['site_labels'][site]}: {_verdict(g)}")
                metrics[f"realmet_dt_{fam}_{site}"] = g.get("slope")
            ticks(ax, sorted(float(k) for k in order))
            ax.axvline(60.0, color=style.MUTED, lw=1, ls=":")
            ax.set_xlabel(f"outer step Δt (s); reference {block['reference']} s")
        ax.set_ylabel("|0–40 m footprint against the finest step|")
        ax.set_title(title)
    for ax in (a1, a2, a3):
        frame(ax)
    fig.subplots_adjust(wspace=0.4, top=0.84, bottom=0.36, left=0.07, right=0.98)
    caption = (
        "(a) The sub-step count on the emission pulse, from task RERUN's records (decision "
        "0027; not rerun): the predicted enhancement against 128 sub-steps, paired by seed. "
        "(b, c) Real meteorology: the 0–40 m footprint against the finest outer step of each "
        "sweep, with the sub-step length held (b) and with the count held (c). Shaded: below "
        "2 standard errors. Open markers are negative differences."
    )
    return finish(fig, root, tag, "convergence_substeps_real_met",
                  "Convergence: sub-step count, and the time step on real meteorology", caption,
                  summary, metrics)  # fmt: skip


BUILDERS = {
    "convergence_time_step": time_step,
    "convergence_vertical_levels": vertical_levels,
    "convergence_particle_count": particle_count,
    "convergence_substeps_real_met": substeps_and_real_dt,
}


FIGURES_START, FIGURES_END = "<!-- figures:start -->", "<!-- figures:end -->"


def write_figure_section(root: Path, drawn: list[Path]) -> None:
    """Put the figures, with their captions, at the end of ``<root>/convergence.md``
    (``analyse.py`` rewrites that page without them; this adds them back)."""

    page = root / "convergence.md"
    if not page.exists():
        return
    text = page.read_text()
    if FIGURES_START in text:
        text = text[: text.index(FIGURES_START)]
    block = [FIGURES_START, "## Figures", ""]
    for path in drawn:
        meta = json.loads(path.with_suffix(".json").read_text())
        block += [f"![{meta['title']}]({path.relative_to(root).as_posix()})", "",
                  meta["caption"], ""]  # fmt: skip
    block.append(FIGURES_END)
    page.write_text(text.rstrip("\n") + "\n\n" + "\n".join(block) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=core.REPO_ROOT / "docs" / "validation")
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args(argv)
    summary = json.loads((args.summary or args.root / "convergence-summary.json").read_text())
    tag = physics_tag_of(summary["provenance"]["src_tree"])
    drawn = []
    for name, build in BUILDERS.items():
        path = build(summary, args.root, tag)
        print(name, path)
        if path:
            drawn.append(Path(path))
    write_figure_section(args.root, drawn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
