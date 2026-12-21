"""Analysis for the vertical-grid sensitivity studies (tasks A5A-GRID and CONVFIX).

One module, one subcommand per analysis; the particle runs are made by
``run_grid.py``. Run from the worktree root with ``PYTHONPATH=src``:

    python scripts/validation/grid_sensitivity/analysis.py <command> [args]

Commands (each prints its own ``--help``):

- ``tables RECORDS A5_RECORDS [--extra DIR ...] [--out-json F] [--out-md F]``: the
  study's tables from the run records (formerly ``tables.py``; ``--extra`` adds
  task CONVFIX's records);
- ``convfix-tables``: task CONVFIX's tables (option on against production and
  placement-only, 40 vs 240 and 160 levels, both cases);
- ``wellmixed OUT``: exact well-mixed test on real columns, option off and on (CONVFIX);
- ``fixture OUT``: the real-column fixture of ``tests/test_convection_mass_layers.py``;
- ``diagnosis OUT``: the cloud diagnosis on the rebuilt pressure, offline (CONVFIX);
- ``pick-case OUT``: the extra convective case by CONVFIX's pre-stated rule;
- ``ft-closure OUT``: the free-troposphere closure's fields offline (formerly
  ``ft_offline.py``);
- ``conv-offline OUT``: the first well-mixed probe, superseded (formerly
  ``conv_offline.py``);
- ``conv-wellmixed-true OUT``: the Monte-Carlo well-mixed probe against the true air
  mass (formerly ``conv_wellmixed_true.py``);
- ``conv-columns [OUT]``: cloud diagnostics in the receptor box on six grids
  (formerly ``conv_columns.py``);
- ``conv-profile OUT``: where backward convection takes particles from (formerly
  ``conv_profile.py``);
- ``flexpart-grid OUT``: the FLEXPART-style 74-level grid (formerly ``flexpart_grid.py``).

The legacy commands keep the old scripts' arguments and outputs. The exact
well-mixed operator below (`column_test`) is also imported by the tests.

Exact (deterministic) well-mixed test of the convective redistribution (task CONVFIX).

A mass-proportional ensemble of particles is represented by its mass in fine height
sub-bins of one column. One convection event moves it exactly, as
``EmanuelReducedConvection._redistribute_particles`` moves particles:

- each sub-bin's host layer is its nearest level (the code's rule, at the sub-bin
  midpoint; sub-bin edges include every height midpoint, so no sub-bin straddles two
  host cells);
- the fraction ``P[i, i]`` of host cell i stays where it is;
- the fraction ``P[i, j]`` (j ≠ i) lands in cell j with the placement's distribution,
  evaluated by quadrature on a regular grid of uniform numbers: with the option
  ``mass_consistent_layers``, ``EmanuelReducedConvection._place_in_cell_by_mass``
  itself; without it, the production formula (uniform between levels j-1 and j).

``P`` is the scheme's own transition matrix (``transition_matrices``), backward or
forward. Repeating the event gives the ensemble after several events. The result is
compared with a reference air mass in height bins, from a reference pressure profile
given by the caller (ln p interpolated linearly in height between its levels). On
synthetic columns the caller gives the hydrostatic truth on a fine grid, independent
of the height grid. On real columns (``reference_pressure``) it is NOT the true air
mass: below 20 m it is an ln-p extrapolation of two grid levels, above 20 m the
column's own AGL pressure ln-p interpolated, the same model the option uses for its
cell bounds and placement, so above 20 m that check is not independent (review of
PR #107, S2; the reviewer's independent check from the raw 137 model levels and the
surface pressure is ``outputs/agents/CONVFIX/review/wm_true.py``).

No Monte-Carlo noise, so 0–10 m (about 0.1% of a column's mass) is resolved. Used
by ``tests/test_convection_mass_layers.py`` (synthetic columns) and by
``analysis.py wellmixed`` (real January 2024 columns).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convergence"))
import analyse  # noqa: E402
import common  # noqa: E402
import grading  # noqa: E402

BINS_M = (
    (0.0, 10.0),
    (10.0, 40.0),
    (40.0, 100.0),
    (100.0, 300.0),
    (300.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 5000.0),
    (5000.0, 15000.0),
)
N_QUADRATURE = 4000


def _interp_lnp(z_ref: np.ndarray, p_ref: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pressure at heights ``z`` by ln-p interpolation (extrapolation at the ends)."""

    lp = np.log(p_ref)
    j = np.clip(np.searchsorted(z_ref, z) - 1, 0, z_ref.size - 2)
    f = (z - z_ref[j]) / (z_ref[j + 1] - z_ref[j])
    return np.exp(lp[j] + f * (lp[j + 1] - lp[j]))


def sub_bin_edges(heights: np.ndarray, bins=BINS_M, fine_m: float = 0.5) -> np.ndarray:
    """Sub-bin edges: every level, height midpoint and bin edge, plus a fine grid
    (``fine_m`` below 100 m, 5 m to 2 km, 25 m above)."""

    top = float(heights[-1])
    mids = 0.5 * (heights[:-1] + heights[1:])
    fine = np.concatenate(
        [
            np.arange(0.0, 100.0, fine_m),
            np.arange(100.0, 2000.0, 5.0),
            np.arange(2000.0, top, 25.0),
        ]
    )
    edges = np.concatenate([heights, mids, fine, [e for b in bins for e in b if e <= top]])
    edges = np.unique(np.clip(edges, heights[0], top))
    return edges


def host_of(z: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """The code's host rule (`_redistribute_particles`): nearest level, ties upward."""

    n_lev = heights.size
    up = np.clip(np.searchsorted(heights, z), 1, n_lev - 1)
    lo = up - 1
    return np.where((z - heights[lo]) < (heights[up] - z), lo, up)


def placement_matrix(
    heights: np.ndarray,
    layer_pressure: np.ndarray | None,
    edges: np.ndarray,
    n_quad: int = N_QUADRATURE,
) -> np.ndarray:
    """[Z, B] probability that a mover to level j lands in sub-bin b."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    n_lev = heights.size
    u = (np.arange(n_quad) + 0.5) / n_quad
    dest = np.repeat(np.arange(n_lev), n_quad)
    uu = np.tile(u, n_lev)
    if layer_pressure is None:  # production: uniform between levels j-1 and j
        lo = heights[np.clip(dest - 1, 0, None)]
        z = lo + uu * (heights[dest] - lo)
    else:
        h = torch.as_tensor(heights, dtype=torch.float64).unsqueeze(0).expand(dest.size, -1)
        z = (
            EmanuelReducedConvection._place_in_cell_by_mass(
                h,
                torch.as_tensor(layer_pressure, dtype=torch.float64).unsqueeze(0),
                torch.zeros(dest.size, dtype=torch.long),
                torch.as_tensor(dest),
                torch.as_tensor(uu),
            )
            .numpy()
            .astype(np.float64)
        )
    b = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, edges.size - 2)
    out = np.zeros((n_lev, edges.size - 1))
    np.add.at(out, (dest, b), 1.0 / n_quad)
    return out


def evolve(
    mass: np.ndarray,
    edges: np.ndarray,
    heights: np.ndarray,
    prob: np.ndarray,
    place: np.ndarray,
    n_events: int,
) -> list[np.ndarray]:
    """Sub-bin masses after 1..n_events events (list of [B])."""

    centre = 0.5 * (edges[:-1] + edges[1:])
    host = host_of(centre, heights)
    n_lev = heights.size
    onehot = np.zeros((edges.size - 1, n_lev))
    onehot[np.arange(centre.size), host] = 1.0
    stay = np.diag(prob)
    move = prob - np.diag(stay)
    out = []
    m = mass.copy()
    for _ in range(n_events):
        cell = onehot.T @ m  # [Z]
        m = m * stay[host] + (cell @ move) @ place
        out.append(m.copy())
    return out


def bin_shares(mass: np.ndarray, edges: np.ndarray, bins=BINS_M) -> np.ndarray:
    lo, hi = edges[:-1], edges[1:]
    total = mass.sum()
    return np.array([mass[(lo >= a) & (hi <= b)].sum() / total for a, b in bins])


def reference_pressure(h: np.ndarray, p: np.ndarray, z_fix: float = 20.0) -> np.ndarray:
    """Reference pressure on a column's levels, independent of the surface pressure:
    below ``z_fix``, ln p extrapolated linearly in height from the two lowest levels
    at or above it (the reference of task A5A-GRID's ``conv_wellmixed_true``); the
    column's own pressure above. Not the true air mass: above ``z_fix`` it is the
    model the option itself uses (review of PR #107, S2)."""

    k2 = int((h < z_fix).sum())
    lp = np.log(p)
    slope = (lp[k2 + 1] - lp[k2]) / (h[k2 + 1] - h[k2])
    return np.where(h < z_fix, np.exp(lp[k2] + slope * (h - h[k2])), p)


def true_sub_bin_mass(edges: np.ndarray, z_ref: np.ndarray, p_ref: np.ndarray) -> np.ndarray:
    p = _interp_lnp(z_ref, p_ref, edges)
    return p[:-1] - p[1:]


def column_test(
    heights: np.ndarray,
    prob: np.ndarray,
    layer_pressure: np.ndarray | None,
    z_ref: np.ndarray,
    p_ref: np.ndarray,
    n_events: int = 5,
    bins=BINS_M,
) -> np.ndarray:
    """Relative change of each bin's share against the reference air mass given by
    ``z_ref``, ``p_ref`` (see the module docstring for what it is), [n_events, nbins]."""

    edges = sub_bin_edges(heights, bins)
    m0 = true_sub_bin_mass(edges, z_ref, p_ref)
    ref = bin_shares(m0, edges, bins)
    place = placement_matrix(heights, layer_pressure, edges)
    res = evolve(m0, edges, heights, prob, place, n_events)
    return np.array([bin_shares(m, edges, bins) / ref - 1.0 for m in res])


# ---------------------------------------------------------------------------
# Task CONVFIX: offline records on real January 2024 columns
# ---------------------------------------------------------------------------

A5_CACHE = "/scratch/u6za/chxmr.u6za/glide-A5-metcache"
JAN_STORE = "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
BOX = {"lon": (-20.0, 10.0), "lat": (45.0, 62.0)}  # around the receptors (A5A-GRID)


def study_windows(every_hours: int = 6) -> list[str]:
    """The study's window start times (15 Jan 13 UTC to 17 Jan 13 UTC), every N h."""

    times = (
        [f"20240115T{h:02d}00" for h in range(13, 24)]
        + [f"20240116T{h:02d}00" for h in range(24)]
        + [f"20240117T{h:02d}00" for h in range(14)]
    )
    return times[::every_hours]


def window_path(cache, levels: int, when: str):
    from pathlib import Path

    hits = sorted(Path(cache).glob(f"L{levels}_{when}_*.pt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one L{levels} window at {when} in {cache}, got {hits}")
    return hits[0]


def box_mask(window) -> np.ndarray:
    lon2, lat2 = np.meshgrid(np.asarray(window.metadata.lon), np.asarray(window.metadata.lat))
    return (
        (lon2 >= BOX["lon"][0])
        & (lon2 <= BOX["lon"][1])
        & (lat2 >= BOX["lat"][0])
        & (lat2 <= BOX["lat"][1])
    ).ravel()


def cmd_wellmixed(args) -> int:
    """Exact well-mixed test on real columns (A5's saved windows), option off and on."""

    import json
    from pathlib import Path

    from lpdm.convection.emanuel import EmanuelReducedConvection

    torch.set_grad_enabled(False)
    cpu = torch.device("cpu")
    res: dict = {"bins_m": BINS_M, "n_events": args.events, "grids": {}, "method": __doc__}
    for g in [int(x) for x in args.grids.split(",")]:
        per_window = []
        for when in study_windows(args.every_hours):
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            entry = {"when": when}
            base = None
            for on in (False, True):
                conv = EmanuelReducedConvection(mass_consistent_layers=on)
                cols = conv.column_state(w, t_alpha=0.5, device=cpu, dtype=torch.float32)
                if base is None:
                    idx = np.flatnonzero(cols.fires.numpy() & box_mask(w))
                    if idx.size > args.max_columns:
                        idx = np.sort(
                            np.random.default_rng(0).choice(idx, args.max_columns, replace=False)
                        )
                    base = idx
                    p0 = cols.pressure_pa[torch.as_tensor(idx)].double().numpy()
                    h0 = cols.height_m[torch.as_tensor(idx)].double().numpy()
                if base.size == 0:
                    break
                use = torch.as_tensor(base)
                for direction in ("backward", "forward"):
                    prob = conv.transition_matrices(
                        cols, use, backward=direction == "backward"
                    ).double()
                    out = []
                    for k in range(base.size):
                        p_ref = reference_pressure(h0[k], p0[k])
                        lp = (
                            None
                            if cols.layer_pressure_pa is None
                            else cols.layer_pressure_pa[base[k]].double().numpy()
                        )
                        out.append(
                            column_test(h0[k], prob[k].numpy(), lp, h0[k], p_ref, args.events)
                        )
                    r = np.array(out)  # [col, event, bin]
                    entry[f"{'on' if on else 'off'}_{direction}"] = {
                        "mean": r.mean(axis=0).tolist(),
                        "max_abs": np.abs(r).max(axis=0).tolist(),
                    }
                if on:
                    lpc = cols.layer_pressure_pa[use].double().numpy()
                    entry["p0_rebuilt_minus_reference_pa"] = {
                        "median": float(
                            np.median(
                                lpc[:, 0]
                                - np.array(
                                    [reference_pressure(h0[k], p0[k])[0] for k in range(base.size)]
                                )
                            )
                        )
                    }
            entry["n_columns"] = int(base.size)
            per_window.append(entry)
            if base.size:
                print(
                    f"L{g} {when}: {base.size} cols; 0-10/10-40 m after 1 event (%): "
                    f"off {100 * np.array(entry['off_backward']['mean'][0][:2])}, "
                    f"on {100 * np.array(entry['on_backward']['mean'][0][:2])}",
                    flush=True,
                )
            del w
        summ = {}
        for key in ("off_backward", "on_backward", "off_forward", "on_forward"):
            m = np.array([e[key]["mean"] for e in per_window if key in e])  # [win, event, bin]
            summ[key] = {
                "mean_over_windows": m.mean(axis=0).tolist(),
                "se_over_windows": (m.std(axis=0, ddof=1) / np.sqrt(m.shape[0])).tolist(),
                "max_abs_any_column": np.max(
                    [e[key]["max_abs"] for e in per_window if key in e], axis=0
                ).tolist(),
            }
        res["grids"][str(g)] = {"windows": per_window, "summary": summ}
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


def cmd_fixture(args) -> int:
    """The real-column fixture of ``tests/test_convection_mass_layers.py``: eight firing
    columns of the receptor box at 17 Jan 2024 12-13 UTC (t_alpha 0.5), 40 and 240 levels."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    torch.set_grad_enabled(False)
    out = {}
    idx = None
    for g in (40, 240):
        w = torch.load(window_path(args.cache, g, "20240117T1200"), weights_only=False)
        cols = EmanuelReducedConvection().column_state(
            w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32
        )
        if idx is None:
            cand = np.flatnonzero(cols.fires.numpy() & box_mask(w))
            idx = cand[np.linspace(0, cand.size - 1, 8).astype(int)]
        sp0, sp1 = w.channel("sp")
        sp = (0.5 * (sp0[0] + sp1[0])).reshape(-1).numpy()
        out[f"L{g}_t"] = cols.t[idx].numpy()
        out[f"L{g}_q"] = cols.q[idx].numpy()
        out[f"L{g}_pressure_pa"] = cols.pressure_pa[idx].numpy()
        out[f"L{g}_height_m"] = cols.height_m[idx].numpy()
        out[f"L{g}_sp_pa"] = sp[idx]
        out[f"L{g}_fires"] = cols.fires[idx].numpy()
    out["column_index"] = idx
    out["window"] = np.array(
        "2024-01-17T12:00 to 13:00 UTC, t_alpha 0.5, A5 met box (EUROPE Jan 2024 ERA5 store)"
    )
    np.savez_compressed(args.out, **out)
    return 0


def cmd_diagnosis(args) -> int:
    """What the cloud diagnosis would do if it were given the rebuilt pressure: the
    option leaves it on the production pressure; this measures the alternative offline
    (firing share, LCL/LNB heights, cloud-base flux in the receptor box)."""

    import json
    from pathlib import Path

    from lpdm.convection.emanuel import EmanuelReducedConvection

    torch.set_grad_enabled(False)
    cpu = torch.device("cpu")
    res: dict = {"grids": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        rows = []
        for when in study_windows(args.every_hours):
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            conv = EmanuelReducedConvection(mass_consistent_layers=True)
            a = conv.column_state(w, t_alpha=0.5, device=cpu, dtype=torch.float32)
            # The same diagnosis on the rebuilt pressure: give the window that pressure.
            lp = a.layer_pressure_pa
            n_lon, n_lat = len(w.metadata.lon), len(w.metadata.lat)
            p3 = (lp / 100.0).transpose(0, 1).reshape(-1, n_lat, n_lon)
            if not a.ascending:
                p3 = p3.flip(0)
            import dataclasses

            w2 = dataclasses.replace(w, pressure_hpa=(p3.contiguous(), p3.contiguous()))
            b = EmanuelReducedConvection().column_state(
                w2, t_alpha=0.5, device=cpu, dtype=torch.float32
            )
            box = box_mask(w)
            fa, fb = a.fires.numpy() & box, b.fires.numpy() & box
            both = fa & fb
            h = a.height_m.numpy()
            row = {
                "when": when,
                "fire_share": [float(fa.sum() / box.sum()), float(fb.sum() / box.sum())],
                "fire_agreement": float(both.sum() / max(1, (fa | fb).sum())),
                "m_b_mean_box": [
                    float(a.m_b.numpy()[box].mean()),
                    float(b.m_b.numpy()[box].mean()),
                ],
                "z_lcl_median_both": [
                    float(np.median(h[both, a.i_lcl.numpy()[both]])),
                    float(np.median(h[both, b.i_lcl.numpy()[both]])),
                ],
                "z_lnb_median_both": [
                    float(np.median(h[both, a.i_lnb.numpy()[both]])),
                    float(np.median(h[both, b.i_lnb.numpy()[both]])),
                ],
                "lcl_index_changed_share": float(
                    (a.i_lcl.numpy()[both] != b.i_lcl.numpy()[both]).mean()
                ),
                "lnb_index_changed_share": float(
                    (a.i_lnb.numpy()[both] != b.i_lnb.numpy()[both]).mean()
                ),
            }
            rows.append(row)
            print(f"L{g} {when}: {row}", flush=True)
            del w, w2
        r = np.array([x["m_b_mean_box"][1] / x["m_b_mean_box"][0] - 1 for x in rows])
        res["grids"][str(g)] = {
            "windows": rows,
            "m_b_box_rel_change": {
                "mean": float(r.mean()),
                "se": float(r.std(ddof=1) / np.sqrt(r.size)),
            },
        }
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


def cmd_pick_case(args) -> int:
    """The extra convective case by the rule fixed in dev/agent/progress/CONVFIX.md:
    among release days 19-30 Jan 2024, the largest mean cloud-base mass flux over all
    columns of the receptor box in the met window 12-13 UTC (t_alpha 0.5, production
    scheme, 40 levels). Windows are read from the January store."""

    import json
    from datetime import UTC, datetime, timedelta
    from pathlib import Path

    from lpdm.convection.emanuel import EmanuelReducedConvection
    from lpdm.met_reader import ArcoEra5ZarrReader, BoundingBoxRequest, SpatialBounds, TimeBounds
    from lpdm.vertical_grid import stretched_agl_levels

    torch.set_grad_enabled(False)
    repo = Path(__file__).resolve().parents[3]
    reader = ArcoEra5ZarrReader(
        zarr_store=str(repo / JAN_STORE),
        channel_names=("u", "v", "w", "blh", "sp", "t", "q"),
        device="cpu",
        agl_levels_m=stretched_agl_levels(40, 15000.0),
    )
    spatial = SpatialBounds(
        lon_min=-60.0, lon_max=30.0, lat_min=30.0, lat_max=75.0, z_min=0.0, z_max=15000.0
    )
    rows = []
    for day in range(19, 31):
        t0 = datetime(2024, 1, day, 12, tzinfo=UTC)
        w = reader.fetch_hourly_window(
            BoundingBoxRequest(
                spatial=spatial, time=TimeBounds(start=t0, end=t0 + timedelta(hours=1))
            )
        )
        c = EmanuelReducedConvection().column_state(
            w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32
        )
        box = box_mask(w)
        row = {
            "day": f"2024-01-{day:02d}",
            "m_b_mean_box": float(c.m_b.numpy()[box].mean()),
            "fire_share_box": float((c.fires.numpy() & box).sum() / box.sum()),
        }
        rows.append(row)
        print(row, flush=True)
    best = max(rows, key=lambda r: (r["m_b_mean_box"], -int(r["day"][-2:])))
    Path(args.out).write_text(
        json.dumps({"rule": cmd_pick_case.__doc__, "rows": rows, "chosen": best}, indent=1)
    )
    print("chosen", best)
    return 0


# ---------------------------------------------------------------------------
# pick-days (task CONVDAYS)
# ---------------------------------------------------------------------------

RECEPTORS = {  # name: (lon, lat, release hour UTC); the study's three receptor-times
    "MHD": (-9.9046, 53.3267, 13),
    "TACd": (1.1387, 52.5176, 13),
    "TACn": (1.1387, 52.5176, 6),
}
SECTOR_KM = (50.0, 1000.0)
SECTOR_HALF_DEG = 45.0
WIND_TOP_M = 1500.0


def _jan_reader(levels: int = 40):
    from lpdm.met_reader import ArcoEra5ZarrReader
    from lpdm.vertical_grid import stretched_agl_levels

    repo = Path(__file__).resolve().parents[3]
    return ArcoEra5ZarrReader(
        zarr_store=str(repo / JAN_STORE),
        channel_names=("u", "v", "w", "blh", "sp", "t", "q"),
        device="cpu",
        agl_levels_m=stretched_agl_levels(levels, 15000.0),
    )


def _fetch(reader, t0):
    from datetime import timedelta

    from lpdm.met_reader import BoundingBoxRequest, SpatialBounds, TimeBounds

    spatial = SpatialBounds(
        lon_min=-60.0, lon_max=30.0, lat_min=30.0, lat_max=75.0, z_min=0.0, z_max=15000.0
    )
    return reader.fetch_hourly_window(
        BoundingBoxRequest(spatial=spatial, time=TimeBounds(start=t0, end=t0 + timedelta(hours=1)))
    )


def release_slots(day: int, hour: int) -> list:
    """The four 6-hourly window starts (00, 06, 12, 18 UTC) in (release - 24 h, release],
    the release slot first."""

    from datetime import UTC, datetime, timedelta

    rel = datetime(2024, 1, day, hour, tzinfo=UTC)
    first = rel.replace(hour=(hour // 6) * 6)
    return [first - timedelta(hours=6 * k) for k in range(4)]


def upwind_sector(window, site: tuple[float, float]) -> tuple[np.ndarray, float]:
    """Columns (flat index iy * n_lon + ix) 50-1,000 km from ``site`` whose bearing from it
    is within 45 degrees of the direction the mean 0-1,500 m wind comes from (wind at
    the grid point nearest the site, t_alpha 0.5); and that direction (degrees)."""

    lon = np.asarray(window.metadata.lon, dtype=np.float64)
    lat = np.asarray(window.metadata.lat, dtype=np.float64)
    lev = np.asarray(window.metadata.level, dtype=np.float64)
    ix, iy = int(np.abs(lon - site[0]).argmin()), int(np.abs(lat - site[1]).argmin())
    low = lev <= WIND_TOP_M
    uv = []
    for name in ("u", "v"):
        a, b = window.channel(name)
        col = 0.5 * (a[:, iy, ix] + b[:, iy, ix])
        uv.append(float(col.double().numpy()[low].mean()))
    from_deg = (np.degrees(np.arctan2(uv[0], uv[1])) + 180.0) % 360.0
    lon2, lat2 = np.meshgrid(lon, lat)
    p1, p2 = np.radians(site[1]), np.radians(lat2)
    dl = np.radians(lon2 - site[0])
    bearing = (
        np.degrees(
            np.arctan2(
                np.sin(dl) * np.cos(p2),
                np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl),
            )
        )
        % 360.0
    )
    d = np.ravel(
        2 * 6371.0 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))
    )  # fmt: skip
    off = np.abs((bearing.ravel() - from_deg + 180.0) % 360.0 - 180.0)
    keep = (d >= SECTOR_KM[0]) & (d <= SECTOR_KM[1]) & (off <= SECTOR_HALF_DEG)
    return np.flatnonzero(keep), float(from_deg)


def cmd_pick_days(args) -> int:
    """Task CONVDAYS's days by the rule committed in dev/agent/progress/CONVDAYS.md before
    any scan or run (meteorology only; production scheme, stretched 40 levels, windows
    read from the January 2024 store). Candidates: release days 3-31 January 2024
    except 17 and 19. Upwind sector of a receptor-time (MHD 13 UTC, TACd 13 UTC, TACn
    06 UTC): from the window starting at the release's 6-hourly slot (12 or 06 UTC;
    t_alpha 0.5), the mean wind over levels <= 1,500 m AGL at the grid point nearest the
    receptor; every column 50-1,000 km away whose bearing from the receptor is within
    45 degrees of the direction the wind comes from. Index I: the sector mean of the
    cloud-base mass flux m_b (non-firing columns count as 0; column_state, t_alpha 0.5),
    averaged over the four 6-hourly windows (00, 06, 12, 18 UTC) whose start lies in
    (release - 24 h, release]; the sector fixed at the release slot. Per day I_M = I(MHD),
    I_T = mean(I(TACd), I(TACn)), I_max = max(I_M, I_T). Picks in order, each from the
    days not yet picked, ties to the earliest: 1 S_M largest I_M; 2 S_T largest I_T; 3 N
    smallest I_max; 4 W I_max closest to the median of I_max over all candidates; 5 S2
    largest I_max; 6 N2 smallest I_max. 17 and 19 January are reported for context."""

    from datetime import datetime

    from lpdm.convection.emanuel import EmanuelReducedConvection

    torch.set_grad_enabled(False)
    reader = _jan_reader(40)
    days = list(range(3, 32))
    candidates = [d for d in days if d not in (17, 19)]

    slots = release_slots

    need = sorted({t for d in days for (_, _, h) in RECEPTORS.values() for t in slots(d, h)})
    m_b: dict[datetime, np.ndarray] = {}
    sectors: dict[tuple[int, str], tuple[np.ndarray, float]] = {}
    slot_of = {(d, r): slots(d, h)[0] for d in days for r, (_, _, h) in RECEPTORS.items()}
    for t in need:
        w = _fetch(reader, t)
        c = EmanuelReducedConvection().column_state(
            w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32
        )
        m_b[t] = c.m_b.numpy().astype(np.float64)
        for (d, r), ts in slot_of.items():
            if ts == t:
                sectors[(d, r)] = upwind_sector(w, RECEPTORS[r][:2])
        print(f"{t:%Y-%m-%dT%H}: domain mean m_b {m_b[t].mean():.5f}", flush=True)
        del w, c
    rows = []
    for d in days:
        row: dict = {"day": f"2024-01-{d:02d}", "candidate": d in candidates}
        for r, (_, _, h) in RECEPTORS.items():
            idx, from_deg = sectors[(d, r)]
            vals = [float(m_b[t][idx].mean()) for t in slots(d, h)]
            row[r] = {"I": float(np.mean(vals)), "per_window": vals,
                      "wind_from_deg": from_deg, "n_columns": int(idx.size)}  # fmt: skip
        row["I_M"] = row["MHD"]["I"]
        row["I_T"] = 0.5 * (row["TACd"]["I"] + row["TACn"]["I"])
        row["I_max"] = max(row["I_M"], row["I_T"])
        rows.append(row)
        print(
            f"{row['day']}: I_M {row['I_M']:.5f}  I_T {row['I_T']:.5f}  "
            f"(MHD from {row['MHD']['wind_from_deg']:.0f}, TAC13 from "
            f"{row['TACd']['wind_from_deg']:.0f}, TAC06 from {row['TACn']['wind_from_deg']:.0f})",
            flush=True,
        )
    cand = [r for r in rows if r["candidate"]]
    median = float(np.median([r["I_max"] for r in cand]))
    picks: list[tuple[str, dict]] = []

    def take(label, key, sign):
        left = [r for r in cand if r["day"] not in {p["day"] for _, p in picks}]
        best = min(left, key=lambda r: (sign * key(r), r["day"]))
        picks.append((label, best))

    take("S_M", lambda r: r["I_M"], -1)
    take("S_T", lambda r: r["I_T"], -1)
    take("N", lambda r: r["I_max"], +1)
    take("W", lambda r: abs(r["I_max"] - median), +1)
    take("S2", lambda r: r["I_max"], -1)
    take("N2", lambda r: r["I_max"], +1)
    out = {
        "rule": cmd_pick_days.__doc__,
        "median_I_max": median,
        "rows": rows,
        "picks": [{"label": lab, "day": p["day"], "I_M": p["I_M"], "I_T": p["I_T"]} for lab, p in picks],
    }  # fmt: skip
    Path(args.out).write_text(json.dumps(out, indent=1))
    for p in out["picks"]:
        print(f"pick {p['label']}: {p['day']}  I_M {p['I_M']:.5f}  I_T {p['I_T']:.5f}", flush=True)
    return 0


def _cached_window(caches: list[Path], levels: int, t, readers: dict):
    stamp = f"{t:%Y%m%dT%H%M}"
    for d in caches:
        hits = sorted(Path(d).glob(f"L{levels}_{stamp}_*.pt"))
        if len(hits) == 1:
            return torch.load(hits[0], weights_only=False), str(hits[0].parent)
    if levels not in readers:
        readers[levels] = _jan_reader(levels)
    return _fetch(readers[levels], t), "store"


def surface_ventilation(heights, prob, layer_pressure, top_m: float = 40.0, n_quad: int = 1000):
    """Fraction of the air in 0-``top_m`` (distributed by the option's own air mass) that
    one backward event takes above ``top_m``: the exact operator of ``column_test``
    (host cells, stayers, movers placed in their cell by mass)."""

    bins = ((0.0, top_m), (top_m, float(heights[-1])))
    edges = sub_bin_edges(heights, bins)
    centre = 0.5 * (edges[:-1] + edges[1:])
    low = centre < top_m
    m0 = true_sub_bin_mass(edges, heights, layer_pressure) * low
    place = placement_matrix(heights, layer_pressure, edges, n_quad)
    m1 = evolve(m0, edges, heights, prob, place, 1)[0]
    return 1.0 - m1[low].sum() / m0.sum()


def cmd_ventilation(args) -> int:
    """Task CONVDAYS item 4, offline, option on: how the cloud diagnosis and the
    ventilation of the lowest 40 m differ between 40 and 240 levels in the upwind sector
    of each receptor-time (``upwind_sector``, from the 40-level window at the release
    slot), over the four 6-hourly windows of the 24 h before release (``release_slots``;
    t_alpha 0.5). Per window and grid: firing share, sector-mean m_b (non-firing 0),
    median cloud base and top heights of firing columns, and the sector-mean
    ventilation V (``surface_ventilation``; 0 for non-firing columns), from up to
    ``--max-columns`` columns firing on either grid (seeded subsample, the same columns
    on both grids). The prediction tested is in dev/agent/progress/CONVDAYS.md."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    torch.set_grad_enabled(False)
    cpu = torch.device("cpu")
    caches = [Path(c) for c in args.cache_dirs.split(",")]
    readers: dict = {}
    conv = EmanuelReducedConvection(mass_consistent_layers=True)
    res: dict = {"method": cmd_ventilation.__doc__, "days": {}}
    if args.out.exists():
        res = json.loads(args.out.read_text())
    for day in [int(d) for d in args.days.split(",")]:
        key = f"2024-01-{day:02d}"
        if key in res["days"]:
            continue
        # Latest first: each receptor's release slot (its sector) comes before its other windows.
        times = sorted(
            {t for (_, _, h) in RECEPTORS.values() for t in release_slots(day, h)}, reverse=True
        )
        slot = {r: release_slots(day, h) for r, (_, _, h) in RECEPTORS.items()}
        sectors = {}
        per: dict = {r: [] for r in RECEPTORS}
        for t in times:
            cols, src = {}, {}
            for g in (40, 240):
                w, src[g] = _cached_window(caches, g, t, readers)
                cols[g] = conv.column_state(w, t_alpha=0.5, device=cpu, dtype=torch.float32)
                for r in RECEPTORS:
                    if g == 40 and slot[r][0] == t:
                        sectors[r] = upwind_sector(w, RECEPTORS[r][:2])
                del w
            for r in RECEPTORS:
                if t not in slot[r]:
                    continue
                idx, from_deg = sectors[r]
                row: dict = {"when": f"{t:%Y%m%dT%H%M}", "sources": src, "n_sector": int(idx.size)}
                fires = {g: cols[g].fires.numpy()[idx] for g in cols}
                union = idx[fires[40] | fires[240]]
                rng = np.random.default_rng(day * 1000 + t.hour * 10 + list(RECEPTORS).index(r))
                pick = (
                    np.sort(rng.choice(union, args.max_columns, replace=False))
                    if union.size > args.max_columns
                    else union
                )
                for g, c in cols.items():
                    f = fires[g]
                    h = c.height_m.numpy()
                    fi = idx[f]
                    v = np.zeros(pick.size)
                    on = c.fires.numpy()[pick]
                    if on.any():
                        use = torch.as_tensor(pick[on])
                        prob = conv.transition_matrices(c, use, backward=True).double().numpy()
                        hp = c.height_m[use].double().numpy()
                        lp = c.layer_pressure_pa[use].double().numpy()
                        v[on] = [
                            surface_ventilation(hp[k], prob[k], lp[k]) for k in range(use.numel())
                        ]
                    row[str(g)] = {
                        "fire_share": float(f.mean()),
                        "m_b_sector_mean": float(c.m_b.numpy()[idx].mean()),
                        "z_lcl_median_m": float(np.median(h[fi, c.i_lcl.numpy()[fi]])) if fi.size else None,
                        "z_lnb_median_m": float(np.median(h[fi, c.i_lnb.numpy()[fi]])) if fi.size else None,
                        "ventilation_sector_mean": float(union.size / max(1, idx.size) * v.mean()) if pick.size else 0.0,
                        "n_ventilation_columns": int(pick.size),
                    }  # fmt: skip
                per[r].append(row)
                print(
                    f"{key} {r} {row['when']}: V40 {row['40']['ventilation_sector_mean']:.5f} "
                    f"V240 {row['240']['ventilation_sector_mean']:.5f}  m_b {row['40']['m_b_sector_mean']:.5f}"
                    f"/{row['240']['m_b_sector_mean']:.5f}  LNB {row['40']['z_lnb_median_m']}/"
                    f"{row['240']['z_lnb_median_m']}",
                    flush=True,
                )  # fmt: skip
            del cols
        out_day = {}
        for r, rows in per.items():
            v40 = np.array([x["40"]["ventilation_sector_mean"] for x in rows])
            v240 = np.array([x["240"]["ventilation_sector_mean"] for x in rows])
            d = v40 - v240
            summ = {"wind_from_deg": sectors[r][1], "windows": rows,
                    "V40": float(v40.mean()), "V240": float(v240.mean()),
                    "V40_minus_V240": float(d.mean()),
                    "V40_minus_V240_se": float(d.std(ddof=1) / np.sqrt(d.size))}  # fmt: skip
            for q in ("m_b_sector_mean", "fire_share"):
                a = np.mean([x["40"][q] for x in rows])
                b = np.mean([x["240"][q] for x in rows])
                summ[f"{q}_40_240"] = [float(a), float(b)]
            for q in ("z_lcl_median_m", "z_lnb_median_m"):
                a = [x["40"][q] for x in rows if x["40"][q] is not None]
                b = [x["240"][q] for x in rows if x["240"][q] is not None]
                summ[f"{q}_40_240"] = [
                    float(np.mean(a)) if a else None,
                    float(np.mean(b)) if b else None,
                ]
            out_day[r] = summ
        res["days"][key] = out_day
        args.out.write_text(json.dumps(res, indent=1))
    return 0


# ---------------------------------------------------------------------------
# Task CLOUDHT: the operator under each cloud-level rule, offline
# ---------------------------------------------------------------------------

LAYERS_M = ((0.0, 40.0), (40.0, 1000.0), (1000.0, 5000.0), (5000.0, 15000.0))
CLOUD_RULES = ("first_above", "nearest", "interpolated")


def layer_exchange(heights, prob, layer_pressure, layers=LAYERS_M, n_quad: int = 1000):
    """[L, L] fraction of each layer's air (by the option's own air mass) that one
    backward event moves to each layer: the exact operator of ``column_test``."""

    top = float(heights[-1])
    layers = tuple((a, min(b, top)) for a, b in layers if a < top)
    edges = sub_bin_edges(heights, layers)
    centre = 0.5 * (edges[:-1] + edges[1:])
    m_all = true_sub_bin_mass(edges, heights, layer_pressure)
    place = placement_matrix(heights, layer_pressure, edges, n_quad)
    which = np.searchsorted([b for _, b in layers], centre, side="right").clip(0, len(layers) - 1)
    out = np.zeros((len(layers), len(layers)))
    for a in range(len(layers)):
        m0 = m_all * (which == a)
        m1 = evolve(m0, edges, heights, prob, place, 1)[0]
        out[a] = np.bincount(which, weights=m1, minlength=len(layers)) / m0.sum()
    return out


def _cloud_geometry(c, rule: str, n_lev: int):
    """The column state ``c`` (from a scheme with ``cloud_level_assignment:
    interpolated``, which also carries i_lcl and i_lnb) for one rule: ``first_above``
    (whole cells, the scheme's own indices), ``nearest`` (whole cells, base and top at
    the levels nearest the interpolated LCL and buoyancy zero: the swap's rule on the
    run's own values; top at least one level above the base) or ``interpolated``."""

    if rule == "interpolated":
        return c
    if rule == "first_above":
        return c._replace(xi_base=None, xi_top=None)
    i_b = torch.round(c.xi_base).long().clamp(0, n_lev - 1)
    i_t = torch.maximum(torch.round(c.xi_top).long(), i_b + 1).clamp(max=n_lev - 1)
    valid = c.i_lcl >= 0
    return c._replace(
        i_lcl=torch.where(valid, i_b, c.i_lcl),
        i_lnb=torch.where(valid, i_t, c.i_lnb),
        xi_base=None,
        xi_top=None,
    )


def _effective_extent(c, rule: str, h: np.ndarray, cols: np.ndarray) -> dict:
    """Heights (m) of the top of the entraining region, of the top of the detraining
    region and of the mean detrainment height (cell centres weighted by the detrainment
    shares), for the columns ``cols``: where the scheme's flux profile actually peaks
    and ends, not the level indices."""

    from lpdm.convection.emanuel import fractional_detrainment_shares

    n_lev = h.shape[1]
    mid = np.concatenate([h[:, :1], 0.5 * (h[:, 1:] + h[:, :-1]), h[:, -1:]], axis=1)
    if rule == "interpolated":
        xb, xt = c.xi_base.numpy()[cols], c.xi_top.numpy()[cols]
        share = fractional_detrainment_shares(n_lev, torch.as_tensor(xb), torch.as_tensor(xt))
        share = share.numpy()
        kk = np.arange(n_lev)

        def z_at(x, row):
            return np.interp(x, kk, h[row])

        base = np.array([z_at(x, r) for x, r in zip(xb, cols, strict=True)])
        top = np.array([z_at(max(t, b + 1.0), r) for t, b, r in zip(xt, xb, cols, strict=True)])
    else:
        ib, it = c.i_lcl.numpy()[cols], c.i_lnb.numpy()[cols]
        base = mid[cols, ib]  # lower bound of cell i_b
        top = mid[cols, it]  # lower bound of cell i_t: detrainment ends there
        k = np.arange(n_lev)[None, :]
        w = np.where((k >= ib[:, None]) & (k <= it[:, None]),
                     1.0 - (k - ib[:, None]) / np.maximum(it - ib, 1)[:, None], 0.0)  # fmt: skip
        share = w / w.sum(axis=1, keepdims=True)
    z_det = (share * h[cols]).sum(axis=1)
    return {"base": base, "top": top, "detrainment": z_det}


def cmd_cloudht_offline(args) -> int:
    """Task CLOUDHT step 4, offline, ``mass_consistent_layers`` on: the convective
    operator on 40 and 240 levels under each cloud-level rule (``first_above``, today's;
    ``nearest``, the diagnosis swap's rule on the run's own values; ``interpolated``, the
    option), in the upwind sector of each receptor-time (``upwind_sector`` of the
    40-level window at the release slot), over the four 6-hourly windows of the 24 h
    before release (t_alpha 0.5), on up to ``--max-columns`` columns firing on either grid
    (the same seeded subsample as ``ventilation``, the same columns for every rule). Per
    rule and grid: the sector-mean one-event layer exchange (``layer_exchange``: 0-40 m,
    40-1,000 m, 1-5 km, above 5 km; non-firing columns move nothing) with V = the
    fraction of the 0-40 m air lifted above 40 m, and the medians over firing columns
    of the effective base, top and mean detrainment height (``_effective_extent``).
    The grid difference of each, 40 minus 240, is the quantity of interest."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.threads)
    cpu = torch.device("cpu")
    caches = [Path(c) for c in args.cache_dirs.split(",")]
    readers: dict = {}
    schemes = {
        r: EmanuelReducedConvection(
            mass_consistent_layers=True,
            cloud_level_assignment="interpolated" if r == "interpolated" else "first_above",
        )
        for r in CLOUD_RULES
    }
    diag = EmanuelReducedConvection(
        mass_consistent_layers=True, cloud_level_assignment="interpolated"
    )
    res: dict = {"method": cmd_cloudht_offline.__doc__, "layers_m": LAYERS_M, "days": {}}
    if args.out.exists():
        res = json.loads(args.out.read_text())
    for day in [int(d) for d in args.days.split(",")]:
        key = f"2024-01-{day:02d}"
        if key in res["days"]:
            continue
        times = sorted(
            {t for (_, _, h) in RECEPTORS.values() for t in release_slots(day, h)}, reverse=True
        )
        slot = {r: release_slots(day, h) for r, (_, _, h) in RECEPTORS.items()}
        sectors: dict = {}
        per: dict = {r: [] for r in RECEPTORS}
        for t in times:
            cols, src = {}, {}
            for g in (40, 240):
                w, src[g] = _cached_window(caches, g, t, readers)
                cols[g] = diag.column_state(w, t_alpha=0.5, device=cpu, dtype=torch.float32)
                for r in RECEPTORS:
                    if g == 40 and slot[r][0] == t:
                        sectors[r] = upwind_sector(w, RECEPTORS[r][:2])
                del w
            for r in RECEPTORS:
                if t not in slot[r]:
                    continue
                idx, _ = sectors[r]
                fires = {g: cols[g].fires.numpy()[idx] for g in cols}
                union = idx[fires[40] | fires[240]]
                rng = np.random.default_rng(day * 1000 + t.hour * 10 + list(RECEPTORS).index(r))
                pick = (
                    np.sort(rng.choice(union, args.max_columns, replace=False))
                    if union.size > args.max_columns
                    else union
                )
                scale = union.size / max(1, idx.size)
                row: dict = {"when": f"{t:%Y%m%dT%H%M}", "sources": src, "n_sector": int(idx.size),
                             "n_union": int(union.size), "n_columns": int(pick.size)}  # fmt: skip
                for g, c in cols.items():
                    n_lev = c.height_m.shape[1]
                    h = c.height_m.double().numpy()
                    on = c.fires.numpy()[pick]
                    fi = idx[fires[g]]
                    row[str(g)] = {"fire_share": float(fires[g].mean())}
                    for rule in CLOUD_RULES:
                        cr = _cloud_geometry(c, rule, n_lev)
                        ex = np.zeros((pick.size, len(LAYERS_M), len(LAYERS_M)))
                        ex[:] = np.eye(len(LAYERS_M))
                        if on.any():
                            use = torch.as_tensor(pick[on])
                            prob = schemes[rule].transition_matrices(cr, use, backward=True)
                            prob = prob.double().numpy()
                            lp = c.layer_pressure_pa[use].double().numpy()
                            ex[on] = [
                                layer_exchange(h[u], prob[k], lp[k])
                                for k, u in enumerate(use.tolist())
                            ]
                        mean_ex = np.eye(len(LAYERS_M)) + scale * (
                            ex.mean(axis=0) - np.eye(len(LAYERS_M))
                        )
                        eff = _effective_extent(cr, rule, h, fi) if fi.size else None
                        row[str(g)][rule] = {
                            "exchange": mean_ex.tolist(),
                            "V": float(1.0 - mean_ex[0, 0]),
                            **({f"{k}_median_m": float(np.median(v)) for k, v in eff.items()} if eff else {}),
                        }  # fmt: skip
                per[r].append(row)
                print(
                    f"{key} {r} {row['when']}: V40/V240 "
                    + "  ".join(
                        f"{rule} {row['40'][rule]['V']:.5f}/{row['240'][rule]['V']:.5f}"
                        for rule in CLOUD_RULES
                    ),
                    flush=True,
                )
            del cols
        out_day = {}
        for r, rows in per.items():
            summ: dict = {"windows": rows}
            for rule in CLOUD_RULES:
                ex = {
                    g: np.mean([x[g][rule]["exchange"] for x in rows], axis=0)
                    for g in ("40", "240")
                }
                v = {g: np.array([x[g][rule]["V"] for x in rows]) for g in ("40", "240")}
                d = v["40"] - v["240"]
                summ[rule] = {
                    "V40": float(v["40"].mean()), "V240": float(v["240"].mean()),
                    "V40_minus_V240": float(d.mean()),
                    "V40_minus_V240_se": float(d.std(ddof=1) / np.sqrt(d.size)),
                    "exchange40": ex["40"].tolist(), "exchange240": ex["240"].tolist(),
                    "exchange_diff_max": float(np.abs(ex["40"] - ex["240"]).max()),
                    "exchange_diff_offdiag_sum": float(np.abs((ex["40"] - ex["240"]) * (1 - np.eye(len(LAYERS_M)))).sum()),
                }  # fmt: skip
                for q in ("base_median_m", "top_median_m", "detrainment_median_m"):
                    a = [x["40"][rule].get(q) for x in rows if x["40"][rule].get(q) is not None]
                    b = [x["240"][rule].get(q) for x in rows if x["240"][rule].get(q) is not None]
                    summ[rule][q + "_40_240"] = [float(np.mean(a)) if a else None,
                                                 float(np.mean(b)) if b else None]  # fmt: skip
            out_day[r] = summ
        res["days"][key] = out_day
        args.out.write_text(json.dumps(res, indent=1))
    if args.out_md:
        args.out_md.write_text(cloudht_offline_markdown(res))
    return 0


def cloudht_offline_markdown(res: dict) -> str:
    """The tables of ``cloudht-offline`` (docs/validation/grid-sensitivity.md §8)."""

    lines = [
        "| day | receptor | rule | V40 | V240 | V40 − V240 (SE over 4 windows) | "
        "max abs exchange diff | sum off-diagonal diff | base 40/240 m | top 40/240 m | "
        "mean detrainment 40/240 m |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def pair(v):
        return "/".join("—" if x is None else f"{x:.0f}" for x in v)

    for day, recs in res["days"].items():
        for r, s in recs.items():
            for rule in CLOUD_RULES:
                q = s[rule]
                lines.append(
                    f"| {day[-2:]} Jan | {r} | {rule} | {q['V40']:.5f} | {q['V240']:.5f} | "
                    f"{1e3 * q['V40_minus_V240']:+.3f}e-3 ({1e3 * q['V40_minus_V240_se']:.3f}e-3) | "
                    f"{q['exchange_diff_max']:.2e} | {q['exchange_diff_offdiag_sum']:.2e} | "
                    f"{pair(q['base_median_m_40_240'])} | {pair(q['top_median_m_40_240'])} | "
                    f"{pair(q['detrainment_median_m_40_240'])} |"
                )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# tables (task A5A-GRID)
# ---------------------------------------------------------------------------


SITES = ("MHD", "TACd", "TACn")
OBS = ("0–40 m", "40–1,000 m", "1–5 km", "concentration")
GRIDS = ("40", "80", "160", "240")
# Bold: |difference| above the two-sided 95% point of Student's t with 15 degrees of freedom.
T15_975 = 2.131
BASE = "realmet_L{g}_dt060_n032_p20000x16_h48_cuda_s42{tag}.json"
VARIANTS = {
    "A5 baseline": ("a5", ""),
    "this build, production": ("own", ""),
    "(a) closure on 40-level grid": ("own", "_ftref40"),
    "(b) constant FT K": ("own", "_ftconst"),
    "no convection": ("own", "_noconv"),
    "convection movers in their mass cell": ("own", "_cellconv"),
    "convection option mass_consistent_layers (CONVFIX)": ("own", "_convfix"),
}


EXTRA_DIRS: list[Path] = []  # `tables --extra`: more record directories for "own" variants


def load_variant(own: Path, a5: Path, where: str, tag: str) -> dict[str, dict]:
    d = a5 if where == "a5" else own
    out = {}
    for g in GRIDS:
        p = d / BASE.format(g=g, tag=tag)
        if not p.exists() and where == "own":
            for extra in EXTRA_DIRS:
                if (extra / BASE.format(g=g, tag=tag)).exists():
                    p = extra / BASE.format(g=g, tag=tag)
        if not p.exists() and where == "own" and tag == "_ftref40" and g == "40":
            # Variant (a) at 40 levels is production by construction (reference = run grid).
            p = own / BASE.format(g=g, tag="")
        if p.exists():
            out[g] = json.loads(p.read_text())
    return out


def fmt(r: dict) -> str:
    s = f"{100 * r['rel']:+.2f}% ± {100 * r['se']:.2f}%"
    return f"**{s}**" if abs(r["rel"]) > T15_975 * r["se"] else s


def variant_block(recs: dict[str, dict]) -> dict:
    grids = [g for g in GRIDS if g in recs]
    obs = {g: analyse.realmet_observables(recs[g]) for g in grids}
    block: dict = {"grids": grids, "vs_finest": {}, "successive": {}}
    if len(grids) < 2:
        return block
    finest = grids[-1]
    for site in SITES:
        for name in OBS:
            key = f"{site} / {name}"
            block["vs_finest"][key] = {
                g: grading.paired_ratio(obs[g][site][name], obs[finest][site][name])
                for g in grids[:-1]
            }
            block["successive"][key] = {
                f"{a}→{b}": grading.paired_ratio(obs[a][site][name], obs[b][site][name])
                for a, b in itertools.pairwise(grids)
            }
    block["finest"] = finest
    return block


def reproduction(own: Path, a5: Path) -> dict:
    a = json.loads((a5 / BASE.format(g="40", tag="")).read_text())
    b_path = own / BASE.format(g="40", tag="")
    if not b_path.exists():
        return {}
    b = json.loads(b_path.read_text())
    oa, ob = analyse.realmet_observables(a), analyse.realmet_observables(b)
    out = {}
    for site in SITES:
        for name in OBS:
            x, y = oa[site][name], ob[site][name]
            out[f"{site} / {name}"] = {"max_rel_member": float(np.max(np.abs(y / x - 1))),
                                       "mean_rel": float(y.mean() / x.mean() - 1)}  # fmt: skip
    out["wall_seconds"] = {"a5": a["wall_seconds"], "own": b["wall_seconds"]}
    out["src_tree"] = {"a5": a["provenance"]["src_tree"], "own": b["provenance"]["src_tree"]}
    return out


def markdown(res: dict) -> str:
    lines = []
    for site in SITES:
        for name in ("0–40 m", "concentration", "1–5 km"):
            key = f"{site} / {name}"
            lines.append(
                f"\n**{key}**, each grid against the finest of its variant (paired, 16 members)\n"
            )
            lines.append("| variant | finest | 40 | 80 | 160 |")
            lines.append("|---|---|---|---|---|")
            for v, blk in res["variants"].items():
                if key not in blk.get("vs_finest", {}):
                    continue
                row = blk["vs_finest"][key]
                cells = [fmt(row[g]) if g in row else "—" for g in ("40", "80", "160")]
                lines.append(f"| {v} | {blk['finest']} | " + " | ".join(cells) + " |")
            lines.append(f"\n**{key}**, each grid against the next finer one (paired)\n")
            lines.append("| variant | 40→80 | 80→160 | 160→240 |")
            lines.append("|---|---|---|---|")
            for v, blk in res["variants"].items():
                if key not in blk.get("successive", {}):
                    continue
                row = blk["successive"][key]
                cells = [fmt(row[s]) if s in row else "—" for s in ("40→80", "80→160", "160→240")]
                lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _main_tables(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records", type=Path)
    ap.add_argument("a5_records", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--extra", type=Path, action="append", default=[],
                    help="more record directories (task CONVFIX's records)")  # fmt: skip
    args = ap.parse_args(argv)
    EXTRA_DIRS[:] = args.extra
    res = {"variants": {}, "reproduction": reproduction(args.records, args.a5_records)}
    for v, (where, tag) in VARIANTS.items():
        recs = load_variant(args.records, args.a5_records, where, tag)
        if recs:
            res["variants"][v] = variant_block(recs) | {
                "files": {g: r["name"] for g, r in recs.items()}
            }
    # Each variant against production (A5's records) at the same grid, paired by member.
    prod = load_variant(args.records, args.a5_records, "a5", "")
    res["vs_production"] = {}
    for v, (where, tag) in VARIANTS.items():
        if where == "a5" or not tag:
            continue
        recs = load_variant(args.records, args.a5_records, where, tag)
        blk = {}
        for g, r in recs.items():
            if g not in prod or (tag == "_ftref40" and g == "40"):
                continue
            oa, ob = analyse.realmet_observables(r), analyse.realmet_observables(prod[g])
            blk[g] = {f"{site} / {name}": grading.paired_ratio(oa[site][name], ob[site][name])
                      for site in SITES for name in OBS}  # fmt: skip
        if blk:
            res["vs_production"][v] = blk
    # The FLEXPART-style grid (production physics) against each stretched grid.
    fx = args.records / BASE.format(g="flexpart", tag="")
    if fx.exists():
        rf = json.loads(fx.read_text())
        of = analyse.realmet_observables(rf)
        res["flexpart"] = {"n_levels": rf["settings"]["n_levels"], "wall_seconds": rf["wall_seconds"],
                           "peak_rss_gib": (rf["runtime"]["peak_rss_bytes"] or 0) / 2**30,
                           "vs": {g: {f"{site} / {name}": grading.paired_ratio(
                               of[site][name], analyse.realmet_observables(prod[g])[site][name])
                               for site in SITES for name in OBS} for g in prod}}  # fmt: skip
    md = markdown(res)
    for v, blk in res["vs_production"].items():
        md += f"\n**{v} against production at the same grid** (paired)\n\n"
        md += "| observable | " + " | ".join(blk) + " |\n|---|" + "---|" * len(blk) + "\n"
        for key in next(iter(blk.values())):
            if key.split(" / ")[1] in ("0–40 m", "1–5 km"):
                md += f"| {key} | " + " | ".join(fmt(blk[g][key]) for g in blk) + " |\n"
    if "flexpart" in res:
        f = res["flexpart"]
        md += (f"\n**FLEXPART-style grid** ({f['n_levels']} levels; production physics) against "
               "each stretched grid (paired)\n\n| observable | " + " | ".join(f["vs"]) + " |\n|---|"
               + "---|" * len(f["vs"]) + "\n")  # fmt: skip
        for key in next(iter(f["vs"].values())):
            if key.split(" / ")[1] in ("0–40 m", "concentration", "1–5 km"):
                md += f"| {key} | " + " | ".join(fmt(f["vs"][g][key]) for g in f["vs"]) + " |\n"
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=1))
    if args.out_md:
        args.out_md.write_text(md)
    print(json.dumps(res["reproduction"], indent=1))
    print(md)
    return 0


# ---------------------------------------------------------------------------
# ft-closure (task A5A-GRID)
# ---------------------------------------------------------------------------


Z_COMMON = np.arange(20.0, 14_000.0, 10.0)
FT_SITES = {"MHD": (-9.9046, 53.3267), "TAC": (1.1387, 52.5176)}
# K within 5% of the floor counts as at the floor: σ_w and T_Lw are sampled
# separately, so (lerp σ_w)² · lerp T_Lw straddles the floor between levels.
# Height bands (m above ground) for the column statistics; only z > blh counts.
BANDS = ((0.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0), (5000.0, 9000.0), (9000.0, 14000.0))
ABOVE_H = ((0.0, 300.0), (300.0, 1000.0))  # bands measured from blh upwards
K_FLOOR, K_CEIL = 0.1, 50.0


class _Frame:
    """Only ``_grid_bounds`` uses the frame; this study never calls it."""


def closure_stack(window) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(stack [4, Z, Y, X], drho_dz [Z, Y, X], levels [Z])`` by the production
    methods, float32 on CPU as the met windows are."""

    from lpdm.turbulence.hanna import HannaScheme

    scheme = HannaScheme()
    # Call the production builder; bypass only the interpolation bounds (no frame).
    orig = HannaScheme._grid_bounds
    HannaScheme._grid_bounds = staticmethod(lambda w, f: None)
    try:
        stack, _ = scheme._free_trop_fields(window, torch.device("cpu"), torch.float32, _Frame())
        dens = scheme._density_fields(window, torch.device("cpu"), torch.float32)
    finally:
        HannaScheme._grid_bounds = orig
    levels = np.asarray(window.metadata.level, dtype=np.float64)
    return stack.numpy(), dens[1].numpy(), levels


def ft_sample(field: np.ndarray, levels: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Linear in z between levels, per column: ``[Z, Y, X] -> [len(z), Y, X]``."""

    i = np.clip(np.searchsorted(levels, z) - 1, 0, levels.size - 2)
    f = ((z - levels[i]) / (levels[i + 1] - levels[i])).clip(0.0, 1.0)
    return field[i] * (1 - f)[:, None, None] + field[i + 1] * f[:, None, None]


def ft_nearest(lon: np.ndarray, lat: np.ndarray, site: tuple[float, float]) -> tuple[int, int]:
    return int(np.abs(lat - site[1]).argmin()), int(np.abs(lon - site[0]).argmin())


def ft_one_window(cache: Path, levels: int, when: str) -> dict:
    w = torch.load(window_path(cache, levels, when), weights_only=False)
    stack, drho, lev = closure_stack(w)
    blh = 0.5 * (w.channel("blh")[0][0] + w.channel("blh")[1][0]).numpy()  # [Y, X]
    lon, lat = np.asarray(w.metadata.lon), np.asarray(w.metadata.lat)
    sw = ft_sample(stack[0], lev, Z_COMMON)
    tl = ft_sample(stack[2], lev, Z_COMMON)
    k = sw.astype(np.float64) ** 2 * tl
    dr = ft_sample(drho, lev, Z_COMMON).astype(np.float64)
    above = Z_COMMON[:, None, None] > blh[None]
    out: dict = {"levels": int(lev.size), "when": when, "bands": {}, "above_h": {}, "sites": {}}
    for lo, hi in BANDS:
        m = above & ((lo <= Z_COMMON) & (hi > Z_COMMON))[:, None, None]
        kk = k[m]
        out["bands"][f"{lo:.0f}-{hi:.0f}"] = {
            "mean_K": float(kk.mean()),
            "median_K": float(np.median(kk)),
            "frac_floor": float((kk <= K_FLOOR * 1.05).mean()),
            "p90_K": float(np.percentile(kk, 90)),
            "p99_K": float(np.percentile(kk, 99)),
            "frac_ceil": float((kk >= K_CEIL * 0.9999).mean()),
            "mean_TL": float(tl[m].mean()),
            "n": int(m.sum()),
        }
    zrel = Z_COMMON[:, None, None] - blh[None]
    for lo, hi in ABOVE_H:
        m = (zrel > lo) & (zrel <= hi)
        out["above_h"][f"h+{lo:.0f}-{hi:.0f}"] = {"mean_K": float(k[m].mean()),
                                                  "frac_floor": float((k[m] <= K_FLOOR * 1.05).mean())}  # fmt: skip
    for name, site in FT_SITES.items():
        j, i = ft_nearest(lon, lat, site)
        sl = (slice(None), slice(max(j - 2, 0), j + 3), slice(max(i - 2, 0), i + 3))
        out["sites"][name] = {
            "blh": float(blh[j, i]),
            "K_profile_5x5_mean": k[sl].mean(axis=(1, 2)).tolist(),
            "K_profile_column": k[:, j, i].tolist(),
            "drho_column": dr[:, j, i].tolist(),
        }
    # Grid-point quantities at the site column (no resampling), for profiles.
    out["sites"]["MHD"]["grid_levels"] = lev.tolist()
    j, i = ft_nearest(lon, lat, FT_SITES["MHD"])
    out["sites"]["MHD"]["grid_K"] = (
        stack[0][:, j, i].astype(np.float64) ** 2 * stack[2][:, j, i]
    ).tolist()
    # Whole-box column integral of K above h to 14 km (m3 s-1 per column, mean).
    out["col_int_K_above_h"] = float((np.where(above, k, 0.0).sum(axis=0) * 10.0).mean())
    out["col_int_drho_rel"] = float(np.abs(dr).mean())
    return out


def _main_ft_closure(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(A5_CACHE))
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"z_common": Z_COMMON.tolist(), "windows": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        res["windows"][str(g)] = []
        for when in times:
            r = ft_one_window(args.cache, g, when)
            res["windows"][str(g)].append(r)
            b = r["bands"]
            print(f"L{g} {when}: " + "  ".join(f"{k} K={v['mean_K']:.3f} fl={v['frac_floor']:.2f}"
                                               for k, v in b.items()), flush=True)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res))
    return 0


# ---------------------------------------------------------------------------
# conv-offline (task A5A-GRID)
# ---------------------------------------------------------------------------


OFFLINE_EDGES = (0.0, 40.0, 200.0, 1000.0, 3000.0)
OFFLINE_N_PER_COLUMN = 8000
OFFLINE_MAX_COLUMNS = 400


def offline_probe(window, device: torch.device, rng: torch.Generator) -> dict:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    conv = EmanuelReducedConvection()
    cols = conv.column_state(window, t_alpha=0.5, device=device, dtype=torch.float32)
    lon = np.asarray(window.metadata.lon)
    lat = np.asarray(window.metadata.lat)
    lon2, lat2 = np.meshgrid(lon, lat)  # columns are [Y*X] in row-major order
    in_box = ((lon2 >= BOX["lon"][0]) & (lon2 <= BOX["lon"][1])
              & (lat2 >= BOX["lat"][0]) & (lat2 <= BOX["lat"][1])).ravel()  # fmt: skip
    fires = cols.fires.cpu().numpy()
    out = {"n_fire": int(fires.sum()), "n_col": int(fires.size),
           "n_fire_box": int((fires & in_box).sum()), "n_box": int(in_box.sum()),
           "mb_mean_fire_box": float(cols.m_b.cpu().numpy()[fires & in_box].mean())
           if (fires & in_box).any() else 0.0}  # fmt: skip
    idx = np.flatnonzero(fires & in_box)
    if idx.size == 0:
        return out
    if idx.size > OFFLINE_MAX_COLUMNS:
        idx = np.sort(np.random.default_rng(0).choice(idx, OFFLINE_MAX_COLUMNS, replace=False))
    use = torch.as_tensor(idx, device=device)
    prob = conv.transition_matrices(cols, use)  # [U, Z, Z]
    h = cols.height_m[use]  # [U, Z]
    p = cols.pressure_pa[use]
    u_n, n_lev = h.shape
    # Mass-proportional particles: uniform in pressure between the surface and 15 km.
    frac = torch.rand(u_n, OFFLINE_N_PER_COLUMN, generator=rng, device=device)
    p_part = p[:, :1] + frac * (p[:, -1:] - p[:, :1])
    # Height of each particle: p is descending with height in each column.
    j = torch.searchsorted(-p.contiguous(), -p_part.contiguous()).clamp(1, n_lev - 1)
    pa, pb = p.gather(1, j - 1), p.gather(1, j)
    za, zb = h.gather(1, j - 1), h.gather(1, j)
    z = za + (p_part - pa) / (pb - pa) * (zb - za)
    n = u_n * OFFLINE_N_PER_COLUMN
    particles = torch.zeros(n, 4, device=device)
    particles[:, 2] = z.reshape(-1)
    slot = torch.arange(u_n, device=device).repeat_interleave(OFFLINE_N_PER_COLUMN)
    # `height_col` is indexed by column: give each particle its own slot's heights.
    gen = torch.Generator(device=device).manual_seed(1234)
    moved, n_moved = conv._redistribute_particles(
        particles=particles,
        eligible=torch.ones(n, dtype=torch.bool, device=device),
        particle_col=slot,
        particle_slot=slot,
        height_col=h,
        prob=prob,
        generator=gen,
        device=device,
        dtype=torch.float32,
    )
    z0 = particles[:, 2]
    z1 = moved[:, 2]
    # The same moves, placed in the layer-mass cell of the destination level.
    hs = h[slot]  # [N, Z]
    host = _nearest(hs, z0)
    dest = _nearest_exact(hs, z1, z0, host)
    mid_lo = torch.where(dest > 0, 0.5 * (hs.gather(1, (dest - 1).clamp(min=0)[:, None])[:, 0]
                                          + hs.gather(1, dest[:, None])[:, 0]), hs[:, 0])  # fmt: skip
    mid_hi = torch.where(dest < n_lev - 1, 0.5 * (hs.gather(1, dest[:, None])[:, 0]
                         + hs.gather(1, (dest + 1).clamp(max=n_lev - 1)[:, None])[:, 0]),
                         hs[:, -1])  # fmt: skip
    u2 = torch.rand(n, generator=rng, device=device)
    z_cell = torch.where(z1 != z0, mid_lo + u2 * (mid_hi - mid_lo), z0)
    counts = {}
    for name, zz in (("before", z0), ("after", z1), ("after_cell", z_cell)):
        counts[name] = [int(((zz >= a) & (zz < b)).sum()) for a, b in zip(OFFLINE_EDGES[:-1], OFFLINE_EDGES[1:], strict=True)]  # fmt: skip
    out.update({"n_columns_probed": int(u_n), "n_particles": int(n), "n_moved": int(n_moved),
                "counts": counts, "edges": list(OFFLINE_EDGES),
                "at_zero_after": int((z1 == 0).sum())})  # fmt: skip
    return out


def _nearest(hs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    n_lev = hs.shape[1]
    up = torch.searchsorted(hs.contiguous(), z[:, None].contiguous())[:, 0].clamp(1, n_lev - 1)
    lo = up - 1
    zl, zu = hs.gather(1, lo[:, None])[:, 0], hs.gather(1, up[:, None])[:, 0]
    return torch.where((z - zl) < (zu - z), lo, up)


def _nearest_exact(hs, z1, z0, host):
    """The destination level of a mover: the production code places it in
    [z(dest-1), z(dest)], so dest is the upper level of the interval holding z1."""

    n_lev = hs.shape[1]
    up = torch.searchsorted(hs.contiguous(), z1[:, None].contiguous(), right=False)[:, 0]
    up = up.clamp(0, n_lev - 1)
    return torch.where(z1 != z0, up, host)


def _main_conv_offline(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(A5_CACHE))
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"windows": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        res["windows"][str(g)] = []
        for when in times:
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            rng = torch.Generator(device=device).manual_seed(99)
            r = offline_probe(w, device, rng) | {"when": when, "levels": g}
            res["windows"][str(g)].append(r)
            c = r.get("counts")
            msg = (f"L{g} {when}: fire {r['n_fire']}/{r['n_col']}, box {r['n_fire_box']}/{r['n_box']}, "
                   f"mb {r['mb_mean_fire_box']:.4f}")  # fmt: skip
            if c:
                b, a, ac = c["before"][0], c["after"][0], c["after_cell"][0]
                msg += (f"; moved {r['n_moved']}/{r['n_particles']}; 0-40 m before {b} after {a} "
                        f"({a / b - 1:+.1%}) cell-placed {ac} ({ac / b - 1:+.1%}); at z=0 {r['at_zero_after']}")  # fmt: skip
            print(msg, flush=True)
            del w
    args.out.write_text(json.dumps(res))
    return 0


# ---------------------------------------------------------------------------
# conv-wellmixed-true (task A5A-GRID)
# ---------------------------------------------------------------------------


WMT_BINS = {
    "0-10": (0.0, 10.0),
    "10-40": (10.0, 40.0),
    "0-40": (0.0, 40.0),
    "40-200": (40.0, 200.0),
}
WMT_N_PER_COLUMN = 20000
WMT_Z_FIX = 20.0
WMT_Z_LOW = 200.0


def corrected_pressure(h: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """ln p extrapolated linearly in z below WMT_Z_FIX from the two lowest levels at or above it."""

    k2 = (h < WMT_Z_FIX).sum(dim=1)  # first level at or above WMT_Z_FIX, per column
    k3 = k2 + 1
    lp = torch.log(p.double())
    z2, z3 = h.double().gather(1, k2[:, None]), h.double().gather(1, k3[:, None])
    l2, l3 = lp.gather(1, k2[:, None]), lp.gather(1, k3[:, None])
    slope = (l3 - l2) / (z3 - z2)
    lp_ex = l2 + slope * (h.double() - z2)
    below = h < WMT_Z_FIX
    return torch.where(below, torch.exp(lp_ex), p.double()).to(p.dtype)


def z_of_p(h, p, p_part):
    n_lev = h.shape[1]
    j = torch.searchsorted(-p.contiguous(), -p_part.contiguous()).clamp(1, n_lev - 1)
    pa, pb = p.gather(1, j - 1), p.gather(1, j)
    za, zb = h.gather(1, j - 1), h.gather(1, j)
    return za + (p_part - pa) / (pb - pa) * (zb - za)


def cell_place(hs, z0, z1, rng):
    n_lev = hs.shape[1]
    host = _nearest(hs, z0)
    dest = _nearest_exact(hs, z1, z0, host)
    zd = hs.gather(1, dest[:, None])[:, 0]
    lo = torch.where(
        dest > 0, 0.5 * (hs.gather(1, (dest - 1).clamp(min=0)[:, None])[:, 0] + zd), zd
    )
    hi = torch.where(
        dest < n_lev - 1,
        0.5 * (zd + hs.gather(1, (dest + 1).clamp(max=n_lev - 1)[:, None])[:, 0]),
        zd,
    )
    u = torch.rand(z0.shape[0], generator=rng, device=z0.device)
    return torch.where(z1 != z0, lo + u * (hi - lo), z0)


def wmt_probe(window, max_columns: int, rng: torch.Generator) -> dict:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    device = torch.device("cpu")
    conv = EmanuelReducedConvection()
    cols = conv.column_state(window, t_alpha=0.5, device=device, dtype=torch.float32)
    p_all = cols.pressure_pa
    dp01 = (p_all[:, 0] - p_all[:, 1]).double().cpu().numpy() / 100.0
    out = {
        "dp01_hpa": {
            "median": float(np.median(dp01)),
            "max": float(dp01.max()),
            "frac_zero": float((dp01 == 0).mean()),
        }
    }
    hc = cols.height_m
    pc = corrected_pressure(hc, p_all)
    dp01c = (pc[:, 0] - pc[:, 1]).double().cpu().numpy() / 100.0
    out["dp01_corrected_hpa_median"] = float(np.median(dp01c))
    lon = np.asarray(window.metadata.lon)
    lat = np.asarray(window.metadata.lat)
    lon2, lat2 = np.meshgrid(lon, lat)
    in_box = ((lon2 >= BOX["lon"][0]) & (lon2 <= BOX["lon"][1])
              & (lat2 >= BOX["lat"][0]) & (lat2 <= BOX["lat"][1])).ravel()  # fmt: skip
    fires = cols.fires.cpu().numpy()
    idx = np.flatnonzero(fires & in_box)
    if idx.size == 0:
        return out
    if idx.size > max_columns:
        idx = np.sort(np.random.default_rng(0).choice(idx, max_columns, replace=False))
    use = torch.as_tensor(idx, device=device)
    prob_prod = conv.transition_matrices(cols, use)
    prob_corr = conv.transition_matrices(cols._replace(pressure_pa=pc), use)
    h = hc[use]
    p = pc[use].double()  # TRUE (corrected) pressure: the reference
    u_n, n_lev = h.shape
    # Mixture proposal: half uniform in corrected p over the column, half over the lowest WMT_Z_LOW.
    p_top, p_sfc = p[:, -1:], p[:, :1]
    p_low = z_to_p(h.double(), p, WMT_Z_LOW)
    comp = torch.rand(u_n, WMT_N_PER_COLUMN, generator=rng, device=device) < 0.5
    f = torch.rand(u_n, WMT_N_PER_COLUMN, generator=rng, device=device, dtype=torch.float64)
    p_part = torch.where(comp, p_sfc + f * (p_low - p_sfc), p_sfc + f * (p_top - p_sfc))
    in_low = p_part >= p_low
    q = 0.5 / (p_sfc - p_top) + 0.5 * in_low / (p_sfc - p_low)
    w = (1.0 / (p_sfc - p_top)) / q  # importance weight against the true air mass
    z = z_of_p(h.double(), p, p_part).float()
    n = u_n * WMT_N_PER_COLUMN
    slot = torch.arange(u_n, device=device).repeat_interleave(WMT_N_PER_COLUMN)
    hs = h[slot]
    particles = torch.zeros(n, 4, device=device)
    particles[:, 2] = z.reshape(-1)
    w = w.reshape(-1)
    z0 = particles[:, 2].clone()
    arms = {}
    for mname, prob in (("prod_matrix", prob_prod), ("corrected_matrix", prob_corr)):
        gen = torch.Generator(device=device).manual_seed(1234)
        moved, _ = conv._redistribute_particles(
            particles=particles.clone(),
            eligible=torch.ones(n, dtype=torch.bool, device=device),
            particle_col=slot,
            particle_slot=slot,
            height_col=h,
            prob=prob,
            generator=gen,
            device=device,
            dtype=torch.float32,
        )
        z1 = moved[:, 2]
        arms[f"{mname}+prod_placement"] = z1
        arms[f"{mname}+cell_placement"] = cell_place(hs, z0, z1, rng)
    res = {}
    for b, (a, c) in WMT_BINS.items():
        m0 = ((z0 >= a) & (z0 < c)).double()
        before = float((w * m0).sum())
        res[b] = {"before_weighted": before}
        for name, zz in arms.items():
            after = float((w * ((zz >= a) & (zz < c)).double()).sum())
            res[b][name] = after / before - 1.0
    # The production-pressure "well mixed" reference (conv_offline.py) against the true one, 0-10 m.
    p_prod = p_all[use].double()
    share_prod = (
        (p_prod[:, 0] - z_to_p(h.double(), p_prod, 10.0)[:, 0]) / (p_prod[:, 0] - p_prod[:, -1])
    ).mean()
    share_true = ((p[:, 0] - z_to_p(h.double(), p, 10.0)[:, 0]) / (p[:, 0] - p[:, -1])).mean()
    out.update(
        {
            "n_columns_probed": int(u_n),
            "n_particles": int(n),
            "rel_change": res,
            "prod_reference_0_10_share_vs_true": float(share_prod / share_true - 1.0),
            "at_zero_after_prod": int((arms["prod_matrix+prod_placement"] == 0).sum()),
        }
    )
    return out


def z_to_p(h, p, z_target: float) -> torch.Tensor:
    """Pressure at height z_target per column, ln p linear in z between levels: [U, 1]."""

    n_lev = h.shape[1]
    j = (h < z_target).sum(dim=1).clamp(1, n_lev - 1)[:, None]
    za, zb = h.gather(1, j - 1), h.gather(1, j)
    la, lb = torch.log(p.gather(1, j - 1)), torch.log(p.gather(1, j))
    return torch.exp(la + (z_target - za) / (zb - za) * (lb - la))


def _main_conv_wellmixed_true(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=WMT_DOC)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(A5_CACHE))
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    ap.add_argument("--max-columns", type=int, default=200)
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"windows": {}, "method": WMT_DOC}
    for g in [int(x) for x in args.grids.split(",")]:
        res["windows"][str(g)] = []
        for when in times:
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            rng = torch.Generator().manual_seed(99)
            r = wmt_probe(w, args.max_columns, rng) | {"when": when, "levels": g}
            res["windows"][str(g)].append(r)
            msg = f"L{g} {when}: dp01 median {r['dp01_hpa']['median']:.3f} hPa (corrected {r['dp01_corrected_hpa_median']:.3f})"
            if "rel_change" in r:
                rc = r["rel_change"]
                msg += " | " + "; ".join(
                    f"{b}: "
                    + " ".join(
                        f"{k.split('+')[0][:4]}/{k.split('+')[1][:4]} {v:+.2%}"
                        for k, v in rc[b].items()
                        if k != "before_weighted"
                    )
                    for b in ("0-10", "0-40")
                )
                msg += f" | prod-ref 0-10 share vs true {r['prod_reference_0_10_share_vs_true']:+.1%}; at z=0 {r['at_zero_after_prod']}"
            print(msg, flush=True)
            del w
        args.out.write_text(json.dumps(res))
    return 0


# ---------------------------------------------------------------------------
# conv-profile (task A5A-GRID)
# ---------------------------------------------------------------------------


Z_REL = np.arange(0.0, 6000.0, 25.0)  # height above the column's LCL level (m)


def conv_profile_one(window) -> dict:
    from lpdm.convection.emanuel import EmanuelReducedConvection

    conv = EmanuelReducedConvection()
    cols = conv.column_state(window, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
    lon2, lat2 = np.meshgrid(np.asarray(window.metadata.lon), np.asarray(window.metadata.lat))
    in_box = ((lon2 >= BOX["lon"][0]) & (lon2 <= BOX["lon"][1])
              & (lat2 >= BOX["lat"][0]) & (lat2 <= BOX["lat"][1])).ravel()  # fmt: skip
    idx = np.flatnonzero(cols.fires.numpy() & in_box)
    if idx.size > OFFLINE_MAX_COLUMNS:
        idx = np.sort(np.random.default_rng(0).choice(idx, OFFLINE_MAX_COLUMNS, replace=False))
    use = torch.as_tensor(idx)
    prob = conv.transition_matrices(cols, use).double().numpy()  # [U, Z, Z]
    h = cols.height_m[use].double().numpy()
    lcl = cols.i_lcl[use].numpy()
    lnb = cols.i_lnb[use].numpy()
    p_bl_all, p_leave_all, z_lcl, z_lnb = [], [], [], []
    for u in range(idx.size):
        k = lcl[u]
        p_bl = prob[u, :, :k].sum(axis=1)  # per host level
        p_leave = 1.0 - np.diagonal(prob[u])
        z = h[u]
        zq = z[k] + Z_REL
        # Host level of a particle at zq: its nearest level.
        up = np.clip(np.searchsorted(z, zq), 1, z.size - 1)
        host = np.where(zq - z[up - 1] < z[up] - zq, up - 1, up)
        p_bl_all.append(p_bl[host])
        p_leave_all.append(p_leave[host])
        z_lcl.append(z[k])
        z_lnb.append(z[lnb[u]])
    return {"n_columns": int(idx.size), "p_bl": np.mean(p_bl_all, axis=0).tolist(),
            "p_leave": np.mean(p_leave_all, axis=0).tolist(),
            "z_lcl_median": float(np.median(z_lcl)), "z_lnb_median": float(np.median(z_lnb))}  # fmt: skip


def _main_conv_profile(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(A5_CACHE))
    ap.add_argument("--grids", default="40,80,160,240")
    ap.add_argument("--every-hours", type=int, default=6)
    args = ap.parse_args(argv)
    common.assert_worktree_lpdm()
    torch.set_grad_enabled(False)
    times = [f"20240115T{h:02d}00" for h in range(13, 24)] + [
        f"20240116T{h:02d}00" for h in range(24)
    ] + [f"20240117T{h:02d}00" for h in range(14)]  # fmt: skip
    times = times[:: args.every_hours]
    res: dict = {"z_rel": Z_REL.tolist(), "grids": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        per = []
        for when in times:
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            per.append(conv_profile_one(w) | {"when": when})
            del w
        p_bl = np.mean([p["p_bl"] for p in per], axis=0)
        res["grids"][str(g)] = {"windows": per, "p_bl_mean": p_bl.tolist(),
                                "p_leave_mean": np.mean([p["p_leave"] for p in per], axis=0).tolist()}  # fmt: skip
        sel = {f"{a}-{b}": float(p_bl[(a <= Z_REL) & (b > Z_REL)].mean())
               for a, b in ((0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000))}  # fmt: skip
        print(f"L{g}: P_bl by height above LCL {sel}; LCL {np.median([p['z_lcl_median'] for p in per]):.0f} m, "
              f"LNB {np.median([p['z_lnb_median'] for p in per]):.0f} m", flush=True)  # fmt: skip
    args.out.write_text(json.dumps(res))
    return 0


# ---------------------------------------------------------------------------
# flexpart-grid (task A5A-GRID)
# ---------------------------------------------------------------------------


FX_G = 9.80665
FX_STORE = common.REPO / "data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr"
FX_WHEN = "2024-01-17T13:00"


def _main_flexpart_grid(argv: list[str] | None = None) -> int:
    import xarray as xr

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    import run_realmet

    dom = run_realmet.MET_DOMAIN
    ds = xr.open_zarr(FX_STORE).sel(time=FX_WHEN)
    lat = ds.latitude.values
    lon = ds.longitude.values
    lat_in = np.sort(lat[(lat >= dom["lat_bounds"][0]) & (lat <= dom["lat_bounds"][1])])
    lon_in = np.sort(lon[(lon >= dom["lon_bounds"][0]) & (lon <= dom["lon_bounds"][1])])
    sp = ds.surface_pressure.sel(latitude=lat_in, longitude=lon_in).values  # [lat asc, lon asc]
    hit = np.argwhere(sp > 100000.0)
    if hit.size == 0:
        raise RuntimeError("no point with surface pressure above 1000 hPa")
    j, i = hit[0]  # first row from the south, first point from the west
    la, lo = float(lat_in[j]), float(lon_in[i])
    col = ds.sel(latitude=la, longitude=lo)
    phi = col.geopotential.values.astype(np.float64)
    phis = float(col.geopotential_at_surface.values)
    h = np.sort((phi - phis) / FX_G)
    top = dom["alt_max_m"]
    levels = [0.0, *[float(v) for v in h if 0.0 < v < top - 1.0], float(top)]
    args.out.write_text(json.dumps(levels))
    print(f"reference column lon {lo}, lat {la}, ps {float(sp[j, i]) / 100:.1f} hPa, "
          f"z_sfc {phis / FX_G:.1f} m; {len(levels)} levels; first {levels[:6]}; "
          f"spacing at ~500 m {np.diff(levels)[np.searchsorted(levels, 500.0) - 1]:.0f} m, "
          f"~1.5 km {np.diff(levels)[np.searchsorted(levels, 1500.0) - 1]:.0f} m, "
          f"~5 km {np.diff(levels)[np.searchsorted(levels, 5000.0) - 1]:.0f} m")  # fmt: skip
    return 0


WMT_DOC = "Task A5A-GRID, review findings B1/S1 (offline): the convection redistribution\nagainst the TRUE air-mass distribution, with no particle run.\n\n    PYTHONPATH=src python scripts/validation/grid_sensitivity/conv_wellmixed_true.py OUT_JSON         [--cache DIR] [--grids 40,80,160,240] [--every-hours 6] [--max-columns 200]\n\n``conv_offline.py`` took \"well mixed\" as uniform in the window's per-column\npressure on the AGL grid. Below ERA5's lowest model level (about 10 m) that\npressure is constant-extrapolated by the regridding, so p(0 m) is close to\np(10 m) and the reference has almost no air in 0–10 m. Here the reference is\ncorrected: below 20 m, ln p is extrapolated linearly in height from the two\nlowest levels at or above 20 m. Particles are drawn in proportion to that\ncorrected air mass (a two-component mixture, uniform in corrected pressure over\nthe column and over the lowest 200 m, with importance weights so the counts are\nunbiased and the near-ground bins are well sampled), moved once through the\nproduction ``_redistribute_particles`` and counted in 0–10, 10–40, 0–40,\n40–200 m. Four arms, the same particles:\n\n- production matrix (production layer masses), production placement;\n- production matrix, movers placed in their layer-mass cell;\n- matrix rebuilt from the corrected pressure, production placement;\n- matrix rebuilt from the corrected pressure, mass-cell placement.\n\nAlso reports p(level 0) − p(level 1) over all columns of each window. This is an\nindependent Monte-Carlo check of the reviewer's deterministic\n``review/real_column_exact.py``."


# ---------------------------------------------------------------------------
# conv-columns (task A5A-GRID)
# ---------------------------------------------------------------------------


def _main_conv_columns(argv: list[str] | None = None) -> int:
    """Cloud diagnostics on six A5 grids: for the firing columns of the receptor box
    in 9 saved windows (every 6 h; A5's cache, read only), the firing share, the
    median LCL and LNB heights, the mean cloud depth and the mean cloud-base flux, by
    the production ``column_state``; with OUT, the per-window record."""

    from lpdm.convection.emanuel import EmanuelReducedConvection

    argv = list(argv or [])
    torch.set_grad_enabled(False)
    times = study_windows(6)
    record = {"box": BOX, "windows": times, "grids": {}}
    for g in (40, 60, 80, 120, 160, 240):
        zl, zn, dep, nf, mb = [], [], [], [], []
        for t in times:
            w = torch.load(window_path(Path(A5_CACHE), g, t), weights_only=False)
            conv = EmanuelReducedConvection()
            c = conv.column_state(w, t_alpha=0.5, device=torch.device("cpu"), dtype=torch.float32)
            box = box_mask(w)
            f = c.fires.numpy() & box
            h = c.height_m.numpy()
            il = c.i_lcl.numpy()
            inb = c.i_lnb.numpy()
            idx = np.flatnonzero(f)
            zl.append(np.median(h[idx, il[idx]]))
            zn.append(np.median(h[idx, inb[idx]]))
            dep.append(np.mean(c.cloud_depth_m.numpy()[idx]))
            nf.append(f.sum() / box.sum())
            mb.append(c.m_b.numpy()[idx].mean())
            del w
        record["grids"][str(g)] = {
            "fire_share": [float(x) for x in nf],
            "z_lcl_median_m": [float(x) for x in zl],
            "z_lnb_median_m": [float(x) for x in zn],
            "cloud_depth_mean_m": [float(x) for x in dep],
            "m_b_mean_kg_m2_s": [float(x) for x in mb],
        }
        print(
            g,
            f"fire {np.mean(nf):.3f}  z_lcl med {np.mean(zl):.0f}  z_lnb med {np.mean(zn):.0f}  "
            f"mean depth {np.mean(dep):.0f}  mb {np.mean(mb):.5f}",
            flush=True,
        )
    if argv:
        for key in ("m_b_mean_kg_m2_s", "z_lnb_median_m", "z_lcl_median_m", "fire_share"):
            a = np.asarray(record["grids"]["40"][key])
            b = np.asarray(record["grids"]["240"][key])
            r = a / b - 1.0
            record.setdefault("paired_40_vs_240", {})[key] = {
                "mean_rel": float(r.mean()),
                "se": float(r.std(ddof=1) / np.sqrt(r.size)),
                "n_windows": int(r.size),
            }
            print(
                f"40 vs 240, {key}: {r.mean():+.2%} ± {r.std(ddof=1) / np.sqrt(r.size):.2%} "
                "(paired by window)"
            )
        Path(argv[0]).write_text(json.dumps(record, indent=1))
    return 0


def cmd_hanna_density(args) -> int:
    """How wrong the general pressure field is near the ground, where Hanna uses it
    (decision 0025: density for the Stohl-Thomson drift, theta for the free-troposphere
    closure). The option rebuilds pressure below the lowest model level inside
    convection only; this measures the error it leaves in Hanna's fields: rho and
    d(ln rho)/dz on each level below 40 m, production pressure against the rebuilt one,
    every column of the domain. (The footprint's dry-air density comes from the
    surface pressure, ``lpdm.air_density``, and is not affected.)"""

    from lpdm.convection.emanuel import EmanuelReducedConvection
    from lpdm.turbulence.hanna import HannaScheme

    torch.set_grad_enabled(False)
    cpu = torch.device("cpu")
    r_d = 287.05
    res: dict = {"grids": {}}
    for g in [int(x) for x in args.grids.split(",")]:
        rows = []
        for when in study_windows(args.every_hours):
            w = torch.load(window_path(args.cache, g, when), weights_only=False)
            a = EmanuelReducedConvection(mass_consistent_layers=True).column_state(
                w, t_alpha=0.5, device=cpu, dtype=torch.float64
            )
            z = a.height_m.T  # [Z, C], ascending
            t = a.t.T.double()
            out = {"when": when, "levels": []}
            dl = {}
            for name, pr in (("production", a.pressure_pa.T), ("rebuilt", a.layer_pressure_pa.T)):
                rho = pr.double() / (r_d * t)
                dl[name] = (rho, HannaScheme._vertical_gradient(rho, z) / rho)
            zmed = z.median(dim=1).values
            for k in range(int((zmed < 40).sum())):
                rel = dl["production"][0][k] / dl["rebuilt"][0][k] - 1
                dd = dl["production"][1][k] - dl["rebuilt"][1][k]
                out["levels"].append({
                    "z_median_m": float(zmed[k]),
                    "rho_rel_error_median": float(rel.median()),
                    "rho_rel_error_p99_abs": float(rel.abs().quantile(0.99)),
                    "dlnrho_dz_rebuilt_median_per_m": float(dl["rebuilt"][1][k].median()),
                    "dlnrho_dz_error_median_per_m": float(dd.median()),
                    "dlnrho_dz_error_p99_abs_per_m": float(dd.abs().quantile(0.99)),
                })  # fmt: skip
            rows.append(out)
            print(f"L{g} {when}: " + "; ".join(
                f"z={v['z_median_m']:.1f} drho {v['rho_rel_error_median']:+.2e} "
                f"dlnrho/dz err {v['dlnrho_dz_error_median_per_m']:+.2e} "
                f"(of {v['dlnrho_dz_rebuilt_median_per_m']:+.2e})" for v in out["levels"]), flush=True)  # fmt: skip
            del w
        res["grids"][str(g)] = rows
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


# ---------------------------------------------------------------------------
# convfix-tables (task CONVFIX)
# ---------------------------------------------------------------------------

# Record directories relative to the repository root (independent of the working directory).
_REPO = Path(__file__).resolve().parents[3]
CONVFIX_RECORDS = str(_REPO / "outputs/agents/CONVFIX/records")
A5A_RECORDS = str(_REPO / "outputs/agents/A5A-GRID/records")
A5_RECORDS = str(_REPO / "outputs/agents/A5/records/realmet")


def cmd_convfix_tables(args) -> int:
    """Task CONVFIX's tables: the option against production and against placement-only
    at each grid, and each variant's grid sensitivity (40 and 160 against 240), paired
    by member (16), for 17 Jan 2024 and the extra case (19 Jan)."""

    dirs = {"a5": args.a5, "a5a": args.a5a, "cf": args.records}
    variants = {
        "jan17": {
            "production": ("a5", ""),
            "no convection": ("a5a", "_noconv"),
            "placement only (A5A-GRID)": ("a5a", "_cellconv"),
            "option on": ("cf", "_convfix"),
        },
        "jan19": {
            "production": ("cf", "_jan19"),
            "no convection": ("cf", "_noconv_jan19"),
            "option on": ("cf", "_convfix_jan19"),
        },
    }
    sites = ("MHD", "TACd", "TACn")
    names = ("0–40 m", "concentration", "1–5 km")

    def load(where, tag):
        out = {}
        for g in GRIDS:
            f = Path(dirs[where]) / BASE.format(g=g, tag=tag)
            if f.exists():
                out[g] = analyse.realmet_observables(json.loads(f.read_text()))
        return out

    res: dict = {}
    md = ""
    for case, vs in variants.items():
        obs = {v: load(*wt) for v, wt in vs.items()}
        res[case] = {"grid": {}, "vs": {}}
        md += f"\n## {case}: each grid against 240 levels, same variant (paired, 16 members)\n"
        for v, o in obs.items():
            if "240" not in o:
                continue
            blk = {}
            for g in [g for g in ("40", "80", "160") if g in o]:
                blk[g] = {f"{s} / {n}": grading.paired_ratio(o[g][s][n], o["240"][s][n])
                          for s in sites for n in names}  # fmt: skip
            res[case]["grid"][v] = blk
        if any(res[case]["grid"].values()):
            md += (
                "\n| receptor / observable | "
                + " | ".join(f"{v} {g}" for v, blk in res[case]["grid"].items() for g in blk)
                + " |\n|---|"
                + "---|" * sum(len(b) for b in res[case]["grid"].values())
                + "\n"
            )
            for s in sites:
                for n in names:
                    k = f"{s} / {n}"
                    md += (
                        f"| {k} | "
                        + " | ".join(
                            fmt(blk[g][k]) for blk in res[case]["grid"].values() for g in blk
                        )
                        + " |\n"
                    )
        ref_names = [v for v in obs if v != "option on"]
        for ref in ref_names:
            if "option on" not in obs:
                continue
            blk = {}
            for g in GRIDS:
                if g in obs["option on"] and g in obs[ref]:
                    blk[g] = {f"{s} / {n}": grading.paired_ratio(obs["option on"][g][s][n], obs[ref][g][s][n])
                              for s in sites for n in names}  # fmt: skip
            if not blk:
                continue
            res[case]["vs"][ref] = blk
            md += f"\n**{case}: option on against {ref}, same grid** (paired)\n\n"
            md += (
                "| receptor / observable | "
                + " | ".join(blk)
                + " |\n|---|"
                + "---|" * len(blk)
                + "\n"
            )
            for s in sites:
                for n in names:
                    k = f"{s} / {n}"
                    md += f"| {k} | " + " | ".join(fmt(blk[g][k]) for g in blk) + " |\n"
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=1))
    if args.out_md:
        Path(args.out_md).write_text(md)
    print(md)
    return 0


# ---------------------------------------------------------------------------
# convdays-tables (task CONVDAYS)
# ---------------------------------------------------------------------------

CONVDAYS_RECORDS = str(_REPO / "outputs/agents/CONVDAYS/records")
CONVDAYS_VARIANTS = {"production": "", "option on": "_convfix", "convection off": "_noconv"}


def _jackknife(fn, *samples) -> tuple[float, float]:
    """``fn(*samples)`` and its delete-one jackknife standard error over members."""

    n = len(samples[0])
    full = fn(*samples)
    loo = np.array([fn(*[np.delete(s, i) for s in samples]) for i in range(n)])
    return float(full), float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))


def _ratio(a, b) -> float:
    return float(np.mean(a) / np.mean(b) - 1.0)


def cmd_convdays_tables(args) -> int:
    """Task CONVDAYS's tables: for every day with records (17 and 19 January from tasks
    A5, A5A-GRID and CONVFIX, the rest from CONVDAYS), each variant's 40-vs-240 ratio of
    the 0-40 m footprint (and concentration) per receptor-time, paired by member (16;
    member-based SE); the option against production on 40 and 240 levels; the convective
    part (production minus convection off, jackknife SE); the second seed against the
    first; the distribution over entries; and the ventilation prediction
    (``ventilation`` record) against the option-on remainder."""

    from scipy.stats import spearmanr

    extra = [Path(d) for d in args.extra_records.split(",") if d]
    dirs = [*extra, *(Path(d) for d in (args.records, CONVFIX_RECORDS, A5_RECORDS, A5A_RECORDS))]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:  # a table of dashes would look like a result
        raise SystemExit(f"convdays-tables: record directories not found: {missing}")
    names = ("0–40 m", "concentration")

    def _day_seeds(spec: str) -> dict[int, int]:
        return {int(a): int(b) for a, b in (x.split(":") for x in spec.split(",") if x)}

    first_seed = _day_seeds(args.seeds)  # a day's first seed (default 42)
    second_seed = _day_seeds(args.second_seeds)  # a day's second seed, if any

    def load(day: int, variant: str, g: str, seed: int | None = None):
        if seed is None:
            # The day's first seed; convection off stays on 42 where its 40-level arm is.
            seed = first_seed.get(day, 42) if variant != "convection off" else 42
        tag = {
            **CONVDAYS_VARIANTS,
            "diagnosis swap": "_convfix_diag240",
            "swap, own rule": "_convfix_diag240rule",
            "240-level m_b only": "_convfix_diag240mb",
        }[variant] + ("" if day == 17 else f"_jan{day:02d}")
        f = BASE.format(g=g, tag=tag).replace("_s42", f"_s{seed}")
        for d in dirs:
            if (d / f).exists():
                rec = json.loads((d / f).read_text())
                return analyse.realmet_observables(rec), str(d / f)
        return None, None

    days = [int(d) for d in args.days.split(",")]
    res: dict = {"days": {}, "files": {}}
    md = [
        "Each ± is a member-based standard error (16 paired releases, one seed); bold where",
        "|value| > 3 SE. R = 40 levels against 240, same variant.\n",
    ]

    def cell(r):
        s = f"{100 * r['rel']:+.2f} ± {100 * r['se']:.2f}"
        return f"**{s}**" if abs(r["rel"]) > 3 * r["se"] else s

    all_obs: dict = {}
    for day in days:
        obs = all_obs.setdefault(day, {})
        for v in CONVDAYS_VARIANTS:
            for g in ("40", "240"):
                o, f = load(day, v, g)
                if o is not None:
                    obs[(v, g)] = o
                    res["files"][f"{day}/{v}/{g}"] = f
        ent: dict = {}
        for s in SITES:
            e: dict = {}
            for n in names:
                for v in CONVDAYS_VARIANTS:
                    if (v, "40") in obs and (v, "240") in obs:
                        e[f"R {v} / {n}"] = grading.paired_ratio(
                            obs[(v, "40")][s][n], obs[(v, "240")][s][n]
                        )
                if ("option on", "40") in obs and ("production", "240") in obs:
                    # The option's 40-level footprint against the production 240-level one.
                    e[f"40 on vs 240 production / {n}"] = grading.paired_ratio(
                        obs[("option on", "40")][s][n], obs[("production", "240")][s][n]
                    )
                for g in ("40", "240"):
                    if ("option on", g) in obs and ("production", g) in obs:
                        e[f"option vs production {g} / {n}"] = grading.paired_ratio(
                            obs[("option on", g)][s][n], obs[("production", g)][s][n]
                        )
                for v in ("production", "option on"):
                    keys = [
                        (v, "40"),
                        (v, "240"),
                        ("convection off", "40"),
                        ("convection off", "240"),
                    ]
                    if all(k in obs for k in keys):
                        x = [obs[k][s][n] for k in keys]
                        rel, se = _jackknife(lambda a, b, c, d: _ratio(a, b) - _ratio(c, d), *x)
                        e[f"R {v} minus R off / {n}"] = {"rel": rel, "se": se}
                keys = [
                    ("option on", "40"),
                    ("option on", "240"),
                    ("production", "40"),
                    ("production", "240"),
                ]
                if all(k in obs for k in keys):
                    x = [obs[k][s][n] for k in keys]
                    # The option's shift of R, and its change of |R| (> 0: the option makes it worse).
                    rel, se = _jackknife(lambda a, b, c, d: _ratio(a, b) - _ratio(c, d), *x)
                    e[f"R on minus R prod / {n}"] = {"rel": rel, "se": se}
                    rel, se = _jackknife(
                        lambda a, b, c, d: abs(_ratio(a, b)) - abs(_ratio(c, d)), *x
                    )
                    e[f"|R on| minus |R prod| / {n}"] = {"rel": rel, "se": se}
            ent[s] = e
        res["days"][str(day)] = ent
    # The second seed against the first, the same day and variant.
    res["seed"] = []
    res["seeds"] = {"first": first_seed, "second": second_seed}
    for day in days:
        if day not in second_seed:
            continue
        for v in CONVDAYS_VARIANTS:
            o2 = {g: load(day, v, g, second_seed[day])[0] for g in ("40", "240")}
            o1 = {g: load(day, v, g)[0] for g in ("40", "240")}
            for s in SITES:
                row = {"day": day, "variant": v, "site": s,
                       "seeds": [first_seed.get(day, 42), second_seed[day]]}  # fmt: skip
                if all(o is not None for o in (*o1.values(), *o2.values())):
                    r1 = grading.paired_ratio(o1["40"][s]["0–40 m"], o1["240"][s]["0–40 m"])
                    r2 = grading.paired_ratio(o2["40"][s]["0–40 m"], o2["240"][s]["0–40 m"])
                    row["R first"], row["R second"] = r1, r2
                if o1["40"] is not None and o2["40"] is not None:
                    # Unpaired: the same configuration, independent seeds.
                    a, b = o2["40"][s]["0–40 m"], o1["40"][s]["0–40 m"]
                    row["40 levels second vs first"] = grading.unpaired_ratio(
                        a.mean(), a.std(ddof=1) / np.sqrt(a.size), b.mean(), b.std(ddof=1) / np.sqrt(b.size)
                    )  # fmt: skip
                if len(row) > 4:
                    res["seed"].append(row)
    md.append("\n## R (40 vs 240 levels), 0–40 m footprint, % (member-based SE)\n")
    md.append(
        "| day | receptor | production | option on | convection off | option vs production, 40 | option vs production, 240 | 40 on vs 240 production |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            cells = [
                cell(e[k]) if k in e else "—"
                for k in ("R production / 0–40 m", "R option on / 0–40 m", "R convection off / 0–40 m",
                          "option vs production 40 / 0–40 m", "option vs production 240 / 0–40 m",
                          "40 on vs 240 production / 0–40 m")
            ]  # fmt: skip
            md.append(f"| {day} Jan | {s} | " + " | ".join(cells) + " |")
    md.append(
        "\n## Convective part (R minus R with convection off) and the option's effect on R, 0–40 m, % (jackknife SE)\n"
    )
    md.append(
        "| day | receptor | production minus off | option on minus off | R on minus R prod | abs(R on) minus abs(R prod) |"
    )
    md.append("|---|---|---|---|---|---|")
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            cells = [cell(e[k]) if k in e else "—"
                     for k in ("R production minus R off / 0–40 m", "R option on minus R off / 0–40 m",
                               "R on minus R prod / 0–40 m", "|R on| minus |R prod| / 0–40 m")]  # fmt: skip
            md.append(f"| {day} Jan | {s} | " + " | ".join(cells) + " |")
    md.append("\n## Concentration, R (40 vs 240), % (member-based SE)\n")
    md.append("| day | receptor | production | option on | convection off |")
    md.append("|---|---|---|---|---|")
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            cells = [cell(e[f"R {v} / concentration"]) if f"R {v} / concentration" in e else "—"
                     for v in CONVDAYS_VARIANTS]  # fmt: skip
            md.append(f"| {day} Jan | {s} | " + " | ".join(cells) + " |")
    if res["seed"]:
        md.append("\n## Second seed against the first\n")
        md.append(
            "| day | variant | receptor | seeds | R first | R second | difference / combined SE | 40 levels, second vs first (unpaired) |"
        )
        md.append("|---|---|---|---|---|---|---|---|")
        for row in res["seed"]:
            if "R first" in row:
                a, b = row["R first"], row["R second"]
                z = (b["rel"] - a["rel"]) / np.hypot(a["se"], b["se"])
                row["z"] = float(z)
                c = [cell(a), cell(b), f"{z:+.2f}"]
            else:
                c = ["—", "—", "—"]
            u = row.get("40 levels second vs first")
            c.append(f"{100 * u['rel']:+.2f} ± {100 * u['se']:.2f}" if u else "—")
            sd = "/".join(str(x) for x in row["seeds"])
            md.append(
                f"| {row['day']} Jan | {row['variant']} | {row['site']} | {sd} | "
                + " | ".join(c)
                + " |"
            )
    # Distribution over entries (seed 42).
    res["distribution"] = {}
    md.append(
        "\n## Distribution over receptor-times and days (each day's first seed), 0–40 m R, %\n"
    )
    md.append("| variant | n | min | 25% | median | 75% | max | mean | mean abs | entries > 3 SE |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for v in CONVDAYS_VARIANTS:
        rs = [(res["days"][str(d)][s][f"R {v} / 0–40 m"]) for d in days for s in SITES
              if f"R {v} / 0–40 m" in res["days"][str(d)][s]]  # fmt: skip
        if not rs:
            continue
        x = 100 * np.array([r["rel"] for r in rs])
        sig = sum(abs(r["rel"]) > 3 * r["se"] for r in rs)
        q = np.percentile(x, [0, 25, 50, 75, 100])
        res["distribution"][v] = {"values_pct": x.tolist(), "n_above_3se": int(sig)}
        md.append(f"| {v} | {x.size} | " + " | ".join(f"{t:+.2f}" for t in q)
                  + f" | {x.mean():+.2f} | {np.abs(x).mean():.2f} | {sig} |")  # fmt: skip
    # Members share random numbers across cases with the same seed (task SECHECK): the
    # cross-case correlation of the member residuals of R, and the mean over entries with
    # three errors: naive (independent entries), jackknife over the member index deleting
    # member k in every entry at once, and the spread between entries (entries as the unit).
    res["pooled"] = {}
    md.append("\n## Mean of R over entries, and the cross-case member correlation (first seeds)\n")
    md.append(
        "| variant | n | mean R % | naive SE | member-jackknife SE | SD between entries / √n "
        "| r of R residuals, different days | same day | r of 40-level footprint, different days |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|")
    for v in CONVDAYS_VARIANTS:
        ent = [
            (d, s_)
            for d in days
            for s_ in SITES
            if (v, "40") in all_obs[d] and (v, "240") in all_obs[d]
        ]
        if len(ent) < 2:
            continue
        a = np.array([all_obs[d][(v, "40")][s_]["0–40 m"] for d, s_ in ent])  # [entry, member]
        b = np.array([all_obs[d][(v, "240")][s_]["0–40 m"] for d, s_ in ent])
        e = a / a.mean(axis=1, keepdims=True) - b / b.mean(axis=1, keepdims=True)
        c = np.corrcoef(e)
        same = [c[i, j] for i in range(len(ent)) for j in range(i) if ent[i][0] == ent[j][0]]
        diff = [c[i, j] for i in range(len(ent)) for j in range(i) if ent[i][0] != ent[j][0]]
        cl = np.corrcoef(a)  # the 40-level footprint itself, member by member
        diff_level = [cl[i, j] for i in range(len(ent)) for j in range(i) if ent[i][0] != ent[j][0]]
        mean_r = lambda aa, bb: float(np.mean(aa.mean(axis=1) / bb.mean(axis=1) - 1.0))  # noqa: E731
        full = mean_r(a, b)
        m = a.shape[1]
        loo = np.array([mean_r(np.delete(a, k, 1), np.delete(b, k, 1)) for k in range(m)])
        jk = float(np.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum()))
        ses = np.array([res["days"][str(d)][s_][f"R {v} / 0–40 m"]["se"] for d, s_ in ent])
        naive = float(np.sqrt((ses**2).sum()) / len(ent))
        rel = np.array([res["days"][str(d)][s_][f"R {v} / 0–40 m"]["rel"] for d, s_ in ent])
        between = float(rel.std(ddof=1) / np.sqrt(len(ent)))
        res["pooled"][v] = {"n": len(ent), "mean": full, "naive_se": naive, "jackknife_se": jk,
                            "between_se": between, "r_different_days": float(np.mean(diff)) if diff else None,
                            "r_same_day": float(np.mean(same)) if same else None,
                            "r_level40_different_days": float(np.mean(diff_level)) if diff_level else None}  # fmt: skip
        md.append(
            f"| {v} | {len(ent)} | {100 * full:+.2f} | {100 * naive:.2f} | {100 * jk:.2f} | {100 * between:.2f} | "
            f"{np.mean(diff) if diff else float('nan'):+.2f} | {np.mean(same) if same else float('nan'):+.2f} | "
            f"{np.mean(diff_level) if diff_level else float('nan'):+.2f} |"
        )  # fmt: skip
    # The same receptor across days (review of PR #111): members of one receptor use the
    # same random-number slots on every day with the same seed; different receptors do not.
    res["same_receptor"] = {}
    md.append(
        "\n## The same receptor across days: member correlation (40 levels; seed 42 days only)\n"
    )
    md.append(
        "| variant | receptor | days | r of 40-level footprint | r, ages 0–3 h | r of R residuals |"
    )
    md.append("|---|---|---|---|---|---|")
    for v in CONVDAYS_VARIANTS:
        for s_ in SITES:
            # Days whose arm of this variant is on seed 42 (convection off always is).
            dd = [d for d in days if (v, "40") in all_obs[d]
                  and (v == "convection off" or first_seed.get(d, 42) == 42)]  # fmt: skip
            if len(dd) < 2:
                continue
            pair = lambda x: float(np.mean([x[i, j] for i in range(len(x)) for j in range(i)]))  # noqa: E731
            f40 = np.array([all_obs[d][(v, "40")][s_]["0–40 m"] for d in dd])
            young = np.array([all_obs[d][(v, "40")][s_]["age 0–3 h"] for d in dd])
            row = {
                "days": dd,
                "r_level40": pair(np.corrcoef(f40)),
                "r_age0_3h": pair(np.corrcoef(young)),
            }
            d2 = [d for d in dd if (v, "240") in all_obs[d]]
            if len(d2) > 1:
                a = np.array([all_obs[d][(v, "40")][s_]["0–40 m"] for d in d2])
                b = np.array([all_obs[d][(v, "240")][s_]["0–40 m"] for d in d2])
                row["r_R_residual"] = pair(
                    np.corrcoef(a / a.mean(1, keepdims=True) - b / b.mean(1, keepdims=True))
                )
            res["same_receptor"][f"{v}/{s_}"] = row
            rr = row.get("r_R_residual")
            md.append(f"| {v} | {s_} | {len(dd)} | {row['r_level40']:+.2f} | {row['r_age0_3h']:+.2f} | "
                      + ("—" if rr is None else f"{rr:+.2f}") + " |")  # fmt: skip
    # Per receptor-time over days, and the pooled summary with and without one entry.
    res["per_receptor"] = {}
    md.append("\n## Per receptor-time over days, 0–40 m R, % (SE = SD over days / √days)\n")
    md.append("| variant | receptor | days | mean | SE over days | min | max | mean abs | RMS |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for v in CONVDAYS_VARIANTS:
        for s_ in SITES:
            x = 100 * np.array([res["days"][str(d)][s_][f"R {v} / 0–40 m"]["rel"] for d in days
                                if f"R {v} / 0–40 m" in res["days"][str(d)][s_]])  # fmt: skip
            if x.size < 2:
                continue
            se = x.std(ddof=1) / np.sqrt(x.size)
            res["per_receptor"][f"{v}/{s_}"] = {"values_pct": x.tolist(), "se_days": float(se)}
            md.append(f"| {v} | {s_} | {x.size} | {x.mean():+.2f} | {se:.2f} | {x.min():+.2f} | {x.max():+.2f} | "
                      f"{np.abs(x).mean():.2f} | {np.sqrt((x**2).mean()):.2f} |")  # fmt: skip
    md.append(
        "\nPooled over entries where both variants have R, with and without the largest entry:\n"
    )
    md.append(
        "| entries | n | mean abs R production | mean abs R option on | RMS production | RMS option on | abs(R on) > abs(R prod) |"
    )
    md.append("|---|---|---|---|---|---|---|")
    both = [(d, s_) for d in days for s_ in SITES
            if "R production / 0–40 m" in res["days"][str(d)][s_] and "R option on / 0–40 m" in res["days"][str(d)][s_]]  # fmt: skip
    if both:
        xp = {k: 100 * res["days"][str(k[0])][k[1]]["R production / 0–40 m"]["rel"] for k in both}
        xo = {k: 100 * res["days"][str(k[0])][k[1]]["R option on / 0–40 m"]["rel"] for k in both}
        top = max(both, key=lambda k: abs(xp[k]))
        res["pooled_abs"] = {}
        for label, ks in (
            ("all", both),
            (f"without {top[0]} Jan {top[1]}", [k for k in both if k != top]),
        ):
            a, o = np.array([xp[k] for k in ks]), np.array([xo[k] for k in ks])
            worse = int((np.abs(o) > np.abs(a)).sum())
            res["pooled_abs"][label] = {"n": len(ks), "mean_abs_prod": float(np.abs(a).mean()),
                                        "mean_abs_on": float(np.abs(o).mean()), "rms_prod": float(np.sqrt((a**2).mean())),
                                        "rms_on": float(np.sqrt((o**2).mean())), "n_on_larger": worse}  # fmt: skip
            md.append(f"| {label} | {len(ks)} | {np.abs(a).mean():.2f} | {np.abs(o).mean():.2f} | "
                      f"{np.sqrt((a**2).mean()):.2f} | {np.sqrt((o**2).mean()):.2f} | {worse} of {len(ks)} |")  # fmt: skip
    # When the remainder builds up: the part of R from ages over 12 h and over 24 h.
    res["age_split"] = {}
    md.append(
        "\n## Part of R from older ages, 0–40 m, % of the 240-level footprint (jackknife SE)\n"
    )
    md.append(
        "| day | receptor | production R | from ages > 12 h | from > 24 h | option on R | from > 12 h | from > 24 h |"
    )
    md.append("|---|---|---|---|---|---|---|---|")
    for day in days:
        obs = all_obs[day]
        for s_ in SITES:
            cells, row = [], {}
            for v in ("production", "option on"):
                if (v, "40") not in obs or (v, "240") not in obs:
                    cells += ["—"] * 3
                    continue
                a, b = obs[(v, "40")][s_], obs[(v, "240")][s_]
                a12 = a["age 12–24 h"] + a["age 24–∞ h"]
                b12 = b["age 12–24 h"] + b["age 24–∞ h"]
                part = lambda x, y, z: (np.mean(x) - np.mean(y)) / np.mean(z)  # noqa: E731
                r = {"rel": _ratio(a["0–40 m"], b["0–40 m"]), "se": 0.0}
                c12 = _jackknife(part, a12, b12, b["0–40 m"])
                c24 = _jackknife(part, a["age 24–∞ h"], b["age 24–∞ h"], b["0–40 m"])
                row[v] = {"R": r["rel"], "from_12h": c12, "from_24h": c24}
                cells += [f"{100 * r['rel']:+.2f}", f"{100 * c12[0]:+.2f} ± {100 * c12[1]:.2f}",
                          f"{100 * c24[0]:+.2f} ± {100 * c24[1]:.2f}"]  # fmt: skip
            if row:
                res["age_split"][f"{day}/{s_}"] = row
                md.append(f"| {day} Jan | {s_} | " + " | ".join(cells) + " |")
    # The diagnosis swap (variant diag240): the option on at 40 levels with the 240-level
    # cloud diagnosis, against the 240-level option-on run.
    res["swap"] = {}
    rows_swap = []
    for day in days:
        o_sw, _f = load(day, "diagnosis swap", "40")
        obs = all_obs[day]
        if o_sw is None or ("option on", "240") not in obs:
            continue
        res["files"][f"{day}/diagnosis swap/40"] = _f
        for s_ in SITES:
            sw, on40, on240 = (
                o_sw[s_]["0–40 m"],
                obs[("option on", "40")][s_]["0–40 m"],
                obs[("option on", "240")][s_]["0–40 m"],
            )
            r_sw = grading.paired_ratio(sw, on240)
            d_on = _jackknife(lambda x, y, z: _ratio(x, z) - _ratio(y, z), on40, sw, on240)
            row = {"R_swap": r_sw, "R_on_minus_R_swap": d_on}
            if ("convection off", "40") in obs and ("convection off", "240") in obs:
                off40, off240 = (
                    obs[("convection off", "40")][s_]["0–40 m"],
                    obs[("convection off", "240")][s_]["0–40 m"],
                )
                row["R_swap_minus_R_off"] = _jackknife(
                    lambda x, y, z, w: _ratio(x, y) - _ratio(z, w), sw, on240, off40, off240
                )
                row["fraction"] = _jackknife(
                    lambda x, y, z, u, w: (_ratio(x, z) - _ratio(y, z)) / (_ratio(x, z) - _ratio(u, w)),
                    on40, sw, on240, off40, off240)  # fmt: skip
            for lay in ("40–1,000 m", "1–5 km"):
                row[f"R_swap {lay}"] = grading.paired_ratio(
                    o_sw[s_][lay], obs[("option on", "240")][s_][lay]
                )
                row[f"R_on {lay}"] = grading.paired_ratio(
                    obs[("option on", "40")][s_][lay], obs[("option on", "240")][s_][lay]
                )
            res["swap"][f"{day}/{s_}"] = row
            rows_swap.append((day, s_, row))
    if rows_swap:
        md.append(
            "\n## Diagnosis swap: the option on at 40 levels with the 240-level cloud diagnosis, against the 240-level option-on run\n"
        )
        md.append(
            "| day | receptor | R_on | R_swap | R_on − R_swap | R_swap − R_off | (R_on − R_swap)/(R_on − R_off) | R_on / R_swap, 40–1,000 m | R_on / R_swap, 1–5 km |"
        )
        md.append("|---|---|---|---|---|---|---|---|---|")
        for day, s_, row in rows_swap:
            e = res["days"][str(day)][s_]
            f = row.get("fraction")
            jc = lambda t: cell({"rel": t[0], "se": t[1]})  # noqa: E731
            md.append(
                f"| {day} Jan | {s_} | {cell(e['R option on / 0–40 m'])} | {cell(row['R_swap'])} | {jc(row['R_on_minus_R_swap'])} | "
                + (jc(row["R_swap_minus_R_off"]) if "R_swap_minus_R_off" in row else "—") + " | "
                + ("—" if f is None else f"{f[0]:+.2f} ± {f[1]:.2f}") + " | "
                + f"{cell(row['R_on 40–1,000 m'])} / {cell(row['R_swap 40–1,000 m'])} | {cell(row['R_on 1–5 km'])} / {cell(row['R_swap 1–5 km'])} |"
            )  # fmt: skip
    # Runs C and D of review 2: the 240-level values under the scheme's own level rule, and
    # the 240-level m_b alone; each paired with the option-on 40-level run and the swap.
    res["swap_cd"] = {}
    rows_cd = []
    for day in days:
        obs = all_obs[day]
        o_sw = load(day, "diagnosis swap", "40")[0]
        for v in ("swap, own rule", "240-level m_b only"):
            o_v, _f = load(day, v, "40")
            if o_v is None or ("option on", "240") not in obs or ("option on", "40") not in obs:
                continue
            res["files"][f"{day}/{v}/40"] = _f
            for s_ in SITES:
                x, on40, on240 = (
                    o_v[s_]["0–40 m"],
                    obs[("option on", "40")][s_]["0–40 m"],
                    obs[("option on", "240")][s_]["0–40 m"],
                )
                row = {"R": grading.paired_ratio(x, on240),
                       "minus_R_on": _jackknife(lambda a, b, c: _ratio(a, c) - _ratio(b, c), x, on40, on240)}  # fmt: skip
                if o_sw is not None:
                    sw = o_sw[s_]["0–40 m"]
                    row["minus_R_swap"] = _jackknife(
                        lambda a, b, c: _ratio(a, c) - _ratio(b, c), x, sw, on240
                    )
                    # Share of the swap's change that this run reproduces.
                    row["share_of_swap"] = _jackknife(
                        lambda a, b, d, c: (_ratio(b, c) - _ratio(a, c)) / (_ratio(b, c) - _ratio(d, c)),
                        x, on40, sw, on240)  # fmt: skip
                res["swap_cd"][f"{day}/{v}/{s_}"] = row
                rows_cd.append((day, v, s_, row))
    if rows_cd:
        md.append(
            "\n## Runs C and D (review 2): 0–40 m R against the 240-level option-on run, % (paired jackknife SE)\n"
        )
        md.append(
            "| day | run | receptor | R | minus R_on | minus R_swap | share of the swap's change |"
        )
        md.append("|---|---|---|---|---|---|---|")
        for day, v, s_, row in rows_cd:
            jc = lambda t: cell({"rel": t[0], "se": t[1]})  # noqa: E731
            sh = row.get("share_of_swap")
            md.append(f"| {day} Jan | {v} | {s_} | {cell(row['R'])} | {jc(row['minus_R_on'])} | "
                      + (jc(row["minus_R_swap"]) if "minus_R_swap" in row else "—") + " | "
                      + ("—" if sh is None else f"{sh[0]:+.2f} ± {sh[1]:.2f}") + " |")  # fmt: skip
    # The ventilation prediction.
    if args.ventilation and Path(args.ventilation).exists():
        vent = json.loads(Path(args.ventilation).read_text())["days"]
        rows = []
        for day in days:
            key = f"2024-01-{day:02d}"
            for s in SITES:
                e = res["days"][str(day)][s]
                if key in vent and "R option on / 0–40 m" in e:
                    vv = vent[key][s]
                    rows.append({"day": day, "site": s, "R_on": e["R option on / 0–40 m"],
                                 "R_prod": e.get("R production / 0–40 m"),
                                 "D": vv["V40_minus_V240"], "D_se": vv["V40_minus_V240_se"],
                                 "V240": vv["V240"], "diag": {k: vv[k] for k in vv if k.endswith("_40_240")}})  # fmt: skip
        if rows:
            strong = [r for r in rows if abs(r["R_on"]["rel"]) > 3 * r["R_on"]["se"]
                      and abs(r["D"]) > 2 * r["D_se"]]  # fmt: skip
            agree = sum(np.sign(r["R_on"]["rel"]) == -np.sign(r["D"]) for r in strong)
            x = [r["R_on"]["rel"] for r in rows]
            y = [-r["D"] / r["V240"] if r["V240"] > 0 else 0.0 for r in rows]
            rho = spearmanr(x, y).statistic if len(rows) > 2 else float("nan")
            yp = [-r["D"] for r in rows]
            rho_prod = (
                spearmanr([r["R_prod"]["rel"] for r in rows if r["R_prod"]], [-r["D"] for r in rows if r["R_prod"]]).statistic
                if len(rows) > 2 else float("nan")
            )  # fmt: skip
            res["ventilation_test"] = {"rows": rows, "n_strong": len(strong), "sign_agree": int(agree),
                                       "spearman_R_on_vs_minus_D_rel": float(rho),
                                       "spearman_R_prod_vs_minus_D": float(rho_prod),
                                       "n": len(rows), "minus_D": yp}  # fmt: skip
            md.append("\n## Offline ventilation (option on) against the option-on remainder\n")
            md.append(
                "| day | receptor | R_on % | V40 − V240 (×10⁻³ per event) | (V40 − V240)/V240 % | m_b 40/240 | LCL 40/240 m | LNB 40/240 m |"
            )
            md.append("|---|---|---|---|---|---|---|---|")
            for r in rows:
                dg = r["diag"]
                lcl, lnb = dg["z_lcl_median_m_40_240"], dg["z_lnb_median_m_40_240"]
                fmt_h = lambda p: "—" if p[0] is None or p[1] is None else f"{p[0]:.0f}/{p[1]:.0f}"  # noqa: E731
                md.append(
                    f"| {r['day']} Jan | {r['site']} | {cell(r['R_on'])} | {1e3 * r['D']:+.3f} ± {1e3 * r['D_se']:.3f} | "
                    f"{100 * r['D'] / r['V240'] if r['V240'] else 0:+.1f} | "
                    f"{dg['m_b_sector_mean_40_240'][0]:.5f}/{dg['m_b_sector_mean_40_240'][1]:.5f} | {fmt_h(lcl)} | {fmt_h(lnb)} |"
                )  # fmt: skip
            md.append(
                f"\nSign test (|R_on| > 3 SE and |D| > 2 SE): {agree} of {len(strong)} agree with "
                f"sign(R_on) = −sign(D). Spearman ρ(R_on, −D/V240) = {rho:+.2f} over {len(rows)} "
                f"entries; ρ(R_prod, −D) = {rho_prod:+.2f}."
            )
    text = "\n".join(md) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=1))
    if args.out_md:
        Path(args.out_md).write_text(text)
    print(text)
    return 0


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

LEGACY = {
    "tables": _main_tables,
    "ft-closure": _main_ft_closure,
    "conv-offline": _main_conv_offline,
    "conv-wellmixed-true": _main_conv_wellmixed_true,
    "conv-columns": _main_conv_columns,
    "conv-profile": _main_conv_profile,
    "flexpart-grid": _main_flexpart_grid,
}


# ---------------------------------------------------------------------------
# cloudht-tables (task CLOUDHT)
# ---------------------------------------------------------------------------

CLOUDHT_RECORDS = str(_REPO / "outputs/agents/CLOUDHT/records")
CLOUDHT_TAGS = {
    "interpolated": "_convfix_cloudht",  # option on, with mass_consistent_layers
    "interpolated_skip": "_convfix_cloudhtskip",  # the review's variant: default top search
    "mcl only": "_convfix",
    "production": "",
    "convection off": "_noconv",
    "diagnosis swap": "_convfix_diag240",
}
CLOUDHT_SEEDS = "17:1042,19:42,29:3042,25:2042"
CLOUDHT_OBS = ("0–40 m", "40–1,000 m", "1–5 km", "concentration")


def cmd_cloudht_tables(args) -> int:
    """Task CLOUDHT's tables. Per receptor-day, at the day's seed (``--seeds``; an arm
    missing there is read at seed 42, unpaired, and says so): R (40 against 240 levels,
    member-paired) with ``cloud_level_assignment: interpolated`` (and
    ``mass_consistent_layers``), with ``mass_consistent_layers`` only, in production,
    with convection off and with the CONVDAYS diagnosis swap; the option's own shift
    (interpolated against mcl only, paired) on 40 and on 240 levels; ΔR = R_interpolated
    − R_mcl (jackknife over the 16 members, four arms paired); the share of the
    convective remainder removed, ΔR / (R_off − R_mcl) (SE from ΔR alone); the layers
    40-1,000 m and 1-5 km; and R by particle age. With ``interpolated_skip`` records (the
    partial cells with the default's top search), the two changes separated: on each
    grid, interpolated_skip against mcl only (the partial cells) and interpolated against
    interpolated_skip (starting the top search at the base), paired; where its 240-level
    arm is missing, its R is against `interpolated`'s 240-level arm (marked ‡)."""

    dirs = [Path(args.records), *(Path(d) for d in args.extra_records.split(",") if d)]
    dirs += [Path(d) for d in (CONVDAYS_RECORDS, CONVFIX_RECORDS, A5_RECORDS, A5A_RECORDS)]
    if args.skip_missing_dirs:
        dirs = [d for d in dirs if d.is_dir()]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:  # a table of dashes would look like a result
        raise SystemExit(f"cloudht-tables: record directories not found: {missing}")
    seeds = {int(a): int(b) for a, b in (x.split(":") for x in args.seeds.split(",") if x)}
    days = [int(d) for d in args.days.split(",")]

    def load(day: int, variant: str, g: str, only_seed: int | None = None):
        tag = CLOUDHT_TAGS[variant] + ("" if day == 17 else f"_jan{day:02d}")
        order = (seeds.get(day, 42), 42) if only_seed is None else (only_seed,)
        for seed in dict.fromkeys(order):
            f = BASE.format(g=g, tag=tag).replace("_s42", f"_s{seed}")
            for d in dirs:
                if (d / f).exists():
                    rec = json.loads((d / f).read_text())
                    return analyse.realmet_observables(rec), str(d / f), seed
        return None, None, None

    res: dict = {"method": cmd_cloudht_tables.__doc__, "seeds": seeds, "days": {}, "files": {}}

    def cell(r, scale=100.0, digits=2):
        if r is None:
            return "—"
        s = f"{scale * r['rel']:+.{digits}f} ± {scale * r['se']:.{digits}f}"
        s = f"**{s}**" if abs(r["rel"]) > 3 * r["se"] else s
        return s + ("†" if r.get("unpaired_seed") else "") + ("‡" if r.get("approx") else "")

    for day in days:
        obs, seed_of = {}, {}
        for v in CLOUDHT_TAGS:
            for g in ("40", "240"):
                o, f, seed = load(day, v, g)
                if o is not None:
                    obs[(v, g)], seed_of[(v, g)] = o, seed
                    res["files"][f"{day}/{v}/{g}"] = f
        if ("diagnosis swap", "40") in obs:
            # The swap is a 40-level arm: its R is against mcl only on 240 levels, same seed.
            o, f, seed = load(day, "mcl only", "240", seed_of[("diagnosis swap", "40")])
            if o is not None:
                obs[("diagnosis swap", "240")], seed_of[("diagnosis swap", "240")] = o, seed
                res["files"][f"{day}/diagnosis swap/240"] = f
        day_seed = seeds.get(day, 42)
        ent: dict = {}
        if not obs:
            raise SystemExit(f"cloudht-tables: no records for {day} January in {dirs}")
        for s in SITES:
            e: dict = {}
            for n in [
                *CLOUDHT_OBS,
                *(k for k in next(iter(obs.values()))[s] if k.startswith("age ")),
            ]:
                for v in CLOUDHT_TAGS:
                    if (v, "40") in obs and (v, "240") in obs:
                        a, b = obs[(v, "40")][s][n], obs[(v, "240")][s][n]
                        if seed_of[(v, "40")] == seed_of[(v, "240")]:
                            r = grading.paired_ratio(a, b)
                        else:  # arms at different seeds: not paired by member
                            r = grading.unpaired_ratio(a.mean(), a.std(ddof=1) / np.sqrt(a.size),
                                                       b.mean(), b.std(ddof=1) / np.sqrt(b.size))  # fmt: skip
                        r["seed"] = [seed_of[(v, "40")], seed_of[(v, "240")]]
                        r["unpaired_seed"] = {seed_of[(v, "40")], seed_of[(v, "240")]} != {day_seed}
                        e[f"R {v} / {n}"] = r
                for g in ("40", "240"):
                    if ("interpolated", g) in obs and ("mcl only", g) in obs:
                        e[f"shift {g} / {n}"] = grading.paired_ratio(
                            obs[("interpolated", g)][s][n], obs[("mcl only", g)][s][n]
                        )
                    for v in ("interpolated", "mcl only"):
                        # What adopting the variant changes in the footprint (same seed only).
                        if (
                            (v, g) in obs
                            and ("production", g) in obs
                            and seed_of[(v, g)] == seed_of[("production", g)]
                        ):
                            e[f"{v} vs production {g} / {n}"] = grading.paired_ratio(
                                obs[(v, g)][s][n], obs[("production", g)][s][n]
                            )
                k40 = ("interpolated_skip", "40")
                if k40 in obs:  # the two changes separated (review of PR #119)
                    for g in ("40", "240"):
                        kg = ("interpolated_skip", g)
                        if kg in obs and ("mcl only", g) in obs:
                            e[f"skip vs mcl {g} / {n}"] = grading.paired_ratio(
                                obs[kg][s][n], obs[("mcl only", g)][s][n]
                            )
                        if kg in obs and ("interpolated", g) in obs:
                            e[f"interp vs skip {g} / {n}"] = grading.paired_ratio(
                                obs[("interpolated", g)][s][n], obs[kg][s][n]
                            )
                    if ("interpolated_skip", "240") not in obs and ("interpolated", "240") in obs:
                        r = grading.paired_ratio(obs[k40][s][n], obs[("interpolated", "240")][s][n])
                        r["approx"] = True
                        e[f"R interpolated_skip / {n}"] = r
                keys = [("interpolated", "40"), ("interpolated", "240"),
                        ("mcl only", "40"), ("mcl only", "240")]  # fmt: skip
                if all(k in obs for k in keys) and len({seed_of[k] for k in keys}) == 1:
                    x = [obs[k][s][n] for k in keys]
                    rel, se = _jackknife(lambda a, b, c, d: _ratio(a, b) - _ratio(c, d), *x)
                    e[f"dR / {n}"] = {"rel": rel, "se": se}
                    rel, se = _jackknife(
                        lambda a, b, c, d: abs(_ratio(a, b)) - abs(_ratio(c, d)), *x
                    )
                    e[f"d|R| / {n}"] = {"rel": rel, "se": se}
                    off, mcl = e.get(f"R convection off / {n}"), e.get(f"R mcl only / {n}")
                    if off is not None and mcl is not None and off["rel"] != mcl["rel"]:
                        # The denominator's error is propagated too, its two R taken as
                        # independent (they are at different seeds on 17 Jan; at one seed,
                        # paired, on 19 Jan, where this overstates it). Review of PR #119.
                        den = off["rel"] - mcl["rel"]
                        se_den = float(np.hypot(off["se"], mcl["se"]))
                        sh = e[f"dR / {n}"]["rel"] / den
                        d_r = e[f"dR / {n}"]
                        se_sh = float(np.hypot(d_r["se"] / den, d_r["rel"] * se_den / den**2))
                        e[f"share removed / {n}"] = {"rel": sh, "se": se_sh,
                                                     "se_dR_only": e[f"dR / {n}"]["se"] / abs(den),
                                                     "unpaired_seed": off["unpaired_seed"]}  # fmt: skip
            ent[s] = e
        res["days"][str(day)] = ent

    md = [
        "Each ± is a member-based standard error (16 paired releases); bold where |value| > 3 SE;",
        "† an arm read at seed 42, not at the day's seed (unpaired with the other arms; where",
        "a variant's two arms are at different seeds, R is unpaired, with an unpaired SE).",
        "R = 40 levels against 240, same variant, %. Interpolated = `cloud_level_assignment:",
        "interpolated` with `mass_consistent_layers`; mcl only = `mass_consistent_layers` alone.\n",
    ]
    md.append("\n### R, 0–40 m footprint, %\n")
    md.append("| day (seed) | receptor | interpolated | interpolated_skip | mcl only | production | "
              "convection off | diagnosis swap | ΔR = interp − mcl (jackknife) | "
              "share of R_off − R_mcl removed |")  # fmt: skip
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            n = "0–40 m"
            share = e.get(f"share removed / {n}")
            cells = [cell(e.get(f"R {v} / {n}")) for v in CLOUDHT_TAGS]
            cells += [cell(e.get(f"dR / {n}")), cell(share, 100.0, 0)]
            md.append(f"| {day} Jan ({seeds.get(day, 42)}) | {s} | " + " | ".join(cells) + " |")
    md.append("\n### The two changes separated, 0–40 m, % (‡: R against interpolated's 240)\n")
    md.append("| day | receptor | R mcl only | R interpolated | R interpolated_skip | "
              "skip vs mcl, 40 | interp vs skip, 40 | skip vs mcl, 240 | interp vs skip, 240 |")  # fmt: skip
    md.append("|---|---|---|---|---|---|---|---|---|")
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            n = "0–40 m"
            ks = (f"R mcl only / {n}", f"R interpolated / {n}", f"R interpolated_skip / {n}",
                  f"skip vs mcl 40 / {n}", f"interp vs skip 40 / {n}",
                  f"skip vs mcl 240 / {n}", f"interp vs skip 240 / {n}")  # fmt: skip
            if f"skip vs mcl 40 / {n}" in e:
                md.append(f"| {day} Jan | {s} | " + " | ".join(cell(e.get(k)) for k in ks) + " |")
    md.append("\nThe share's SE includes the denominator R_off − R_mcl, its two R taken as")
    md.append("independent (17 Jan: R_off at seed 42, unpaired; 19 Jan: same seed, overstated).")
    for n in CLOUDHT_OBS:
        md.append(f"\n### The option's own shift (interpolated against mcl only), {n}, %\n")
        md.append("| day | receptor | 40 levels | 240 levels | R interpolated | R mcl only | ΔR |")
        md.append("|---|---|---|---|---|---|---|")
        for day in days:
            for s in SITES:
                e = res["days"][str(day)][s]
                ks = (f"shift 40 / {n}", f"shift 240 / {n}", f"R interpolated / {n}",
                      f"R mcl only / {n}", f"dR / {n}")  # fmt: skip
                md.append(f"| {day} Jan | {s} | " + " | ".join(cell(e.get(k)) for k in ks) + " |")
    md.append("\n### Against production (what adopting the variant changes), same seed, %\n")
    md.append(
        "| day | receptor | quantity | interp + mcl, 40 | mcl only, 40 | interp + mcl, 240 | mcl only, 240 |"
    )
    md.append("|---|---|---|---|---|---|---|")
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            for n in ("0–40 m", "1–5 km"):
                ks = [
                    f"{v} vs production {g} / {n}"
                    for g in ("40", "240")
                    for v in ("interpolated", "mcl only")
                ]
                md.append(
                    f"| {day} Jan | {s} | {n} | " + " | ".join(cell(e.get(k)) for k in ks) + " |"
                )
    ages = sorted({k.split(" / ")[1] for e in res["days"].values() for x in e.values()
                   for k in x if " / age " in k}, key=lambda a: float(a.split()[1].split("–")[0]))  # fmt: skip
    md.append("\n### R by particle age (0–40 m footprint in each age band), %\n")
    md.append("| day | receptor | variant | " + " | ".join(ages) + " |")
    md.append("|---|---|---|" + "---|" * len(ages))
    for day in days:
        for s in SITES:
            e = res["days"][str(day)][s]
            for v in ("interpolated", "mcl only"):
                md.append(f"| {day} Jan | {s} | {v} | "
                          + " | ".join(cell(e.get(f"R {v} / {a}")) for a in ages) + " |")  # fmt: skip
            md.append(f"| {day} Jan | {s} | ΔR | "
                      + " | ".join(cell(e.get(f"dR / {a}")) for a in ages) + " |")  # fmt: skip
    text = "\n".join(md) + "\n"
    if args.out_json:
        args.out_json.write_text(json.dumps(res, indent=1))
    if args.out_md:
        args.out_md.write_text(text)
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    common.assert_worktree_lpdm()
    if argv and argv[0] in LEGACY:
        return LEGACY[argv[0]](argv[1:])
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in LEGACY:
        sub.add_parser(name, help=f"(see {name} --help)")

    def add(name, func, *, grids=None, every=None, cache=True):
        p = sub.add_parser(name, help=(func.__doc__ or "").strip().split("\n")[0])
        p.add_argument("out", type=Path)
        if cache:
            p.add_argument("--cache", type=Path, default=Path(A5_CACHE))
        if grids:
            p.add_argument("--grids", default=grids)
        if every:
            p.add_argument("--every-hours", type=int, default=every)
        p.set_defaults(func=func)
        return p

    p = add("wellmixed", cmd_wellmixed, grids="40,80,160,240", every=6)
    p.add_argument("--max-columns", type=int, default=100)
    p.add_argument("--events", type=int, default=5)
    add("fixture", cmd_fixture)
    add("diagnosis", cmd_diagnosis, grids="40,240", every=6)
    add("pick-case", cmd_pick_case, cache=False)
    add("pick-days", cmd_pick_days, cache=False)
    p = add("ventilation", cmd_ventilation, cache=False)
    p.add_argument("--days", required=True, help="comma-separated January days, e.g. 17,19")
    p.add_argument("--cache-dirs", default=A5_CACHE,
                   help="comma-separated met caches searched in order; misses read the store")  # fmt: skip
    p.add_argument("--max-columns", type=int, default=30)
    p = add("cloudht-offline", cmd_cloudht_offline, cache=False)
    p.add_argument("--days", required=True, help="comma-separated January days, e.g. 17,19")
    p.add_argument("--cache-dirs", default=A5_CACHE,
                   help="comma-separated met caches searched in order; misses read the store")  # fmt: skip
    p.add_argument("--max-columns", type=int, default=40)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-md", type=Path, default=None)
    add("hanna-density", cmd_hanna_density, grids="40,240", every=6)
    p = sub.add_parser("convfix-tables", help=cmd_convfix_tables.__doc__.split("\n")[0])
    p.add_argument("--records", type=Path, default=Path(CONVFIX_RECORDS))
    p.add_argument("--a5a", type=Path, default=Path(A5A_RECORDS))
    p.add_argument("--a5", type=Path, default=Path(A5_RECORDS))
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.set_defaults(func=cmd_convfix_tables)
    p = sub.add_parser("convdays-tables", help=cmd_convdays_tables.__doc__.split("\n")[0])
    p.add_argument("--records", type=Path, default=Path(CONVDAYS_RECORDS))
    p.add_argument("--extra-records", default="", help="comma-separated record dirs searched first")
    p.add_argument(
        "--seeds", default="", help="a day's first seed, e.g. 25:2042,29:3042 (default 42)"
    )
    p.add_argument("--second-seeds", default="17:1042", help="e.g. 17:1042,15:4042,18:5042")
    p.add_argument("--days", default="17,19,15,18,25,29")
    p.add_argument("--ventilation", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.set_defaults(func=cmd_convdays_tables)
    p = sub.add_parser("cloudht-tables", help=cmd_cloudht_tables.__doc__.split("\n")[0])
    p.add_argument("--records", type=Path, default=Path(CLOUDHT_RECORDS))
    p.add_argument("--extra-records", default="", help="comma-separated record dirs searched next")
    p.add_argument("--skip-missing-dirs", action="store_true",
                   help="ignore default record directories that do not exist (a worktree)")  # fmt: skip
    p.add_argument("--seeds", default=CLOUDHT_SEEDS, help="a day's seed, e.g. 17:1042,19:42")
    p.add_argument("--days", default="17,19,29,25")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.set_defaults(func=cmd_cloudht_tables)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
