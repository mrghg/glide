"""How large is the meander velocity scale σ_m in real meteorology? (task MEANDER)

Reads hourly windows of a GLIDE met store with GLIDE's own reader and computes
σ_m exactly as the step does (`HannaScheme._meander_sigma_fields`: coefficient ×
the standard deviation of the grid wind over the 3 × 3 stencil, from the
window's midpoint fields), then interpolates it to fixed heights above ground.
Reports, per height, the distribution of σ_m = sqrt((σ_m,u² + σ_m,v²)/2) over the
grid points of a box and the sampled windows, and its time series at named sites.

    PYTHONPATH=src python scripts/validation/meander_start/sigma_m_stats.py \
        --store data/era5-arco/EUROPE_20240101-20240131_ERA5-ARCO.zarr \
        --start 2024-01-01T00:00:00Z --end 2024-01-31T23:00:00Z --every-hours 6 \
        --out <dir>

Writes ``<dir>/sigma_m_stats.json`` and prints a Markdown table. Used to choose the
representative and the high σ_m of the synthetic forward/backward study
(``run_synthetic.py``).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

import lpdm
from lpdm.config import MetDomainConfig
from lpdm.local_frame import DEGREES
from lpdm.met_reader import ArcoEra5ZarrReader, BoundingBoxRequest, SpatialBounds, TimeBounds
from lpdm.turbulence import HannaScheme

SITES = {"MHD": (-9.9046, 53.3267), "TAC": (1.1387, 52.5176)}
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999)


def _height_slice(fields: torch.Tensor, levels: torch.Tensor, h: float) -> torch.Tensor:
    """Linear interpolation of a [C, Z, Y, X] stack to height h -> [C, Y, X]."""

    k = int(torch.searchsorted(levels, torch.tensor(h, dtype=levels.dtype)))
    k = min(max(k, 1), levels.numel() - 1)
    f = float((h - levels[k - 1]) / (levels[k] - levels[k - 1]))
    return (1 - f) * fields[:, k - 1] + f * fields[:, k]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", required=True)
    ap.add_argument("--start", required=True, help="start of the first window (ISO)")
    ap.add_argument("--end", required=True, help="no window ends after this (ISO)")
    ap.add_argument("--every-hours", type=int, default=6)
    ap.add_argument("--lon", type=float, nargs=2, default=(-25.0, 20.0))
    ap.add_argument("--lat", type=float, nargs=2, default=(40.0, 65.0))
    ap.add_argument("--heights", type=float, nargs="+", default=[10.0, 185.0, 700.0, 3000.0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    md = MetDomainConfig(lon_bounds=tuple(args.lon), lat_bounds=tuple(args.lat), alt_max_m=15000.0)
    reader = ArcoEra5ZarrReader(
        zarr_store=args.store,
        channel_names=("u", "v", "w", "blh", "sp"),
        device="cpu",
        agl_levels_m=md.resolve_agl_levels(),
    )
    scheme = HannaScheme(meander_enabled=True)
    scheme.bind_met_interval(reader.met_interval_seconds)
    interval = timedelta(seconds=reader.met_interval_seconds)
    spatial = SpatialBounds(
        lon_min=args.lon[0], lon_max=args.lon[1], lat_min=args.lat[0], lat_max=args.lat[1],
        z_min=0.0, z_max=md.alt_max_m,
    )  # fmt: skip
    t_end = datetime.fromisoformat(args.start.replace("Z", "+00:00")) + interval
    last = datetime.fromisoformat(args.end.replace("Z", "+00:00"))
    device, dtype = torch.device("cpu"), torch.float32
    samples: dict[float, list[np.ndarray]] = {h: [] for h in args.heights}
    comp: dict[float, list[np.ndarray]] = {h: [] for h in args.heights}
    site_series: dict[str, dict[float, list[float]]] = {
        s: {h: [] for h in args.heights} for s in SITES
    }
    times = []
    t0 = time.time()
    while t_end <= last:
        met = reader.fetch_hourly_window(
            BoundingBoxRequest(spatial=spatial, time=TimeBounds(start=t_end - interval, end=t_end))
        )
        fields, _ = scheme._meander_sigma_fields(met, device, dtype, frame=DEGREES)
        levels = torch.as_tensor(np.asarray(met.metadata.level), dtype=dtype)
        lon = np.asarray(met.metadata.lon, dtype=np.float64)
        lat = np.asarray(met.metadata.lat, dtype=np.float64)
        for h in args.heights:
            s = _height_slice(fields, levels, h)  # [2, Y, X]
            rms = s.pow(2).mean(0).sqrt().numpy()
            # Interior points only: the stencil at the box edge has fewer neighbours.
            samples[h].append(rms[1:-1, 1:-1].ravel().astype(np.float32))
            comp[h].append(s[:, 1:-1, 1:-1].reshape(2, -1).numpy().astype(np.float32))
            for name, (slon, slat) in SITES.items():
                j = int(np.abs(lat - slat).argmin())
                i = int(np.abs(lon - slon).argmin())
                site_series[name][h].append(float(rms[j, i]))
        times.append((t_end - interval).isoformat())
        t_end += timedelta(hours=args.every_hours)
    result: dict = {
        "lpdm": lpdm.__file__,
        "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()},
        "meander_coefficient": scheme.meander_coefficient,
        "stencil_radius": scheme.meander_stencil_radius,
        "timescale_s": scheme.meander_timescale_seconds,
        "n_windows": len(times),
        "window_starts": times,
        "seconds": time.time() - t0,
        "heights": {},
        "sites": {},
    }
    lines = [
        f"σ_m = sqrt((σ_m,u² + σ_m,v²)/2), m/s; {len(times)} windows, box lon {args.lon}, "
        f"lat {args.lat}, interior grid points; τ_m = {scheme.meander_timescale_seconds:.0f} s",
        "",
        "| height (m) | mean | " + " | ".join(f"p{100 * q:g}" for q in QUANTILES) + " | max |",
        "|---|---|" + "---|" * (len(QUANTILES) + 1),
    ]
    for h in args.heights:
        x = np.concatenate(samples[h])
        c = np.concatenate(comp[h], axis=1)
        qs = np.quantile(x, QUANTILES)
        result["heights"][f"{h:g}"] = {
            "n": int(x.size),
            "mean": float(x.mean()),
            "rms": float(np.sqrt((x.astype(np.float64) ** 2).mean())),
            "quantiles": {f"{q:g}": float(v) for q, v in zip(QUANTILES, qs, strict=True)},
            "max": float(x.max()),
            "mean_sigma_u": float(c[0].mean()),
            "mean_sigma_v": float(c[1].mean()),
        }
        lines.append(
            f"| {h:g} | {x.mean():.3f} | " + " | ".join(f"{v:.3f}" for v in qs)
            + f" | {x.max():.3f} |"
        )  # fmt: skip
    lines += ["", "| site | height (m) | mean | median | p90 | max |", "|---|---|---|---|---|---|"]
    for name in SITES:
        result["sites"][name] = {}
        for h in args.heights:
            x = np.asarray(site_series[name][h])
            result["sites"][name][f"{h:g}"] = {
                "mean": float(x.mean()), "median": float(np.median(x)),
                "p90": float(np.quantile(x, 0.9)), "max": float(x.max()),
                "series": x.tolist(),
            }  # fmt: skip
            lines.append(
                f"| {name} | {h:g} | {x.mean():.3f} | {np.median(x):.3f} | "
                f"{np.quantile(x, 0.9):.3f} | {x.max():.3f} |"
            )
    (out / "sigma_m_stats.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "sigma_m_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
