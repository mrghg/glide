#!/usr/bin/env python
"""Peak memory and time of the convective transition matrices for U columns and Z levels.

Builds synthetic but physical columns (a standard-atmosphere pressure profile,
LCL at Z/8, LNB at 3Z/4, cloud-base mass flux 0.05 kg m⁻² s⁻¹) and calls
``EmanuelReducedConvection.transition_matrices`` with the default
``exponential`` application, the runtime's path. Reports the peak memory above
the baseline in units of one float64 [U, Z, Z] tensor, so the count of live
temporaries can be read off directly.

    python scripts/agent/convmem_micro.py --device cuda --cols 20000 --levels 40 80
    python scripts/agent/convmem_micro.py --device cpu --cols 5000 --levels 40   # host (RSS)
"""

from __future__ import annotations

import argparse
import json
import resource
import time

import torch

from lpdm.convection import emanuel as em
from lpdm.convection.emanuel import ColumnConvection, EmanuelReducedConvection


def synthetic_columns(n_col: int, n_lev: int, device: str, dtype: torch.dtype) -> ColumnConvection:
    z = torch.linspace(0.0, 15000.0, n_lev, dtype=torch.float64)
    p = (101325.0 * torch.exp(-z / 8000.0)).to(dtype)
    pressure = p.unsqueeze(0).expand(n_col, n_lev).contiguous().to(device)
    height = z.to(dtype).unsqueeze(0).expand(n_col, n_lev).contiguous().to(device)
    lcl = torch.full((n_col,), max(1, n_lev // 8), dtype=torch.long, device=device)
    lnb = torch.full((n_col,), (3 * n_lev) // 4, dtype=torch.long, device=device)
    # Vary M_b across columns so no two matrices are identical.
    m_b = torch.linspace(0.01, 0.1, n_col, dtype=torch.float64, device=device)
    zeros = torch.zeros(n_col, dtype=dtype, device=device)
    fields = dict(
        pressure_pa=pressure,
        height_m=height,
        i_lcl=lcl,
        i_lnb=lnb,
        m_b=m_b,
        cape=zeros + 500.0,
        fires=torch.ones(n_col, dtype=torch.bool, device=device),
        interval_s=3600.0,
        ascending=True,
        dtmin_k=None,
    )
    names = ColumnConvection._fields
    return ColumnConvection(**{k: fields.get(k, zeros) for k in names})


def measure(scheme, cols, device: str, n_col: int, n_lev: int) -> dict:
    idx = torch.arange(n_col, device=device)
    unit = n_col * n_lev * n_lev * 8
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = scheme.transition_matrices(cols, idx)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() - base
    else:
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        t0 = time.perf_counter()
        out = scheme.transition_matrices(cols, idx)
        dt = time.perf_counter() - t0
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 - rss0
    del out
    return {
        "device": device,
        "U": n_col,
        "Z": n_lev,
        "peak_bytes": int(peak),
        "unit_bytes": unit,
        "peak_in_units": peak / unit,
        "seconds": dt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cols", type=int, nargs="+", default=[5000])
    ap.add_argument("--levels", type=int, nargs="+", default=[40])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument(
        "--compare",
        action="store_true",
        help="also check the chunked result equals the unchunked one (chunked code only)",
    )
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    scheme = EmanuelReducedConvection()
    for n_lev in args.levels:
        for n_col in args.cols:
            cols = synthetic_columns(n_col, n_lev, args.device, dtype)
            # Warm-up on a small batch (kernels, allocator) outside the measurement.
            scheme.transition_matrices(cols, torch.arange(min(n_col, 64), device=args.device))
            print(json.dumps(measure(scheme, cols, args.device, n_col, n_lev)), flush=True)
            if args.compare:
                idx = torch.arange(n_col, device=args.device)
                one = EmanuelReducedConvection()
                one.chunk_columns = n_col
                ref = one.transition_matrices(cols, idx)
                out = scheme.transition_matrices(cols, idx)
                rec = {
                    "compare": True,
                    "U": n_col,
                    "Z": n_lev,
                    "chunk_columns": em.transition_chunk_columns(n_lev),
                    "bit_identical": bool(torch.equal(out, ref)),
                    "max_abs_diff": float((out.double() - ref.double()).abs().max()),
                }
                print(json.dumps(rec), flush=True)
                del ref, out
            del cols


if __name__ == "__main__":
    main()
