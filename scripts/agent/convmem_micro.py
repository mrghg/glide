#!/usr/bin/env python
"""Peak memory and time of the convective transition matrices for U columns and Z levels.

Builds synthetic but physical columns (a standard-atmosphere pressure profile,
LCL at Z/8, LNB at 3Z/4, cloud-base mass flux 0.01-0.1 kg m⁻² s⁻¹) and calls
``EmanuelReducedConvection.transition_matrices`` with the default
``exponential`` application, the runtime's path. One JSON line per case.

* ``cuda``: ``peak_bytes`` is the CUDA allocator's peak above the allocation
  before the build (peak counter reset just before it), also in units of one
  float64 [U, Z, Z] tensor, so the count of live temporaries can be read off.
* ``cpu``: each case runs in a fresh process, which builds the synthetic
  columns, warms up on 64 columns, then builds all U while a thread samples the
  process's current RSS (``/proc/self/statm``) every 0.5 ms. ``rss_before_bytes``
  is the RSS just before the build, ``peak_rss_bytes`` the largest sample during
  it (absolute: Python, torch, the inputs and the build) and
  ``build_peak_bytes`` their difference. Sampling can miss a short spike and the
  C allocator can reuse pages freed before the build, so ``build_peak_bytes`` is
  a lower bound. (The lifetime high-water mark ``ru_maxrss`` is not used: the
  ``import torch`` transient alone exceeds small builds, so its growth reads 0.)

``--compare`` also checks the default (chunked) result equals the unchunked one
exactly; the maximum difference is computed (in column chunks) only on a
mismatch, and the exit status is 1 if any case differs. ``--plant-mismatch``
perturbs the reference, to test that check.

    python scripts/agent/convmem_micro.py --device cuda --cols 20000 --levels 40 80
    python scripts/agent/convmem_micro.py --device cpu --cols 5000 --levels 40
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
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
        layer_pressure_pa=None,  # option mass_consistent_layers off (task CONVFIX)
        xi_base=None,  # option cloud_level_assignment off (task CLOUDHT)
        xi_top=None,
    )
    names = ColumnConvection._fields
    return ColumnConvection(**{k: fields.get(k, zeros) for k in names})


_PAGE = os.sysconf("SC_PAGE_SIZE")


def _rss_bytes() -> int:
    """The process's current resident set size (Linux)."""

    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * _PAGE


class _RssSampler:
    """Largest current RSS seen by a background thread while active."""

    def __init__(self, interval_s: float = 5e-4) -> None:
        self.interval_s = interval_s
        self.peak = _rss_bytes()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, _rss_bytes())
            time.sleep(self.interval_s)

    def __enter__(self) -> _RssSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())


def measure(scheme, cols, device: str, n_col: int, n_lev: int) -> dict:
    idx = torch.arange(n_col, device=device)
    unit = n_col * n_lev * n_lev * 8
    rec: dict = {"device": device, "U": n_col, "Z": n_lev, "unit_bytes": unit}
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
        rec.update(peak_bytes=int(peak), peak_in_units=peak / unit)
    else:
        before = _rss_bytes()
        with _RssSampler() as sampler:
            t0 = time.perf_counter()
            out = scheme.transition_matrices(cols, idx)
            dt = time.perf_counter() - t0
        rec.update(
            rss_before_bytes=before,
            peak_rss_bytes=sampler.peak,
            build_peak_bytes=sampler.peak - before,
            build_peak_in_units=(sampler.peak - before) / unit,
        )
    del out
    rec["seconds"] = dt
    return rec


def reference_matrices(cols: ColumnConvection, idx: torch.Tensor) -> torch.Tensor:
    """The unchunked build (one chunk holding every column)."""

    one = EmanuelReducedConvection()
    one.chunk_columns = int(idx.numel())
    return one.transition_matrices(cols, idx)


def compare(out: torch.Tensor, ref: torch.Tensor, chunk: int = 1024) -> dict:
    """Exact comparison; the max |difference| only on a mismatch, in column chunks."""

    same = bool(torch.equal(out, ref))
    rec: dict = {"bit_identical": same, "max_abs_diff": 0.0}
    if not same:
        worst = 0.0
        for lo in range(0, out.shape[0], chunk):
            d = (out[lo : lo + chunk].double() - ref[lo : lo + chunk].double()).abs().max()
            worst = max(worst, float(d))
        rec["max_abs_diff"] = worst
    return rec


def run_case(args: argparse.Namespace, n_col: int, n_lev: int) -> bool:
    """One case in this process; prints its JSON lines. False on a mismatch."""

    dtype = getattr(torch, args.dtype)
    scheme = EmanuelReducedConvection()
    cols = synthetic_columns(n_col, n_lev, args.device, dtype)
    # Warm-up on a small batch (kernels, allocator) outside the measurement.
    scheme.transition_matrices(cols, torch.arange(min(n_col, 64), device=args.device))
    print(json.dumps(measure(scheme, cols, args.device, n_col, n_lev)), flush=True)
    if not args.compare:
        return True
    idx = torch.arange(n_col, device=args.device)
    ref = reference_matrices(cols, idx)
    if args.plant_mismatch:
        ref.view(-1)[ref.numel() // 2] += 1.0
    out = scheme.transition_matrices(cols, idx)
    rec: dict = {"compare": True, "U": n_col, "Z": n_lev}
    rec["chunk_columns"] = em.transition_chunk_columns(n_lev)
    rec.update(compare(out, ref))
    print(json.dumps(rec), flush=True)
    return rec["bit_identical"]


def main(argv: list[str] | None = None) -> int:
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
    ap.add_argument("--plant-mismatch", action="store_true", help="perturb the reference (test)")
    ap.add_argument(
        "--in-process", action="store_true", help="cpu: do not spawn a process per case"
    )
    args = ap.parse_args(argv)
    ok = True
    for n_lev in args.levels:
        for n_col in args.cols:
            if args.device == "cpu" and not args.in_process:
                # A fresh process per case: no pages freed by an earlier case to reuse.
                cmd = [sys.executable, __file__, "--in-process", "--device", "cpu"]
                cmd += ["--cols", str(n_col), "--levels", str(n_lev), "--dtype", args.dtype]
                cmd += ["--compare"] * args.compare + ["--plant-mismatch"] * args.plant_mismatch
                ok &= subprocess.run(cmd, check=False).returncode == 0
            else:
                ok &= run_case(args, n_col, n_lev)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
