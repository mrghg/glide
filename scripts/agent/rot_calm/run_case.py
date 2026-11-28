"""Run lpdm.main with a read-only hook on HannaScheme._wind_axes that counts, per
outer step, the particle-steps whose wind axes fell back to the grid axes (calm:
|U| <= sigma_u), in total and below 300 m (z as passed to _wind_axes, the clamped
height the coefficients use). Counts accumulate on the device (no host sync per
step) and are written as JSON at exit. Uses no RNG, so the run is unchanged.

Only meaningful with turbulence.horizontal_frame: wind (grid never calls _wind_axes).

usage: run_case.py <src_dir> <calm_json|-> -- <lpdm.main args...>
"""

import atexit
import json
import runpy
import sys

src, calm_json = sys.argv[1], sys.argv[2]
assert sys.argv[3] == "--"
main_args = sys.argv[4:]

import lpdm  # noqa: E402

assert lpdm.__file__.startswith(src), lpdm.__file__
print("lpdm from", lpdm.__file__, flush=True)

if calm_json != "-":
    import torch

    from lpdm.turbulence.hanna import HannaScheme

    _orig = HannaScheme._wind_axes
    _rec = []

    def _counting(self, uv_start, uv_end, alpha, sigma_u, **kw):
        out = _orig(self, uv_start, uv_end, alpha, sigma_u, **kw)
        calm = (out[0] == 1.0) & (out[1] == 0.0)
        low = kw["z"] < 300.0
        # |U| <= 2 sigma_u, for context (same test with a doubled threshold)
        c2 = _orig(self, uv_start, uv_end, alpha, 2.0 * sigma_u, **kw)
        calm2 = (c2[0] == 1.0) & (c2[1] == 0.0)
        _rec.append(
            torch.stack(
                [
                    torch.tensor(float(calm.numel()), device=calm.device),
                    calm.sum().float(),
                    low.sum().float(),
                    (calm & low).sum().float(),
                    calm2.sum().float(),
                    (calm2 & low).sum().float(),
                ]
            )
        )
        return out

    HannaScheme._wind_axes = _counting

    @atexit.register
    def _dump():
        if not _rec:
            print("CALMCOUNT no _wind_axes calls", flush=True)
            return
        a = torch.stack(_rec).cpu().numpy()
        keys = ["n", "calm", "n_low", "calm_low", "calm2", "calm2_low"]
        tot = dict(zip(keys, a.sum(axis=0).tolist()))
        with open(calm_json, "w") as fh:
            json.dump({"per_call": a.tolist(), "keys": keys, "total": tot}, fh)
        print(
            "CALMCOUNT calls {c}; particle-steps {n:.0f}; calm {calm:.0f} ({p:.3f}%); "
            "below 300 m {n_low:.0f}, calm there {calm_low:.0f} ({pl:.3f}%); "
            "|U|<=2 sigma_u {calm2:.0f} ({p2:.3f}%)".format(
                c=len(_rec),
                p=100 * tot["calm"] / max(tot["n"], 1),
                pl=100 * tot["calm_low"] / max(tot["n_low"], 1),
                p2=100 * tot["calm2"] / max(tot["n"], 1),
                **tot,
            ),
            flush=True,
        )


sys.argv = ["lpdm.main", *main_args]
runpy.run_module("lpdm.main", run_name="__main__")
