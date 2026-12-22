"""The numbers behind the sign-construction test, per case, at the test's own
counts (``SIGN_N`` particles, ``SIGN_STEPS`` steps): the fraction of paths whose
heights agree to 1 cm, the largest height difference among them, the mirror
error of the advection, the error against the arrangement's own Δt Σ U, the
smallest miss of the other arrangements, and the fraction of paths a backward
drift error of 0.1% and 1% separates by more than 1 cm."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))
import test_reciprocity_gate_v2 as g2  # noqa: E402

out = {}
for regime in g2.REGIMES:
    for split in g2.SPLITS:
        for static in (False, True):
            kw = dict(static=static, n=g2.SIGN_N, n_steps=g2.SIGN_STEPS)
            cfg = g2.Config("half", split)
            zb, xb, _ = g2._sheared_run(regime, cfg, forward=False, **kw)
            zf, xf, _ = g2._sheared_run(regime, cfg, forward=True, **kw)
            if not all(bool(x.isfinite().all()) for x in (zb, xb, zf, xf)):
                raise SystemExit(f"{regime} {split}: a particle left the finite numbers")
            d = (zb - zf).abs().amax(0)
            same = d < 0.01
            _, xb0, _ = g2._sheared_run(regime, cfg, forward=False, wind=False, **kw)
            _, xf0, _ = g2._sheared_run(regime, cfg, forward=True, wind=False, **kw)
            ab = -(xb - xb0)[same] * g2.M_PER_DEG_LON
            af = (xf - xf0)[same] * g2.M_PER_DEG_LON
            err = {
                o: float((af - g2._advection_sum_m(zb, o, regime)[same]).abs().max())
                for o in g2.SPLITS
            }
            sep = {}
            for eps in ("0.001", "0.01"):
                zm, _, _ = g2._sheared_run(
                    regime, g2.Config("half", split, "drift" + eps), forward=False, **kw
                )
                sep[eps] = float(((zm - zf).abs().amax(0) > 0.01).float().mean())
            key = f"{regime}-{split}-{'static' if static else 'dynamic'}"
            out[key] = dict(
                frac_same=float(same.float().mean()),
                max_dz_same_m=float(d[same].max()),
                mirror_err_m=float((ab - af).abs().max()),
                own_err_m=err[split],
                other_min_m=min(v for o, v in err.items() if o != split),
                other_max_m=max(v for o, v in err.items() if o != split),
                separated=sep,
            )
            print(key, out[key], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
