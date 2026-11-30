"""HTURB: the private switch ``_no_horizontal_gradient_correction`` reproduces the
code before decision 0035 bit for bit. Runs a few steps of the stable and neutral
test columns (particles on both sides of h; both step paths; grid and wind frames;
a non-trivial wind) and saves the state; run once with each source tree on
PYTHONPATH, then compare:

    PYTHONPATH=<main src>:. python legacy_identity.py save <out.pt>
    PYTHONPATH=<branch src>:. python legacy_identity.py save <out.pt> legacy
    python legacy_identity.py compare <a.pt> <b.pt>
"""

from __future__ import annotations

import sys

import torch


def run(legacy: bool) -> dict:
    import lpdm
    from lpdm.turbulence import HannaScheme
    from tests.test_horizontal_gradient import NEUTRAL, STABLE, _equilibrium_start, _met, _run

    print("lpdm from", lpdm.__file__)
    out = {}
    for name, regime in (("stable", STABLE), ("neutral", NEUTRAL)):
        for frame in ("grid", "wind"):
            for static in (False, True):
                scheme = HannaScheme(horizontal_frame=frame, static_substeps=static)
                if legacy:
                    scheme._no_horizontal_gradient_correction = True
                p, st = _equilibrium_start(scheme, regime, 2048, frame=frame)
                p[:, 2] = torch.linspace(5.0, 1.5 * regime[0], 2048)
                p, st = _run(scheme, _met(regime), p, st, steps=5, seed=21)
                key = f"{name}-{frame}-{'static' if static else 'dynamic'}"
                out[key] = {"p": p.clone(), **{k: v.clone() for k, v in st.items()}}
    return out


def main() -> None:
    if sys.argv[1] == "save":
        torch.save(run(len(sys.argv) > 3 and sys.argv[3] == "legacy"), sys.argv[2])
        return
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    ok = True
    for key in a:
        for k in a[key]:
            same = torch.equal(a[key][k], b[key][k])
            ok &= same
            if not same:
                d = (a[key][k] - b[key][k]).abs().max().item()
                print(f"DIFF {key} {k}: max abs {d:.3e}")
    print("bit-identical" if ok else "NOT bit-identical", f"({len(a)} cases)")


if __name__ == "__main__":
    main()
