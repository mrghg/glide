"""Specs of item 2 (JSONL to stdout): one switch at a time on the moving-h TAC column,
each at 32 and 128 sub-steps with noise coupled to 128 (seed 3, 4 chunks of 25,000), so
that a switch and production at the same count are paired, and so are 32 and 128 within a
switch. Receptor-height sweep and the steady 00 UTC column (receptor inside the boundary
layer) at the same counts; the outer step at fixed sub-step lengths (30 s and 120 s, coupled
within each outer step)."""

import json

R = dict(z_lo=175.0, z_hi=195.0)
S = dict(target_lo=0.0, target_hi=40.0)
base = dict(column="night:12", direction="backward", hours=12.0, n_particles=25_000, seed=3)
out = []


def add(tag, counts=(32, 128), n_fine=128, **kw):
    for chunk in range(4):
        for n in counts:
            d = {**base, **R, **S, "n_substeps": n, "chunk": chunk, "n_fine": n_fine, **kw}
            out.append({"name": f"{tag}_n{n:03d}_c{chunk}", **d})


add("sw_production")
for sw in ("free_interface", "lid_interface", "fd_drift_gradient", "no_density_drift", "no_clip"):
    add(f"sw_{sw}", switch=sw)
add("sw_basal_zero_gradient", scheme_kwargs={"basal_zero_gradient": True})
add("sw_zubl10", scheme_kwargs={"z_ubl_m": 10.0})
for lo in (40.0, 90.0, 140.0, 240.0, 390.0):
    add(f"rz{int(lo + 10):03d}", z_lo=lo, z_hi=lo + 20.0)
add("steady00", column="steady:6")
add("dt030", counts=(16, 64), n_fine=64, dt=30.0)
add("dt120", counts=(64, 256), n_fine=256, dt=120.0)
for d in out:
    print(json.dumps(d))
