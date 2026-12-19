"""Specs of item 2b (JSONL to stdout): closed-column well-mixed checks at the TAC night's
boundary layers (h a lid, ``lid_interface``), particles started uniform in [0, h] with the
Eulerian velocities, 6 h, at 16/32/128 coupled to 128 (2 chunks of 25,000): in a well-mixed
state the residence dt/ρ per metre is the same in every layer, so the 0-40 m residence per
metre against the column mean is the stationary (well-mixed) error. Columns: 00 UTC (h 377 m,
u* 0.515, H -51 W m-2, stable) and 03 UTC (h 277 m, u* 0.391, stable); and the 00 UTC column
with each switch that is not about h (decision 0030, density drift, basal gradient)."""

import json

from column import TAC_NIGHT

out = []
for hour in (6, 9):
    h = TAC_NIGHT["blh"][hour]
    for sw, kw in (("production", {}), ("fd_drift_gradient", {}), ("no_density_drift", {}),
                   ("basal", {"scheme_kwargs": {"basal_zero_gradient": True}})):  # fmt: skip
        if hour == 9 and sw != "production":
            continue
        for chunk in range(2):
            for n in (16, 32, 128):
                d = dict(column=f"steady:{hour}", direction="backward", z_lo=0.0, z_hi=h,
                         hours=6.0, n_particles=25_000, n_substeps=n, seed=5, chunk=chunk,
                         n_fine=128, switch="lid_interface", target_lo=0.0, target_hi=40.0,
                         snap_hours=(), **kw)  # fmt: skip
                if sw not in ("production", "basal"):
                    d["switch"] = "lid_interface+" + sw
                print(json.dumps({"name": f"wm{hour:02d}_{sw}_n{n:03d}_c{chunk}", **d}))
