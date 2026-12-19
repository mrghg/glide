"""Specs of item 2c (JSONL to stdout): the closed 00 UTC column of item 2b (lid at h, start
uniform in [0, h], 6 h, seed 5, 2 chunks) with the boundary-layer T_Lw held at 30 s, with
the T_L floors off, without the 4σ clip, and with a 10 m basal layer; 16/32/128 coupled to 128."""

import json

from column import TAC_NIGHT

h = TAC_NIGHT["blh"][6]
for tag, kw in (("constant_tlw", {"switch": "lid_interface+constant_tlw"}),
                ("no_tl_floor", {"switch": "lid_interface+no_tl_floor"}),
                ("no_clip", {"switch": "lid_interface+no_clip"}),
                ("zubl10", {"switch": "lid_interface", "scheme_kwargs": {"z_ubl_m": 10.0}})):  # fmt: skip
    for chunk in range(2):
        for n in (16, 32, 128):
            d = dict(column="steady:6", direction="backward", z_lo=0.0, z_hi=h, hours=6.0,
                     n_particles=25_000, n_substeps=n, seed=5, chunk=chunk, n_fine=128,
                     target_lo=0.0, target_hi=40.0, snap_hours=(), **kw)  # fmt: skip
            print(json.dumps({"name": f"wm06_{tag}_n{n:03d}_c{chunk}", **d}))
