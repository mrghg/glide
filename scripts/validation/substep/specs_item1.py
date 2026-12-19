"""Specs of item 1 (JSONL to stdout): the steady and the moving-h TAC columns, backward
from the inlet row (175-195 m) at 06 UTC, 12 h back, at 16-256 sub-steps with coupled noise;
forward from the 0-40 m layer at 18, 21, 00 and 03 UTC to the inlet row at 06 UTC, at 128 and
256 sub-steps (independent seeds)."""

import json

R = dict(z_lo=175.0, z_hi=195.0)
S = dict(target_lo=0.0, target_hi=40.0)
out = []
for chunk in range(4):
    for n in (16, 32, 64, 128, 256):
        out.append(
            dict(
                name=f"night_b_n{n:03d}_c{chunk}",
                column="night:12",
                direction="backward",
                hours=12.0,
                n_particles=25_000,
                n_substeps=n,
                seed=1,
                chunk=chunk,
                n_fine=256,
                **R,
                **S,
            )
        )
for chunk in range(2):
    for n in (16, 32, 128):
        out.append(
            dict(
                name=f"steady_b_n{n:03d}_c{chunk}",
                column="steady:12",
                direction="backward",
                hours=12.0,
                n_particles=25_000,
                n_substeps=n,
                seed=2,
                chunk=chunk,
                n_fine=128,
                **R,
                **S,
            )
        )
for t_s in (0, 3, 6, 9):
    for n in (128, 256):
        for chunk in range(2):
            out.append(
                dict(
                    name=f"night_f_ts{t_s:02d}_n{n:03d}_c{chunk}",
                    column="night:12",
                    direction="forward",
                    z_lo=0.0,
                    z_hi=40.0,
                    hours=float(12 - t_s),
                    t_end_hour=12.0,
                    target_lo=175.0,
                    target_hi=195.0,
                    n_particles=25_000,
                    n_substeps=n,
                    seed=100 + n + t_s,
                    chunk=chunk,
                    snap_hours=(),
                )
            )
# The steady column's forward reference: residence in the inlet row over 12 h from 0-40 m.
for n in (32, 128):
    for chunk in range(2):
        out.append(
            dict(
                name=f"steady_f_n{n:03d}_c{chunk}",
                column="steady:12",
                direction="forward",
                z_lo=0.0,
                z_hi=40.0,
                hours=12.0,
                t_end_hour=12.0,
                target_lo=175.0,
                target_hi=195.0,
                n_particles=25_000,
                n_substeps=n,
                seed=300 + n,
                chunk=chunk,
                snap_hours=(),
            )
        )
for d in out:
    print(json.dumps(d))
