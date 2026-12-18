"""Specs added after the first tables (JSONL to stdout), by set:

    python scripts/validation/substep/specs_extra.py item2d|item2e|item2f|item2f_forward|
                                                     more_forward|more_steady

item2d: the half kick (``move_kick`` 0.5) and no kick (0.0) in the closed 00 UTC column, and
        the half kick on the moving-h night (seed 3, paired with item 2's production).
item2e: neutral and convective closed columns, production and half kick (seed 7).
item2f: the steady case with the half kick, backward (first launch; its forward lines ran
        without the half kick and were set aside); item2f_forward: the forward lines as rerun,
        with ``n_fine = n_substeps``.
more_forward / more_steady: extra independent chunks of item 1's forward references.
rz010: the receptor-height sweep extended to a surface inlet (0-20 m row), as item 2's rz*.
"""

import json
import sys

ITEM1_STEADY_F = {32: 332, 128: 428}  # item 1's forward seeds (300 + count)


def item2d():
    h = 376.6
    for mk, tag in ((0.5, "halfkick"), (0.0, "nokick")):
        for chunk in range(2):
            for n in (16, 32, 128):
                yield dict(name=f"wm06_{tag}_n{n:03d}_c{chunk}", column="steady:6",
                           direction="backward", z_lo=0.0, z_hi=h, hours=6.0, n_particles=25_000,
                           n_substeps=n, seed=5, chunk=chunk, n_fine=128, switch="lid_interface",
                           target_lo=0.0, target_hi=40.0, snap_hours=[], move_kick=mk)  # fmt: skip
    for chunk in range(4):
        for n in (32, 128):
            yield dict(name=f"sw_halfkick_n{n:03d}_c{chunk}", column="night:12",
                       direction="backward", z_lo=175.0, z_hi=195.0, hours=12.0,
                       n_particles=25_000, n_substeps=n, seed=3, chunk=chunk, n_fine=128,
                       target_lo=0.0, target_hi=40.0, move_kick=0.5)  # fmt: skip


def item2e():
    cases = {"wmconv": ("fixed:1000,0.3,100", 1000.0), "wmneut": ("fixed:800,0.4,0.0", 800.0)}
    for tag, (col, h) in cases.items():
        for mk, sw in ((1.0, "production"), (0.5, "halfkick")):
            for chunk in range(2):
                for n in (16, 32, 128):
                    yield dict(name=f"{tag}_{sw}_n{n:03d}_c{chunk}", column=col,
                               direction="backward", z_lo=0.0, z_hi=h, hours=6.0,
                               n_particles=25_000, n_substeps=n, seed=7, chunk=chunk,
                               n_fine=128, switch="lid_interface", target_lo=0.0,
                               target_hi=40.0, snap_hours=[], move_kick=mk)  # fmt: skip


def _steady(direction, n, chunk, **kw):
    if direction == "backward":
        d = dict(name=f"steady_b_n{n:03d}_c{chunk}", column="steady:12", direction="backward",
                 hours=12.0, n_particles=25_000, n_substeps=n, seed=2, chunk=chunk, n_fine=128,
                 z_lo=175.0, z_hi=195.0, target_lo=0.0, target_hi=40.0)  # fmt: skip
    else:
        d = dict(name=f"steady_f_n{n:03d}_c{chunk}", column="steady:12", direction="forward",
                 z_lo=0.0, z_hi=40.0, hours=12.0, t_end_hour=12.0, target_lo=175.0,
                 target_hi=195.0, n_particles=25_000, n_substeps=n, seed=ITEM1_STEADY_F[n],
                 chunk=chunk, snap_hours=[])  # fmt: skip
    d.update(kw)
    return d


def item2f(forward_fixed=False):
    if not forward_fixed:
        for n in (32, 128):
            for c in (0, 1):
                d = _steady("backward", n, c, move_kick=0.5)
                yield dict(d, name=d["name"].replace("steady_", "steadyhk_"))
    for n in (32, 128):
        for c in range(4):
            d = _steady("forward", n, c, move_kick=0.5)
            if forward_fixed:
                d["n_fine"] = n
            yield dict(d, name=d["name"].replace("steady_", "steadyhk_"))


def more_forward():
    for t_s in (3, 6):
        for chunk in range(2, 6):
            yield dict(name=f"night_f_ts{t_s:02d}_n256_c{chunk}", column="night:12",
                       direction="forward", z_lo=0.0, z_hi=40.0, hours=float(12 - t_s),
                       t_end_hour=12.0, target_lo=175.0, target_hi=195.0, n_particles=25_000,
                       n_substeps=256, seed=100 + 256 + t_s, chunk=chunk, snap_hours=[])  # fmt: skip


def more_steady():
    for n in (32, 128):
        for c in (2, 3):
            yield _steady("forward", n, c)


def rz010():
    for chunk in range(4):
        for n in (32, 128):
            yield dict(name=f"rz010_n{n:03d}_c{chunk}", column="night:12", direction="backward",
                       hours=12.0, n_particles=25_000, seed=3, z_lo=0.0, z_hi=20.0,
                       target_lo=0.0, target_hi=40.0, n_substeps=n, chunk=chunk, n_fine=128)  # fmt: skip


SETS = {"rz010": rz010, "item2d": item2d, "item2e": item2e, "item2f": item2f,
        "item2f_forward": lambda: item2f(forward_fixed=True), "more_forward": more_forward,
        "more_steady": more_steady}  # fmt: skip

if __name__ == "__main__":
    for d in SETS[sys.argv[1]]():
        print(json.dumps(d))
