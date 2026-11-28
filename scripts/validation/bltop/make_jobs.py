"""Write the BLTOP job list (priority order) to jobs.txt next to this file."""

from pathlib import Path

O = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/BLTOP"
SEEDS, NS = (1, 2, 3), (64, 32, 16)
jobs = []
for c in ("stable_shallow", "stable_thin_floor", "convective"):
    for s in SEEDS:
        for n in NS:
            jobs.append(f"exchange.py {c} {n} {s} --particles 100000 --hours 2 --out {O}/runs")
for s in SEEDS:
    for n in NS:
        for c, row in (("stable_thin_floor", 40), ("convective", 40), ("stable_shallow", 20)):
            jobs.append(
                f"transfer.py {c} {n} {s} --per-row 20000 --row-m {row} --out {O}/transfer"
            )
for s in SEEDS:
    for n in NS:
        for c in ("neutral", "stable_200"):
            jobs.append(f"exchange.py {c} {n} {s} --particles 60000 --hours 2 --out {O}/runs")
(Path(__file__).parent / "jobs.txt").write_text("\n".join(jobs) + "\n")
print(len(jobs))
