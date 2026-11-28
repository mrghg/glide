"""Second BLTOP queue: extra seeds where the near-h events are rare (stable
columns: transmissions are limited by the σ_w floor, a few hundred per run)."""

from pathlib import Path

O = "/home/u6za/chxmr.u6za/code/glide/outputs/agents/BLTOP"
jobs = []
for s in (4, 5, 6, 7, 8, 9):
    for n in (64, 32, 16):
        jobs.append(f"exchange.py stable_thin_floor {n} {s} --particles 100000 --hours 2 --out {O}/runs")
for s in (4, 5, 6):
    for n in (64, 32, 16):
        jobs.append(f"exchange.py stable_shallow {n} {s} --particles 100000 --hours 2 --out {O}/runs")
        jobs.append(f"exchange.py convective {n} {s} --particles 100000 --hours 2 --out {O}/runs")
(Path(__file__).parent / "jobs2.txt").write_text("\n".join(jobs) + "\n")
print(len(jobs))
