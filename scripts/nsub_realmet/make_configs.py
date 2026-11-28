"""Write NSUB real-met study configs: n_substeps x seed variants with age bins.

Study only (no model change). Usage: python make_configs.py <out_dir>
"""
import sys
from pathlib import Path

import yaml

ROOT = Path("/home/u6za/chxmr.u6za/code/glide")
CASES = {
    "mhd": (ROOT / "configs/smoke_mhd_single_release.yaml", 8, 10800),  # 1 day, 3 h age bins
    "tac": (ROOT / "outputs/agents/SF/configs/tac_night.s42.yaml", 8, 10800),
    "jfj": (ROOT / "outputs/agents/CONV/pr/after/jfj/default.yaml", 6, 43200),  # 3 days, 12 h bins
    # what was actually run for (c): JFJ truncated to 1 day (time budget), 3 h bins
    "jfj1d": (ROOT / "outputs/agents/CONV/pr/after/jfj/default.yaml", 8, 10800),
}
LENGTH = {"jfj1d": 86400}
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for case, (src, nbins, binw) in CASES.items():
    base = yaml.safe_load(src.read_text())
    base.get("convection", {}).pop("emanuel", None)  # closure_c ignored on main (PR #78)
    for nsub in (16, 32, 64):
        for seed in (42, 43):
            c = yaml.safe_load(yaml.safe_dump(base))
            c["release"]["seed"] = seed
            c["turbulence"]["n_substeps"] = nsub
            c["output_grid"]["n_time_bins"] = nbins
            c["output_grid"]["time_bin_seconds"] = binw
            if case in LENGTH:
                c["simulation"]["length_seconds"] = LENGTH[case]
            (out / f"{case}_n{nsub}_s{seed}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
