"""The slow hx and pulse reciprocity comparisons at another seed (task ALLON).

    python scripts/validation/allon/allon_plugin.py run scripts/validation/allon/recip_seeds.py \
        hx|pulse SEED OUT_DIR

Calls ``tests/test_reciprocity_hx.hx_comparisons`` / ``tests/test_reciprocity_pulse.
pulse_comparisons`` with the slow tests' counts (``SLOW_COUNTS``) and only the seed changed,
production only (no planted faults), and prints each comparison's verdict and summary as
the slow tests do. Run through ``allon_plugin.py run`` to have the four options as defaults.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))


def main(argv: list[str]) -> int:
    which, seed, out = argv[0], int(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if which == "hx":
            import test_reciprocity_hx as m

            counts = dict(m.SLOW_COUNTS, seed=seed)
            res = m.hx_comparisons(Path(tmp), **counts, faults={},
                                   fwd_column_shift_m=m.FWD_REVERSAL_SHIFT_M)  # fmt: skip
            for name, c in res["production"].items():
                rows[name] = {"verdict": m.verdict(c), **c.summary()}
        else:
            import test_reciprocity_pulse as m

            counts = dict(m.SLOW_COUNTS, seed=seed)
            saved, m.FAULTS = m.FAULTS, {}
            try:
                res = m.pulse_comparisons(Path(tmp), **counts)
            finally:
                m.FAULTS = saved
            rows["production"] = {"verdict": m._verdict(res["production"]),
                                  **res["production"].summary()}  # fmt: skip
    rec = {"harness": which, "seed": seed, "counts": counts, "rows": rows}
    (out / f"{which}_s{seed}.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    for k, v in rows.items():
        print(
            which,
            seed,
            k,
            v["verdict"],
            {q: v.get(q) for q in ("ratio", "diff_rel", "diff_se_rel")},
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
