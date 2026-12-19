"""Shared pieces of the A5 convergence study: provenance and run records.

Every run record is one JSON file holding the sweep point's settings, its
results and ``provenance``: the source SHA of the ``lpdm`` that ran, the git
tree hash of ``src/lpdm`` (unchanged by commits that leave the model alone, so
records made at different commits of this branch pool when it matches), the
hash of the exact configuration, the seeds, the device and the library
versions. ``analyse.py`` refuses to pool records whose ``src_tree`` differ.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# The sub-step length of the shipped defaults (60 s outer step, 32 sub-steps).
DEFAULT_DT_S = 60
DEFAULT_N_SUBSTEPS = 32
DEFAULT_SUBSTEP_S = DEFAULT_DT_S / DEFAULT_N_SUBSTEPS


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unrecorded"


def config_hash(config: Mapping) -> str:
    """First 10 hex digits of the SHA-256 of ``config`` as canonical JSON (the
    figure library's rule, ``scripts/validation/figures/core.py``)."""

    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:10]


def assert_worktree_lpdm() -> str:
    """The path of the imported ``lpdm``; it must be this checkout's ``src/``
    (the venv is an editable install of another checkout)."""

    import lpdm

    path = str(Path(lpdm.__file__).resolve())
    if not path.startswith(str(REPO / "src")):
        raise RuntimeError(f"lpdm imported from {path}, not from {REPO / 'src'}: set PYTHONPATH")
    return path


def provenance(config: Mapping, *, seeds: Mapping, device: str, settings: Mapping) -> dict:
    """What a run was made with. ``config`` is the resolved run configuration (or
    the case parameters of an analytic case)."""

    import torch

    lpdm_file = assert_worktree_lpdm()
    dirty = _git(REPO, "status", "--porcelain", "--", "src")
    out = {
        "source_sha": _git(REPO, "rev-parse", "HEAD") + ("-dirty" if dirty else ""),
        "src_tree": _git(REPO, "rev-parse", "HEAD:src/lpdm"),
        "lpdm": lpdm_file,
        "config_hash": config_hash(config),
        "seeds": dict(seeds),
        "device": device,
        "settings": dict(settings),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "command": " ".join(sys.argv),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


def exceedance_of(run_dir: Path) -> dict | None:
    """``runtime.substep_exceedance`` of a finished run (decision 0027), or None."""

    meta = json.loads((run_dir / "run_metadata.json").read_text())
    return meta.get("runtime", {}).get("substep_exceedance")


def runtime_of(run_dir: Path) -> dict:
    """The memory peaks and counts of a finished run's ``run_metadata.json``."""

    rt = json.loads((run_dir / "run_metadata.json").read_text()).get("runtime", {})
    keep = ("device", "status", "steps", "hour_windows", "peak_rss_bytes",
            "peak_device_allocated_bytes", "peak_device_reserved_bytes")  # fmt: skip
    return {k: rt.get(k) for k in keep}


def write_record(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    tmp.replace(path)
