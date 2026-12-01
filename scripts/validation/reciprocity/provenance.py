"""What a reciprocity study run was made with, and the checks before pooling runs.

Every new run record carries ``provenance()``: the source SHA of the ``lpdm``
that ran, the physics revision (the decision records in force beside that
source, by number and content digest) and the study's conventions (how the
receptor is sampled, how releases start). ``check_poolable`` refuses to pool
records whose conventions or physics revision differ, or that have none (runs
made before these were recorded), naming the files; ``check_unique`` refuses
two records of the same run key.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable, Hashable, Iterable
from pathlib import Path

UNRECORDED = "unrecorded"


def _repo_of(lpdm_file: str) -> Path:
    return Path(lpdm_file).resolve().parents[2]


def source_sha(lpdm_file: str) -> str:
    """``git rev-parse HEAD`` of the checkout the ``lpdm`` package was imported
    from, with ``-dirty`` when its ``src/`` has uncommitted changes."""

    repo = _repo_of(lpdm_file)
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--", "src"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return UNRECORDED
    return sha + ("-dirty" if dirty else "")


def physics_revision(lpdm_file: str) -> dict:
    """The decision records beside the source (``dev/decisions/NNNN-*.md``): the
    latest number and a digest of their contents, so an amended decision (0036's
    global step grid, for one) is a different revision."""

    files = sorted((_repo_of(lpdm_file) / "dev" / "decisions").glob("[0-9][0-9][0-9][0-9]-*.md"))
    if not files:
        return {"latest_decision": UNRECORDED, "decisions_digest": UNRECORDED}
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.name.encode() + b"\0" + f.read_bytes())
    return {"latest_decision": files[-1].name[:4], "decisions_digest": digest.hexdigest()[:16]}


def provenance(lpdm_file: str, conventions: dict) -> dict:
    return {
        "source_sha": source_sha(lpdm_file),
        "physics_revision": physics_revision(lpdm_file),
        "conventions": conventions,
    }


def pooling_key(rec: dict) -> tuple:
    """What must agree between pooled records: the physics revision and the
    conventions (not the SHA: commits that leave the physics alone pool)."""

    prov = rec.get("provenance")
    if not prov:
        return (UNRECORDED,)
    return (
        tuple(sorted(prov["physics_revision"].items())),
        tuple(sorted(prov["conventions"].items())),
    )


def check_poolable(records: Iterable[tuple[Path, dict]], *, allow_legacy: bool = False) -> None:
    """Raise ``ValueError`` when the records differ in physics revision or
    conventions, or when any has none recorded, listing the files of each kind.

    ``allow_legacy`` pools records that *all* lack provenance (an old archive,
    tabulated as it was); it never mixes them with recorded ones."""

    groups: dict[tuple, list[str]] = {}
    for path, rec in records:
        groups.setdefault(pooling_key(rec), []).append(str(path))
    if (UNRECORDED,) in groups and not (allow_legacy and len(groups) == 1):
        raise ValueError(
            "refusing to pool runs with no recorded provenance (made before FREEZE2; "
            "run_pulse.py --table: pass --legacy-forward left|trap to tabulate an old archive "
            "on its own):\n" + "\n".join(f"- {p}" for p in groups[(UNRECORDED,)])
        )
    if len(groups) > 1:
        lines = [f"- {k}: {', '.join(v)}" for k, v in groups.items()]
        raise ValueError(
            "refusing to pool runs made with different physics revisions or conventions "
            "(or none recorded):\n" + "\n".join(lines)
        )


def check_unique(records: Iterable[tuple[Path, dict]], key: Callable[[dict], Hashable]) -> None:
    """Raise ``ValueError`` naming the files when two records share ``key``."""

    seen: dict[Hashable, list[str]] = {}
    for path, rec in records:
        seen.setdefault(key(rec), []).append(str(path))
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    if dups:
        lines = [f"- {k}: {', '.join(v)}" for k, v in dups.items()]
        raise ValueError("duplicate run records (the same run key):\n" + "\n".join(lines))
