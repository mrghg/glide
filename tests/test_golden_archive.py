"""The archive of the large reference fixture's data (scripts/agent/golden_archive.sh).

Those data live outside git, so the copy made before regeneration overwrites them
may be the only one left. A failed copy must stop the caller with the live data
untouched, and a partial or stale archive must never be accepted as complete
(review of PR #87). The copy failure is injected with a fake `cp` that creates one
destination file and then fails, as a full file system would.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HELPER = Path(__file__).resolve().parents[1] / "scripts" / "agent" / "golden_archive.sh"
REV = "0123456789abcdef"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _live(tmp_path: Path) -> Path:
    d = tmp_path / "golden" / "ab_multisite_perf" / "cuda"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"git_rev": REV}))
    (d / "footprint.npz").write_bytes(os.urandom(50_000))
    (d / "endpoint_particles.parquet").write_bytes(os.urandom(80_000))
    (d / "run_metadata.json").write_text('{"status": "completed"}\n')
    return d


def _digest(d: Path) -> dict[str, str]:
    return {
        str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*"))
        if p.is_file()
    }


def _failing_cp(tmp_path: Path) -> Path:
    """A `cp -a SRC DST` that creates DST and copies one file, then fails."""

    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    cp = bindir / "cp"
    cp.write_text(
        "#!/bin/bash\n"
        'src="${@: -2:1}"; dst="${@: -1}"\n'
        'mkdir -p "$dst"\n'
        'first=$(ls "$src" | sort | head -1)\n'
        '/bin/cp "$src/$first" "$dst/$first"\n'
        'echo "cp: error writing: No space left on device" >&2\n'
        "exit 1\n"
    )
    cp.chmod(0o755)
    return bindir


def _run(script: str, *, path_prefix: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PY=sys.executable)
    if path_prefix is not None:
        env["PATH"] = f"{path_prefix}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["bash", "-c", f"set -u\nsource {HELPER}\n{script}"],
        env=env,
        capture_output=True,
        text=True,
    )


def test_a_failed_copy_stops_the_caller_and_leaves_the_data_untouched(tmp_path: Path) -> None:
    live = _live(tmp_path)
    before = _digest(live)
    keep = live.with_name(f"cuda-superseded-{REV[:7]}")
    # The caller as in regenerate_golden.sh: stop on failure, overwrite only after.
    script = f'keep_superseded "{live}" || exit 1\necho overwritten > "{live}/footprint.npz"\n'
    res = _run(script, path_prefix=_failing_cp(tmp_path))
    assert res.returncode != 0, res.stdout + res.stderr
    assert "copying" in res.stderr and "failed" in res.stderr
    assert _digest(live) == before  # the live data were not overwritten
    assert not keep.exists()  # no archive that could later pass for complete
    assert not list(live.parent.glob("*.partial.*"))  # the partial copy was removed


@pytest.mark.parametrize("damage", ["partial", "corrupt", "extra"])
def test_a_partial_or_stale_archive_is_refused_not_accepted(tmp_path: Path, damage: str) -> None:
    live = _live(tmp_path)
    before = _digest(live)
    keep = live.with_name(f"cuda-superseded-{REV[:7]}")
    shutil.copytree(live, keep)
    if damage == "partial":  # what the old helper left after a failed `cp -a`
        for p in sorted(keep.iterdir())[1:]:
            p.unlink()
    elif damage == "corrupt":  # same names and sizes, one byte changed
        f = keep / "footprint.npz"
        b = bytearray(f.read_bytes())
        b[100] ^= 0xFF
        f.write_bytes(bytes(b))
    else:
        (keep / "stray.txt").write_text("x")
    archived = _digest(keep)

    res = _run(f'keep_superseded "{live}" || exit 1\necho overwritten > "{live}/footprint.npz"\n')
    assert res.returncode != 0, res.stdout + res.stderr
    assert "does not match" in res.stderr
    assert _digest(live) == before
    assert _digest(keep) == archived  # refused, left as found for a human to inspect


def test_a_complete_archive_is_made_verified_and_then_reused(tmp_path: Path) -> None:
    live = _live(tmp_path)
    before = _digest(live)
    keep = live.with_name(f"cuda-superseded-{REV[:7]}")

    res = _run(f'keep_superseded "{live}"')
    assert res.returncode == 0, res.stderr
    assert "kept superseded copy (verified)" in res.stdout
    assert _digest(keep) == before == _digest(live)
    assert not list(live.parent.glob("*.partial.*"))

    res = _run(f'keep_superseded "{live}"')  # a retry accepts it only after verifying
    assert res.returncode == 0, res.stderr
    assert "kept already (verified" in res.stdout


def test_no_manifest_means_nothing_to_archive(tmp_path: Path) -> None:
    d = tmp_path / "empty"
    d.mkdir()
    res = _run(f'keep_superseded "{d}"')
    assert res.returncode == 0
    assert list(tmp_path.iterdir()) == [d]
