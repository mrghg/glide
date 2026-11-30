# shellcheck shell=bash
# Archiving a golden fixture's data before they are overwritten (sourced by
# regenerate_golden.sh; tested by tests/test_golden_archive.py).
#
#   keep_superseded <dir>
#
# If <dir> holds a manifest.json, copy <dir> to <dir>-superseded-<rev> (rev: the
# manifest's git_rev, 7 characters) and return 0 only once that archive is
# complete and verified. The copy goes to a temporary sibling first and is renamed
# into place only after it succeeded and matches <dir> file for file (names, sizes
# and SHA-256), so a failed copy (e.g. a full file system) never leaves an archive
# that looks complete. An archive that already exists is accepted only if it
# matches <dir> the same way; otherwise it is refused (moved aside or deleted by
# hand), never trusted. Any failure returns non-zero with <dir> untouched; callers
# must stop on it (`keep_superseded "$d" || exit 1`).
#
# Needs $PY (a Python 3 interpreter).

golden_tree_matches() {  # <live dir> <archive dir>: 0 if file names, sizes and SHA-256 agree
  "$PY" - "$1" "$2" <<'PYEOF'
import hashlib
import sys
from pathlib import Path

live, arch = Path(sys.argv[1]), Path(sys.argv[2])


def listing(d):
    return {str(p.relative_to(d)): p for p in sorted(d.rglob("*")) if p.is_file()}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


a, b = listing(live), listing(arch)
if a.keys() != b.keys():
    missing = sorted(a.keys() - b.keys())
    extra = sorted(b.keys() - a.keys())
    sys.exit(f"{arch}: files differ from {live} (missing {missing}, extra {extra})")
for name in a:
    if a[name].stat().st_size != b[name].stat().st_size or sha(a[name]) != sha(b[name]):
        sys.exit(f"{arch}: {name} differs from {live}")
PYEOF
}

keep_superseded() {  # <dir holding manifest.json and/or data>
  local d=$1
  [ -f "$d/manifest.json" ] || return 0
  local rev
  rev=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['git_rev'][:7])" \
    "$d/manifest.json") || { echo "keep_superseded: cannot read $d/manifest.json" >&2; return 1; }
  [ -n "$rev" ] || { echo "keep_superseded: no git_rev in $d/manifest.json" >&2; return 1; }
  local keep="$d-superseded-$rev"
  if [ -e "$keep" ]; then
    if golden_tree_matches "$d" "$keep"; then
      echo "kept already (verified against $d): $keep"
      return 0
    fi
    echo "keep_superseded: $keep exists but does not match $d (a partial or stale" >&2
    echo "archive?); move it aside or delete it by hand, then retry. Nothing overwritten." >&2
    return 1
  fi
  local tmp="$keep.partial.$$"
  if [ -e "$tmp" ]; then
    echo "keep_superseded: $tmp exists; remove it by hand" >&2
    return 1
  fi
  if ! cp -a "$d" "$tmp"; then
    echo "keep_superseded: copying $d to $tmp failed; $d untouched" >&2
    rm -rf -- "$tmp"
    return 1
  fi
  if ! golden_tree_matches "$d" "$tmp"; then
    echo "keep_superseded: the copy $tmp does not match $d; $d untouched" >&2
    rm -rf -- "$tmp"
    return 1
  fi
  if ! mv -T -- "$tmp" "$keep"; then
    echo "keep_superseded: renaming $tmp to $keep failed; $d untouched" >&2
    return 1
  fi
  echo "kept superseded copy (verified): $keep"
}
