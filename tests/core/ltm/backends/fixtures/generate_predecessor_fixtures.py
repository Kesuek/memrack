"""Regenerate the predecessor-generated SQLite fixtures for the base-db tests.

The fixtures are REAL stores written by the predecessor backends (loaded
verbatim from git history), not handcrafted SQL: the migration and pointer
alias behaviour under test depends on exactly what those writers emitted.

Run from the repo root:

    PYTHONPATH=. python3 tests/core/ltm/backends/fixtures/generate_predecessor_fixtures.py

Pinned commits (source sha256 is verified before a fixture is written):

- 29ebef0b99  first base-db backend: mirror writes went through ``write()``
              with ``source='write'`` and a content-derived ``builtin:<src>#<hash8>``
              target — indistinguishable from an explicit fact with a chosen hint.
- c0d518258f  second base-db backend: explicit facts kept ``source='write'``
              and arbitrary hints; mirrors recorded ``source='builtin:<src>'``.
              Pointer targets were ``pointer:<location>`` for a unique location
              and ``pointer:<location>#<id>`` for duplicates (bare forms can
              collide with locations that end in ``#<digits>``).
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import types
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent

_PREDECESSORS = {
    "c0d518258f": "8bd225a8c42d24da368ef5142d1004e9c21a398992f8fdc5bdaacdb65b0bad9c",
    "29ebef0b99": "d76e61c036984569d6682cc5195a4ed0bb06d19cf16c39bfbd250fd72b2c7c2b",
}


def _load_predecessor(commit: str):
    src = subprocess.check_output(
        ["git", "show", f"{commit}:memrack_core/ltm/backends/base_db.py"], text=True
    )
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    if digest != _PREDECESSORS[commit]:
        raise SystemExit(
            f"predecessor {commit} source changed: {digest} != {_PREDECESSORS[commit]}"
        )
    module = types.ModuleType(f"memrack_core.ltm.backends._predecessor_{commit}")
    module.__package__ = "memrack_core.ltm.backends"
    exec(compile(src, f"<{commit} base_db.py>", "exec"), module.__dict__)
    return module


def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _snapshot_store(home: Path, dest: Path) -> None:
    """Copy only the committed memrack.db (checkpoint WAL into it first)."""
    db = home / "plugin-data" / "memrack" / "memrack.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
    finally:
        conn.close()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(db, dest)


def build_c0d518_facts(module, work: Path, dest: Path) -> None:
    home = work / "c0d518-facts"
    b = module.BaseDbBackend()
    b.initialize(session_id="FIX", hermes_home=str(home))
    try:
        chosen = "legacy explicit chosen mirror hint"
        b.write(
            "explicit",
            chosen,
            target_hint="builtin:memory#" + _sha8(chosen),
        )
        other = "legacy explicit other hint"
        b.write(
            "explicit",
            other,
            target_hint="builtin:memory#" + _sha8("never existed"),
        )
        b.write("explicit", "legacy plain explicit entry")
        b.on_memory_write("add", "memory", "legacy mirrored memory entry")
        b.on_memory_write("add", "memory#archive", "legacy archive mirror entry")
    finally:
        b.shutdown()
    _snapshot_store(home, dest)


def build_c0d518_pointers(module, work: Path, dest: Path) -> None:
    home = work / "c0d518-pointers"
    b = module.BaseDbBackend()
    b.initialize(session_id="FIX", hermes_home=str(home))
    try:
        b.write_pointer("first", "loc")
        b.write_pointer("special", "loc#1")
        b.write_pointer("doc", "wiki/page.md#section")
        b.write_pointer("dupA", "dup")
        b.write_pointer("dupB", "dup")
        b.write_pointer("alpha", "#1")
    finally:
        b.shutdown()
    _snapshot_store(home, dest)


def build_v1_facts(module, work: Path, dest: Path) -> None:
    home = work / "v1-facts"
    b = module.BaseDbBackend()
    b.initialize(session_id="FIX", hermes_home=str(home))
    try:
        b.on_memory_write("add", "memory", "v1 mirrored memory entry")
        b.write("explicit", "v1 plain explicit entry")
        hinted = "v1 explicit mirror-looking hint"
        b.write(
            "explicit",
            hinted,
            target_hint="builtin:memory#" + _sha8(hinted),
        )
    finally:
        b.shutdown()
    _snapshot_store(home, dest)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="memrack-fixtures-") as tmp:
        work = Path(tmp)
        c0d518 = _load_predecessor("c0d518258f")
        v1 = _load_predecessor("29ebef0b99")
        build_c0d518_facts(c0d518, work, FIXTURE_DIR / "predecessor_c0d518_facts.db")
        build_c0d518_pointers(c0d518, work, FIXTURE_DIR / "predecessor_c0d518_pointers.db")
        build_v1_facts(v1, work, FIXTURE_DIR / "predecessor_v1_facts.db")
    for path in sorted(FIXTURE_DIR.glob("predecessor_*.db")):
        print(path.name, path.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
