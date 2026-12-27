"""tests/core/kernel/test_paths.py — contract tests for memrack_core.kernel.paths."""

from pathlib import Path
import os

import pytest

from memrack_core.kernel.paths import (
    InvalidNameError,
    PathEscapeError,
    PathLawError,
    ScopePaths,
    assert_store_fd_current,
    atomic_write_text,
    contained,
    default_hermes_home,
    enforce_mode,
    ensure_dir,
    open_scope_dirs,
    profile_home,
    read_text,
    safe_name,
    scope_paths,
)


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


# --- default_hermes_home ------------------------------------------------------


def test_default_hermes_home_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    assert default_hermes_home() == tmp_path / "hh"
    monkeypatch.delenv("HERMES_HOME", raising=False)
    assert default_hermes_home() == Path.home() / ".hermes"


# --- profile_home -------------------------------------------------------------


def test_profile_home_default_and_named(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    assert profile_home("default", root=root) == root
    assert profile_home("coder", root=root) == root / "profiles" / "coder"
    assert not (root / "profiles").exists()  # reine Pfadberechnung, kein mkdir


def test_profile_home_ensure_creates_0700(tmp_path):
    p = profile_home("coder", root=tmp_path, ensure=True)
    assert p.is_dir()
    assert _mode(p) == 0o700


# --- safe_name ----------------------------------------------------------------


def test_safe_name_rejects_traversal_and_bad_names():
    for bad in ("../x", "A", "a/b", ""):
        with pytest.raises(InvalidNameError):
            safe_name(bad)
    assert safe_name("base-db") == "base-db"


# --- ScopePaths ---------------------------------------------------------------


def test_scope_paths_layout(tmp_path):
    home = tmp_path / "home"
    sp = scope_paths(home)
    assert isinstance(sp, ScopePaths)
    assert sp.home == home.resolve()
    assert sp.store_dir == sp.home / "plugin-data" / "memrack"
    assert sp.memrack_db == sp.store_dir / "memrack.db"
    assert sp.vec_db == sp.store_dir / "vec-index.db"
    assert sp.cache_dir == sp.store_dir / "cache"
    assert sp.tmp_dir == sp.cache_dir / "tmp"
    assert sp.removed_cards_dir == sp.store_dir / "removed-cards"
    assert sp.state_db == sp.home / "state.db"
    assert sp.config_file == sp.home / "memrack" / "config.json"
    assert sp.backends_dir == sp.home / "plugins" / "memrack" / "backends.d"


def test_scope_paths_ensure_permissions_and_idempotent(tmp_path):
    sp = scope_paths(tmp_path / "h")
    sp.ensure()
    for d in (sp.store_dir, sp.cache_dir, sp.tmp_dir, sp.removed_cards_dir):
        assert d.is_dir()
        assert _mode(d) == 0o700
    sp.ensure()  # idempotent, zweiter Aufruf ohne Fehler
    assert sp.store_dir.is_dir()


# --- atomic_write_text / read_text -------------------------------------------


def test_atomic_write_text_0600_and_no_tmp_left(tmp_path):
    p = tmp_path / "f.json"
    atomic_write_text(p, '{"a": 1}')
    assert p.read_text(encoding="utf-8") == '{"a": 1}'
    assert _mode(p) == 0o600
    assert not list(p.parent.glob("*.tmp"))  # keine tmp-Reste


def test_atomic_write_replaces_existing_content(tmp_path):
    p = tmp_path / "f.txt"
    atomic_write_text(p, "old")
    atomic_write_text(p, "new")
    assert read_text(p) == "new"
    assert not list(p.parent.glob("*.tmp"))


def test_read_text_missing_returns_default(tmp_path):
    missing = tmp_path / "nope.json"
    assert read_text(missing) is None
    assert read_text(missing, default="fb") == "fb"


def test_read_text_reads_utf8(tmp_path):
    p = tmp_path / "u.txt"
    p.write_text("grüße — ok", encoding="utf-8")
    assert read_text(p) == "grüße — ok"


# --- contained / enforce_mode -------------------------------------------------


def test_contained_rejects_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    assert contained(root, "sub", "f.txt") == (root / "sub" / "f.txt").resolve()
    with pytest.raises(PathEscapeError):
        contained(root, "..")
    with pytest.raises(PathEscapeError):
        contained(root, "/abs")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "link"
    link.symlink_to(outside)
    with pytest.raises(PathEscapeError):
        contained(root, "link")  # Symlink-Ausbruch via resolve() gefangen


def test_enforce_mode_missing_file_is_quiet(tmp_path):
    enforce_mode(tmp_path / "missing", 0o600)  # kein Raise, nur Warn-Log


# --- review r1 regressions ----------------------------------------------------


def test_profile_home_rejects_symlinked_profiles_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "profiles").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PathEscapeError):
        profile_home("tenant", root=root, ensure=True)
    assert not (outside / "tenant").exists()


def test_ensure_dir_intermediate_dirs_are_0700_under_umask_zero(tmp_path):
    target = tmp_path / "a" / "b" / "c"
    old_umask = os.umask(0)
    try:
        ensure_dir(target)
    finally:
        os.umask(old_umask)
    for d in (tmp_path / "a", tmp_path / "a" / "b", target):
        assert _mode(d) == 0o700


def test_ensure_dir_does_not_chmod_existing_foreign_parent(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    os.chmod(parent, 0o755)
    ensure_dir(parent / "child")
    assert _mode(parent) == 0o755
    assert _mode(parent / "child") == 0o700


def test_read_text_invalid_utf8_raises_pathlaw_error(tmp_path):
    p = tmp_path / "bad.json"
    p.write_bytes(b"\xff\xfe")
    with pytest.raises(PathLawError):
        read_text(p)

def test_ensure_dir_rejects_dangling_symlink_target(tmp_path):
    target = tmp_path / "dangling"
    os.symlink(tmp_path / "missing", target)
    with pytest.raises(PathLawError):
        ensure_dir(target)


def test_ensure_dir_rejects_file_in_the_way(tmp_path):
    target = tmp_path / "file"
    target.write_text("x")
    with pytest.raises(FileExistsError):
        ensure_dir(target)


# --- scope chain verification (review r3) ------------------------------------


def test_assert_store_fd_current_accepts_untouched_store(tmp_path):
    sp = scope_paths(tmp_path / "home")
    fd = open_scope_dirs(sp)
    try:
        assert_store_fd_current(fd, sp)
    finally:
        os.close(fd)


def test_assert_store_fd_current_rejects_symlinked_ancestor(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    sp = scope_paths(home)
    fd = open_scope_dirs(sp)
    try:
        moved = tmp_path / "moved"
        (home / "plugin-data").rename(moved)
        (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        with pytest.raises(PathEscapeError):
            assert_store_fd_current(fd, sp)
    finally:
        os.close(fd)


def test_assert_store_fd_current_rejects_replaced_store_dir(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    sp = scope_paths(home)
    fd = open_scope_dirs(sp)
    try:
        store = home / "plugin-data" / "memrack"
        store.rename(home / "plugin-data" / "saved")
        store.mkdir()
        with pytest.raises(PathEscapeError):
            assert_store_fd_current(fd, sp)
        store.rmdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        store.symlink_to(outside, target_is_directory=True)
        with pytest.raises(PathEscapeError):
            assert_store_fd_current(fd, sp)
    finally:
        os.close(fd)


def test_assert_store_fd_current_rejects_vanished_store_dir(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    sp = scope_paths(home)
    fd = open_scope_dirs(sp)
    try:
        (home / "plugin-data" / "memrack").rename(tmp_path / "gone")
        with pytest.raises(PathLawError):
            assert_store_fd_current(fd, sp)
    finally:
        os.close(fd)
