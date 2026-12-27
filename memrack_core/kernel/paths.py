"""paths.py — profile home to store paths, permissions, no traversal. No module state, no cache."""

from __future__ import annotations

import errno
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .log import get_logger

STORE_DIRNAME: str = "plugin-data/memrack"
CONFIG_DIRNAME: str = "memrack"
DOCK_DIRNAME: str = "plugins/memrack/backends.d"
CACHE_DIRNAME: str = "cache"
STATE_DB_NAME: str = "state.db"
MEMRACK_DB_NAME: str = "memrack.db"
VEC_DB_NAME: str = "vec-index.db"
CONFIG_FILE_NAME: str = "config.json"
REMOVED_CARDS_DIRNAME: str = "removed-cards"
NAME_RE: str = r"^[a-z0-9][a-z0-9_-]{0,63}$"

_LOG = get_logger("kernel.paths")
_NAME_RE = re.compile(NAME_RE)


class PathLawError(ValueError):
    """Ein Pfad-Gesetz wurde verletzt."""


class InvalidNameError(PathLawError):
    """Name verletzt NAME_RE."""


class PathEscapeError(PathLawError):
    """Pfad verlässt das erlaubte Root."""


@dataclass(frozen=True)
class ScopePaths:
    home: Path

    @property
    def store_dir(self) -> Path:
        return self.home / STORE_DIRNAME

    @property
    def memrack_db(self) -> Path:
        return self.store_dir / MEMRACK_DB_NAME

    @property
    def vec_db(self) -> Path:
        return self.store_dir / VEC_DB_NAME

    @property
    def cache_dir(self) -> Path:
        return self.store_dir / CACHE_DIRNAME

    @property
    def tmp_dir(self) -> Path:
        return self.cache_dir / "tmp"

    @property
    def removed_cards_dir(self) -> Path:
        return self.store_dir / REMOVED_CARDS_DIRNAME

    @property
    def state_db(self) -> Path:
        return self.home / STATE_DB_NAME

    @property
    def config_file(self) -> Path:
        return self.home / CONFIG_DIRNAME / CONFIG_FILE_NAME

    @property
    def backends_dir(self) -> Path:
        return self.home / DOCK_DIRNAME

    def ensure(self) -> "ScopePaths":
        assert_scope_contained(self)
        ensure_dir(self.store_dir)
        ensure_dir(self.cache_dir)
        ensure_dir(self.tmp_dir)
        ensure_dir(self.removed_cards_dir)
        return self


_SCOPE_COMPONENTS: tuple[tuple[str, ...], ...] = (
    ("plugin-data",),
    ("plugin-data", "memrack"),
    ("plugin-data", "memrack", "memrack.db"),
    ("plugin-data", "memrack", "memrack.db-wal"),
    ("plugin-data", "memrack", "memrack.db-shm"),
    ("plugin-data", "memrack", "memrack.db-journal"),
    ("plugin-data", "memrack", "cache"),
    ("plugin-data", "memrack", "cache", "tmp"),
    ("plugin-data", "memrack", "removed-cards"),
)


def assert_scope_contained(paths: ScopePaths) -> None:
    """Reject symlinked scope components before any side effect (Path-Law).

    `paths.home` is the already-resolved anchor from `scope_paths()`; it is
    never re-resolved here, so replacing the home path with a symlink after
    the anchor was fixed cannot redirect the check (the home swap requires
    write access to the home's parent, which is outside the trust boundary).
    """
    root = Path(paths.home).expanduser()
    for parts in _SCOPE_COMPONENTS:
        current = root
        for part in parts:
            current = current / part
            try:
                st = os.lstat(current)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise PathLawError(f"cannot stat {current}: {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise PathEscapeError(
                    f"symlinked scope path component not allowed: {current}"
                )
            try:
                resolved = current.resolve(strict=False)
            except OSError as exc:
                raise PathLawError(f"cannot resolve {current}: {exc}") from exc
            if resolved != root and root not in resolved.parents:
                raise PathEscapeError(f"path {resolved} escapes home {root}")


def _scope_dir_open_error(name: str, exc: OSError) -> PathLawError:
    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
        return PathEscapeError(
            f"symlinked or non-directory scope path component not allowed: {name!r}"
        )
    return PathLawError(f"cannot open scope path component {name!r}: {exc}")


def _open_scope_subdir(
    parent_fd: int, name: str, *, create: bool, mode: int = 0o700, enforce: bool
) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if create:
        try:
            os.mkdir(name, mode, dir_fd=parent_fd)
        except FileExistsError:
            pass
        except OSError as exc:
            raise PathLawError(f"cannot create scope dir {name!r}: {exc}") from exc
    try:
        fd = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        raise _scope_dir_open_error(name, exc) from exc
    if enforce:
        try:
            os.fchmod(fd, mode)
        except OSError as exc:
            _LOG.warning("memrack chmod failed for %s: %s", name, exc)
    return fd


_SCOPE_FILE_ENTRIES: tuple[str, ...] = (
    "memrack.db",
    "memrack.db-wal",
    "memrack.db-shm",
    "memrack.db-journal",
)


def _check_scope_entries_fd(store_fd: int) -> None:
    for name in _SCOPE_FILE_ENTRIES:
        try:
            st = os.stat(name, dir_fd=store_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise PathLawError(f"cannot stat scope entry {name!r}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise PathEscapeError(
                f"symlinked scope path component not allowed: {name}"
            )


def open_scope_dirs(paths: ScopePaths) -> int:
    """Race-safe create/open of the scope ring; returns the store dir fd.

    Every path component is opened via dir_fd with O_DIRECTORY|O_NOFOLLOW,
    so a component swapped for a symlink before we open it is rejected
    without creating anything outside the home. The returned fd pins the
    validated store directory inode for the caller's subsequent open/connect.
    """
    # `paths.home` is the one-time resolved anchor; opening the literal path
    # with O_NOFOLLOW rejects a home replaced by a symlink after anchoring.
    root = Path(paths.home).expanduser()
    try:
        root_st = os.lstat(root)
    except FileNotFoundError:
        ensure_dir(root)
    except OSError as exc:
        raise PathLawError(f"cannot stat home root {root}: {exc}") from exc
    else:
        if stat.S_ISLNK(root_st.st_mode):
            raise PathEscapeError(
                f"symlinked home root not allowed: {root}"
            )
        if not stat.S_ISDIR(root_st.st_mode):
            raise PathLawError(f"home root is not a directory: {root}")
    home_fd = -1
    try:
        home_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise _scope_dir_open_error(str(root), exc) from exc
    try:
        plugin_fd = _open_scope_subdir(
            home_fd, "plugin-data", create=True, mode=0o700, enforce=False
        )
        try:
            store_fd = _open_scope_subdir(
                plugin_fd, "memrack", create=True, mode=0o700, enforce=True
            )
        finally:
            os.close(plugin_fd)
        try:
            cache_fd = _open_scope_subdir(
                store_fd, "cache", create=True, mode=0o700, enforce=True
            )
            try:
                tmp_fd = _open_scope_subdir(
                    cache_fd, "tmp", create=True, mode=0o700, enforce=True
                )
                os.close(tmp_fd)
            finally:
                os.close(cache_fd)
            removed_fd = _open_scope_subdir(
                store_fd, "removed-cards", create=True, mode=0o700, enforce=True
            )
            os.close(removed_fd)
            _check_scope_entries_fd(store_fd)
        except BaseException:
            os.close(store_fd)
            raise
        return store_fd
    finally:
        os.close(home_fd)


def _open_scope_chain(paths: ScopePaths) -> int:
    """Open the store dir through a fresh no-follow walk from the home root.

    Never stats the joined path: `os.stat` follows symlinked ancestors, so a
    directory renamed out of the home and symlinked back would still compare
    equal by inode. Every component is opened from its parent with
    O_DIRECTORY|O_NOFOLLOW instead, so a swapped ancestor fails exactly like a
    swapped store directory.
    """
    root = Path(paths.home).expanduser()
    try:
        current = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise _scope_dir_open_error(str(root), exc) from exc
    try:
        for part in Path(STORE_DIRNAME).parts:
            try:
                nxt = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current
                )
            except FileNotFoundError as exc:
                raise PathLawError(
                    f"scope store dir vanished: {paths.store_dir}"
                ) from exc
            except OSError as exc:
                raise _scope_dir_open_error(part, exc) from exc
            os.close(current)
            current = nxt
        return current
    except BaseException:
        os.close(current)
        raise


def assert_store_fd_current(store_fd: int, paths: ScopePaths) -> None:
    """Verify the pinned store dir fd still IS the store dir reached from home.

    Re-walks every scope component from the resolved home (dir_fd +
    O_DIRECTORY|O_NOFOLLOW) and compares the final inode with the pinned fd:
    a renamed/symlinked ancestor (`<home>/plugin-data` moved out and symlinked
    back) is rejected exactly like a replaced store directory. The joined
    path is never stat'ed, because path resolution follows ancestor symlinks.
    """
    fd_st = os.fstat(store_fd)
    if not stat.S_ISDIR(fd_st.st_mode):
        raise PathEscapeError(
            f"scope store fd is not a directory: {paths.store_dir}"
        )
    chain_fd = _open_scope_chain(paths)
    try:
        path_st = os.fstat(chain_fd)
    finally:
        os.close(chain_fd)
    if (fd_st.st_dev, fd_st.st_ino) != (path_st.st_dev, path_st.st_ino):
        raise PathEscapeError(
            f"scope store directory changed during open: {paths.store_dir}"
        )


def default_hermes_home() -> Path:
    raw = os.environ.get("HERMES_HOME", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".hermes"


def safe_name(name: str, *, what: str = "name") -> str:
    text = name.strip() if isinstance(name, str) else ""
    if not text or _NAME_RE.fullmatch(text) is None:
        raise InvalidNameError(f"invalid {what} {name!r} (expected pattern {NAME_RE})")
    return text


def profile_home(profile: str, *, root: str | Path | None = None, ensure: bool = False) -> Path:
    base = Path(root).expanduser() if root is not None else default_hermes_home()
    if profile == "default":
        path = base
    else:
        name = safe_name(profile, what="profile")
        candidate = base / "profiles" / name
        resolved_root = base.resolve()
        resolved_candidate = candidate.resolve()
        if resolved_candidate != resolved_root and resolved_root not in resolved_candidate.parents:
            raise PathEscapeError(
                f"profile path {resolved_candidate} escapes root {resolved_root}"
            )
        path = candidate
    if ensure:
        ensure_dir(path)
    return path


def scope_paths(home: str | Path) -> ScopePaths:
    return ScopePaths(home=Path(home).expanduser().resolve())


def contained(root: str | Path, *parts: str) -> Path:
    root_path = Path(root).expanduser().resolve()
    cleaned: list[str] = []
    for part in parts:
        if not isinstance(part, str) or not part:
            raise PathEscapeError(f"invalid path component {part!r}")
        if "/" in part or "\\" in part or part in (".", "..") or os.path.isabs(part):
            raise PathEscapeError(f"path component {part!r} escapes the root")
        cleaned.append(part)
    candidate = root_path.joinpath(*cleaned).resolve()
    if candidate != root_path and root_path not in candidate.parents:
        raise PathEscapeError(f"path {candidate} escapes root {root_path}")
    return candidate


def ensure_dir(path: str | Path, *, mode: int = 0o700) -> Path:
    target = Path(path).expanduser()
    if target.exists():
        if not target.is_dir():
            raise FileExistsError(f"{target} exists and is not a directory")
        enforce_mode(target, mode)
        return target
    missing: list[Path] = []
    current = target
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    # Create missing ancestors outermost-first with 0700; existing foreign parents stay untouched.
    for directory in reversed(missing):
        is_target = directory == target
        directory_mode = mode if is_target else 0o700
        try:
            os.mkdir(directory, directory_mode)
        except FileExistsError:
            # A dangling symlink or a file in the way is not a directory: fail loud.
            if not directory.is_dir():
                raise PathLawError(f"{directory} exists and is not a directory")
            if is_target:
                enforce_mode(directory, directory_mode)
            continue
        enforce_mode(directory, directory_mode)
    return target


def enforce_mode(path: str | Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError as exc:
        _LOG.warning("memrack chmod failed for %s: %s", path, exc)


def atomic_write_text(path: str | Path, text: str, *, mode: int = 0o600) -> None:
    target = Path(path).expanduser()
    parent = target.parent
    ensure_dir(parent, mode=0o700)
    fd, tmp_name = tempfile.mkstemp(dir=str(parent), prefix=target.name + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def read_text(path: str | Path, default: str | None = None) -> str | None:
    target = Path(path).expanduser()
    try:
        return target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default
    except UnicodeDecodeError as exc:
        raise PathLawError(f"cannot decode {target}: {exc}") from exc
    except OSError as exc:
        raise PathLawError(f"cannot read {target}: {exc}") from exc
