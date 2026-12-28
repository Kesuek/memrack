"""tests/daemon/test_import_law.py — AST import laws and package surface for `daemon/`.

Contract locks: the daemon package is stdlib + `memrack_core` (+ itself), never
imports Hermes/legacy modules, never calls `print`, and its package surface
stays lazy (importing `daemon` does not eagerly import `daemon.app`).
"""

import ast
import subprocess
import sys
from pathlib import Path

import daemon

_DAEMON_DIR = Path(__file__).resolve().parents[2] / "daemon"
_REPO = Path(__file__).resolve().parents[2]


def _files():
    return sorted(_DAEMON_DIR.rglob("*.py"))


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _abs_tops(tree):
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops.add(node.module.split(".")[0])
    return tops


def _imports_with_function_depth(tree):
    entries = []

    def walk(node, inside_function):
        for child in ast.iter_child_nodes(node):
            nested = inside_function or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            if isinstance(child, ast.Import):
                for alias in child.names:
                    entries.append((alias.name.split(".")[0], inside_function))
            elif (
                isinstance(child, ast.ImportFrom)
                and child.level == 0
                and child.module
            ):
                entries.append((child.module.split(".")[0], inside_function))
            walk(child, nested)

    walk(tree, False)
    return entries


def test_daemon_imports_no_hermes_module():
    for f in _files():
        for top in _abs_tops(_parse(f)):
            assert top != "agent" and not top.startswith("agent."), f"{f}: agent import"
            assert not top.startswith("hermes"), f"{f}: hermes import {top}"
            assert top != "plugins" and not top.startswith("plugins."), (
                f"{f}: plugins import"
            )


def test_daemon_imports_no_legacy_module():
    legacy = {"memrack", "backends", "buffer", "config_schema", "cli", "hermes_sdk"}
    for f in _files():
        bad = _abs_tops(_parse(f)) & legacy
        assert not bad, f"{f}: legacy imports {bad}"


def test_daemon_is_stdlib_plus_memrack_core():
    allowed = set(sys.stdlib_module_names) | {"memrack_core", "daemon"}
    third_party = {"yaml", "sqlite_vec"}
    for f in _files():
        for top, inside_function in _imports_with_function_depth(_parse(f)):
            if top in third_party:
                assert inside_function, f"{f}: third-party import {top} must be lazy"
                continue
            assert top in allowed, f"{f}: non-stdlib imports {top}"


def test_daemon_has_no_print_calls():
    for f in _files():
        for node in ast.walk(_parse(f)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"{f}: print() call"


def test_package_surface_is_lazy_and_resolves():
    assert daemon.__all__ == ["DaemonApp", "create_app"]
    assert callable(daemon.create_app)
    assert daemon.DaemonApp.__name__ == "DaemonApp"
    try:
        daemon.does_not_exist
    except AttributeError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("unknown daemon attribute must raise AttributeError")
    code = (
        "import sys, daemon;"
        "assert 'daemon.app' not in sys.modules, 'daemon.app eagerly imported';"
        "assert callable(daemon.create_app);"
        "assert 'daemon.app' in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_daemon_files_exist_as_the_public_module_set():
    names = {path.stem for path in _files()}
    assert {"__init__", "app", "auth", "jobs", "store_migrate"} <= names
