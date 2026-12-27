"""tests/core/kernel/test_import_law.py — AST import laws for memrack_core (design §8)."""

import ast
import subprocess
import sys
from pathlib import Path

import memrack_core

_PKG = Path(memrack_core.__file__).resolve().parent
_REPO = _PKG.parent
_KERNEL = _PKG / "kernel"


def _files():
    return sorted(_PKG.rglob("*.py"))


def _kernel_files():
    return sorted(_KERNEL.rglob("*.py"))


def _abs_tops(tree):
    """Top-level module names of ABSOLUTE imports (relative imports skipped)."""
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops.add(node.module.split(".")[0])
    return tops


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_memrack_core_imports_no_hermes():
    for f in _files():
        for top in _abs_tops(_parse(f)):
            assert top != "agent" and not top.startswith("agent."), f"{f}: agent import"
            assert not top.startswith("hermes"), f"{f}: hermes import {top}"
            assert top != "plugins" and not top.startswith("plugins."), f"{f}: plugins import"


def test_memrack_core_imports_no_legacy():
    legacy = {"memrack", "backends", "buffer", "config_schema", "cli", "hermes_sdk"}
    for f in _files():
        bad = _abs_tops(_parse(f)) & legacy
        assert not bad, f"{f}: legacy imports {bad}"


def test_memrack_core_stdlib_only():
    """memrack_core is stdlib + core; third-party only lazily inside functions.

    Allowlist: {"yaml", "sqlite_vec"} — optional dependencies imported at the
    point of use (docked manifest cards, vec backend). A module-level import
    of either would make importing a module require the optional dependency,
    so top-level placement is rejected. Mirrors the LTM import-law gate.
    """
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    third_party = {"yaml", "sqlite_vec"}
    for f in _files():
        for top, inside_function in _imports_with_function_depth(_parse(f)):
            if top in third_party:
                assert inside_function, (
                    f"{f}: third-party import {top} must be lazy (inside a function), "
                    "never at module top level"
                )
                continue
            assert top in allowed, f"{f}: non-stdlib imports {top}"


def _imports_with_function_depth(tree):
    """Every absolute import as (top-level module, inside_function)."""
    entries = []

    def walk(node, inside_function):
        for child in ast.iter_child_nodes(node):
            nested = inside_function or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            if isinstance(child, ast.Import):
                for alias in child.names:
                    entries.append((alias.name.split(".")[0], inside_function))
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                entries.append((child.module.split(".")[0], inside_function))
            walk(child, nested)

    walk(tree, False)
    return entries


def test_kernel_imports_only_kernel():
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    for f in _kernel_files():
        tree = _parse(f)
        bad = _abs_tops(tree) - allowed
        assert not bad, f"{f}: non-stdlib/non-core imports {bad}"
        for top in _abs_tops(tree):
            if top == "memrack_core":
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        assert node.module == "memrack_core.kernel" or node.module.startswith(
                            "memrack_core.kernel."
                        ), f"{f}: {node.module} outside kernel"
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert alias.name == "memrack_core.kernel" or alias.name.startswith(
                                "memrack_core.kernel."
                            ), f"{f}: {alias.name} outside kernel"
        # relative imports must stay inside the kernel package (level 1 only)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                assert node.level == 1, f"{f}: relative escape level={node.level}"


def test_no_print_calls_in_memrack_core():
    for f in _files():
        for node in ast.walk(_parse(f)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"{f}: print() call"


def test_no_nondeterministic_imports():
    banned = {"random", "uuid", "secrets"}
    for f in _files():
        tree = _parse(f)
        bad = _abs_tops(tree) & banned
        assert not bad, f"{f}: nondeterministic imports {bad}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "urandom":
                assert not (isinstance(node.value, ast.Name) and node.value.id == "os"), \
                    f"{f}: os.urandom"
            if isinstance(node, ast.ImportFrom) and node.module == "os":
                for alias in node.names:
                    assert alias.name != "urandom", f"{f}: os.urandom"


def test_kernel_starts_no_threads():
    for f in _kernel_files():
        tree = _parse(f)
        for top in _abs_tops(tree):
            assert top != "asyncio", f"{f}: asyncio import"
            assert top != "concurrent.futures", f"{f}: concurrent.futures import"
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("Thread", "ThreadPoolExecutor"), f"{f}: .{node.attr}"
            if isinstance(node, ast.Name):
                assert node.id != "ThreadPoolExecutor", f"{f}: ThreadPoolExecutor"


def test_package_import_is_side_effect_free():
    assert memrack_core.__version__ == "0.13.0.dev0"
    assert memrack_core.__all__ == ["__version__"]
    # __init__.py defines only __version__/__all__ — no imports at all
    init = _PKG / "__init__.py"
    tree = _parse(init)
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)), \
        "memrack_core/__init__.py must not import submodules"
    # runtime: importing memrack_core must not eagerly load kernel
    code = (
        "import sys, memrack_core;"
        "assert 'memrack_core.kernel' not in sys.modules, 'kernel eager geladen';"
        "assert memrack_core.__version__ == '0.13.0.dev0'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(_REPO),
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


def test_kernel_export_surface():
    import memrack_core.kernel as k
    submodules = {"config", "contracts", "events", "log", "paths", "telemetry"}
    assert submodules <= set(k.__all__), f"missing submodules in __all__: {submodules - set(k.__all__)}"
    contract_names = {
        "ScopeKey", "SearchRequest", "Hit", "Card", "SearchAnswer", "IngestJob",
        "ContractError", "MODE_ALL", "MIN_LIMIT", "MAX_LIMIT", "DEFAULT_LIMIT",
        "WRITE_KINDS", "EPISODIC", "INGEST_STATES", "HIT_FIELDS", "CARD_FIELDS",
        "ANSWER_FIELDS", "INGEST_JOB_FIELDS", "SCOPE_FIELDS", "hit_key", "query_tokens",
        "jaccard", "estimate_tokens", "hit_tokens", "union_modes", "utc_now_iso",
        "valid_ts",
    }
    missing = contract_names - set(k.__all__)
    assert not missing, f"missing contracts in __all__: {missing}"
    for name in k.__all__:
        assert hasattr(k, name), f"kernel.__all__ entry not resolvable: {name}"