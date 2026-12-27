"""tests/core/ltm/test_sdk.py — contract tests for memrack_core.ltm.sdk (L1).

Import-law note: `memrack_core/ltm/**` stays stdlib + `memrack_core` only,
with ONE documented exception: the third-party allowlist {"yaml",
"sqlite_vec"} (PyYAML for docked manifest cards, sqlite-vec for the vec
backend). Those packages must be imported lazily inside functions — never at
module top level — so importing a module never requires the optional
dependency. The test below enforces both halves: allowlist membership AND
lazy (non-top-level) placement.
"""

import sys
import threading

import pytest

from memrack_core.ltm import sdk
from memrack_core.ltm.sdk import fts_match_tokens


# ── fts_match_tokens ──────────────────────────────────────────────────────────


def test_fts_quotes_hyphen_tokens():
    out = fts_match_tokens("Hit-me")
    assert out == '"Hit" "me"'


def test_fts_quotes_stray_colons():
    assert fts_match_tokens("10:30") == '"10" "30"'
    assert fts_match_tokens("http://x") == '"http" "x"'


def test_fts_real_column_filter_passthrough():
    assert fts_match_tokens("subject:x", columns=("subject",)) == "subject:x"


def test_fts_unknown_column_is_not_passed_through():
    out = fts_match_tokens("subject:x", columns=("location",))
    assert out == 'location:("subject" "x")'


def test_fts_columns_emit_or_over_columns():
    out = fts_match_tokens("Relay x", columns=("subject", "location"))
    assert out == 'subject:("Relay" "x") OR location:("Relay" "x")'


def test_fts_empty_and_whitespace_query_returns_empty():
    assert fts_match_tokens("") == ""
    assert fts_match_tokens("   \t\n ") == ""
    assert fts_match_tokens(None) == ""


def test_fts_strips_double_quotes():
    assert fts_match_tokens('"Hit-me"') == '"Hit" "me"'


# ── MemrackBackend ────────────────────────────────────────────────────────────


def test_backend_defaults():
    b = sdk.MemrackBackend()
    assert b.name == ""
    assert b.best_for == ""
    assert b.limits == ""
    assert b.search_modes == ()
    assert b.built_in is False


def test_initialize_raises_not_implemented():
    b = sdk.MemrackBackend()
    with pytest.raises(NotImplementedError):
        b.initialize()


def test_hooks_are_noops():
    b = sdk.MemrackBackend()
    assert b.on_turn("u", "a") is None
    assert b.on_memory_write("add", "t", "c") is None
    assert b.on_session_end([]) is None
    assert b.prefetch("q") == ""
    assert b.system_prompt_block() == ""
    assert b.shutdown() is None


def test_card_modes_defaults_to_search_modes():
    b = sdk.MemrackBackend()
    b.search_modes = ("fts", "pointers")
    assert b.card_modes() == ("fts", "pointers")


def test_card_modes_override_is_honored():
    class EnvBackend(sdk.MemrackBackend):
        search_modes = ("fts", "vec")

        def card_modes(self):
            return ("fts",)

    assert EnvBackend().card_modes() == ("fts",)


def test_lock_is_per_instance_reentrant_rlock():
    a = sdk.MemrackBackend()
    b = sdk.MemrackBackend()
    assert isinstance(a._lock, type(threading.RLock()))
    assert a._lock is not b._lock
    with a._lock:
        with a._lock:
            pass


def test_base_class_defines_no_capability_methods():
    b = sdk.MemrackBackend()
    for name in (
        "search",
        "get",
        "write",
        "put",
        "add_source",
        "ingest_status",
        "remove_source",
        "touch",
        "handle_tool_call",
        "tool_schemas",
    ):
        assert not hasattr(b, name), f"base class must not define {name}"


def test_no_legacy_writeable_flag_or_export():
    b = sdk.MemrackBackend()
    assert not hasattr(b, "writeable")
    assert not hasattr(b, "export")


# ── legal / surface ───────────────────────────────────────────────────────────


def test_ltm_package_export_surface():
    import memrack_core.ltm as ltm

    assert ltm.__all__ == [
        "capabilities",
        "cards",
        "conformance",
        "docking",
        "executor",
        "ingest",
        "rack",
        "registry",
        "rrf",
        "sdk",
        "search_flow",
        "write",
    ]
    assert ltm.sdk is sdk
    for name in ltm.__all__:
        assert getattr(ltm, name) is not None
    assert set(sdk.__all__) == {"MemrackBackend", "fts_match_tokens"}


def test_ltm_imports_only_stdlib_and_core_no_legacy_no_print():
    import ast
    from pathlib import Path

    import memrack_core

    ltm_dir = Path(memrack_core.__file__).resolve().parent / "ltm"
    files = sorted(ltm_dir.rglob("*.py"))
    assert files
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    third_party = {"yaml", "sqlite_vec"}
    legacy = {"memrack", "backends", "buffer", "config_schema", "cli"}
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        imports = _imports_with_function_depth(tree)
        for node, inside_function in imports:
            if isinstance(node, ast.Import):
                tops = [alias.name.split(".")[0] for alias in node.names]
            elif node.module:
                tops = [node.module.split(".")[0]]
            else:
                tops = []
            for top in tops:
                assert top not in legacy, f"{f}: legacy import {top}"
                assert top not in {"agent", "plugins"}, f"{f}: forbidden import {top}"
                assert not top.startswith("hermes"), f"{f}: hermes import {top}"
                if not isinstance(node, ast.Import) and node.level > 0:
                    continue  # relative imports stay inside the package
                if top in third_party:
                    assert inside_function, (
                        f"{f}: third-party import {top} must be lazy (inside a function), "
                        "never at module top level"
                    )
                    continue
                assert top in allowed, f"{f}: non-stdlib/core import {top}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"print", "__import__"}, f"{f}: {node.func.id}() call"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                # dynamic imports and qualified prints: static string args are checked,
                # non-constant args are a documented limit of the AST gate
                if node.func.attr in {"import_module", "__import__"} and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        top = arg.value.split(".")[0]
                        assert top not in legacy | {"agent", "plugins"}, f"{f}: dynamic import {arg.value}"
                        assert not top.startswith("hermes"), f"{f}: dynamic import {arg.value}"
                        assert top in allowed | third_party, f"{f}: dynamic import {arg.value}"
                if node.func.attr == "print":
                    value = node.func.value
                    if isinstance(value, ast.Name) and value.id in {"builtins", "__builtins__"}:
                        raise AssertionError(f"{f}: qualified print() call")


def _imports_with_function_depth(tree):
    """Yield (import node, inside_function) for every Import/ImportFrom node."""
    import ast

    found = []

    def walk(node, inside_function):
        for child in ast.iter_child_nodes(node):
            nested = inside_function or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                found.append((child, inside_function))
            walk(child, nested)

    walk(tree, False)
    return found


def test_fts_columns_iterator_is_not_drained_twice():
    out = fts_match_tokens("hello:x", columns=iter(("subject", "location")))
    assert out == 'subject:("hello" "x") OR location:("hello" "x")'
    # real column prefix with an iterator: also not drained (passthrough)
    assert fts_match_tokens("subject:relay", columns=iter(("subject",))) == "subject:relay" 
