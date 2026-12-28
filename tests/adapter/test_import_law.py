"""tests/adapter/test_import_law.py — Hermes imports live ONLY in memrack_hermes.

Rules pinned here:
- `memrack_core` imports no `agent` / `hermes_*` / `plugins.*` (the existing
  kernel/ltm gates stay the primary check; this one stays green next to it);
- the adapter tests never import real Hermes (stub ABCs only);
- inside `memrack_hermes` every Hermes import is lazy (inside a function) or
  import-guarded (inside a try block) so the package stays importable without
  a Hermes tree;
- the adapter imports no legacy monolith module (`memrack`, `backends`, ...),
  no third-party top-level package and calls no `print`;
- a clean interpreter with Hermes imports blocked can import the adapter and
  build a working provider.
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

import memrack_core

_PKG = Path(memrack_core.__file__).resolve().parent
_REPO = _PKG.parent
_ADAPTER = _REPO / "memrack_hermes"
_ADAPTER_TESTS = _REPO / "tests" / "adapter"

_HERMES_TOPS = ("agent", "hermes", "plugins")
_LEGACY_TOPS = {"memrack", "backends", "buffer", "config_schema", "cli"}


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _top_of_import(node: ast.AST) -> list[tuple[str, str]]:
    """[(top_level, full_module)] of absolute imports of one node."""
    out: list[tuple[str, str]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            out.append((alias.name.split(".")[0], alias.name))
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        out.append((node.module.split(".")[0], node.module))
    return out


def _is_hermes(top: str) -> bool:
    return top in ("agent", "plugins") or top.startswith("hermes")


def _hermes_imports(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        for top, full in _top_of_import(node):
            if _is_hermes(top):
                found.append((getattr(node, "lineno", 0), full))
    return found


def _all_imports(tree: ast.AST) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        for top, full in _top_of_import(node):
            out.append((getattr(node, "lineno", 0), top, full))
    return out


def _parents(tree: ast.AST) -> dict:
    parent: dict = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


def _guarded_or_lazy(node: ast.AST, parent: dict) -> bool:
    current = parent.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
        if isinstance(current, ast.Try) and current.handlers:
            return True
        current = parent.get(current)
    return False


def test_memrack_core_imports_no_hermes():
    for path in sorted(_PKG.rglob("*.py")):
        assert _hermes_imports(_parse(path)) == [], path


def test_adapter_tests_do_not_import_real_hermes():
    for path in sorted(_ADAPTER_TESTS.glob("*.py")):
        assert _hermes_imports(_parse(path)) == [], path


def test_adapter_hermes_imports_are_lazy_or_guarded():
    offenders = []
    for path in sorted(_ADAPTER.rglob("*.py")):
        tree = _parse(path)
        parent = _parents(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if any(_is_hermes(top) for top, _full in _top_of_import(node)):
                if not _guarded_or_lazy(node, parent):
                    offenders.append((str(path), node.lineno))
    assert offenders == []


def test_adapter_imports_no_legacy_and_no_third_party_top_level():
    allowed_third_party = {"yaml", "sqlite_vec"}  # lazy-only inside functions
    for path in sorted(_ADAPTER.rglob("*.py")):
        tree = _parse(path)
        parent = _parents(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for top, full in _top_of_import(node):
                assert top not in _LEGACY_TOPS, (path, full)
                if top in ("memrack_core", "memrack_hermes") or _is_hermes(top):
                    continue
                if top in allowed_third_party:
                    current = parent.get(node)
                    inside = False
                    while current is not None:
                        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            inside = True
                            break
                        current = parent.get(current)
                    assert inside, (path, full)
                    continue
                assert top in sys.stdlib_module_names, (path, full)


def test_adapter_calls_no_print():
    for path in sorted(_ADAPTER.rglob("*.py")):
        for node in ast.walk(_parse(path)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", (path, node.lineno)


def test_adapter_imports_without_hermes_and_still_works():
    """A clean interpreter with Hermes imports blocked can use the adapter."""
    code = r"""
import json, sys
from importlib.abc import MetaPathFinder

BLOCKED = ("agent", "plugins", "hermes_sdk", "hermes_cli", "hermes_constants")

class Block(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED or top.startswith("hermes"):
            raise ImportError("blocked hermes import: %s" % fullname)
        return None

sys.meta_path.insert(0, Block())

class Client:
    def __init__(self):
        self.calls = []
    @property
    def mode(self):
        return "embedded"
    @property
    def url(self):
        return None
    def search(self, req, **kw):
        self.calls.append(("search", kw))
        return {"query": "relay", "results": [{"backend": "base-db", "kind": "fact", "id": 1,
                "content": "relay listens on 443", "target": "t1", "score": 0.5, "rank": 1,
                "ts": "2026-11-06T01:25:16.123456Z", "hits": 0}]}
    def write(self, kind, content, **kw):
        self.calls.append(("write", kind, content))
        return {"status": "stored"}
    def get(self, target, **kw):
        return None
    def status(self):
        return {"mode": "embedded", "ok": True, "rack": {"cards": {}}}
    def close(self):
        self.calls.append(("close",))

import memrack_hermes
from memrack_hermes.provider import MemrackMemoryProvider
from memrack_hermes.context_engine import MemrackContextEngine

client = Client()
provider = MemrackMemoryProvider(client=client)
provider.initialize("s1")
assert provider.name == "memrack"
assert provider.is_available() is True
section = provider.prefetch("relay")
assert "relay listens on 443" in section
answer = json.loads(provider.handle_tool_call("memrack_write", {"content": "a fact"}))
assert answer["status"] == "stored"
engine = MemrackContextEngine(client)
engine.update_model("m", 1000)
assert engine.threshold_tokens == int(1000 * engine.threshold_percent)
print("OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "OK"


def test_plugin_manifest_declares_the_adapter():
    yaml = pytest.importorskip("yaml")
    manifest_path = _ADAPTER / "plugin.yaml"
    assert manifest_path.is_file()
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert manifest["name"] == "memrack_hermes"
    assert manifest["version"] == "0.13.0.dev0"
    assert manifest["description"]
    assert isinstance(manifest.get("capabilities"), list) and manifest["capabilities"]
    assert isinstance(manifest.get("hooks"), list)
    assert "on_session_end" in manifest["hooks"]
    assert "on_memory_write" in manifest["hooks"]
