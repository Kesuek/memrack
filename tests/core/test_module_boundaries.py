"""tests/core/test_module_boundaries.py — mechanical guard for memrack_core boundaries.

The declared architecture lives in `memrack_core/README.md` §2 (layers/import
laws), §3/§4 (ownership), §5 (new-module guide) and §6 (open deviations).
This module enforces it mechanically, beyond the kernel-only import test in
`tests/core/kernel/test_import_law.py` (which stays untouched):

1. Layer table (`LAYERS`): every `.py` under `memrack_core/` must be assigned a
   layer; an unknown new file/module or an import of an unknown target fails.
   Absolute AND relative imports are resolved (relative against the importing
   file's package) and checked against the per-layer allowance (`ALLOWED_IMPORTS`
   narrows README §2 beyond "downward": `wm` may only import kernel + itself).
   Upward imports are allowed only through the narrow, module-specific
   `IMPORT_EXCEPTIONS` documented in README §6 — never as a package-wide pass.
2. Private accesses at public module boundaries: `from memrack_core.x import _y`,
   attribute access on an imported module (`docking._mirror_tool_names`), and
   the clear foreign-state patterns (`x.pinboard._…`, `x.rack._…`,
   `.backends[...] =` outside the Rack owner). Allowlist is empty today.
3. Behavior guards a pure import test cannot see (context selection never
   searches, stale recall publishes nothing, automatic recall uses touch=False,
   explicit search never touches WM, maintenance skips ingest cleanly, optional
   flow steps can be omitted, ingest errors stay isolated).
4. Negative examples: tiny packages in `tmp_path` prove each check actually
   reports a violation (so the guard cannot rot silently). Nothing is written
   into the repository.
"""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

import memrack_core
from memrack_core.flows import automatic_recall, context_selection, explicit_search, maintenance
from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import SearchRequest
from memrack_core.ltm import search_flow
from memrack_core.ltm.cards import card_for_backend
from memrack_core.wm.ops import WmOps

_REPO = Path(memrack_core.__file__).resolve().parent.parent
_PKG = _REPO / "memrack_core"

# ─────────────────────────────────────────────────────────────────────────────
# 1. Layer table (README §2) — code, not a comment. A new module must be added
#    here (and in README §3) or the guard fails on purpose.
# ─────────────────────────────────────────────────────────────────────────────

LAYERS: dict[str, int] = {
    # L0 — kernel (stdlib only, shared by LTM + WM)
    "memrack_core": 0,
    "memrack_core.kernel": 0,
    "memrack_core.kernel.config": 0,
    "memrack_core.kernel.contracts": 0,
    "memrack_core.kernel.events": 0,
    "memrack_core.kernel.log": 0,
    "memrack_core.kernel.paths": 0,
    "memrack_core.kernel.telemetry": 0,
    # L1 — ltm (+ ltm/backends)
    "memrack_core.ltm": 1,
    "memrack_core.ltm.capabilities": 1,
    "memrack_core.ltm.cards": 1,
    "memrack_core.ltm.conformance": 1,
    "memrack_core.ltm.docking": 1,
    "memrack_core.ltm.executor": 1,
    "memrack_core.ltm.ingest": 1,
    "memrack_core.ltm.rack": 1,
    "memrack_core.ltm.registry": 1,
    "memrack_core.ltm.rrf": 1,
    "memrack_core.ltm.sdk": 1,
    "memrack_core.ltm.search_flow": 1,
    "memrack_core.ltm.write": 1,
    "memrack_core.ltm.backends": 1,
    "memrack_core.ltm.backends._catalog_proxy": 1,
    "memrack_core.ltm.backends.base_db": 1,
    "memrack_core.ltm.backends.state_epi": 1,
    "memrack_core.ltm.backends.vec": 1,
    "memrack_core.ltm.backends.wiki": 1,
    # L2 — wm (store-free, kernel-only)
    "memrack_core.wm": 2,
    "memrack_core.wm.ops": 2,
    "memrack_core.wm.pinboard": 2,
    "memrack_core.wm.recall": 2,
    "memrack_core.wm.recall_scheduler": 2,
    "memrack_core.wm.selection": 2,
    # L3 — flows (pure orchestrators)
    "memrack_core.flows": 3,
    "memrack_core.flows.automatic_recall": 3,
    "memrack_core.flows.context_selection": 3,
    "memrack_core.flows.explicit_search": 3,
    "memrack_core.flows.maintenance": 3,
    # L4 — interfaces (client + tools)
    "memrack_core.client": 4,
    "memrack_core.tools": 4,
    "memrack_core.tools.mirror": 4,
    "memrack_core.tools.namechain": 4,
    "memrack_core.tools.registry": 4,
}

# Per-layer allowance (README §2 table): target layers a module may import.
# Self-imports inside one package are always included; the hard edges are the
# absences (L0: only kernel, L2 wm: no ltm/L3/L4, L1 ltm: no wm/L3/L4/tools,
# L3 flows: no tools/client).
ALLOWED_IMPORTS: dict[int, set[int]] = {
    0: {0},
    1: {0, 1},
    2: {0, 2},
    3: {0, 1, 2, 3},
    4: {0, 1, 2, 3, 4},
}

# Upward imports that README §6 documents as open deviations. Keyed by
# (importer module, target module); module-specific — an exception may never
# name a package (checked in `test_import_exceptions_are_narrow_and_still_used`).
IMPORT_EXCEPTIONS: dict[tuple[str, str], str] = {
    # README §6 #1: catalog proxy delegates mirrored tool names to the shared chain.
    ("memrack_core.ltm.backends._catalog_proxy", "memrack_core.tools.mirror"): "README §6 #1",
    ("memrack_core.ltm.backends._catalog_proxy", "memrack_core.tools.namechain"): "README §6 #1",
    # README §6 #2: docking's private name helpers delegate to tools.namechain.
    ("memrack_core.ltm.docking", "memrack_core.tools.namechain"): "README §6 #2",
}

# Private accesses at public module boundaries that are accepted today. Empty:
# README §6 documents none. A new entry needs a reason referencing README §6.
PRIVATE_ACCESS_EXCEPTIONS: dict[tuple[str, str], str] = {}

# Owner module of the rack membership dict (README §4, only writer).
STATE_OWNER_MODULE = "memrack_core.ltm.rack"
_STATE_CONTAINERS = ("pinboard", "rack")


# ─────────────────────────────────────────────────────────────────────────────
# AST helpers (pure functions over files; also exercised by negative examples)
# ─────────────────────────────────────────────────────────────────────────────


def _module_name(path: Path, root: Path = _REPO) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _package_of(module: str, path: Path) -> str:
    if path.name == "__init__.py":
        return module
    return module.rpartition(".")[0]


def _resolve_relative(module: str, path: Path, level: int, target: str | None) -> str:
    """Resolve `from ..x import y` against the importing file's package."""
    base = _package_of(module, path)
    for _ in range(level - 1):
        base = base.rpartition(".")[0]
    return f"{base}.{target}" if target else base


def _import_targets(path: Path, module: str, known: set[str]) -> list[tuple[int, str, str]]:
    """Every memrack_core import as `(lineno, raw, target_module)`.

    Relative imports are resolved against the importing file's package. For a
    `from pkg import name` where `name` is a known submodule, only the
    submodule target is checked (the package base is just the path); when the
    import pulls symbols or a star, the package itself is checked too.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if not (name == "memrack_core" or name.startswith("memrack_core.")):
                    continue
                out.append((node.lineno, f"import {name}", name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, path, node.level, node.module)
            else:
                base = node.module or ""
            if not (base == "memrack_core" or base.startswith("memrack_core.")):
                continue
            subs: list[str] = []
            needs_base = False
            for alias in node.names:
                if alias.name == "*":
                    needs_base = True
                    continue
                sub = f"{base}.{alias.name}"
                if sub in known:
                    subs.append(sub)
                else:
                    needs_base = True
            targets = list(subs)
            if needs_base or not subs:
                targets.insert(0, base)
            raw = f"from {'.' * node.level}{node.module or ''} import ..."
            for target in targets:
                out.append((node.lineno, raw, target))
    return out


def _repo_files() -> dict[str, Path]:
    return {_module_name(path): path for path in sorted(_PKG.rglob("*.py"))}


def layer_violations(
    files: dict[str, Path],
    layers: dict[str, int] | None = None,
    exceptions: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """All layer-table violations for a module inventory (list of messages)."""
    layers = LAYERS if layers is None else layers
    exceptions = IMPORT_EXCEPTIONS if exceptions is None else exceptions
    known = set(layers)
    problems: list[str] = []
    for module, path in sorted(files.items()):
        if module not in layers:
            problems.append(
                f"{module}: module not in LAYERS — register it in "
                "memrack_core/README.md §3 and in the layer table"
            )
            continue
        source_layer = layers[module]
        for lineno, raw, target in _import_targets(path, module, known):
            if target not in layers:
                problems.append(
                    f"{module}:{lineno}: {raw}: target {target} is not in LAYERS"
                )
                continue
            target_layer = layers[target]
            if target_layer in ALLOWED_IMPORTS[source_layer]:
                continue
            if (module, target) in exceptions:
                continue
            problems.append(
                f"{module}:{lineno}: L{source_layer} must not import "
                f"L{target_layer} target {target} ({raw})"
            )
    return problems


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def private_access_violations(
    files: dict[str, Path],
    *,
    known: set[str] | None = None,
    exceptions: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """Private imports / private attributes on memrack_core module boundaries."""
    known = set(files) if known is None else known
    exceptions = PRIVATE_ACCESS_EXCEPTIONS if exceptions is None else exceptions
    problems: list[str] = []
    for module, path in sorted(files.items()):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        my_package = _package_of(module, path)

        # Names bound to an imported memrack_core module (for `mod._x` checks).
        bound: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname and alias.name in known:
                        bound[alias.asname] = alias.name
                    elif not alias.asname:
                        top = alias.name.split(".")[0]
                        if top in known:
                            bound[top] = top
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = _resolve_relative(module, path, node.level, node.module)
                else:
                    base = node.module or ""
                if not base:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{base}.{alias.name}"
                    if candidate in known:
                        bound[alias.asname or alias.name] = candidate

        # (a) `from memrack_core.x import _private`.
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                base = _resolve_relative(module, path, node.level, node.module)
            else:
                base = node.module or ""
            if not base:
                continue
            for alias in node.names:
                if alias.name == "*" or not _is_private(alias.name):
                    continue
                candidate = f"{base}.{alias.name}"
                if candidate in known and candidate.rpartition(".")[0] == my_package:
                    # own-package helper module (`from . import _catalog_proxy`)
                    continue
                if (module, candidate) in exceptions:
                    continue
                problems.append(
                    f"{module}:{node.lineno}: private from-import {candidate} "
                    f"from module boundary {base}"
                )

        # (b) `mod._private` attribute access on an imported module.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            parts: list[str] = []
            current: ast.AST = node
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if not isinstance(current, ast.Name) or current.id not in bound:
                continue
            parts.reverse()
            resolved = bound[current.id]
            for attr in parts:
                candidate = f"{resolved}.{attr}"
                if candidate in known:
                    resolved = candidate
                    continue
                if _is_private(attr):
                    target = f"{resolved}.{attr}"
                    if (module, target) in exceptions:
                        break
                    problems.append(
                        f"{module}:{node.lineno}: private attribute access "
                        f"{target} on imported module"
                    )
                break
    return problems


def state_access_violations(files: dict[str, Path]) -> list[str]:
    """Foreign state-dict / private-container patterns (README §4 ownership)."""
    problems: list[str] = []
    for module, path in sorted(files.items()):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and _is_private(node.attr):
                parent = node.value
                if isinstance(parent, ast.Attribute) and parent.attr in _STATE_CONTAINERS:
                    problems.append(
                        f"{module}:{node.lineno}: direct foreign state access "
                        f"{parent.attr}.{node.attr} (use the owner's public operation)"
                    )
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not isinstance(target, ast.Subscript):
                        continue
                    holder = target.value
                    if (
                        isinstance(holder, ast.Attribute)
                        and holder.attr == "backends"
                        and module != STATE_OWNER_MODULE
                    ):
                        problems.append(
                            f"{module}:{node.lineno}: .backends[...] written outside "
                            f"{STATE_OWNER_MODULE}"
                        )
    return problems


def _top_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tops: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops.add(node.module.split(".")[0])
    return tops


def _is_hermes_top(top: str) -> bool:
    return top in ("agent", "plugins") or top.startswith("hermes")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Layer table guards (real tree)
# ─────────────────────────────────────────────────────────────────────────────


def test_every_module_has_a_layer():
    files = _repo_files()
    assert files, "memrack_core package has modules"
    missing = sorted(set(files) - set(LAYERS))
    stale = sorted(set(LAYERS) - set(files))
    assert not missing, f"modules without a layer entry: {missing}"
    assert not stale, f"layer table entries without a module: {stale}"


def test_imports_follow_the_layer_table():
    problems = layer_violations(_repo_files(), LAYERS, IMPORT_EXCEPTIONS)
    assert problems == [], "layer violations:\n" + "\n".join(problems)


def test_import_exceptions_are_narrow_and_still_used():
    files = _repo_files()
    used: set[tuple[str, str]] = set()
    for module, path in files.items():
        if module not in LAYERS:
            continue
        for _lineno, _raw, target in _import_targets(path, module, set(LAYERS)):
            if (module, target) in IMPORT_EXCEPTIONS:
                used.add((module, target))
    assert used == set(IMPORT_EXCEPTIONS), (
        f"stale import exceptions: {sorted(set(IMPORT_EXCEPTIONS) - used)}"
    )
    for importer, target in IMPORT_EXCEPTIONS:
        reason = IMPORT_EXCEPTIONS[(importer, target)]
        assert reason.startswith("README §6"), f"exception {importer}->{target} needs a README §6 reference"
        assert importer in LAYERS and target in LAYERS
        assert LAYERS[target] not in ALLOWED_IMPORTS[LAYERS[importer]], (
            f"exception {importer}->{target} is unnecessary"
        )
        assert not any(
            other != target and other.startswith(target + ".") for other in LAYERS
        ), f"exception target {target} is a package — name one module only"


def test_kernel_imports_nothing_from_higher_layers():
    known = set(LAYERS)
    for module, path in _repo_files().items():
        if LAYERS.get(module) != 0:
            continue
        for lineno, raw, target in _import_targets(path, module, known):
            assert LAYERS.get(target) == 0, f"{module}:{lineno}: {raw} -> {target}"


def test_wm_imports_only_kernel_and_wm():
    known = set(LAYERS)
    wm_modules = [m for m, layer in LAYERS.items() if layer == 2]
    assert wm_modules
    for module in wm_modules:
        for lineno, raw, target in _import_targets(_repo_files()[module], module, known):
            assert target.startswith(("memrack_core.kernel", "memrack_core.wm")), (
                f"{module}:{lineno}: wm must import only kernel/wm, got {raw} -> {target}"
            )


def test_ltm_never_imports_wm_flows_client_or_tools():
    known = set(LAYERS)
    ltm_modules = [m for m, layer in LAYERS.items() if layer == 1]
    assert ltm_modules
    for module in ltm_modules:
        for lineno, raw, target in _import_targets(_repo_files()[module], module, known):
            if target.startswith(
                ("memrack_core.wm", "memrack_core.flows", "memrack_core.client")
            ):
                raise AssertionError(f"{module}:{lineno}: ltm imports {raw} -> {target}")
            if target == "memrack_core.tools" or target.startswith("memrack_core.tools."):
                assert (module, target) in IMPORT_EXCEPTIONS, (
                    f"{module}:{lineno}: ltm imports tools without a README §6 exception: {target}"
                )


def test_flows_never_import_tools_or_client():
    known = set(LAYERS)
    flow_modules = [m for m, layer in LAYERS.items() if layer == 3]
    assert flow_modules
    for module in flow_modules:
        for lineno, raw, target in _import_targets(_repo_files()[module], module, known):
            assert not target.startswith(("memrack_core.tools", "memrack_core.client")), (
                f"{module}:{lineno}: flows must not import {raw} -> {target}"
            )
            assert target != "memrack_core.ltm.backends" and not target.startswith(
                "memrack_core.ltm.backends."
            ), f"{module}:{lineno}: flows must not reach backend internals ({target})"


def test_only_memrack_hermes_may_import_hermes():
    allowed_root = _REPO / "memrack_hermes"
    for root in (_PKG, _REPO / "daemon", allowed_root):
        assert root.is_dir(), root
        for path in sorted(root.rglob("*.py")):
            for top in _top_imports(path):
                if _is_hermes_top(top):
                    assert allowed_root in path.parents, (
                        f"{path}: Hermes import {top} outside memrack_hermes"
                    )


def test_memrack_core_imports_no_agent_hermes_or_plugins():
    for path in sorted(_PKG.rglob("*.py")):
        bad = {top for top in _top_imports(path) if _is_hermes_top(top)}
        assert not bad, f"{path}: forbidden host imports {sorted(bad)}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Private accesses at public module boundaries (README §1, §4)
# ─────────────────────────────────────────────────────────────────────────────


def test_no_private_accesses_at_module_boundaries():
    problems = private_access_violations(
        _repo_files(), known=set(LAYERS), exceptions=PRIVATE_ACCESS_EXCEPTIONS
    )
    assert problems == [], "private boundary accesses:\n" + "\n".join(problems)


def test_private_access_allowlist_is_empty_or_justified():
    for (module, target), reason in PRIVATE_ACCESS_EXCEPTIONS.items():
        assert reason.startswith("README §6"), (module, target, reason)
        assert module in LAYERS
        assert not any(
            other != target and other.startswith(target + ".") for other in LAYERS
        ), f"private exception {target} names a package"


def test_no_direct_foreign_state_access():
    problems = state_access_violations(_repo_files())
    assert problems == [], "foreign state access:\n" + "\n".join(problems)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Behavior guards (what an import test cannot see)
# ─────────────────────────────────────────────────────────────────────────────


class _FakeBackend:
    def __init__(self, name="base-db", modes=("fts",), *, hits=None):
        self.name = name
        self.search_modes = tuple(modes)
        self._hits = hits or {}
        self.calls = []
        self.touched = []

    def card_modes(self):
        return tuple(self.search_modes)

    def search(self, query, mode, k, session_id=""):
        self.calls.append((mode, query, k))
        return [dict(hit) for hit in self._hits.get(mode, [])]

    def touch(self, ids):
        self.touched.append(list(ids))


class _FakeRack:
    def __init__(self, backends):
        self.backends = dict(backends)
        self.cards = {name: card_for_backend(be) for name, be in backends.items()}


class _StrictRack:
    """Rack without any WM object; touching an unexpected attribute fails."""

    def __init__(self, backends):
        self.backends = dict(backends)
        self.cards = {name: card_for_backend(be) for name, be in backends.items()}

    def __getattr__(self, name):
        if name == "_snapshot":
            raise AttributeError(name)
        raise AssertionError(f"explicit_search touched rack.{name}")


class _RecordingDispatcher:
    def __init__(self):
        self.calls = []

    def request(
        self,
        session_id,
        epoch_expected,
        query,
        candidates,
        on_result=None,
        *,
        limit=None,
        epoch_ok=None,
    ):
        self.calls.append((session_id, epoch_expected, query, list(candidates), limit))
        return {}


def _hit(backend="base-db", target="t1", *, hid=1, content="relay port 443", score=0.9):
    return {
        "backend": backend,
        "kind": "fact",
        "id": hid,
        "content": content,
        "target": target,
        "score": score,
        "rank": 1,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }


def _ltm_modules_bound_by(module) -> list[str]:
    return [
        value.__name__
        for value in vars(module).values()
        if isinstance(value, types.ModuleType)
        and value.__name__.startswith("memrack_core.ltm")
    ]


def _ltm_objects_reachable_from(wm: WmOps) -> list[tuple[str, str, str]]:
    owners = {"wm": wm, "pinboard": wm.pinboard, "recall_engine": wm.recall_engine}
    found = []
    for owner_name, owner in owners.items():
        for attr, value in vars(owner).items():
            module = getattr(type(value), "__module__", "") or ""
            if module.startswith("memrack_core.ltm"):
                found.append((owner_name, attr, module))
    return found


def test_context_selection_triggers_no_search_and_touches_no_ltm(monkeypatch):
    telemetry.reset("wm")
    try:
        calls = []

        def spy_search(query):
            calls.append(("search", query))
            return [_hit(target="never")]

        def spy_vec(query):
            calls.append(("vec", query))
            return [_hit(target="never-vec")]

        wm = WmOps(search_fn=spy_search, vec_fn=spy_vec)
        wm.publish([_hit(target="t1", content="relay port 443")], query="relay")

        def boom(*args, **kwargs):
            raise AssertionError("context selection must not run an LTM search")

        monkeypatch.setattr(search_flow, "explicit_search", boom)
        monkeypatch.setattr(search_flow, "cache_scope", boom)

        out = context_selection.run(wm)

        assert calls == []
        assert [pin["ref"] for pin in out["selected"]] == ["base-db:t1"]
        assert not any(
            target.startswith("memrack_core.ltm")
            for _lineno, _raw, target in _import_targets(
                _PKG / "flows" / "context_selection.py",
                "memrack_core.flows.context_selection",
                set(LAYERS),
            )
        )
        assert _ltm_modules_bound_by(context_selection) == []
        assert _ltm_objects_reachable_from(wm) == []
    finally:
        telemetry.reset("wm")


def test_stale_recall_publishes_nothing_and_counts_stale():
    telemetry.reset("wm")
    try:
        wm = WmOps()
        wm.publish([_hit(target="keep", content="relay port 443")], query="relay")
        before = [(pin.ref, pin.activation, pin.content) for pin in wm.snapshot()]

        def late_search(query):
            wm.recall_engine.bump()  # a newer generation starts while the search runs
            return [_hit(target="late", content="late hit")]

        result = wm.recall("relay port", search_fn=late_search)

        assert result["stale"] is True
        assert result["hits"] == []
        assert [(pin.ref, pin.activation, pin.content) for pin in wm.snapshot()] == before
        assert wm.pinboard.get("base-db:late") is None
        assert telemetry.value("wm.recall.stale") == 1.0
    finally:
        telemetry.reset("wm")


def test_automatic_recall_default_search_uses_touch_false(monkeypatch):
    seen = {}

    def fake_explicit_search(backends, cards, req, *, budget_s=2.0, max_workers=8, touch=True):
        seen.update(
            backends=sorted(backends),
            cards=sorted(cards),
            limit=req.limit,
            touch=touch,
        )
        return {"query": req.query, "results": [_hit(target="t1")]}

    monkeypatch.setattr(search_flow, "explicit_search", fake_explicit_search)
    rack = _FakeRack({"base-db": _FakeBackend("base-db", ("fts",))})
    wm = WmOps()

    out = automatic_recall.run(rack, wm, "relay port", limit=2)

    assert seen == {
        "backends": ["base-db"],
        "cards": ["base-db"],
        "limit": 2,
        "touch": False,
    }
    assert out["stale"] is False
    assert [pin.ref for pin in wm.snapshot()] == ["base-db:t1"]


def test_explicit_search_imports_no_wm_and_runs_without_wm_objects(monkeypatch):
    telemetry.reset("ltm")
    try:
        source = _PKG / "flows" / "explicit_search.py"
        targets = [
            target
            for _lineno, _raw, target in _import_targets(
                source, "memrack_core.flows.explicit_search", set(LAYERS)
            )
        ]
        assert not any(
            target == "memrack_core.wm" or target.startswith("memrack_core.wm.")
            for target in targets
        )

        def no_wm(*args, **kwargs):
            raise AssertionError("explicit search must not touch working memory")

        for name in ("select", "publish", "recall", "advance_turn", "snapshot", "reset"):
            monkeypatch.setattr(WmOps, name, no_wm)

        backend = _FakeBackend("base-db", ("fts",), hits={"fts": [_hit(target="t1", hid=4)]})
        rack = _StrictRack({"base-db": backend})

        out = explicit_search.run(rack, SearchRequest(query="relay port"))

        assert out["error"] is None and out["error_kind"] is None
        assert [hit["target"] for hit in out["results"]] == ["t1"]
        assert backend.touched == [[4]]  # explicit search still writes heat
    finally:
        telemetry.reset("ltm")


def test_maintenance_without_ingest_fn_skips_ingest_and_refresh():
    telemetry.reset("wm")
    try:
        wm = WmOps()
        wm.publish([_hit(target="t1", content="relay port 443")], query="relay")

        out = maintenance.run(wm)

        assert out["ingest"] == {"ran": False, "ok": None, "error": None, "result": None}
        assert out["refresh"] is None
        assert out["turn"] == 1
        assert out["decay"]["size"] == 1
    finally:
        telemetry.reset("wm")


def test_maintenance_order_and_ingest_error_isolation():
    telemetry.reset("wm")
    try:
        wm = WmOps()
        wm.publish([_hit(target="t1", content="relay port 443")], query="relay")

        def broken_ingest():
            raise RuntimeError("ingest backend offline")

        out = maintenance.run(
            wm,
            turn_result={"hits": [_hit(target="t2", hid=2, content="fresh content")]},
            ingest_fn=broken_ingest,
        )

        assert out["ingest"]["ran"] is True
        assert out["ingest"]["ok"] is False
        assert "ingest backend offline" in out["ingest"]["error"]
        assert out["turn"] == 1
        assert out["refresh"] == {"added": 1, "refreshed": 0, "size": 2}
        pins = {pin.ref: pin for pin in wm.snapshot()}
        assert pins["base-db:t1"].activation == wm.pinboard.max_score - 1  # decay first
        assert pins["base-db:t2"].activation == wm.pinboard.max_score  # then fresh hit
    finally:
        telemetry.reset("wm")


def test_automatic_recall_dispatcher_is_an_optional_step():
    telemetry.reset("wm")
    try:
        wm = WmOps()
        sync = automatic_recall.run(None, wm, "relay", search_fn=lambda query: [_hit(target="t1")])
        assert sync["stale"] is False
        assert "dispatched" not in sync
        assert [pin.ref for pin in wm.snapshot()] == ["base-db:t1"]

        dispatcher = _RecordingDispatcher()
        async_out = automatic_recall.run(None, wm, "relay", dispatcher=dispatcher)
        assert dispatcher.calls == []
        assert async_out["dispatched"] == {}
        assert async_out["stale"] is False
    finally:
        telemetry.reset("wm")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Negative examples — temporary mini packages in tmp_path prove each check
#    reports violations (never written into the repository).
# ─────────────────────────────────────────────────────────────────────────────


def _write_pkg(tmp_path: Path, files: dict[str, str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for rel, source in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        out[_module_name(path, tmp_path)] = path
    return out


def test_negative_import_from_higher_layer_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {"memrack_core/kernel/contracts.py": "from memrack_core.wm.ops import WmOps\n"},
    )
    problems = layer_violations(files, LAYERS, IMPORT_EXCEPTIONS)
    assert len(problems) == 1
    assert "memrack_core.kernel.contracts" in problems[0]
    assert "memrack_core.wm.ops" in problems[0]


def test_negative_wm_importing_ltm_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {"memrack_core/wm/ops.py": "from memrack_core.ltm.cards import card_for_backend\n"},
    )
    problems = layer_violations(files, LAYERS, IMPORT_EXCEPTIONS)
    assert len(problems) == 1
    assert "memrack_core.wm.ops" in problems[0]
    assert "memrack_core.ltm.cards" in problems[0]


def test_negative_relative_import_breaking_the_layer_rule_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/wm/ops.py": "from ..ltm.sdk import MemrackBackend\n",
            "memrack_core/wm/recall.py": "from ..kernel import log\n",  # legal control
        },
    )
    problems = layer_violations(files, LAYERS, IMPORT_EXCEPTIONS)
    assert len(problems) == 1
    assert "memrack_core.wm.ops" in problems[0]
    assert "memrack_core.ltm.sdk" in problems[0]


def test_negative_unclassified_module_is_reported(tmp_path):
    files = _write_pkg(tmp_path, {"memrack_core/wm/brand_new.py": "VALUE = 1\n"})
    problems = layer_violations(files, LAYERS, IMPORT_EXCEPTIONS)
    assert len(problems) == 1
    assert "memrack_core.wm.brand_new" in problems[0]


def test_negative_unknown_import_target_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {"memrack_core/kernel/log.py": "from memrack_core.mystery import thing\n"},
    )
    problems = layer_violations(files, LAYERS, IMPORT_EXCEPTIONS)
    assert len(problems) == 1
    assert "memrack_core.mystery" in problems[0]


def test_negative_private_from_import_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {"memrack_core/client.py": "from memrack_core.ltm.docking import _mirror_tool_names\n"},
    )
    problems = private_access_violations(files, known=set(LAYERS))
    assert len(problems) == 1
    assert "memrack_core.ltm.docking._mirror_tool_names" in problems[0]


def test_private_import_inside_the_own_package_is_not_a_violation(tmp_path):
    files = _write_pkg(
        tmp_path,
        {"memrack_core/ltm/backends/__init__.py": "from . import _catalog_proxy\n"},
    )
    assert private_access_violations(files, known=set(LAYERS)) == []


def test_negative_private_attribute_access_on_imported_module_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/client.py": (
                "from memrack_core.ltm import docking\n\n"
                "def names(tools):\n"
                "    return docking._mirror_tool_names('p', tools)\n"
            ),
        },
    )
    problems = private_access_violations(files, known=set(LAYERS))
    assert len(problems) == 1
    assert "memrack_core.ltm.docking._mirror_tool_names" in problems[0]


def test_negative_private_attribute_on_aliased_dotted_module_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/client.py": (
                "import memrack_core.ltm.docking as d\n\n"
                "def names(tools):\n"
                "    return d._mirror_tool_names('p', tools)\n"
            ),
        },
    )
    problems = private_access_violations(files, known=set(LAYERS))
    assert len(problems) == 1
    assert "_mirror_tool_names" in problems[0]


def test_public_attribute_access_on_imported_module_is_not_a_violation(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/client.py": (
                "from memrack_core.ltm import docking\n\n"
                "def call(provider):\n"
                "    return docking.dock(provider)\n"
            ),
        },
    )
    assert private_access_violations(files, known=set(LAYERS)) == []


def test_negative_foreign_state_dict_access_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/flows/maintenance.py": (
                "def tamper(wm):\n"
                "    wm.pinboard._pins.clear()\n"
            ),
        },
    )
    problems = state_access_violations(files)
    assert len(problems) == 1
    assert "pinboard._pins" in problems[0]


def test_negative_rack_private_attribute_access_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/flows/maintenance.py": (
                "def peek(ctx):\n"
                "    return ctx.rack._snapshot()\n"
            ),
        },
    )
    problems = state_access_violations(files)
    assert len(problems) == 1
    assert "rack._snapshot" in problems[0]


def test_negative_rack_backends_write_outside_the_owner_is_reported(tmp_path):
    files = _write_pkg(
        tmp_path,
        {
            "memrack_core/flows/maintenance.py": (
                "def tamper(rack, backend):\n"
                "    rack.backends['x'] = backend\n"
            ),
            # owner module control: the rack itself may write its map
            "memrack_core/ltm/rack.py": (
                "def own(self, name, backend):\n"
                "    self.backends[name] = backend\n"
            ),
        },
    )
    problems = state_access_violations(files)
    assert len(problems) == 1
    assert "memrack_core.flows.maintenance" in problems[0]
