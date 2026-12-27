"""registry.py — backend discovery: built-in modules plus docked manifests.

Built-ins are code-first modules in the built-in backends directory (each
exposes `export_backend()`). Docked backends live under
`<home>/plugins/memrack/backends.d/`: a manifest file is the card and points at
its module, `disabled-` parks an entry without deleting it, and library files
with a leading underscore (shared adapters) are never loaded as standalone
backends. A module referenced by a manifest is loaded through that manifest
only (two-pass discovery, never double-loaded). An orphan generated dock shim
(no card references it) is reported as a load error instead of resurrecting a
provider as a legacy drop-in.

Returns `(backends, load_errors)`; one bad entry never kills the rack.
PyYAML is imported lazily inside the manifest loader.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .docking import docked_dir, is_generated_shim

__all__ = ["discover_backends", "docked_dir"]

_REQUIRED_CALLABLES = (
    "initialize",
    "on_turn",
    "on_memory_write",
    "on_session_end",
    "prefetch",
    "system_prompt_block",
    "shutdown",
)


def _ensure_backend(obj: Any, origin: str) -> Any:
    missing = [
        name for name in _REQUIRED_CALLABLES if not callable(getattr(obj, name, None))
    ]
    if missing:
        raise TypeError(
            "backend %r misses: %s" % (origin, ", ".join(missing))
        )
    name = getattr(obj, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise TypeError("backend %r misses a name" % origin)
    dyn = getattr(obj, "card_modes", None)
    modes = tuple(dyn()) if callable(dyn) else tuple(getattr(obj, "search_modes", ()) or ())
    if modes and not callable(getattr(obj, "search", None)):
        raise TypeError(
            "backend %r claims search=%r without a search method" % (origin, modes)
        )
    return obj


def _package_module_name(path: Path) -> str | None:
    """Dotted module name when the file lives inside the memrack_core package.

    Package-internal modules may use relative imports, so they load through
    normal import semantics; external dock files load by file location.
    """
    try:
        import memrack_core

        root = Path(memrack_core.__file__).resolve().parent
        relative = path.resolve().relative_to(root)
    except (ImportError, ValueError, OSError):
        return None
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return None
    return ".".join(["memrack_core", *parts])


def load_backend_file(path: Path) -> Any:
    """Load one backend module; contract: the module exposes `export_backend()`."""
    path = Path(path)
    dotted = _package_module_name(path)
    if dotted is not None:
        module = importlib.import_module(dotted)
    else:
        spec = importlib.util.spec_from_file_location(
            "memrack_backend_%s" % path.stem.replace("-", "_"), path
        )
        if spec is None or spec.loader is None:
            raise ImportError("no loader for %s" % path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    factory = getattr(module, "export_backend", None)
    if not callable(factory):
        raise TypeError("module %s misses export_backend()" % path.name)
    return _ensure_backend(factory(), origin=path.name)


def _manifest_module_path(manifest_path: Path, manifest: Mapping[str, Any]) -> Path:
    module = manifest.get("module")
    if not isinstance(module, str) or not module.strip():
        raise TypeError("manifest %s misses its module field" % manifest_path.name)
    module_path = Path(module.strip())
    if not module_path.is_absolute():
        module_path = manifest_path.parent / module_path
    if not module_path.is_file():
        raise FileNotFoundError(
            "manifest %s points to missing module %s" % (manifest_path.name, module_path)
        )
    return module_path


def load_manifest(path: Path) -> Any:
    """Load a docked backend through its manifest card."""
    path = Path(path)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("docked manifests need pyyaml: %s" % exc) from exc
    manifest = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest %s carries no mapping" % path.name)
    name = manifest.get("name")
    if not isinstance(name, str) or not name.strip():
        raise TypeError("manifest %s misses a name" % path.name)
    module_path = _manifest_module_path(path, manifest)
    backend = load_backend_file(module_path)
    if backend.name != name:
        raise TypeError(
            "manifest %r names backend %r but code says %r"
            % (path.name, name, backend.name)
        )
    claims = manifest.get("search") or ()
    if claims and not callable(getattr(backend, "search", None)):
        raise TypeError(
            "manifest %s claims search=%r but the code ships no search method"
            % (path.name, list(claims))
        )
    backend.manifest = dict(manifest)
    backend.manifest_file = path.name
    return backend


def _referenced_modules(dock: Path) -> set[Path]:
    """Pass 0: module files referenced by any manifest (never loaded twice)."""
    referenced: set[Path] = set()
    if not dock.is_dir():
        return referenced
    manifests = sorted(list(dock.glob("*.yaml")) + list(dock.glob("*.yml")))
    for manifest_path in manifests:
        try:
            import yaml

            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            if not isinstance(manifest, Mapping):
                continue
            module = manifest.get("module")
            if not isinstance(module, str) or not module.strip():
                continue
            module_path = Path(module.strip())
            if not module_path.is_absolute():
                module_path = manifest_path.parent / module_path
            referenced.add(module_path.resolve())
        except Exception:
            continue  # unparseable manifests surface as load errors in the main pass
    return referenced


def discover_backends(
    hermes_home=None,
    *,
    builtin_dir=None,
    enabled_builtins=None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Discover built-in and docked backends; return `(backends, load_errors)`."""
    backends: dict[str, Any] = {}
    errors: list[dict[str, str]] = []
    dock = docked_dir(hermes_home)
    builtin_root = (
        Path(builtin_dir)
        if builtin_dir is not None
        else Path(__file__).resolve().parent / "backends"
    )
    candidates: list[tuple[Path, bool]] = []
    if builtin_root.is_dir():
        candidates.extend((p, False) for p in sorted(builtin_root.glob("*.py")))
    if dock.is_dir():
        docked_files = (
            sorted(dock.glob("*.yaml"))
            + sorted(dock.glob("*.yml"))
            + sorted(dock.glob("*.py"))
        )
        candidates.extend((p, True) for p in docked_files)
    referenced = _referenced_modules(dock)
    for path, from_dock in candidates:
        if path.name.startswith("_") or path.name.startswith("disabled-"):
            continue
        try:
            if path.suffix in (".yaml", ".yml"):
                backend = load_manifest(path)
            else:
                if path.resolve() in referenced:
                    continue  # belongs to a manifest — its backend loads there
                if from_dock and is_generated_shim(path):
                    errors.append(
                        {
                            "file": path.name,
                            "error": "orphan generated dock shim ignored — no "
                                     "card references it (the card was removed; "
                                     "the shim does not load as a legacy drop-in)",
                        }
                    )
                    continue
                backend = load_backend_file(path)
            if from_dock:
                backend.built_in = False
                backend.docked_file = True
            if backend.name in backends:
                errors.append(
                    {
                        "file": path.name,
                        "error": "duplicate backend name %r" % backend.name,
                    }
                )
                continue
            if (
                not from_dock
                and enabled_builtins is not None
                and backend.name not in tuple(enabled_builtins)
            ):
                continue  # parked (not enabled), not an error
            backends[backend.name] = backend
        except Exception as exc:
            errors.append(
                {
                    "file": path.name,
                    "error": "%s: %s" % (type(exc).__name__, exc),
                }
            )
    return backends, errors
