"""conformance.py — one code path validates the backend docking contract.

Used by tests, the registry and the standalone runner
(`python -m memrack_core.ltm.conformance <backend.py> [home]`).

Checks: required surface, card-delivery law (a card never promises more modes
than the backend delivers), mirrored tool-name collisions, and contract probes
for write/get/put/ingest that run only when the method exists. Probe errors
are isolated: one exploding probe never hides the findings of the others.
PyYAML is imported lazily inside the sidecar-manifest helper.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .cards import card_for_backend

__all__ = ["assert_conformant", "check_backend", "main", "run"]

REQUIRED_CALLABLES = (
    "initialize",
    "on_turn",
    "on_memory_write",
    "on_session_end",
    "prefetch",
    "system_prompt_block",
    "shutdown",
)

_WRITE_STATUSES = ("stored", "duplicate")
_PUT_FIRST_STATUSES = ("created", "written")
_INGEST_STATUSES = ("ingested", "queued", "running")
_INGEST_REQUIRED = ("status", "source_ref", "chunks_total", "chunks_done")
_WRITE_PROBE_TEXT = "conformance probe fact about the memory rack"
_INGEST_PROBE_REF = "conformance/probe.md"
_PUT_PROBE_TARGET = "conformance-probe.md"


def _err(errors, key, message, **kv):
    entry = {"kind": key, "error": message}
    entry.update(kv)
    errors.append(entry)
    return entry


def _schema_name(schema):
    if not isinstance(schema, Mapping):
        return None
    function = schema.get("function")
    if isinstance(function, Mapping) and function.get("name"):
        return str(function["name"])
    name = schema.get("name")
    return str(name) if name else None


# ── contract probes (only run when the method exists) ───────────────────────


def _probe_write(obj, errors, state) -> None:
    writer = getattr(obj, "write", None)
    if not callable(writer):
        return
    first = writer("explicit", _WRITE_PROBE_TEXT)
    if not isinstance(first, Mapping):
        _err(errors, "write-probe", "write must return a dict")
        return
    status = first.get("status")
    if status not in _WRITE_STATUSES:
        _err(
            errors,
            "write-probe",
            "write status %r not in %s" % (status, list(_WRITE_STATUSES)),
        )
        return
    target = first.get("target")
    if not target:
        _err(errors, "write-probe", "write result carries no target")
        return
    second = writer("explicit", _WRITE_PROBE_TEXT)
    if not isinstance(second, Mapping):
        _err(errors, "write-probe", "second write must return a dict")
    else:
        if second.get("status") not in _WRITE_STATUSES:
            _err(
                errors,
                "write-probe",
                "second write status %r not in %s"
                % (second.get("status"), list(_WRITE_STATUSES)),
            )
        if second.get("target") != target:
            _err(
                errors,
                "idempotence",
                "same content produced a different target: %r != %r"
                % (second.get("target"), target),
            )
        if second.get("status") != "duplicate":
            _err(
                errors,
                "idempotence",
                "second write status %r is not duplicate"
                % (second.get("status"),),
            )
        if first.get("id") is not None and second.get("id") is not None:
            if first.get("id") != second.get("id"):
                _err(errors, "idempotence", "same content produced different ids")
    try:
        writer("explicit", "   ")
    except ValueError:
        pass
    except Exception as exc:
        _err(
            errors,
            "write-probe",
            "empty content raised %s instead of ValueError" % type(exc).__name__,
        )
    else:
        _err(
            errors,
            "write-probe",
            "empty content was accepted (contract: ValueError)",
        )
    state["write_target"] = target
    state["write_content"] = _WRITE_PROBE_TEXT


def _probe_get(obj, errors, state) -> None:
    getter = getattr(obj, "get", None)
    if not callable(getter):
        return
    missing = getter("conformance-missing-target-xyz")
    if missing is not None:
        _err(
            errors,
            "get-probe",
            "get on a missing target returned %r instead of None" % (missing,),
        )
    target = state.get("write_target")
    if not target:
        return
    doc = getter(target)
    if not isinstance(doc, Mapping):
        _err(errors, "get-probe", "get(%r) did not return a dict" % (target,))
        return
    for key in ("target", "kind", "content", "rev"):
        if key not in doc:
            _err(errors, "get-probe", "get result misses %r" % key)
    if str(doc.get("target") or "") != str(target):
        _err(
            errors,
            "get-probe",
            "get(%r) returned target %r" % (target, doc.get("target")),
        )
    if not str(doc.get("content") or "").strip():
        _err(errors, "get-probe", "get(%r) returned no content" % (target,))


def _probe_put(obj, errors, state) -> None:
    putter = getattr(obj, "put", None)
    if not callable(putter):
        return
    first = putter(_PUT_PROBE_TARGET, "conformance page probe\n")
    if not isinstance(first, Mapping):
        _err(errors, "put-probe", "put must return a dict")
        return
    if first.get("status") not in _PUT_FIRST_STATUSES:
        _err(
            errors,
            "put-probe",
            "put status %r not in %s" % (first.get("status"), list(_PUT_FIRST_STATUSES)),
        )
        return
    if not first.get("rev"):
        _err(errors, "put-probe", "put result carries no rev")
        return
    second = putter(
        _PUT_PROBE_TARGET, "conformance page probe v2\n", base_rev=first.get("rev")
    )
    if not isinstance(second, Mapping):
        _err(errors, "put-probe", "second put must return a dict")
    elif second.get("status") not in _PUT_FIRST_STATUSES:
        _err(
            errors,
            "put-probe",
            "second put status %r not in %s"
            % (second.get("status"), list(_PUT_FIRST_STATUSES)),
        )
    stale = putter(_PUT_PROBE_TARGET, "stale", base_rev="conformance-stale-rev")
    if not isinstance(stale, Mapping):
        _err(errors, "put-probe", "stale put must return a dict")
    elif stale.get("status") != "conflict":
        _err(
            errors,
            "put-probe",
            "stale base_rev must return conflict, got %r" % (stale.get("status"),),
        )


def _probe_ingest(obj, errors, state) -> None:
    adder = getattr(obj, "add_source", None)
    if not callable(adder):
        return
    result = adder(_INGEST_PROBE_REF, text="conformance ingest probe source text\n")
    if not isinstance(result, Mapping):
        _err(errors, "ingest-probe", "add_source must return a dict")
        return
    for key in _INGEST_REQUIRED:
        if key not in result:
            _err(errors, "ingest-probe", "add_source result misses %r" % key)
    if "status" in result and result.get("status") not in _INGEST_STATUSES:
        _err(
            errors,
            "ingest-probe",
            "add_source status %r not in %s"
            % (result.get("status"), list(_INGEST_STATUSES)),
        )
    if "source_ref" in result and str(result.get("source_ref") or "") != _INGEST_PROBE_REF:
        _err(
            errors,
            "ingest-probe",
            "add_source returned source_ref %r instead of %r"
            % (result.get("source_ref"), _INGEST_PROBE_REF),
        )
    try:
        adder("conformance/invalid.md", text="x", path="/tmp/x.md")
    except ValueError:
        pass
    except Exception as exc:
        _err(
            errors,
            "ingest-probe",
            "text+path raised %s instead of ValueError" % type(exc).__name__,
        )
    else:
        _err(
            errors,
            "ingest-probe",
            "add_source with both text and path was accepted (contract: ValueError)",
        )
    status_fn = getattr(obj, "ingest_status", None)
    if callable(status_fn):
        status = status_fn(_INGEST_PROBE_REF)
        if status is not None and not isinstance(status, Mapping):
            _err(errors, "ingest-probe", "ingest_status must return a dict or None")


_PROBES = (
    (_probe_write, "write-probe"),
    (_probe_get, "get-probe"),
    (_probe_put, "put-probe"),
    (_probe_ingest, "ingest-probe"),
)


# ── structural + card checks ────────────────────────────────────────────────


def _check_surface(obj, errors) -> None:
    for member in REQUIRED_CALLABLES:
        if not callable(getattr(obj, member, None)):
            _err(errors, "contract", "misses %s" % member)
    name = getattr(obj, "name", None)
    if not isinstance(name, str) or not name.strip():
        _err(errors, "card", "name empty")


def _check_card(obj, errors, warnings) -> None:
    card = card_for_backend(obj)
    promised = list(card.modes or []) + list(card.declared or [])
    if promised and not callable(getattr(obj, "search", None)):
        _err(
            errors,
            "card-lie",
            "claims search modes %r without a search method" % (tuple(promised),),
        )
    if not str(card.best_for or "").strip():
        warnings.append("card: best_for empty — the agent routes blind-ish")
    if not str(card.limits or "").strip():
        warnings.append("card: limits empty")


def _check_mirror(obj, errors, warnings) -> None:
    schemas = getattr(obj, "tool_schemas", None)
    if callable(schemas):
        try:
            schemas = schemas()
        except Exception as exc:
            _err(
                errors,
                "mirror",
                "tool mirror unreadable: %s: %s" % (type(exc).__name__, exc),
            )
            return
    if not isinstance(schemas, (list, tuple)):
        return
    claimed: set[str] = set()
    for schema in schemas:
        name = _schema_name(schema)
        if not name:
            warnings.append("tool schema without a name — skipped (it mirrors to nothing)")
            continue
        if name in claimed:
            _err(
                errors,
                "mirror-collision",
                "mirrored tool name %r would register twice (fail-closed "
                "collision, never silently deduplicated)" % name,
            )
        claimed.add(name)


def check_backend(obj, *, tmp_home=None) -> dict[str, Any]:
    """Validate any backend object against the docking contract."""
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    report: dict[str, Any] = {"ok": False, "errors": errors, "warnings": warnings}
    _check_surface(obj, errors)
    _check_card(obj, errors, warnings)
    _check_mirror(obj, errors, warnings)

    work_home = Path(tmp_home) if tmp_home else Path(
        tempfile.mkdtemp(prefix="memrack-conformance-")
    )
    created = tmp_home is None
    initialized = False
    initializer = getattr(obj, "initialize", None)
    if callable(initializer):
        try:
            initializer(
                session_id="CONFORMANCE",
                hermes_home=str(work_home),
                provider_config={},
            )
            initialized = True
        except NotImplementedError as exc:
            _err(errors, "contract", "initialize NotImplementedError: %s" % exc)
        except Exception as exc:
            _err(errors, "init", "%s: %s" % (type(exc).__name__, exc))
    if initialized:
        state: dict[str, Any] = {}
        try:
            for probe, kind in _PROBES:
                try:
                    probe(obj, errors, state)
                except Exception as exc:
                    _err(errors, kind, "%s: %s" % (type(exc).__name__, exc))
        finally:
            shutdown = getattr(obj, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception as exc:
                    _err(errors, "shutdown", "%s: %s" % (type(exc).__name__, exc))
    if created:
        shutil.rmtree(work_home, ignore_errors=True)
    report["ok"] = not errors
    return report


def assert_conformant(obj, *, tmp_home=None) -> dict[str, Any]:
    report = check_backend(obj, tmp_home=tmp_home)
    assert report["ok"], json.dumps(report, indent=2, ensure_ascii=False)
    return report


# ── standalone runner ────────────────────────────────────────────────────────


def _apply_sidecar_manifest(obj, path) -> dict[str, Any]:
    """Docking parity: an adjacent manifest supplies the card claims."""
    path = Path(path)
    info: dict[str, Any] = {"manifest": None, "card_source": "code-attrs"}
    try:
        import yaml
    except ImportError:
        return info
    for candidate in (path.with_suffix(".yaml"), path.with_suffix(".yml")):
        if not candidate.exists():
            continue
        try:
            manifest = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if not isinstance(manifest, Mapping):
            continue
        obj.manifest = dict(manifest)
        info["manifest"] = candidate.name
        info["card_source"] = "manifest(+code-verify)"
        dyn = getattr(obj, "card_modes", None)
        live = tuple(dyn()) if callable(dyn) else tuple(getattr(obj, "search_modes", ()) or ())
        info["declared_not_armed"] = [
            mode for mode in (manifest.get("search") or ()) if mode not in live
        ]
        break
    return info


def run(path, *, tmp_home=None, stream=None) -> int:
    """Load one backend module, check it, emit the JSON report on `stream`."""
    stream = stream if stream is not None else sys.stdout
    target = Path(path)
    try:
        spec = importlib.util.spec_from_file_location(
            "memrack_conformance_target", target
        )
        if spec is None or spec.loader is None:
            raise ImportError("no loader for %s" % target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        factory = getattr(module, "export_backend", None)
        if not callable(factory):
            raise TypeError("module %s misses export_backend()" % target.name)
        obj = factory()
    except Exception as exc:
        report = {
            "ok": False,
            "errors": [{"kind": "load", "error": "%s: %s" % (type(exc).__name__, exc)}],
            "warnings": [],
            "manifest": None,
            "card_source": "code-attrs",
        }
        stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return 1
    manifest_info = _apply_sidecar_manifest(obj, target)
    report = check_backend(obj, tmp_home=tmp_home)
    report.update(manifest_info)
    stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0 if report["ok"] else 1


_run = run


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    target = args[0] if len(args) > 0 else None
    home = args[1] if len(args) > 1 else None
    return run(target, tmp_home=home) if target else 2


if __name__ == "__main__":
    raise SystemExit(main())
