"""tests/core/flows/test_maintenance.py — memory maintenance flow + flows import law (L2 flows).

    turn finished -> decay tick (always) -> refresh from fresh hits
                  -> optional ingest trigger -> telemetry counters
"""

import ast
import sys
from pathlib import Path

import pytest

import memrack_core
from memrack_core.flows import maintenance as flow
from memrack_core.kernel import telemetry
from memrack_core.wm.ops import WmOps

_PKG = Path(memrack_core.__file__).resolve().parent


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    telemetry.reset("ltm")
    yield
    telemetry.reset("wm")
    telemetry.reset("ltm")


def _hit(target="t1", *, hid=1, content="relay port 443", score=0.5):
    return {
        "backend": "base-db",
        "kind": "fact",
        "id": hid,
        "content": content,
        "target": target,
        "score": score,
        "rank": 1,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }


class _TurnResult:
    def __init__(self, hits, query=""):
        self.hits = hits
        self.query = query


class _Sink:
    def __init__(self):
        self.counters = []

    def counter(self, name, n=1):
        self.counters.append((name, n))


class _BrokenSink:
    def counter(self, name, n=1):
        raise RuntimeError("metric registry offline")


def test_decay_tick_runs_on_every_maintenance_call():
    wm = WmOps()
    wm.publish([_hit(target="t1")], query="relay")

    out = flow.run(wm)

    assert out["turn"] == 1
    assert wm.turn == 1
    assert wm.snapshot()[0].activation == wm.pinboard.max_score - 1
    assert out["refresh"] is None
    assert out["ingest"] == {"ran": False, "ok": None, "error": None, "result": None}
    assert telemetry.value("wm.flows.maintenance.runs") == 1.0


def test_refresh_uses_fresh_hits_from_the_turn_result():
    wm = WmOps()
    wm.publish([_hit(target="t1", content="old content")], query="relay")
    wm.advance_turn()
    wm.advance_turn()

    out = flow.run(
        wm,
        turn_result={"hits": [_hit(target="t1", content="fresh content", hid=2)], "query": "relay"},
    )

    assert out["turn"] == 3
    assert out["refresh"] == {"added": 0, "refreshed": 1, "size": 1}
    pin = wm.snapshot()[0]
    assert pin.content == "fresh content"
    assert pin.activation == wm.pinboard.max_score
    assert telemetry.value("wm.flows.maintenance.refreshed") == 1.0


def test_decay_runs_before_refresh():
    wm = WmOps()
    wm.publish([_hit(target="t1", content="old content")], query="relay")

    out = flow.run(wm, turn_result={"hits": [_hit(target="t2", hid=2, content="new content")]})

    pins = {pin.ref: pin for pin in wm.snapshot()}
    assert pins["base-db:t1"].activation == wm.pinboard.max_score - 1  # decayed this turn
    assert pins["base-db:t2"].activation == wm.pinboard.max_score      # fresh, published after
    assert out["refresh"] == {"added": 1, "refreshed": 0, "size": 2}


def test_ingest_trigger_is_injected_and_reported():
    wm = WmOps()
    calls = []

    def ingest_fn():
        calls.append("ran")
        return {"queued": 2}

    out = flow.run(wm, ingest_fn=ingest_fn)

    assert calls == ["ran"]
    assert out["ingest"] == {"ran": True, "ok": True, "error": None, "result": {"queued": 2}}
    assert telemetry.value("wm.flows.maintenance.ingest") == 1.0
    assert telemetry.value("wm.flows.maintenance.ingest_errors") is None


def test_ingest_failure_is_isolated():
    wm = WmOps()
    wm.publish([_hit(target="t1")], query="relay")

    def ingest_fn():
        raise RuntimeError("ingest store offline")

    out = flow.run(
        wm,
        turn_result={"hits": [_hit(target="t2", hid=2, content="fresh content")]},
        ingest_fn=ingest_fn,
    )

    assert out["ingest"]["ran"] is True
    assert out["ingest"]["ok"] is False
    assert "ingest store offline" in out["ingest"]["error"]
    # the rest of the maintenance turn still ran and is reported
    assert out["turn"] == 1
    assert out["refresh"] == {"added": 1, "refreshed": 0, "size": 2}
    assert telemetry.value("wm.flows.maintenance.ingest_errors") == 1.0


def test_turn_result_accepts_attribute_access_and_missing_hits():
    wm = WmOps()

    out = flow.run(wm, turn_result=_TurnResult([_hit(target="t3")], "relay"))
    assert out["refresh"] == {"added": 1, "refreshed": 0, "size": 1}

    no_hits = flow.run(wm, turn_result={"query": "relay"})
    assert no_hits["refresh"] is None

    empty_hits = flow.run(wm, turn_result={"hits": [], "query": "relay"})
    assert empty_hits["refresh"] is None


def test_telemetry_snapshot_grows():
    before = telemetry.snapshot()["counters"]
    wm = WmOps()

    flow.run(wm, ingest_fn=lambda: None)

    after = telemetry.snapshot()["counters"]
    assert set(before) <= set(after)
    assert after["wm.flows.maintenance.runs"] == before.get("wm.flows.maintenance.runs", 0) + 1
    assert after["wm.flows.maintenance.ingest"] == before.get("wm.flows.maintenance.ingest", 0) + 1


def test_injected_telemetry_sink_receives_counters():
    wm = WmOps()
    sink = _Sink()

    flow.run(wm, ingest_fn=lambda: None, telemetry=sink)

    assert ("wm.flows.maintenance.runs", 1) in sink.counters
    assert ("wm.flows.maintenance.ingest", 1) in sink.counters
    assert "wm.flows.maintenance.runs" not in telemetry.names()


def test_failing_telemetry_sink_does_not_abort_maintenance():
    wm = WmOps()
    wm.publish([_hit(target="t1")], query="relay")

    out = flow.run(
        wm,
        turn_result={"hits": [_hit(target="t2", hid=2, content="fresh")]},
        ingest_fn=lambda: "queued",
        telemetry=_BrokenSink(),
    )

    assert out["turn"] == 1
    assert out["refresh"]["added"] == 1
    assert out["ingest"]["ok"] is True
    assert out["ingest"]["result"] == "queued"


def test_maintenance_is_deterministic():
    def one_turn():
        wm = WmOps()
        wm.publish([_hit(target="t1", content="relay port 443")], query="relay")
        return flow.run(
            wm,
            turn_result={"hits": [_hit(target="t2", hid=2, content="other content")]},
            ingest_fn=lambda: {"queued": 1},
        )

    assert one_turn() == one_turn()


def test_decay_tick_evicts_dead_pins_and_counts_them():
    wm = WmOps()
    wm.publish([_hit(target="t1", content="relay port 443")], query="relay")
    for _ in range(wm.pinboard.max_score - 1):  # activation 10 -> 1
        wm.advance_turn()

    out = flow.run(wm)

    assert out["decay"]["evicted"] == 1
    assert out["decay"]["evicted_tokens"] == 4
    assert out["decay"]["size"] == 0
    assert wm.snapshot() == []
    assert telemetry.value("wm.flows.maintenance.pins_evicted") == 1.0


def test_run_requires_wm():
    with pytest.raises(TypeError):
        flow.run(None)


# --- import law ---------------------------------------------------------------

_FLOWS_DIR = _PKG / "flows"
_LTM_DIR = _PKG / "ltm"
_LEGACY = {"memrack", "backends", "buffer", "config_schema", "cli", "hermes_sdk"}
_FORBIDDEN_TOPS = {"memrack_hermes", "daemon", "client", "agent", "plugins"} | _LEGACY
_ALLOWED_CORE = ("memrack_core.kernel", "memrack_core.wm", "memrack_core.ltm", "memrack_core.flows")


def _flows_files():
    files = sorted(_FLOWS_DIR.rglob("*.py"))
    assert files, "flows package has modules"
    return files


def test_flows_import_only_core_and_stdlib():
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    for path in _flows_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        tops = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    tops.add(top)
                    assert top not in _FORBIDDEN_TOPS, f"{path}: forbidden import {alias.name}"
                    assert not top.startswith("hermes"), f"{path}: hermes import {alias.name}"
                    assert top in allowed, f"{path}: non-stdlib import {alias.name}"
                    if top == "memrack_core":
                        assert alias.name.startswith(_ALLOWED_CORE), (
                            f"{path}: flow may only import kernel/wm/ltm/flows, got {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1, f"{path}: relative escape level={node.level}"
                    continue
                if not node.module:
                    continue
                top = node.module.split(".")[0]
                tops.add(top)
                assert top not in _FORBIDDEN_TOPS, f"{path}: forbidden import {node.module}"
                assert not top.startswith("hermes"), f"{path}: hermes import {node.module}"
                assert top in allowed, f"{path}: non-stdlib import {node.module}"
                if top == "memrack_core":
                    assert node.module.startswith(_ALLOWED_CORE), (
                        f"{path}: flow may only import kernel/wm/ltm/flows, got {node.module}"
                    )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"print", "__import__"}, f"{path}: {node.func.id}()"
        # deterministic flows: no thread zoo
        assert not (tops & {"asyncio", "concurrent", "multiprocessing"}), (
            f"{path}: thread zoo import {tops}"
        )


def test_ltm_never_imports_wm_or_flows():
    files = sorted(_LTM_DIR.rglob("*.py"))
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        depth = len(path.relative_to(_LTM_DIR).parts) - 1  # package levels inside ltm
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("memrack_core.wm", "memrack_core.flows")), (
                        f"{path}: LTM imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level <= depth + 1, (
                        f"{path}: relative import escapes the ltm package "
                        f"(level={node.level})"
                    )
                    continue
                module = node.module or ""
                assert not module.startswith(("memrack_core.wm", "memrack_core.flows")), (
                    f"{path}: LTM imports {module}"
                )


def test_flows_package_export_surface():
    import memrack_core.flows as flows

    assert flows.__all__ == [
        "automatic_recall",
        "context_selection",
        "explicit_search",
        "maintenance",
    ]
    for name in flows.__all__:
        assert callable(getattr(flows, name).run)
