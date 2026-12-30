"""tests/core/wm/test_ops.py — WmOps surface + telemetry + import law (W1 WM)."""

import ast
import sys
import threading
from pathlib import Path

import pytest

import memrack_core
from memrack_core.kernel import telemetry
from memrack_core.kernel.config import Config, WmConfig
from memrack_core.kernel.contracts import Hit, Pin, ScopeKey, SelectionPolicy, SelectionResult
from memrack_core.wm.ops import WmOps


@pytest.fixture(autouse=True)
def _reset_wm_metrics():
    telemetry.reset("wm")
    yield
    telemetry.reset("wm")


def _hit(backend="base-db", target="t1", content="relay port 443", score=0.5):
    return Hit(backend=backend, target=target, content=content, score=score)


def _recaller(hits):
    def search_fn(query):
        return list(hits)
    return search_fn


# --- observe -----------------------------------------------------------------


def test_observe_builds_hint_and_tracks_last_context():
    ops = WmOps()
    first = ops.observe("relay port 443")
    assert first["turn"] == 0
    assert first["hint"]["keywords"] == ["relay", "port", "443"]
    assert first["hint"]["source"] == "observe"
    assert telemetry.value("wm.hints") == 1.0
    second = ops.observe("weather forecast")
    assert second["hint"]["keywords"] == ["weather", "forecast"]
    assert telemetry.value("wm.hints") == 2.0
    # recall picks up current text + previous text as last context
    seen = []
    ops2 = WmOps(search_fn=lambda q: seen.append(q) or [])
    ops2.observe("relay port 443")
    ops2.observe("where is it")
    ops2.recall()
    assert len(seen) == 1
    assert "where is it" in seen[0]
    assert "relay port 443" in seen[0]


def test_observe_with_turn_records_turn_and_empty_observe_is_safe():
    ops = WmOps()
    out = ops.observe("hello world", turn=3)
    assert out["observed_turn"] == 3
    assert out["turn"] == 0  # observe never advances the pinboard clock
    empty = ops.observe("   ")
    assert empty["hint"]["keywords"] == ["hello", "world"]  # last hint kept
    bare = WmOps().observe()
    assert bare["hint"] is None


# --- publish / snapshot / select ---------------------------------------------


def test_publish_seeds_pinboard_and_emits_telemetry():
    ops = WmOps()
    report = ops.publish([_hit(target="t1"), _hit(target="t2", content="other")], query="relay")
    assert report == {"added": 2, "refreshed": 0, "size": 2}
    assert telemetry.value("wm.pins.added") == 2.0
    assert telemetry.value("wm.pins") == 2.0
    again = ops.publish([_hit(target="t1")], query="relay")
    assert again["refreshed"] == 1
    assert telemetry.value("wm.pins.refreshed") == 1.0
    snap = ops.snapshot()
    assert [p.ref for p in snap] == ["base-db:t1", "base-db:t2"]
    assert all(isinstance(p, Pin) for p in snap)


def test_select_returns_selection_result_and_records_telemetry():
    ops = WmOps()
    ops.publish([_hit(target="t1", content="relay port 443"),
                 _hit(target="t2", content="weather")], query="relay")
    result = ops.select()
    assert isinstance(result, SelectionResult)
    assert [p.ref for p in result.selected] == ["base-db:t1", "base-db:t2"]
    assert "- [base-db] relay port 443" in result.tail_block
    assert telemetry.value("wm.selection.runs") == 1.0
    assert telemetry.value("wm.tokens.selected") == float(result.tokens)
    assert result.tokens == sum(p.tokens for p in result.selected)
    # hysteresis skips are counted (activation below enter_score 4, no prior selection)
    fresh = WmOps()
    fresh.publish([_hit(target="t1", content="relay port 443"),
                   _hit(target="t2", content="weather")], query="relay")
    for _ in range(7):
        fresh.advance_turn()
    skipped = fresh.select()
    assert skipped.selected == []
    assert skipped.hysteresis_skips == 2
    assert telemetry.value("wm.selection.hysteresis_skips") == 2.0
    assert telemetry.value("wm.tokens.selected") == 0.0


def test_select_uses_previous_selection_for_hysteresis():
    ops = WmOps()
    ops.publish([_hit(target="t1", content="relay detail")], query="relay")
    for _ in range(6):
        ops.advance_turn()  # activation 10 -> 4 (enters at default enter_score)
    first = ops.select()
    assert [p.ref for p in first.selected] == ["base-db:t1"]
    ops.advance_turn()  # activation 3 (< enter 4, >= keep 1)
    kept = ops.select()
    assert [p.ref for p in kept.selected] == ["base-db:t1"]
    assert kept.hysteresis_skips == 0
    ops.advance_turn()
    ops.advance_turn()  # activation 1
    still = ops.select()
    assert [p.ref for p in still.selected] == ["base-db:t1"]
    ops.advance_turn()  # activation 0 -> evicted on tick
    assert ops.snapshot() == []


def test_select_policy_from_config():
    ops = WmOps(config=Config(wm=WmConfig(budget_tokens=5, max_items=1, enter_score=5)))
    ops.publish([_hit(target="t1", content="a" * 20), _hit(target="t2", content="b" * 20)],
                query="q")
    result = ops.select()
    assert len(result.selected) == 1
    assert result.budget_tokens == 5
    custom = ops.select(SelectionPolicy(budget_tokens=100, max_items=8, enter_score=10))
    assert len(custom.selected) == 2


# --- recall ------------------------------------------------------------------


def test_recall_runs_engine_and_publishes():
    ops = WmOps(search_fn=_recaller([_hit(target="t1", content="relay port 443")]))
    ops.observe("relay port")
    result = ops.recall()
    assert result["stale"] is False
    assert "relay port" in result["query"]
    assert result["published"]["added"] == 1
    assert [p.ref for p in ops.snapshot()] == ["base-db:t1"]
    assert telemetry.value("wm.recall.runs") == 1.0
    assert telemetry.value("wm.recall.hits") == 1.0
    assert telemetry.value("wm.hints") == 2.0  # observe + recall
    assert telemetry.value("wm.pins") == 1.0


def test_recall_stale_guard_counted_in_telemetry():
    holder = {}

    def inner_hits(query):
        return [_hit(backend="vec", target="fresh", content="fresh hit")]

    def slow_search(query):
        # a newer recall starts while this (old generation) search is in flight
        holder["ops"].recall("second", search_fn=inner_hits)
        return [_hit(backend="base-db", target="late", content="late hit")]

    ops = WmOps(search_fn=slow_search)
    holder["ops"] = ops
    result = ops.recall("first")
    assert result["stale"] is True
    assert result["hits"] == []
    assert telemetry.value("wm.recall.stale") == 1.0
    assert telemetry.value("wm.recall.hits") == 1.0  # only the newer generation published
    assert telemetry.value("wm.recall.runs") == 2.0
    assert [p.ref for p in ops.snapshot()] == ["vec:fresh"]


def test_full_round_observe_advance_snapshot_select_reset():
    ops = WmOps(scope=ScopeKey(session="s1"),
                search_fn=_recaller([_hit(target="t1", content="relay port 443"),
                                     _hit(target="t2", content="second pin", score=0.2)]))
    ops.observe("relay port where?")
    run = ops.recall()
    assert run["published"]["added"] == 2
    tick = ops.advance_turn()
    assert tick == {"turn": 1, "evicted": 0, "evicted_tokens": 0, "size": 2}
    snap = ops.snapshot()
    assert [p.activation for p in snap] == [9, 9]
    selection = ops.select()
    assert [p.ref for p in selection.selected] == ["base-db:t1", "base-db:t2"]
    assert selection.tail_block.split("\n")[0] == "- [base-db] relay port 443"
    summary = ops.summary()
    assert summary["size"] == 2 and summary["turn"] == 1
    assert summary["hint"]["keywords"] == ["relay", "port", "where"]
    reset = ops.reset()
    assert reset["cleared"] == 2
    assert reset["turn"] == 0
    assert reset["generation"] == 2  # bumped past the recall generation
    assert ops.snapshot() == []
    assert telemetry.value("wm.pins") == 0.0


def test_advance_turn_emits_evicted_telemetry():
    ops = WmOps()
    ops.publish([_hit(target="t1", content="a" * 20), _hit(target="t2", content="b" * 20)],
                query="q")
    tokens = sum(p.tokens for p in ops.snapshot())
    for _ in range(9):
        assert ops.advance_turn()["evicted"] == 0
    last = ops.advance_turn()
    assert last["evicted"] == 2
    assert last["evicted_tokens"] == tokens
    assert last["size"] == 0
    assert telemetry.value("wm.pins.evicted") == 2.0
    assert telemetry.value("wm.tokens.evicted") == float(tokens)
    assert telemetry.value("wm.pins") == 0.0


def test_bind_scope_clears_and_invalidates_inflight_recall():
    holder = {}

    def search_fn(query):
        holder["ops"].bind_scope(ScopeKey(session="s2"))
        return [_hit(target="late", content="old session hit")]

    ops = WmOps(scope=ScopeKey(session="s1"), search_fn=search_fn)
    holder["ops"] = ops
    ops.publish([_hit(target="t1")], query="q")
    assert ops.bind_scope(ScopeKey(session="s1")) == 0
    assert len(ops.snapshot()) == 1
    gen_before = ops.generation
    result = ops.recall("relay")
    assert result["stale"] is True
    assert ops.snapshot() == []
    assert ops.generation > gen_before
    assert telemetry.value("wm.recall.stale") == 1.0


def test_ops_is_thread_safe_smoke():
    ops = WmOps()
    errors: list[BaseException] = []

    def writer(i):
        try:
            for n in range(20):
                ops.publish([_hit(target=f"t{i}-{n}", content=f"content {i} {n}")], query="q")
                ops.snapshot()
                ops.select(SelectionPolicy(hysteresis=False, budget_tokens=50))
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def ticker():
        try:
            for _ in range(20):
                ops.advance_turn()
                ops.summary()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(3)]
    threads.append(threading.Thread(target=ticker))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert len(ops.snapshot()) <= 64


# --- import law + export surface ---------------------------------------------


def _wm_files():
    wm_dir = Path(memrack_core.__file__).resolve().parent / "wm"
    files = sorted(wm_dir.rglob("*.py"))
    assert files, "memrack_core/wm has no python files"
    return files


def test_wm_imports_only_kernel_and_stdlib():
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    forbidden_tops = {"ltm", "flows", "memrack_hermes", "daemon", "client", "agent", "plugins",
                      "memrack", "backends", "buffer", "config_schema", "cli"}
    for path in _wm_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_tops, f"{path}: forbidden import {alias.name}"
                    assert not top.startswith("hermes"), f"{path}: hermes import {alias.name}"
                    assert top in allowed, f"{path}: non-stdlib import {alias.name}"
                    if top == "memrack_core":
                        assert alias.name.startswith("memrack_core.kernel"), (
                            f"{path}: wm may only import memrack_core.kernel, got {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1, f"{path}: relative escape level={node.level}"
                    continue
                if not node.module:
                    continue
                top = node.module.split(".")[0]
                assert top not in forbidden_tops, f"{path}: forbidden import {node.module}"
                assert not top.startswith("hermes"), f"{path}: hermes import {node.module}"
                assert top in allowed, f"{path}: non-stdlib import {node.module}"
                if top == "memrack_core":
                    assert node.module == "memrack_core.kernel" or node.module.startswith(
                        "memrack_core.kernel."
                    ), f"{path}: wm may only import memrack_core.kernel, got {node.module}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"print", "__import__"}, f"{path}: {node.func.id}()"
    # no own thread zoo: no asyncio / concurrent.futures / multiprocessing
    for path in _wm_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        tops = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                tops.add(node.module.split(".")[0])
        assert not (tops & {"asyncio", "concurrent", "multiprocessing"}), (
            f"{path}: thread zoo import {tops}"
        )


def test_wm_package_export_surface():
    import memrack_core.wm as wm

    assert wm.__all__ == ["pinboard", "recall", "recall_scheduler", "selection", "ops"]
    for name in wm.__all__:
        assert getattr(wm, name) is not None


def test_wm_ops_rejects_a_scope_without_session():
    with pytest.raises(ValueError):
        WmOps(scope=ScopeKey(session=""))
