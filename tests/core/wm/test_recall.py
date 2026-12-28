"""tests/core/wm/test_recall.py — automatic recall contract tests (W1 WM)."""

from memrack_core.kernel.config import Config, WmConfig
from memrack_core.kernel.contracts import Hit, Pin, ScopeKey
from memrack_core.wm.pinboard import Pinboard
from memrack_core.wm.recall import RecallEngine, make_hint, prepare_query


def _hit(backend="base-db", target="t1", content="relay port 443", score=0.5):
    return Hit(backend=backend, target=target, content=content, score=score)


def _pin(ref="base-db:p1", content="pin content", activation=8, backend="base-db"):
    return Pin(ref=ref, backend=backend, content=content, activation=activation, tokens=2)


# --- query preparation -------------------------------------------------------


def test_prepare_query_includes_text_pins_and_last_context():
    pins = [_pin(content="relay port 443"), _pin(ref="wiki:p2", content="wiki page")]
    query = prepare_query("where is the relay", pins=pins, last_context="previous turn text")
    assert "where is the relay" in query
    assert "relay port 443" in query
    assert "wiki page" in query
    assert "previous turn text" in query
    # order: user text, active pins, last context
    assert query.index("where is the relay") < query.index("relay port 443") < query.index(
        "previous turn text"
    )


def test_prepare_query_bounds_and_ignores_empty_parts():
    assert prepare_query("", pins=[], last_context="") == ""
    assert prepare_query("   ", pins=[_pin(content="  ")], last_context="") == ""
    long_pins = [_pin(ref=f"p{i}", content="p" * 100) for i in range(5)]
    query = prepare_query("text", pins=long_pins, last_context="c" * 300, max_chars=300)
    assert len(query) <= 300
    # only the first pins are used (bounded pin count) and each pin is bounded
    assert query.count("p" * 80) == 3
    assert query.count("p" * 81) == 0


def test_make_hint_keywords_bounded_and_filtered():
    hint = make_hint("A relay port 443 with x supercalifragilistic", turn=5,
                     source="observe", max_keywords=3, min_len=2, max_len=10)
    assert hint.turn == 5 and hint.source == "observe"
    # single-char tokens dropped, overlong token dropped, keyword cap applied
    assert hint.keywords == ["relay", "port", "443"]
    assert hint.text.startswith("A relay port 443")
    assert make_hint("Relay relay RELAY").keywords == ["relay"]  # deduped, lowercased


# --- recall round trip -------------------------------------------------------


def test_recall_runs_search_and_publishes_to_pinboard():
    board = Pinboard()
    seen = []

    def search_fn(query):
        seen.append(query)
        return [_hit(target="t1", content="relay port 443"), _hit(target="t2", content="other")]

    engine = RecallEngine(board, search_fn=search_fn, limit=5)
    result = engine.recall("relay port")
    assert seen == ["relay port"]
    assert result["stale"] is False
    assert result["query"] == "relay port"
    assert result["generation"] == 1
    assert [h["target"] for h in result["hits"]] == ["t1", "t2"]
    assert result["published"]["added"] == 2
    assert result["published"]["size"] == 2
    assert result["stages"] == ["immediate"]
    assert [p["ref"] for p in result["pins"]] == ["base-db:t1", "base-db:t2"]
    assert board.get("base-db:t1").activation == 10
    assert result["hint"]["keywords"] == ["relay", "port"]
    assert result["hint"]["source"] == "recall"


def test_recall_without_search_fn_returns_query_and_hint_only():
    board = Pinboard()
    engine = RecallEngine(board)
    result = engine.recall("relay port", last_context="earlier")
    assert result["stale"] is False
    assert result["hits"] == []
    assert result["published"] == {"added": 0, "refreshed": 0, "size": 0}
    assert "relay port" in result["query"] and "earlier" in result["query"]
    assert result["stages"] == []
    assert board.size == 0


def test_recall_passes_active_pins_into_query():
    board = Pinboard()
    board.seed([_hit(target="p1", content="relay port 443")], query="relay")
    seen = []

    def search_fn(query):
        seen.append(query)
        return []

    engine = RecallEngine(board, search_fn=search_fn)
    engine.recall("where", last_context="context")
    assert len(seen) == 1
    query = seen[0]
    assert "where" in query
    assert "relay port 443" in query
    assert "context" in query


# --- generation / session guard ---------------------------------------------


def test_generation_guard_discards_late_result():
    board = Pinboard()
    engine = RecallEngine(board)

    def inner_search(query):
        return [_hit(backend="vec", target="fresh", content="newer generation hit")]

    def slow_search(query):
        # a newer recall starts before this (old generation) search returns
        engine.recall("second query", search_fn=inner_search)
        return [_hit(backend="base-db", target="stale", content="old generation hit")]

    result = engine.recall("first query", search_fn=slow_search)
    assert result["stale"] is True
    assert result["hits"] == []
    assert result["generation"] == 1
    assert result["current_generation"] == 2
    assert "base-db:stale" not in [p.ref for p in board.snapshot()]
    assert board.get("base-db:stale") is None
    # the newer generation's hit was published
    assert board.get("vec:fresh") is not None


def test_session_guard_discards_result_after_scope_switch():
    board = Pinboard()
    board.bind_scope(ScopeKey(session="s1"))
    engine = RecallEngine(board)

    def search_fn(query):
        board.bind_scope(ScopeKey(session="s2"))  # session switched mid-flight
        return [_hit(target="t1", content="late hit")]

    result = engine.recall("relay", search_fn=search_fn)
    assert result["stale"] is True
    assert result["hits"] == []
    assert board.size == 0  # late hit of the old session is never seeded
    # a normal recall in the new session publishes again
    ok = engine.recall("relay", search_fn=lambda q: [_hit(target="t2", content="ok")])
    assert ok["stale"] is False
    assert board.get("base-db:t2") is not None


def test_bump_generation_invalidates_inflight_recall():
    board = Pinboard()
    engine = RecallEngine(board)

    def search_fn(query):
        engine.bump()
        return [_hit(target="t1", content="late")]

    result = engine.recall("relay", search_fn=search_fn)
    assert result["stale"] is True
    assert board.size == 0
    assert engine.generation == 2


# --- staged search + budget + limit -----------------------------------------


def test_staged_immediate_before_vec_and_budget_zero_skips_vec():
    board = Pinboard()
    calls = []

    def immediate(query):
        calls.append("immediate")
        return [_hit(backend="fts", target="i1", content="immediate hit")]

    def warm(query):
        calls.append("vec")
        return [_hit(backend="vec", target="v1", content="vec hit")]

    engine = RecallEngine(board, search_fn=immediate, vec_fn=warm, budget_s=5.0)
    result = engine.recall("relay")
    assert calls == ["immediate", "vec"]
    assert result["stages"] == ["immediate", "vec"]
    assert [h["backend"] for h in result["hits"]] == ["fts", "vec"]

    # zero budget: the vec stage is never touched (no thread zoo, honest skip)
    board2 = Pinboard()
    calls.clear()
    engine2 = RecallEngine(board2, search_fn=immediate, vec_fn=warm, budget_s=0.0)
    result2 = engine2.recall("relay")
    assert calls == ["immediate"]
    assert result2["stages"] == ["immediate"]
    assert [h["backend"] for h in result2["hits"]] == ["fts"]


def test_recall_limit_truncates_hits_and_config_wires_defaults():
    board = Pinboard()
    many = [_hit(target=f"t{i}", content=f"hit {i}") for i in range(5)]
    engine = RecallEngine(board, config=Config(wm=WmConfig(recall_limit=2)),
                          search_fn=lambda q: many)
    result = engine.recall("relay")
    assert [h["target"] for h in result["hits"]] == ["t0", "t1"]
    assert board.size == 2
    # explicit limit overrides the config
    board2 = Pinboard()
    engine2 = RecallEngine(board2, config=WmConfig(recall_limit=2),
                           search_fn=lambda q: many)
    result2 = engine2.recall("relay", limit=4)
    assert len(result2["hits"]) == 4
    assert board2.size == 4


def test_hint_config_from_wm_section():
    board = Pinboard()
    engine = RecallEngine(board, config=WmConfig(hint_max_keywords=2, hint_keyword_min_len=3,
                                                 hint_keyword_max_len=8))
    hint = engine.make_hint("go relay port 443")
    assert hint.keywords == ["relay", "port"]
    assert hint.text == "go relay port 443"
    assert engine.make_hint("").keywords == []
