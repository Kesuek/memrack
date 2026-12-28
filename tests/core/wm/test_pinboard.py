"""tests/core/wm/test_pinboard.py — pinboard contract tests (W1 WM)."""

import pytest

from memrack_core.kernel.config import Config, WmConfig
from memrack_core.kernel.contracts import Hit, Pin, ScopeKey
from memrack_core.wm.pinboard import Pinboard


def _hit(backend="base-db", target="t1", content="relay port 443", score=0.5, **kw):
    return Hit(backend=backend, target=target, content=content, score=score, **kw)


# --- seed --------------------------------------------------------------------


def test_seed_creates_pins_from_hits():
    board = Pinboard()
    report = board.seed([_hit(target="t1", content="relay port 443", score=0.75)], query="relay")
    assert report == {"added": 1, "refreshed": 0, "size": 1}
    pin = board.get("base-db:t1")
    assert isinstance(pin, Pin)
    assert pin.ref == "base-db:t1"
    assert pin.backend == "base-db"
    assert pin.content == "relay port 443"
    assert pin.source == "search"
    assert pin.activation == 10  # max_score
    assert pin.relevance == 0.75
    assert pin.turn == 0
    assert pin.tokens == 4  # estimate_tokens("relay port 443") = (14+3)//4


def test_seed_report_added_refreshed_and_fresh_copy_wins():
    board = Pinboard()
    board.seed([_hit(target="t1", content="old", score=0.2)], query="old query")
    report = board.seed([_hit(target="t1", content="new", score=0.9), _hit(target="t2")],
                        query="new query")
    assert report == {"added": 1, "refreshed": 1, "size": 2}
    pin = board.get("base-db:t1")
    assert pin.content == "new"  # fresh copy wins
    assert pin.relevance == 0.9


def test_seed_accepts_hit_mappings_and_pins():
    board = Pinboard()
    board.seed([
        {"backend": "vec", "target": "chunk-1", "content": "vec chunk", "score": 0.3, "mode": "vec"},
        Pin(ref="wiki:page", backend="wiki", content="wiki page", activation=2, tokens=3),
    ], query="chunk")
    vec = board.get("vec:chunk-1")
    assert vec is not None and vec.source == "vec" and vec.relevance == 0.3
    wiki = board.get("wiki:page")
    assert wiki is not None and wiki.activation == 10  # fresh hit -> full activation


# --- refresh only through fresh hits -----------------------------------------


def test_refresh_only_through_fresh_hits_not_self():
    board = Pinboard()
    board.seed([_hit(target="t1")], query="relay")
    for _ in range(3):
        board.tick_turn()
    decayed = board.get("base-db:t1").activation
    assert decayed == 7
    # read-only surfaces never refresh a pin
    board.lookup("relay")
    board.summary()
    board.snapshot()
    assert board.get("base-db:t1").activation == 7
    # a fresh hit refreshes back to max_score and stamps the current turn
    report = board.refresh([_hit(target="t1")], query="relay")
    assert report == {"added": 0, "refreshed": 1, "size": 1}
    pin = board.get("base-db:t1")
    assert pin.activation == 10
    assert pin.turn == board.turn == 3


# --- decay / eviction --------------------------------------------------------


def test_decay_minus_one_per_turn_and_eviction_at_threshold():
    board = Pinboard()
    board.seed([_hit(target="t1", content="a" * 8)], query="q")
    tokens = board.get("base-db:t1").tokens
    assert board.tick_turn() == 0
    assert board.get("base-db:t1").activation == 9
    for _ in range(8):
        assert board.tick_turn() == 0
    assert board.get("base-db:t1").activation == 1
    assert board.turn == 9
    # activation 1 -> 0 crosses evict_below=1 and evicts
    assert board.tick_turn() == 1
    assert board.get("base-db:t1") is None
    assert board.size == 0
    assert board.evicted_total == 1
    assert board.evicted_tokens == tokens
    assert board.evicted_count == 1  # alias of evicted_total


def test_custom_decay_per_turn_and_evict_at():
    board = Pinboard(max_score=6, decay_per_turn=2, evict_at=0)
    board.seed([_hit(target="t1")], query="q")
    assert board.tick_turn() == 0
    assert board.get("base-db:t1").activation == 4
    assert board.tick_turn() == 0
    assert board.get("base-db:t1").activation == 2
    assert board.tick_turn() == 1  # 2 - 2 = 0 <= evict_at(0) -> evicted
    assert board.size == 0


def test_max_pins_cap_evicts_lowest_activation_deterministically():
    board = Pinboard(max_pins=2)
    board.seed([_hit(target="t1"), _hit(target="t2")], query="q")
    board.tick_turn()
    board.seed([_hit(target="t3")], query="q")
    assert board.size == 2
    # t1/t2 were at 9, t3 at 10 -> t1 (lexicographically first tie) is evicted
    assert board.get("base-db:t3") is not None
    assert board.get("base-db:t1") is None
    assert board.get("base-db:t2") is not None


# --- lookup (cache-aside gate) ------------------------------------------------


def test_lookup_similarity_gate_and_min_serve_score():
    board = Pinboard(min_serve_score=3, match_threshold=0.5)
    board.seed([_hit(target="t1", content="relay port")], query="relay port 443")
    board.seed([_hit(target="t2", content="weather")], query="weather forecast")
    # unrelated query: nothing matches
    matched, best = board.lookup("unrelated topic")
    assert matched == [] and best == 0.0
    # empty query never matches
    assert board.lookup("") == ([], 0.0)
    matched, best = board.lookup("relay port")
    assert [p.ref for p in matched] == ["base-db:t1"]
    assert best == round(2 / 3, 3)
    # threshold argument overrides the board default
    assert board.lookup("relay port", threshold=0.9)[0] == []
    # sorted by (-activation, ref)
    board.tick_turn()  # t1 and t2 both decay to 9
    board.seed([_hit(target="t2", content="weather")], query="relay port")  # t2 back to 10
    matched, _ = board.lookup("relay port")
    assert [p.ref for p in matched] == ["base-db:t2", "base-db:t1"]
    # below min_serve_score the pin is no longer served (zombie guard)
    for _ in range(7):
        board.tick_turn()
    assert board.get("base-db:t1").activation == 2
    matched, _ = board.lookup("relay port")
    assert [p.ref for p in matched] == ["base-db:t2"]


# --- invalidation / scope / reset --------------------------------------------


def test_invalidate_targets_by_backend_targets_and_all():
    board = Pinboard()
    board.seed([_hit(backend="base-db", target="t1"),
                _hit(backend="base-db", target="t2"),
                _hit(backend="vec", target="chunk-1")], query="q")
    assert board.invalidate_targets("vec") == 1
    assert board.get("vec:chunk-1") is None
    assert board.size == 2
    assert board.invalidate_targets("base-db", targets=["t1"]) == 1
    assert board.get("base-db:t1") is None
    assert board.size == 1
    assert board.invalidate_targets() == 1  # backend None, no targets -> clear all
    assert board.size == 0
    assert board.invalidate_targets() == 0


def test_invalidate_targets_only_matching_backend_and_targets():
    board = Pinboard()
    board.seed([_hit(backend="base-db", target="t1"),
                _hit(backend="vec", target="t1")], query="q")
    assert board.invalidate_targets("base-db", targets=["t1", "miss"]) == 1
    assert board.get("base-db:t1") is None
    assert board.get("vec:t1") is not None


def test_scope_bind_same_session_keeps_other_session_clears():
    board = Pinboard()
    board.bind_scope(ScopeKey(session="s1"))
    board.seed([_hit(target="t1")], query="q")
    assert board.bind_scope(ScopeKey(session="s1", agent="other")) == 0
    assert board.size == 1
    assert board.bind_scope(ScopeKey(session="s2")) == 1
    assert board.size == 0
    assert board.scope.session == "s2"
    # returning to the old session does not resurrect dropped pins
    assert board.bind_scope(ScopeKey(session="s1")) == 0
    assert board.size == 0


def test_reset_clears_pins_turn_and_scope_while_clear_keeps_turn():
    board = Pinboard()
    board.bind_scope(ScopeKey(session="s1"))
    board.seed([_hit(target="t1")], query="q")
    board.tick_turn()
    assert board.clear() == 1
    assert board.size == 0
    assert board.turn == 1  # clear keeps the turn clock
    board.seed([_hit(target="t2")], query="q")
    assert board.reset() == 1
    assert board.size == 0
    assert board.turn == 0
    assert board.scope is None
    assert board.lookup("q") == ([], 0.0)


# --- summary / snapshot / from_config ----------------------------------------


def test_summary_shape_sorted_and_bounded():
    board = Pinboard()
    board.seed([_hit(target="t1", content="long " + "x" * 400, score=0.1),
                _hit(target="t2", content="short", score=0.9)], query="q")
    board.tick_turn()
    board.seed([_hit(target="t2", content="short", score=0.9)], query="q")  # t2 back to 10
    summary = board.summary()
    assert summary["turn"] == 1
    assert summary["size"] == 2
    assert summary["max_score"] == 10
    assert summary["min_serve_score"] == 3
    assert [p["ref"] for p in summary["pins"]] == ["base-db:t2", "base-db:t1"]
    first = summary["pins"][0]
    assert first["activation"] == 10
    assert first["age_turns"] == 0
    assert first["snippet"] == "short"
    second = summary["pins"][1]
    assert second["activation"] == 9
    assert second["age_turns"] == 1
    assert len(second["snippet"]) == 160  # snippet bounded
    assert len(board.summary(limit=1)["pins"]) == 1


def test_snapshot_returns_copies_not_live_state():
    board = Pinboard()
    board.seed([_hit(target="t1", content="c")], query="q")
    snap = board.snapshot()
    assert [p.ref for p in snap] == ["base-db:t1"]
    snap[0].activation = 0
    assert board.get("base-db:t1").activation == 10


def test_seed_query_memory_is_bounded():
    board = Pinboard(max_seed_queries=2, match_threshold=0.9)
    board.seed([_hit(target="t1", content="c")], query="alpha beta")
    for q in ("gamma delta", "epsilon zeta"):
        board.seed([_hit(target="t1", content="c")], query=q)
    matched, _ = board.lookup("alpha beta")
    assert matched == []  # old seed query evicted by the bound
    matched, _ = board.lookup("epsilon zeta")
    assert [p.ref for p in matched] == ["base-db:t1"]


def test_from_config_reads_wm_section():
    board = Pinboard.from_config(Config(wm=WmConfig(pin_max_score=6, pin_decay_per_turn=2,
                                                    min_serve_score=2, match_threshold=0.8,
                                                    keep_score=1, max_seed_queries=3)))
    board.seed([_hit(target="t1", content="alpha beta")], query="alpha beta")
    assert board.get("base-db:t1").activation == 6
    assert board.tick_turn() == 0
    assert board.get("base-db:t1").activation == 4
    matched, best = board.lookup("alpha beta")
    assert [p.ref for p in matched] == ["base-db:t1"] and best == 1.0
    board.tick_turn()
    assert board.get("base-db:t1").activation == 2
    board.tick_turn()  # 2 - 2 = 0 < keep_score(1) -> evicted
    assert board.size == 0
    assert Pinboard.from_config(WmConfig()).max_score == 10


@pytest.mark.parametrize("bad", [None, [], ()])
def test_seed_tolerates_empty_hit_iterables(bad):
    board = Pinboard()
    assert board.seed(bad, query="") == {"added": 0, "refreshed": 0, "size": 0}
