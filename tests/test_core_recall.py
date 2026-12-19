"""Prototype tests for the WM keyword-hint + automatic_recall flow."""

from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memrack_core.contracts import ScopeKey, SearchRequest
from memrack_core.ltm.executor import fan_out  # noqa: F401 — import law smoke
from memrack_core.ltm.search_flow import explicit_search
from memrack_core.wm.pinboard import Pinboard
from memrack_core.wm.recall import (
    HINT_INSTRUCTION,
    HINT_MODES,
    MAX_KEYWORDS,
    TOOL_NAME,
    HintStore,
    RecallHint,
    automatic_recall,
    clean_keywords,
    hint_from_turn,
    ltm_search_binding,
    parse_text_hint,
    parse_tool_hint,
    parse_user_hashtags,
    reactive_recall,
    recall_tool_schema,
    render_hint,
    user_hint,
)
from memrack_core.wm.selection import SelectionPolicy, Selector


# ── fake search (wraps explicit_search like an adapter would) ───────────────

class _FakeBackend:
    def __init__(self, name, modes, hits):
        self.name = name
        self._modes = tuple(modes)
        self._hits = hits          # {mode: [hit, ...]}
        self.calls: list[tuple[str, str, int]] = []
        self.touched: list[list[int]] = []

    def search(self, query, mode, limit):
        self.calls.append((query, mode, limit))
        return [dict(h) for h in (self._hits.get(mode) or [])][:limit]

    def touch(self, ids):
        self.touched.append(list(ids))

    def card(self):
        return {"modes": list(self._modes)}


def _search_binding(backends):
    cards = {name: b.card() for name, b in backends.items()}
    return ltm_search_binding(backends, cards)


def _recording_binding(answer_for):
    """search stub with the portable signature; records (mode, budget_s)."""
    calls: list[tuple[str, str, float]] = []

    def search(query, mode, limit, *, budget_s=2.0):
        calls.append((query, mode, budget_s))
        return answer_for(query, mode, limit)
    return search, calls


HIT_FTS = {"backend": "base-db", "kind": "fact", "id": 33,
           "content": "Manuel Ostermann ist Arbzträger", "target": "base-db:33",
           "ts": 1000}
HIT_VEC = {"backend": "vec", "kind": "doc", "id": 7, "chunk_id": 7,
           "content": "Ostermann Vergleich 2019", "target": "vec:doc#c0",
           "source_ref": "doc", "ts": 900}


# ── keyword cleaning & parsing ──────────────────────────────────────────────

def test_clean_keywords_strips_hashes_punctuation_dedupes_and_caps():
    kws = clean_keywords(["#Ostermann,", "ostermann", "x", "  arztbesuch ", "#a", "#" + "z" * 50])
    assert kws == ("Ostermann", "arztbesuch")
    assert len(clean_keywords(["#k%d" % i for i in range(50)])) == MAX_KEYWORDS


def test_parse_text_hint_uses_last_recall_line_only():
    text = "Das hab ich notiert. (#quatsch)\nNa gut.\nRECALL: #Ostermann #arztbesuch #Rente\n"
    assert parse_text_hint(text) == ("Ostermann", "arztbesuch", "Rente")


def test_parse_text_hint_ignores_arbitrary_hashtags_and_prose():
    assert parse_text_hint("Siehe Ticket #123.") == ()
    assert parse_text_hint("Farbwert #ff00aa") == ()
    assert parse_text_hint("Code:\n```\nRECALL: #beispiel\n```") == ()
    assert parse_text_hint("Erst #quatsch dann\nRECALL: #Rente") == ("Rente",)
    assert parse_text_hint("RECALL: #Rente\nund noch mehr #text") == ("Rente",)


def test_parse_text_hint_ignores_text_without_hashtags():
    assert parse_text_hint("Nur ein normaler Satz ohne Marker.") == ()
    assert parse_text_hint(None) == ()


def test_parse_tool_hint_accepts_list_or_string():
    assert parse_tool_hint({"keywords": ["ostermann", "Arzt"]}) == ("ostermann", "Arzt")
    assert parse_tool_hint({"keywords": "ostermann, arzt; rente"}) == ("ostermann", "arzt", "rente")
    assert parse_tool_hint({"keywords": []}) == ()
    assert parse_tool_hint(None) == ()
    assert parse_tool_hint({"keywords": 42}) == ()


def test_render_hint_roundtrips_through_parse_text_hint():
    rendered = render_hint(["Ostermann", "arztbesuch"])
    assert rendered == "RECALL: #Ostermann #arztbesuch"
    assert parse_text_hint("Antwort...\n" + rendered) == ("Ostermann", "arztbesuch")
    assert render_hint([]) == ""


def test_tool_schema_shape_and_static_instruction():
    schema = recall_tool_schema()
    assert schema["name"] == TOOL_NAME == "memrack_recall_terms"
    assert schema["parameters"]["properties"]["keywords"]["type"] == "array"
    assert "RECALL:" in HINT_INSTRUCTION and "#" in HINT_INSTRUCTION


# ── hint store ──────────────────────────────────────────────────────────────

def test_hint_store_is_scope_bound_and_one_shot():
    store = HintStore()
    a = ScopeKey(session="a")
    b = ScopeKey(session="b")
    store.put(a, RecallHint(("ostermann",), source="text"))
    peeked = store.peek(a)
    assert peeked is not None and peeked.keywords == ("ostermann",)
    assert store.peek(b) is None
    got = store.consume(a)
    assert got is not None and got.keywords == ("ostermann",)
    assert store.consume(a) is None          # one-shot
    store.put(a, RecallHint(()) )            # empty hint is dropped
    assert store.peek(a) is None


# ── automatic_recall flow ───────────────────────────────────────────────────

def test_automatic_recall_seeds_pinboard_and_next_selection_sees_it():
    backends = {
        "base-db": _FakeBackend("base-db", ("fts", "pointers"), {"fts": [HIT_FTS]}),
        "vec": _FakeBackend("vec", ("vec",), {"vec": [HIT_VEC]}),
    }
    search = _search_binding(backends)
    board = Pinboard(ScopeKey(session="s1"))
    hint = RecallHint(("Ostermann", "arztbesuch"), source="text")

    outcome = automatic_recall(hint, board, search=search, limit=3)

    assert outcome.published == 2 and outcome.refreshed == 0
    assert outcome.errors == []
    assert "fts" in outcome.modes and "vec" in outcome.modes
    assert outcome.skipped == ""
    # the pinboard holds both fresh hits at MAX score
    snap = {p["key"]: p for p in board.snapshot()}
    assert set(snap) == {"base-db:base-db:33", "vec:vec:doc#c0"}
    assert all(p["score"] == 10 for p in snap.values())
    # next turn's selection can inject them
    sel = Selector(SelectionPolicy(budget_tokens=200)).select(board.snapshot())
    assert len(sel.chosen) == 2 and "working memory" in sel.block
    # the query text the flow sent is the keyword join
    assert backends["base-db"].calls[0][0] == "Ostermann arztbesuch"


def test_automatic_recall_tiers_control_which_modes_run():
    backends = {
        "base-db": _FakeBackend("base-db", ("fts", "pointers"), {"fts": [HIT_FTS]}),
        "vec": _FakeBackend("vec", ("vec",), {"vec": [HIT_VEC]}),
    }
    search = _search_binding(backends)
    board = Pinboard()
    hint = RecallHint(("ostermann",))

    fast = automatic_recall(hint, board, search=search, tier="fast")
    assert fast.modes == ["fts", "pointers"]
    assert backends["vec"].calls == []
    slow = automatic_recall(hint, board, search=search, tier="slow")
    assert slow.modes == ["vec"]

    bad = automatic_recall(hint, board, search=search, tier="wat")
    assert bad.skipped.startswith("unknown tier")


def test_automatic_recall_discards_stale_generation():
    backends = {"base-db": _FakeBackend("base-db", ("fts", "pointers"), {"fts": [HIT_FTS]})}
    search = _search_binding(backends)
    board = Pinboard()
    outcome = automatic_recall(RecallHint(("ostermann",)), board, search=search,
                               tier="fast", is_current=lambda: False)
    assert outcome.skipped == "stale"
    assert outcome.published == 0
    assert board.snapshot() == []


def test_automatic_recall_without_keywords_is_an_honest_skip():
    board = Pinboard()
    called = []
    outcome = automatic_recall(RecallHint(()), board,
                               search=lambda q, m, l: called.append(m) or {"results": []})
    assert outcome.skipped == "no keywords"
    assert called == []


def test_automatic_recall_isolates_a_failing_mode():
    def search(query, mode, limit, *, budget_s=2.0):
        if mode == "vec":
            raise RuntimeError("embed model down")
        return {"results": [HIT_FTS], "cache_scope": {"modes": [mode]}}
    board = Pinboard()
    outcome = automatic_recall(RecallHint(("ostermann",)), board, search=search)
    assert outcome.errors and "embed model down" in outcome.errors[0]
    assert outcome.published == 1 and "fts" in outcome.modes


def test_seeded_pin_carries_the_mode_coverage():
    backends = {"base-db": _FakeBackend("base-db", ("fts", "pointers"), {"fts": [HIT_FTS]})}
    board = Pinboard()
    automatic_recall(RecallHint(("ostermann",)), board, search=_search_binding(backends),
                     tier="fast")
    pin = board.snapshot()[0]
    assert pin["coverage"] == ["fts"] and pin["rack_wide"] is False
    # a rack-wide request may not be answered from fts-only pins (T-056)
    hits, _sim = board.lookup("ostermann", mode="all", rack_wide=True, limit=3)
    assert hits == []


# ── channel selection (the user picks via config) ───────────────────────────

def test_hint_modes_tuple_and_off():
    assert HINT_MODES == ("off", "text", "tool", "both")
    assert hint_from_turn("off", "RECALL: #a #b", [{"name": TOOL_NAME, "arguments": {"keywords": ["x"]}}]) is None


def test_hint_from_turn_text_and_tool_and_both_prefers_tool():
    text = "Antwort\nRECALL: #ostermann #rente"
    calls = [{"function": {"name": TOOL_NAME, "arguments": '{"keywords": ["arzt"]}'}}]

    text_only = hint_from_turn("text", text, calls)
    assert text_only is not None and text_only.source == "text"
    assert text_only.keywords == ("ostermann", "rente")

    tool_only = hint_from_turn("tool", text, calls)
    assert tool_only is not None and tool_only.source == "tool" and tool_only.keywords == ("arzt",)

    both = hint_from_turn("both", text, calls)
    assert both is not None and both.source == "tool" and both.keywords == ("arzt",)

    # both falls back to the text hint when no tool call is present
    fallback = hint_from_turn("both", text, [])
    assert fallback is not None and fallback.source == "text"

    # malformed tool arguments do not raise and do not shadow the text hint
    broken = [{"name": TOOL_NAME, "arguments": "{not json"}]
    assert hint_from_turn("both", text, broken).source == "text"

    # a different tool call is ignored
    other = [{"name": "memrack_search", "arguments": {"query": "x"}}]
    assert hint_from_turn("tool", text, other) is None


# ── user hashtags channel (reactive) ────────────────────────────────────────

def test_parse_user_hashtags_whole_text_and_quoted_phrases():
    text = ("Heute gab es wieder eine #Gerichtsverhandlung mit diesem Typen von der "
            "#Polizeigewerkschaft. Und #\"Manuel Ostermann\" war auch da.\n"
            "Zeile zwei mit #Rente.")
    assert parse_user_hashtags(text) == ("Gerichtsverhandlung", "Polizeigewerkschaft",
                                         "Manuel Ostermann", "Rente")


def test_parse_user_hashtags_ignores_code_numeric_hex_and_headings():
    text = ("Ticket #123 und Farbe #ff00aa\n"
            "```\n#include <stdio.h>\n#kommentar\n```\n"
            "# Überschrift\n#echtes_them a#bc")
    assert parse_user_hashtags(text) == ("echtes_them", "bc")


def test_user_hint_none_without_hashtags():
    assert user_hint("ganz normale Nachricht ohne Marker") is None
    h = user_hint("#Ostermann bitte, #Rente", turn=3, session="s1")
    assert h is not None and h.source == "user" and h.keywords == ("Ostermann", "Rente")
    assert h.turn == 3 and h.session == "s1"


def test_reactive_recall_runs_in_the_same_turn_and_seeds_the_pinboard():
    backends = {"base-db": _FakeBackend("base-db", ("fts", "pointers"), {"fts": [HIT_FTS]})}
    board = Pinboard()
    outcome = reactive_recall("Heute war eine #Gerichtsverhandlung",
                              board, search=_search_binding(backends), tier="fast")
    assert outcome.published == 1 and outcome.modes == ["fts", "pointers"]
    assert board.snapshot() and board.snapshot()[0]["score"] == 10
    assert backends["base-db"].calls[0][0] == "Gerichtsverhandlung"


def test_reactive_recall_without_hashtags_is_an_honest_skip():
    board = Pinboard()
    outcome = reactive_recall("Nur Text ohne Marker", board, search=_search_binding({}))
    assert outcome.skipped == "no user hashtags" and outcome.published == 0


# ── review fixes: budget, heat, hint ordering ───────────────────────────────

def test_recall_uses_split_budgets_per_tier():
    def answer(query, mode, limit):
        return {"results": [], "cache_scope": {"modes": [mode]}}
    search, calls = _recording_binding(answer)
    board = Pinboard()
    automatic_recall(RecallHint(("x",)), board, search=search, tier="fast")
    assert [b for _q, _m, b in calls] == [0.2, 0.2]
    calls.clear()
    automatic_recall(RecallHint(("x",)), board, search=search, tier="slow")
    assert [b for _q, _m, b in calls] == [10.0]


def test_recall_never_touches_heat():
    backends = {"base-db": _FakeBackend("base-db", ("fts", "pointers"), {"fts": [HIT_FTS]})}
    board = Pinboard()
    automatic_recall(RecallHint(("ostermann",)), board,
                     search=_search_binding(backends), tier="fast")
    assert backends["base-db"].touched == []
    # explicit_search with touch=True would have touched — prove the binding is the guard
    cards = {"base-db": backends["base-db"].card()}
    explicit_search(backends, cards, SearchRequest(query="ostermann", mode="fts", limit=3),
                    touch=True)
    assert backends["base-db"].touched == [[33]]


def test_hint_store_rejects_a_stale_older_turn():
    store = HintStore()
    scope = ScopeKey(session="s")
    assert store.put(scope, RecallHint(("neu",), turn=12)) is True
    assert store.put(scope, RecallHint(("alt",), turn=11)) is False
    assert store.put(scope, RecallHint(("gleich",), turn=12)) is True
    assert store.consume(scope).keywords == ("gleich",)
