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
    parse_text_hint,
    parse_tool_hint,
    recall_tool_schema,
    render_hint,
)
from memrack_core.wm.selection import SelectionPolicy, Selector


# ── fake search (wraps explicit_search like an adapter would) ───────────────

class _FakeBackend:
    def __init__(self, name, modes, hits):
        self.name = name
        self._modes = tuple(modes)
        self._hits = hits          # {mode: [hit, ...]}
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query, mode, limit):
        self.calls.append((query, mode, limit))
        return [dict(h) for h in (self._hits.get(mode) or [])][:limit]

    def card(self):
        return {"modes": list(self._modes)}


def _search_binding(backends):
    cards = {name: b.card() for name, b in backends.items()}

    def search(query, mode, limit):
        return explicit_search(backends, cards,
                               SearchRequest(query=query, mode=mode, limit=limit))
    return search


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


def test_parse_text_hint_uses_last_line_with_hashtags():
    text = "Das hab ich notiert. (#quatsch)\nNa gut.\nRECALL: #Ostermann #arztbesuch #Rente\n"
    assert parse_text_hint(text) == ("Ostermann", "arztbesuch", "Rente")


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
    def search(query, mode, limit):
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
