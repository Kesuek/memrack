"""tests/core/flows/test_automatic_recall.py — automatic recall flow (L2 flows).

    text + active pins -> wm.recall (query prep + generation guard)
    -> guarded hits -> wm.publish (pinboard) -> wm.select (tail block)
"""

import pytest

from memrack_core.flows import automatic_recall as flow
from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import (
    PIN_FIELDS,
    SelectionPolicy,
    estimate_tokens,
)
from memrack_core.ltm.cards import card_for_backend
from memrack_core.wm.ops import WmOps


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    telemetry.reset("ltm")
    yield
    telemetry.reset("wm")
    telemetry.reset("ltm")


class FakeBackend:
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


class FakeRack:
    def __init__(self, backends):
        self.backends = dict(backends)
        self.cards = {name: card_for_backend(be) for name, be in backends.items()}


def _hit(backend="base-db", target="t1", *, hid=1, content="relay port 443", score=0.5):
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


def _racket(*hits):
    backend = FakeBackend("base-db", ("fts",), hits={"fts": list(hits)})
    return FakeRack({"base-db": backend}), backend


def test_query_is_built_from_text_and_active_pins():
    wm = WmOps()
    wm.publish([_hit(target="t1", content="relay port 443")], query="earlier")
    seen = []

    def search_fn(query):
        seen.append(query)
        return []

    out = flow.run(None, wm, "where is the relay", search_fn=search_fn)

    assert len(seen) == 1
    assert seen[0].startswith("where is the relay")
    assert "relay port 443" in seen[0]
    assert out["query"] == seen[0]
    assert out["stale"] is False


def test_hits_are_published_to_the_pinboard_as_pins():
    wm = WmOps()
    hits = [_hit(target="t1", content="relay port 443", score=0.9)]

    out = flow.run(None, wm, "relay", search_fn=lambda query: hits)

    pins = wm.snapshot()
    assert [pin.ref for pin in pins] == ["base-db:t1"]
    pin = pins[0]
    assert pin.backend == "base-db"
    assert pin.content == "relay port 443"
    assert pin.tokens == estimate_tokens("relay port 443")
    assert pin.activation == wm.pinboard.max_score
    # the guarded recall seeds the hit inside the engine; the flow's own
    # publish step re-stamps exactly those guarded hits (telemetry-visible)
    assert telemetry.value("wm.pins.refreshed") == 1.0
    assert telemetry.value("wm.pins") == 1.0
    assert out["published"] == {"added": 0, "refreshed": 1, "size": 1}
    assert [p["ref"] for p in out["pins"]] == ["base-db:t1"]
    assert set(out["pins"][0]) == set(PIN_FIELDS)
    assert out["hits"] == hits


def test_default_search_uses_the_rack_with_touch_false():
    rack, backend = _racket(_hit(target="t1", hid=11))
    wm = WmOps()

    out = flow.run(rack, wm, "relay port")

    assert backend.calls, "the rack backend was searched through the default callable"
    assert backend.calls[0][1].startswith("relay port")
    assert backend.touched == [], "automatic recall never writes heat"
    assert [hit["backend"] for hit in out["hits"]] == ["base-db"]
    assert [pin.ref for pin in wm.snapshot()] == ["base-db:t1"]
    assert out["stale"] is False


def test_injected_search_fn_is_the_only_search_injection():
    rack, backend = _racket(_hit(target="t1"))
    wm = WmOps()
    seen = []

    def search_fn(query):
        seen.append(query)
        return [_hit(target="t2", content="injected hit")]

    out = flow.run(rack, wm, "relay", search_fn=search_fn)

    assert len(seen) == 1
    assert backend.calls == [], "an injected search_fn replaces the rack callable"
    assert [pin.ref for pin in wm.snapshot()] == ["base-db:t2"]
    assert "injected hit" in out["section"]


def test_stale_recall_is_discarded():
    wm = WmOps()

    def search_fn(query):
        wm.reset()  # a newer generation starts while the search is in flight
        return [_hit(target="late", content="late hit")]

    out = flow.run(None, wm, "relay", search_fn=search_fn)

    assert out["stale"] is True
    assert out["hits"] == []
    assert out["pins"] == []
    assert out["selected"] == []
    assert out["section"] == ""
    assert out["published"] == {"added": 0, "refreshed": 0, "size": 0}
    assert wm.snapshot() == []
    assert telemetry.value("wm.recall.stale") == 1.0
    assert telemetry.value("wm.flows.automatic_recall.stale") == 1.0


def test_section_is_the_selected_tail_block():
    wm = WmOps()
    hits = [
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", content="other content", hid=2, score=0.4),
    ]

    out = flow.run(None, wm, "relay", search_fn=lambda query: hits)

    assert out["section"].splitlines() == [
        "- [base-db] relay port 443",
        "- [base-db] other content",
    ]
    assert [p["ref"] for p in out["selected"]] == ["base-db:t1", "base-db:t2"]
    assert out["dropped"] == []
    assert telemetry.value("wm.selection.runs") == 1.0


def test_policy_limits_the_section_and_reports_dropped_reasons():
    wm = WmOps()
    hits = [
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", content="other content", hid=2, score=0.4),
    ]
    policy = SelectionPolicy(budget_tokens=5, max_items=8, hysteresis=False)

    out = flow.run(None, wm, "relay", search_fn=lambda query: hits, policy=policy)

    assert [p["ref"] for p in out["selected"]] == ["base-db:t1"]
    assert out["dropped"] == [{"ref": "base-db:t2", "reason": "budget"}]
    assert out["section"] == "- [base-db] relay port 443"


def test_limit_caps_hits_and_pins():
    wm = WmOps()
    hits = [_hit(target=f"t{i}", hid=i, content=f"hit {i}") for i in range(1, 5)]

    out = flow.run(None, wm, "hit", search_fn=lambda query: hits, limit=2)

    assert [hit["target"] for hit in out["hits"]] == ["t1", "t2"]
    assert [pin.ref for pin in wm.snapshot()] == ["base-db:t1", "base-db:t2"]


def test_no_hits_keeps_the_board_empty_and_the_section_empty():
    wm = WmOps()

    out = flow.run(None, wm, "nothing here", search_fn=lambda query: [])

    assert out["hits"] == []
    assert out["pins"] == []
    assert out["selected"] == []
    assert out["section"] == ""
    assert out["published"] == {"added": 0, "refreshed": 0, "size": 0}
    assert wm.snapshot() == []


def test_result_shape_is_documented_and_counters_grow():
    wm = WmOps()
    out = flow.run(None, wm, "relay", search_fn=lambda query: [_hit(target="t1")])

    assert set(out) == {
        "query",
        "stale",
        "generation",
        "hits",
        "published",
        "pins",
        "selected",
        "dropped",
        "section",
        "hint",
    }
    assert out["hint"]["keywords"] == ["relay"]
    assert out["generation"] == 1
    assert telemetry.value("wm.flows.automatic_recall.runs") == 1.0
    assert telemetry.value("wm.flows.automatic_recall.hits") == 1.0


def test_run_requires_wm_and_a_search_source():
    with pytest.raises(TypeError):
        flow.run(None, None, "relay", search_fn=lambda query: [])
    with pytest.raises(TypeError):
        flow.run(None, WmOps(), "relay")
