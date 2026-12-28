"""tests/core/flows/test_explicit_search.py — explicit search flow (L2 flows).

The flow is pure delegation over `memrack_core.ltm.search_flow.explicit_search`:
rack -> (backends, cards) -> answer wire dict. No own routing, no own fusion.
"""

import pytest

from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import ANSWER_FIELDS, Card, SearchRequest
from memrack_core.ltm import search_flow
from memrack_core.ltm.cards import card_for_backend
from memrack_core.flows import explicit_search as flow


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("ltm")
    yield
    telemetry.reset("ltm")


class FakeBackend:
    """Duck backend: cards from card_modes(), deterministic canned hits + touch log."""

    def __init__(self, name="base-db", modes=("fts",), *, hits=None, touched=None, calls=None):
        self.name = name
        self.search_modes = tuple(modes)
        self._hits = hits or {}
        self.calls = calls if calls is not None else []
        self.touched = touched if touched is not None else []

    def card_modes(self):
        return tuple(self.search_modes)

    def search(self, query, mode, k, session_id=""):
        self.calls.append((mode, query, k))
        return [dict(hit) for hit in self._hits.get(mode, [])]

    def touch(self, ids):
        self.touched.append(list(ids))


class FakeRack:
    """Rack surface a flow relies on: a consistent (backends, cards) pair."""

    def __init__(self, backends):
        self.backends = dict(backends)
        self.cards = {name: card_for_backend(be) for name, be in backends.items()}


def _hit(backend="base-db", target="t1", *, hid=1, content=None):
    return {
        "backend": backend,
        "kind": "fact",
        "id": hid,
        "content": content if content is not None else f"content {target}",
        "target": target,
        "rank": 1,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }


def _rack_with_hits(**kwargs):
    backend = FakeBackend("base-db", ("fts", "pointers"), **kwargs)
    return FakeRack({"base-db": backend}), backend


def test_run_delegates_to_ltm_search_flow_and_returns_answer_dict():
    rack, backend = _rack_with_hits(hits={"fts": [_hit(target="t1")]})

    out = flow.run(rack, SearchRequest(query="relay port", limit=5))

    assert set(ANSWER_FIELDS) <= set(out)
    assert out["query"] == "relay port"
    assert out["error"] is None and out["error_kind"] is None
    assert out["cached"] is False
    assert len(out["results"]) == 1
    assert out["results"][0]["backend"] == "base-db"
    assert out["results"][0]["mode"] == "fts"
    # the rack's backend actually answered (delegation, not a canned answer)
    assert backend.calls and backend.calls[0][1] == "relay port"
    # cards-derived routing: the one card carrying fts ran, nothing else
    assert out["rack_status"]["base-db"]["participation"] == "searched"


def test_touch_defaults_on_and_touch_false_is_forwarded():
    rack, backend = _rack_with_hits(hits={"fts": [_hit(target="t1", hid=7)]})

    flow.run(rack, SearchRequest(query="relay port"))
    assert backend.touched == [[7]]

    backend.touched.clear()
    out = flow.run(rack, SearchRequest(query="relay port"), touch=False)
    assert backend.touched == []          # recall-style call writes no heat
    assert len(out["results"]) == 1       # but still returns the hits


def test_run_forwards_budget_workers_and_touch_unchanged(monkeypatch):
    seen = {}

    def fake_search(backends, cards, req, *, budget_s=2.0, max_workers=8, touch=True):
        seen["backends"] = sorted(backends)
        seen["cards"] = sorted(cards)
        seen["req"] = req
        seen["budget_s"] = budget_s
        seen["max_workers"] = max_workers
        seen["touch"] = touch
        return {"query": req.query, "results": [], "error": None}

    monkeypatch.setattr(search_flow, "explicit_search", fake_search)
    rack, _backend = _rack_with_hits()
    req = SearchRequest(query="relay port", limit=4)

    out = flow.run(rack, req, budget_s=0.25, max_workers=2, touch=False)

    assert seen == {
        "backends": ["base-db"],
        "cards": ["base-db"],
        "req": req,
        "budget_s": 0.25,
        "max_workers": 2,
        "touch": False,
    }
    assert out["results"] == []


def test_run_accepts_a_mapping_request_and_coerces_it_in_ltm():
    rack, _backend = _rack_with_hits(hits={"fts": [_hit(target="t1")]})

    out = flow.run(rack, {"query": "relay port", "limit": 3})

    assert out["query"] == "relay port"
    assert len(out["results"]) == 1


def test_run_empty_query_is_an_honest_error_answer():
    rack, backend = _rack_with_hits(hits={"fts": [_hit(target="t1")]})

    out = flow.run(rack, SearchRequest(query="   "))

    assert out["error_kind"] == "empty_query"
    assert out["results"] == []
    assert out["hint"]
    assert backend.calls == []


def test_run_requires_a_rack_with_backends_and_cards():
    req = SearchRequest(query="relay port")
    with pytest.raises(TypeError):
        flow.run(None, req)
    with pytest.raises(TypeError):
        flow.run(object(), req)


def test_run_prefers_the_rack_snapshot_pair_when_offered():
    backend = FakeBackend("other", ("fts",), hits={"fts": [_hit(backend="other", target="t9")]})
    card = Card(name="other", modes=["fts"], search=True, built_in=True)

    class SnapshotRack:
        backends = {}
        cards = {}

        def _snapshot(self):
            return {"other": backend}, {"other": card}

    out = flow.run(SnapshotRack(), SearchRequest(query="relay port"))

    assert [hit["backend"] for hit in out["results"]] == ["other"]


def test_run_counts_runs_and_hits_in_the_shared_registry():
    rack, _backend = _rack_with_hits(hits={"fts": [_hit(target="t1"), _hit(target="t2", hid=2)]})

    flow.run(rack, SearchRequest(query="relay port"))
    flow.run(rack, SearchRequest(query="relay port"))

    assert telemetry.value("ltm.flows.explicit_search.runs") == 2.0
    assert telemetry.value("ltm.flows.explicit_search.hits") == 4.0
