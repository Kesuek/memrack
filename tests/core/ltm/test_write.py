"""tests/core/ltm/test_write.py — write flow + memory mirror (L7)."""

import pytest

from memrack_core.kernel import events
from memrack_core.kernel.contracts import ScopeKey
from memrack_core.ltm.backends.base_db import BaseDbBackend
from memrack_core.ltm.write import mirror_memory_write, write_fact


class WriteBackend:
    """Fake fact backend: records every write() call and answers a fixed result."""

    def __init__(self, name="base-db", *, result=None, raises=None):
        self.name = name
        self.calls = []
        self._result = result
        self._raises = raises

    def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
        self.calls.append(
            {
                "kind": kind,
                "content": content,
                "tags": tags,
                "target_hint": target_hint,
                "session_id": session_id,
            }
        )
        if self._raises is not None:
            raise self._raises
        if self._result is not None:
            return dict(self._result)
        return {
            "status": "stored",
            "target": "fact:%d" % len(self.calls),
            "ts": "2026-12-27T10:00:00.000000Z",
        }


class NoWriteBackend:
    """A backend without an atomic write (capability = method presence)."""

    def __init__(self, name="wiki"):
        self.name = name

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        return None


class HookBackend:
    """Backend carrying a recording on_memory_write hook."""

    def __init__(self, name="base-db", *, result=None, raises=None):
        self.name = name
        self.calls = []
        self._result = result
        self._raises = raises

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        self.calls.append(
            {
                "action": action,
                "target": target,
                "content": content,
                "metadata": metadata,
                "session_id": session_id,
            }
        )
        if self._raises is not None:
            raise self._raises
        return self._result


@pytest.fixture()
def write_events():
    seen = []

    def handler(event):
        seen.append(event)

    sub = events.subscribe(events.WRITE_COMMITTED, handler)
    try:
        yield seen
    finally:
        sub.close()


# ── routing: explicit / default / floor ──────────────────────────────────────


def test_write_fact_explicit_backend_routes_and_returns_result():
    base = WriteBackend("base-db")
    other = WriteBackend("notes")
    out = write_fact(
        {"base-db": base, "notes": other}, {}, kind="explicit", content="the relay runs", backend="notes"
    )
    assert out["status"] == "stored"
    assert out["target"] == "fact:1"
    assert other.calls and not base.calls
    assert other.calls[0]["kind"] == "explicit"
    assert other.calls[0]["content"] == "the relay runs"


def test_write_fact_forwards_tags_target_hint_and_session():
    base = WriteBackend("base-db")
    write_fact(
        {"base-db": base},
        {},
        kind="curated",
        content="a curated line",
        tags=["import:MEMORY.md"],
        target_hint="builtin:MEMORY.md#abcdef12",
        session_id="S-42",
    )
    call = base.calls[0]
    assert call["kind"] == "curated"
    assert call["tags"] == ["import:MEMORY.md"]
    assert call["target_hint"] == "builtin:MEMORY.md#abcdef12"
    assert call["session_id"] == "S-42"


def test_write_fact_always_sends_target_hint_kwarg():
    base = WriteBackend("base-db")
    write_fact({"base-db": base}, {}, kind="explicit", content="a fact")
    assert base.calls[0]["target_hint"] is None


def test_write_fact_default_floor_prefers_base_db():
    base = WriteBackend("base-db")
    other = WriteBackend("aaa-other")
    out = write_fact({"aaa-other": other, "base-db": base}, {}, kind="explicit", content="a fact")
    assert out["status"] == "stored"
    assert base.calls and not other.calls


def test_write_fact_default_backend_config_beats_base_db():
    base = WriteBackend("base-db")
    other = WriteBackend("notes")
    write_fact(
        {"base-db": base, "notes": other}, {}, kind="explicit", content="a fact", default_backend="notes"
    )
    assert other.calls and not base.calls


def test_write_fact_default_backend_missing_from_rack_falls_to_floor():
    base = WriteBackend("base-db")
    write_fact(
        {"base-db": base}, {}, kind="explicit", content="a fact", default_backend="absent"
    )
    assert base.calls


def test_write_fact_floor_picks_first_sorted_write_backend_without_base_db():
    no_write = NoWriteBackend("aaa-nowrite")
    beta = WriteBackend("beta")
    gamma = WriteBackend("gamma")
    write_fact(
        {"gamma": gamma, "aaa-nowrite": no_write, "beta": beta},
        {},
        kind="explicit",
        content="a fact",
    )
    assert beta.calls and not gamma.calls


def test_write_fact_explicit_backend_skips_capability_floor():
    no_write = NoWriteBackend("wiki")
    base = WriteBackend("base-db")
    out = write_fact(
        {"base-db": base, "wiki": no_write}, {}, kind="explicit", content="a fact", backend="wiki"
    )
    assert "error" in out
    assert not base.calls


# ── kind + content validation ────────────────────────────────────────────────


def test_write_fact_curation_alias_normalizes_to_curated():
    base = WriteBackend("base-db")
    write_fact({"base-db": base}, {}, kind="curation", content="legacy vocabulary line")
    assert base.calls[0]["kind"] == "curated"


def test_write_fact_empty_kind_defaults_to_explicit():
    base = WriteBackend("base-db")
    write_fact({"base-db": base}, {}, kind="", content="a fact")
    assert base.calls[0]["kind"] == "explicit"


def test_write_fact_invalid_kind_returns_error_with_hint():
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="episodic", content="a fact")
    assert "error" in out
    assert "episodic" in out["error"]
    assert "explicit|curated" in out["hint"]
    assert not base.calls


def test_write_fact_blank_content_returns_error():
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="explicit", content="")
    assert out == {"error": "content required"}
    assert not base.calls


def test_write_fact_whitespace_content_returns_error():
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="explicit", content="   \n\t ")
    assert out == {"error": "content required"}
    assert not base.calls


def test_write_fact_strips_content_before_writing():
    base = WriteBackend("base-db")
    write_fact({"base-db": base}, {}, kind="explicit", content="  padded fact  \n")
    assert base.calls[0]["content"] == "padded fact"


# ── honest routing errors ────────────────────────────────────────────────────


def test_write_fact_unknown_backend_returns_error_with_registered_list():
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="explicit", content="x", backend="wiki")
    assert "unknown backend" in out["error"]
    assert "wiki" in out["error"]
    assert out["hint"] == "registered: base-db"
    assert not base.calls


def test_write_fact_backend_without_write_returns_honest_error_and_hint():
    out = write_fact(
        {"wiki": NoWriteBackend("wiki")}, {}, kind="explicit", content="x", backend="wiki"
    )
    assert out["error"] == "backend 'wiki' does not carry an atomic write"
    assert "wiki page" in out["hint"]
    assert "memrack_write without the backend param" in out["hint"]


def test_write_fact_empty_rack_returns_no_backend_error():
    out = write_fact({}, {}, kind="explicit", content="x")
    assert out["error"] == "no backend for kind 'explicit' in the rack"
    assert out["hint"] == "memrack_status shows the cards"


def test_write_fact_rack_without_any_write_backend_returns_error():
    out = write_fact({"wiki": NoWriteBackend("wiki")}, {}, kind="explicit", content="x")
    assert "error" in out and "hint" in out


# ── backend failures ─────────────────────────────────────────────────────────


def test_write_fact_backend_exception_returns_error_dict():
    base = WriteBackend("base-db", raises=RuntimeError("disk full"))
    out = write_fact({"base-db": base}, {}, kind="explicit", content="x")
    assert out == {"error": "write failed: RuntimeError: disk full"}


def test_write_fact_non_dict_result_returns_error_dict():
    class BadBackend(WriteBackend):
        def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
            return "not-a-dict"

    out = write_fact({"base-db": BadBackend("base-db")}, {}, kind="explicit", content="x")
    assert out["error"].startswith("write failed: AssertionError:")
    assert "must report a dict" in out["error"]


# ── WriteCommitted event ─────────────────────────────────────────────────────


def test_write_fact_emits_write_committed_event(write_events):
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="explicit", content="a fact")
    assert len(write_events) == 1
    event = write_events[0]
    assert event.TYPE == events.WRITE_COMMITTED
    assert event.backend == "base-db"
    assert event.targets == (out["target"],)
    assert event.kind == "explicit"
    assert event.ts == "2026-12-27T10:00:00.000000Z"
    assert isinstance(event.scope, ScopeKey)


def test_write_fact_duplicate_status_still_emits_event(write_events):
    base = WriteBackend(
        "base-db", result={"status": "duplicate", "target": "fact:9", "ts": "2026-12-27T11:11:11.111111Z"}
    )
    out = write_fact({"base-db": base}, {}, kind="curated", content="a dup")
    assert out["status"] == "duplicate"
    assert len(write_events) == 1
    assert write_events[0].targets == ("fact:9",)
    assert write_events[0].kind == "curated"


def test_write_fact_event_targets_empty_when_result_has_no_target(write_events):
    base = WriteBackend("base-db", result={"status": "stored"})
    write_fact({"base-db": base}, {}, kind="explicit", content="a fact")
    assert write_events[0].targets == ()
    assert write_events[0].ts is None


def test_write_fact_errors_emit_no_event(write_events):
    base = WriteBackend("base-db", raises=RuntimeError("boom"))
    write_fact({"base-db": base}, {}, kind="explicit", content="x")
    write_fact({"base-db": base}, {}, kind="explicit", content="")
    write_fact({"base-db": base}, {}, kind="explicit", content="x", backend="nope")
    assert write_events == []


def test_write_fact_event_carries_session_in_scope(write_events):
    base = WriteBackend("base-db")
    write_fact({"base-db": base}, {}, kind="explicit", content="a fact", session_id="sess-7")
    assert write_events[0].scope.session == "sess-7"


def test_write_fact_event_tolerates_unusable_session_id(write_events):
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="explicit", content="a fact", session_id="bad\x00id")
    assert out["status"] == "stored"
    assert len(write_events) == 1
    assert write_events[0].scope.session == ""


def test_write_fact_emit_failure_never_breaks_the_write(write_events, monkeypatch):
    def explode(_event):
        raise RuntimeError("bus down")

    monkeypatch.setattr(events.BUS, "emit", explode)
    base = WriteBackend("base-db")
    out = write_fact({"base-db": base}, {}, kind="explicit", content="a fact")
    assert out["status"] == "stored"


def test_write_fact_event_dict_shape(write_events):
    base = WriteBackend("base-db")
    write_fact({"base-db": base}, {}, kind="explicit", content="a fact")
    payload = write_events[0].to_dict()
    assert payload["backend"] == "base-db"
    assert payload["targets"] == ["fact:1"]
    assert payload["kind"] == "explicit"
    assert set(payload["scope"]) == {"profile", "client", "session", "agent"}


# ── argument validation / cards slot ─────────────────────────────────────────


def test_write_fact_cards_argument_does_not_alter_result():
    base = WriteBackend("base-db")
    cards = {"base-db": {"name": "base-db", "write": True}}
    out = write_fact({"base-db": base}, cards, kind="explicit", content="a fact")
    assert out == {"status": "stored", "target": "fact:1", "ts": "2026-12-27T10:00:00.000000Z"}


def test_write_fact_rejects_non_mapping_backends():
    with pytest.raises(TypeError):
        write_fact(["base-db"], {}, kind="explicit", content="a fact")


def test_write_fact_rejects_non_mapping_cards():
    with pytest.raises(TypeError):
        write_fact({"base-db": WriteBackend("base-db")}, ["card"], kind="explicit", content="x")


# ── memory mirror ────────────────────────────────────────────────────────────


def test_mirror_memory_write_delegates_to_hook():
    backend = HookBackend("base-db", result={"status": "stored", "target": "builtin:MEMORY.md#ab12"})
    out = mirror_memory_write(
        backend,
        "add",
        "MEMORY.md",
        "a mirrored line",
        {"previous_content": None},
        session_id="S9",
    )
    assert out == {"status": "stored", "target": "builtin:MEMORY.md#ab12"}
    assert backend.calls == [
        {
            "action": "add",
            "target": "MEMORY.md",
            "content": "a mirrored line",
            "metadata": {"previous_content": None},
            "session_id": "S9",
        }
    ]


def test_mirror_memory_write_without_hook_returns_none():
    assert mirror_memory_write(object(), "add", "MEMORY.md", "x") is None


def test_mirror_memory_write_without_backend_returns_none():
    assert mirror_memory_write(None, "add", "MEMORY.md", "x") is None


def test_mirror_memory_write_lets_hook_errors_propagate():
    backend = HookBackend("base-db", raises=ValueError("bad entry"))
    with pytest.raises(ValueError, match="bad entry"):
        mirror_memory_write(backend, "add", "MEMORY.md", "x")


def test_mirror_memory_write_defaults_metadata_and_session():
    backend = HookBackend("base-db", result={"status": "stored"})
    mirror_memory_write(backend, "remove", "MEMORY.md", "old line")
    call = backend.calls[0]
    assert call["metadata"] is None
    assert call["session_id"] == ""


# ── real base-db integration ─────────────────────────────────────────────────


def test_write_fact_with_real_base_db_stores_and_searches(tmp_path, write_events):
    backend = BaseDbBackend()
    backend.initialize(session_id="W1", hermes_home=str(tmp_path / "home"))
    try:
        out = write_fact(
            {"base-db": backend}, {}, kind="explicit", content="relay runs on lxc 903"
        )
        assert out["status"] == "stored"
        hits = backend.search("relay", "fts", 5)
        assert hits and out["target"] in {hit["target"] for hit in hits}
        assert len(write_events) == 1
        assert write_events[0].targets == (out["target"],)
        dup = write_fact(
            {"base-db": backend}, {}, kind="explicit", content="relay runs on lxc 903"
        )
        assert dup["status"] == "duplicate"
        assert dup["target"] == out["target"]
    finally:
        backend.shutdown()
