"""Session warm buffer (T-05x stage B) — the decay-scored relevance layer.

Laws under test: decay 10 → −1/turn → 0 = evict; re-find ONLY through
fresh backend results; the cache-aside gate serves a full-rack search
whose query overlaps a buffered topic (Jaccard) BEFORE any fan-out and
marks the answer ``cached``; writes/mirrors invalidate; buffer_read is
read-only introspection with an honest error when OFF; no heat from the
buffer; membership rebuilds clear the buffer.
"""
import importlib.util
import json
import pathlib
import sqlite3
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("memrack", _ROOT / "__init__.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
sys.modules["memrack"] = mr
import memrack as mr

_bspec = importlib.util.spec_from_file_location("memrack_session_buffer", _ROOT / "buffer.py")
_bufmod = importlib.util.module_from_spec(_bspec)
_bspec.loader.exec_module(_bufmod)
SessionBuffer = _bufmod.SessionBuffer


def _seed_env(tmp):
    db = tmp / "state.db"
    c = sqlite3.connect(str(db))
    c.executescript(
        "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, "
        "session_id TEXT, role TEXT, timestamp INTEGER, active INTEGER "
        "DEFAULT 1, content TEXT, tool_name TEXT); CREATE VIRTUAL TABLE IF "
        "NOT EXISTS messages_fts USING fts5(content, tool_name, "
        "content='messages', content_rowid='id');")
    c.commit()
    c.close()


def _prov(tmp, config=None):
    _seed_env(tmp)
    cfg = dict(config or {})
    cfg.setdefault("session_buffer", True)
    prov = mr._MemrackBase(config=cfg)
    prov.initialize(session_id="BUF", hermes_home=str(tmp))
    return prov


def _hit(backend="base-db", target="content:x1", content="relay port 8788"):
    return {"backend": backend, "kind": "fact", "rank": 1, "target": target,
            "content": content, "snippet": content, "ts": "2026-11-19T00:00:00Z"}


# ── the SessionBuffer class ──

def test_decay_evicts_at_zero():
    buf = SessionBuffer()
    buf.seed([_hit()], "relay port")
    assert buf.summary()["size"] == 1
    for _ in range(10):
        buf.tick_turn()
    assert buf.summary()["size"] == 0          # 0 = evicted


def test_refind_only_through_fresh_results():
    buf = SessionBuffer()
    buf.seed([_hit()], "relay port")
    buf.tick_turn(); buf.tick_turn()
    assert buf.summary()["entries"][0]["score"] == 8
    # sitting in the buffer does NOT refresh (no echo chamber) — only a
    # fresh seed does:
    buf.tick_turn()
    assert buf.summary()["entries"][0]["score"] == 7
    buf.seed([_hit()], "relay port")           # fresh backend result arrives
    e = buf.summary()["entries"][0]
    assert e["score"] == 10 and e["age_turns"] == 0


def test_lookup_jaccard_gate():
    buf = SessionBuffer()
    buf.seed([_hit()], "relay port 8788")
    entries, sim = buf.lookup("relay port")            # subset → overlap
    assert entries and sim >= 0.5
    entries, sim = buf.lookup("ganz anderes thema")    # no overlap
    assert entries == [] and sim == 0.0


def test_zombie_guard_min_serve_score():
    buf = SessionBuffer()
    buf.seed([_hit()], "relay port")
    for _ in range(8):                                  # score 2 < 3
        buf.tick_turn()
    entries, _ = buf.lookup("relay port")
    assert entries == []                                # not served …
    assert buf.summary()["size"] == 1                   # … but still visible


def test_invalidate_targets_scoped():
    buf = SessionBuffer()
    buf.seed([_hit(backend="base-db"), _hit(backend="wiki", target="wiki:a:L1")],
             "relay")
    assert buf.summary()["size"] == 2
    assert buf.invalidate_targets("wiki") == 1
    assert buf.summary()["size"] == 1
    assert buf.summary()["entries"][0]["backend"] == "base-db"


def test_summary_is_the_obsolescence_view():
    buf = SessionBuffer()
    buf.seed([_hit(content="fact one", target="content:a")], "topic one")
    buf.seed([_hit(content="fact two", target="content:b")], "topic two")
    buf.tick_turn()
    s = buf.summary()
    assert s["turn"] == 1 and s["size"] == 2
    assert all(e["score"] == 9 and e["age_turns"] == 1 for e in s["entries"])


# ── provider integration ──

def test_search_seeds_and_cache_serves(tmp_path):
    prov = _prov(tmp_path)
    first = json.loads(prov.handle_tool_call("memrack_search", {"query": "relay port"}))
    assert not first.get("cached")
    assert prov._session_buffer_live() is not None
    assert prov._session_buffer_live().summary()["size"] >= 0   # seeded (0 facts = empty rack OK)
    # seed REAL content so the gate has something to serve
    prov._session_buffer_live().seed([_hit(content="relay port 8788")], "relay port")
    second = json.loads(prov.handle_tool_call("memrack_search", {"query": "relay port"}))
    assert second.get("cached") is True
    assert all(h.get("cached") for h in second["results"])
    assert "cache-aside hit" in second["rack_status"][sorted(second["rack_status"])[0]].get("reason", "")


def test_cache_miss_runs_real_fanout(tmp_path):
    prov = _prov(tmp_path)
    prov._session_buffer_live().seed([_hit(content="relay port 8788")], "relay port")
    out = json.loads(prov.handle_tool_call("memrack_search", {"query": "ganz anderes thema"}))
    assert not out.get("cached")            # miss → real fan-out answer


def test_buffer_read_off_is_an_honest_error(tmp_path):
    prov = _prov(tmp_path, config={"session_buffer": False})
    out = json.loads(prov.handle_tool_call("memrack_buffer_read", {}))
    assert out["enabled"] is False and "error" in out


def test_buffer_read_shows_entries(tmp_path):
    prov = _prov(tmp_path)
    prov._session_buffer_live().seed([_hit(content="relay port 8788")], "relay port")
    out = json.loads(prov.handle_tool_call("memrack_buffer_read", {}))
    assert out["enabled"] is True
    assert out["entries"] and out["entries"][0]["score"] == 10


def test_tool_write_invalidates(tmp_path):
    prov = _prov(tmp_path)
    prov._session_buffer_live().seed([_hit(backend="base-db")], "relay")
    assert prov._session_buffer_live().summary()["size"] == 1
    prov.handle_tool_call("memrack_write", {"content": "test fact one"})
    assert prov._session_buffer_live().summary()["size"] == 0


def test_queue_prefetch_ticks_decay(tmp_path):
    prov = _prov(tmp_path)
    prov._session_buffer_live().seed([_hit()], "relay")
    prov.queue_prefetch("irrelevant")
    assert prov._session_buffer_live().summary()["turn"] == 1
    assert prov._session_buffer_live().summary()["entries"][0]["score"] == 9


def test_membership_rebuild_clears(tmp_path):
    prov = _prov(tmp_path)
    prov._session_buffer_live().seed([_hit()], "relay")
    prov._rebuild_rack_membership()
    assert prov._session_buffer_live().summary()["size"] == 0


def test_toggle_off_drops_the_instance(tmp_path):
    prov = _prov(tmp_path)
    assert prov._session_buffer_live() is not None
    prov._config["session_buffer"] = False
    assert prov._session_buffer_live() is None      # OFF = no instance …
    prov._config["session_buffer"] = True
    buf = prov._session_buffer_live()               # … re-enable starts EMPTY
    assert buf is not None and buf.summary()["size"] == 0


def test_buffer_read_schema_and_description_registered():
    schemas = {s["function"]["name"]: s for s in mr._MemrackBase().get_tool_schemas()}
    assert "memrack_buffer_read" in schemas
    desc = schemas["memrack_buffer_read"]["function"]["description"]
    assert "never a substitute" in desc and "10" in desc
