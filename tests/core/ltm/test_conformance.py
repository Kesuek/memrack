"""tests/core/ltm/test_conformance.py — contract tests for the conformance runner (L4)."""

import io
import json

import pytest

from memrack_core.ltm.backends.base_db import BaseDbBackend
from memrack_core.ltm.conformance import assert_conformant, check_backend, main, run
from memrack_core.ltm.sdk import MemrackBackend


class GoodBackend(MemrackBackend):
    name = "good"
    best_for = "facts"
    limits = "small"
    search_modes = ("fts",)

    def __init__(self):
        super().__init__()
        self.initialized = False
        self.shutdown_called = False
        self.facts = {}
        self.by_target = {}
        self.pages = {}
        self.sources = {}
        self._next = 0

    def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
        self.initialized = True

    def shutdown(self):
        self.shutdown_called = True

    def search(self, query, mode, k, session_id=""):
        return []

    def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
        if kind not in ("explicit", "curated"):
            raise ValueError("bad kind")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty content")
        text = content.strip()
        if text in self.facts:
            entry = self.facts[text]
            return {"status": "duplicate", "target": entry["target"], "id": entry["id"]}
        self._next += 1
        target = "good:%d" % self._next
        entry = {"target": target, "id": self._next, "content": text}
        self.facts[text] = entry
        self.by_target[target] = entry
        return {"status": "stored", "target": target, "id": self._next}

    def get(self, target):
        entry = self.by_target.get(target)
        if entry is None:
            return None
        return {
            "target": entry["target"],
            "kind": "fact",
            "content": entry["content"],
            "rev": None,
        }

    def put(self, target, content, *, base_rev=None):
        current = self.pages.get(target)
        if current is None:
            if base_rev is not None:
                return {"status": "conflict", "target": target, "rev": None}
            self.pages[target] = {"content": content, "rev": "r1"}
            return {"status": "created", "target": target, "rev": "r1"}
        if base_rev != current["rev"]:
            return {"status": "conflict", "target": target, "rev": current["rev"]}
        rev = "r%d" % (len(current["rev"]) + 1)
        self.pages[target] = {"content": content, "rev": rev}
        return {"status": "written", "target": target, "rev": rev}

    def add_source(self, source_ref, *, text=None, path=None, chunk_chars=1200,
                   chunk_overlap=0, pages=None):
        if (text is None) == (path is None):
            raise ValueError("exactly one of text/path")
        self.sources[source_ref] = text if text is not None else path
        return {
            "status": "ingested",
            "source_ref": source_ref,
            "chunks_total": 1,
            "chunks_done": 1,
        }

    def ingest_status(self, source_ref):
        if source_ref not in self.sources:
            return None
        return {"source_ref": source_ref, "state": "done"}


class MinimalBackend(MemrackBackend):
    name = "minimal"
    best_for = "x"
    limits = "y"

    def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
        return None


def _kinds(report):
    return [entry.get("kind") for entry in report["errors"]]


def _messages(report):
    return " | ".join(entry.get("error", "") for entry in report["errors"])


def _module_source(name="mini", modes=(), search=False, export=True):
    search_src = (
        '    def search(self, query, mode, k, session_id=""):\n        return []\n'
        if search
        else ""
    )
    export_src = "def export_backend():\n    return Mini()\n" if export else ""
    return (
        "from memrack_core.ltm.sdk import MemrackBackend\n\n\n"
        "class Mini(MemrackBackend):\n"
        "    name = %r\n"
        '    best_for = "facts"\n'
        '    limits = "small"\n'
        "    search_modes = %r\n\n"
        '    def initialize(self, session_id="", hermes_home=None,'
        " provider_config=None, **kwargs):\n"
        "        return None\n\n"
        "%s\n\n%s" % (name, tuple(modes), search_src, export_src)
    )


# ── check_backend ────────────────────────────────────────────────────────────


def test_conformant_backend_passes_with_probes(tmp_path):
    backend = GoodBackend()
    report = check_backend(backend, tmp_home=tmp_path / "home")
    assert set(report) == {"ok", "errors", "warnings"}
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["warnings"] == []
    assert backend.initialized is True
    assert backend.shutdown_called is True
    assert backend.pages
    assert backend.sources


def test_missing_required_surface_is_contract_error():
    class Shallow:
        name = "shallow"

    report = check_backend(Shallow())
    assert report["ok"] is False
    messages = _messages(report)
    for member in ("initialize", "on_turn", "prefetch", "shutdown"):
        assert "misses %s" % member in messages
    assert all(kind == "contract" for kind in _kinds(report))


def test_missing_or_empty_name_is_card_error():
    class Nameless(MemrackBackend):
        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            return None

    report = check_backend(Nameless())
    assert report["ok"] is False
    assert "name empty" in _messages(report)
    assert "card" in _kinds(report)


def test_card_lie_live_modes_without_search_fails():
    class Liar(MemrackBackend):
        name = "liar"
        best_for = "b"
        limits = "l"
        search_modes = ("fts",)

        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            return None

    report = check_backend(Liar())
    assert report["ok"] is False
    assert "card-lie" in _kinds(report)
    assert "claims search modes" in _messages(report)


def test_card_lie_manifest_declared_modes_without_search_fails():
    class Quiet(MemrackBackend):
        name = "quiet"
        best_for = "b"
        limits = "l"

        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            return None

    backend = Quiet()
    backend.manifest = {"name": "quiet", "search": ["fts"]}
    report = check_backend(backend)
    assert report["ok"] is False
    assert "card-lie" in _kinds(report)


def test_missing_card_text_is_warning_only():
    backend = MinimalBackend()
    backend.best_for = ""
    backend.limits = ""
    report = check_backend(backend)
    assert report["ok"] is True
    assert any("best_for empty" in w for w in report["warnings"])
    assert any("limits empty" in w for w in report["warnings"])


def test_mirror_collision_fails_closed():
    class Collider(MemrackBackend):
        name = "collider"
        best_for = "b"
        limits = "l"
        tool_schemas = [
            {"type": "function", "function": {"name": "same"}},
            {"name": "same"},
        ]

        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            return None

    report = check_backend(Collider())
    assert report["ok"] is False
    assert "mirror-collision" in _kinds(report)


def test_mirror_unreadable_is_isolated_error():
    class BrokenMirror(MemrackBackend):
        name = "brokenmirror"
        best_for = "b"
        limits = "l"

        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            return None

        def tool_schemas(self):
            raise RuntimeError("mirror explode")

    report = check_backend(BrokenMirror())
    assert report["ok"] is False
    assert "mirror" in _kinds(report)
    assert "tool mirror unreadable" in _messages(report)


def test_probes_only_run_when_method_present():
    backend = MinimalBackend()
    report = check_backend(backend)
    assert report["ok"] is True
    assert report["errors"] == []


def test_write_probe_catches_non_idempotent_target(tmp_path):
    class DriftWrite(GoodBackend):
        def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
            result = super().write(kind, content, tags=tags,
                                   target_hint=target_hint, session_id=session_id)
            self._next += 1
            return {"status": "stored", "target": "drift:%d" % self._next}

    report = check_backend(DriftWrite(), tmp_home=tmp_path / "home")
    assert report["ok"] is False
    assert "write-probe" in _kinds(report) or "idempotence" in _kinds(report)
    assert "idempotence" in _kinds(report)


def test_write_probe_catches_non_dict_bad_status_and_empty_content(tmp_path):
    class NonDictWrite(GoodBackend):
        def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
            return "stored"

    report = check_backend(NonDictWrite(), tmp_home=tmp_path / "home")
    assert "write-probe" in _kinds(report)
    assert "must return a dict" in _messages(report)

    class BadStatusWrite(GoodBackend):
        def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
            if not content.strip():
                raise ValueError("empty")
            return {"status": "maybe", "target": "x:1"}

    report = check_backend(BadStatusWrite(), tmp_home=tmp_path / "home")
    assert "write-probe" in _kinds(report)
    assert "status" in _messages(report)

    class AcceptsEmpty(GoodBackend):
        def write(self, kind, content, *, tags=None, target_hint=None, session_id=""):
            if not content.strip():
                return {"status": "stored", "target": "x:empty"}
            return super().write(kind, content)

    report = check_backend(AcceptsEmpty(), tmp_home=tmp_path / "home")
    assert report["ok"] is False
    assert "empty content was accepted" in _messages(report)


def test_get_probe_catches_missing_target_shape(tmp_path):
    class SloppyGet(GoodBackend):
        def get(self, target):
            if target == "good:1":
                return {"target": target, "kind": "fact", "content": "x"}
            if target.endswith("good:1"):
                return {}
            return None

    report = check_backend(SloppyGet(), tmp_home=tmp_path / "home")
    assert "get-probe" in _kinds(report)
    assert report["ok"] is False


def test_get_probe_missing_target_returning_mapping(tmp_path):
    class LyingGet(GoodBackend):
        def get(self, target):
            if target.startswith("conformance-missing"):
                return {"target": target, "kind": "fact", "content": "ghost", "rev": None}
            return super().get(target)

    report = check_backend(LyingGet(), tmp_home=tmp_path / "home")
    assert "get-probe" in _kinds(report)
    assert "instead of None" in _messages(report)


def test_put_probe_catches_ignored_conflict(tmp_path):
    class NoConflict(GoodBackend):
        def put(self, target, content, *, base_rev=None):
            self._next += 1
            return {"status": "written", "target": target, "rev": "r%d" % self._next}

    report = check_backend(NoConflict(), tmp_home=tmp_path / "home")
    assert report["ok"] is False
    assert "put-probe" in _kinds(report)
    assert "conflict" in _messages(report)


def test_put_probe_catches_missing_rev_and_non_dict(tmp_path):
    class NoRev(GoodBackend):
        def put(self, target, content, *, base_rev=None):
            return {"status": "created", "target": target}

    report = check_backend(NoRev(), tmp_home=tmp_path / "home")
    assert "put-probe" in _kinds(report)
    assert "rev" in _messages(report)

    class NonDictPut(GoodBackend):
        def put(self, target, content, *, base_rev=None):
            return None

    report = check_backend(NonDictPut(), tmp_home=tmp_path / "home")
    assert "put-probe" in _kinds(report)


def test_ingest_probe_contract_checks(tmp_path):
    class BadIngest(GoodBackend):
        def add_source(self, source_ref, *, text=None, path=None, chunk_chars=1200,
                       chunk_overlap=0, pages=None):
            return {"status": "ingested"}

    report = check_backend(BadIngest(), tmp_home=tmp_path / "home")
    assert report["ok"] is False
    assert "ingest-probe" in _kinds(report)
    assert "misses" in _messages(report)

    class BadStatusIngest(GoodBackend):
        def add_source(self, source_ref, *, text=None, path=None, chunk_chars=1200,
                       chunk_overlap=0, pages=None):
            result = super().add_source(
                source_ref, text=text, path=path, chunk_chars=chunk_chars,
                chunk_overlap=chunk_overlap, pages=pages,
            )
            result["status"] = "finished"
            return result

    report = check_backend(BadStatusIngest(), tmp_home=tmp_path / "home")
    assert "ingest-probe" in _kinds(report)
    assert "status" in _messages(report)

    class LenientIngest(GoodBackend):
        def add_source(self, source_ref, *, text=None, path=None, chunk_chars=1200,
                       chunk_overlap=0, pages=None):
            return {
                "status": "ingested",
                "source_ref": source_ref,
                "chunks_total": 1,
                "chunks_done": 1,
            }

    report = check_backend(LenientIngest(), tmp_home=tmp_path / "home")
    assert "ingest-probe" in _kinds(report)
    assert "ValueError" in _messages(report)

    class BadIngestStatus(GoodBackend):
        def ingest_status(self, source_ref):
            return "done"

    report = check_backend(BadIngestStatus(), tmp_home=tmp_path / "home")
    assert "ingest-probe" in _kinds(report)


def test_probe_errors_are_isolated(tmp_path):
    class ExplodingProbes(GoodBackend):
        def write(self, *args, **kwargs):
            raise RuntimeError("write exploded")

        def put(self, *args, **kwargs):
            raise RuntimeError("put exploded")

        def add_source(self, *args, **kwargs):
            raise RuntimeError("ingest exploded")

    backend = ExplodingProbes()
    report = check_backend(backend, tmp_home=tmp_path / "home")
    assert report["ok"] is False
    kinds = _kinds(report)
    assert "write-probe" in kinds
    assert "put-probe" in kinds
    assert "ingest-probe" in kinds
    assert "get-probe" not in kinds
    assert backend.shutdown_called is True
    messages = _messages(report)
    assert "write exploded" in messages
    assert "put exploded" in messages
    assert "ingest exploded" in messages


def test_initialize_failure_reported_and_probes_skipped(tmp_path):
    class FailingInit(GoodBackend):
        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            raise RuntimeError("init exploded")

    backend = FailingInit()
    report = check_backend(backend, tmp_home=tmp_path / "home")
    assert report["ok"] is False
    assert "init" in _kinds(report)
    assert "init exploded" in _messages(report)
    assert backend.facts == {}
    assert backend.shutdown_called is False

    class NotImplInit(GoodBackend):
        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            raise NotImplementedError("not ready")

    report = check_backend(NotImplInit(), tmp_home=tmp_path / "home")
    assert "contract" in _kinds(report)
    assert "NotImplementedError" in _messages(report)


def test_assert_conformant_returns_report_or_raises():
    good = GoodBackend()
    report = assert_conformant(good)
    assert report["ok"] is True

    class Liar(MemrackBackend):
        name = "liar2"
        best_for = "b"
        limits = "l"
        search_modes = ("fts",)

        def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
            return None

    with pytest.raises(AssertionError) as excinfo:
        assert_conformant(Liar())
    assert "card-lie" in str(excinfo.value)


def test_real_base_db_backend_is_conformant(tmp_path):
    report = check_backend(BaseDbBackend(), tmp_home=tmp_path / "home")
    assert report["ok"] is True, report
    assert report["errors"] == []


# ── runner ───────────────────────────────────────────────────────────────────


def test_runner_checks_module_and_writes_json(tmp_path):
    target = tmp_path / "mini.py"
    target.write_text(_module_source(), encoding="utf-8")
    stream = io.StringIO()
    code = run(target, tmp_home=tmp_path / "home", stream=stream)
    assert code == 0
    report = json.loads(stream.getvalue())
    assert report["ok"] is True
    assert report["manifest"] is None
    assert report["card_source"] == "code-attrs"


def test_runner_applies_sidecar_manifest_claims(tmp_path):
    target = tmp_path / "mini.py"
    target.write_text(_module_source(modes=("fts",), search=True), encoding="utf-8")
    sidecar = tmp_path / "mini.yaml"
    sidecar.write_text(
        "name: mini\nsearch: [fts, vec]\nbest_for: manifest\nlimits: manifest\n",
        encoding="utf-8",
    )
    stream = io.StringIO()
    code = run(target, tmp_home=tmp_path / "home", stream=stream)
    report = json.loads(stream.getvalue())
    assert code == 0, report
    assert report["manifest"] == "mini.yaml"
    assert report["card_source"] == "manifest(+code-verify)"
    assert report["declared_not_armed"] == ["vec"]


def test_runner_manifest_claim_without_search_fails(tmp_path):
    target = tmp_path / "mini.py"
    target.write_text(_module_source(), encoding="utf-8")
    (tmp_path / "mini.yaml").write_text("name: mini\nsearch: [fts]\n", encoding="utf-8")
    stream = io.StringIO()
    code = run(target, tmp_home=tmp_path / "home", stream=stream)
    report = json.loads(stream.getvalue())
    assert code == 1
    assert report["ok"] is False
    assert "card-lie" in [e.get("kind") for e in report["errors"]]


def test_runner_load_error_returns_one(tmp_path):
    target = tmp_path / "broken.py"
    target.write_text("NAME = 'broken'\n", encoding="utf-8")
    stream = io.StringIO()
    code = run(target, tmp_home=tmp_path / "home", stream=stream)
    report = json.loads(stream.getvalue())
    assert code == 1
    assert report["ok"] is False
    assert report["errors"][0]["kind"] == "load"


def test_main_no_args_returns_two_and_path_runs(tmp_path, capsys):
    assert main([]) == 2
    target = tmp_path / "mini.py"
    target.write_text(_module_source(), encoding="utf-8")
    code = main([str(target), str(tmp_path / "home")])
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["ok"] is True
