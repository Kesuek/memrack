"""Shared stub doubles for the Hermes adapter tests (no real Hermes imports)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from memrack_core.kernel.contracts import SearchAnswer


def hit(
    target: str = "t1",
    *,
    hid: int = 1,
    content: str = "relay port 443",
    score: float = 0.5,
    backend: str = "base-db",
) -> dict:
    """One hit dict in the kernel Hit shape (usable by WM pinboard seeding)."""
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


class FakeClient:
    """Duck-typed MemoryClient: records every call, answers canned data.

    Deliberately carries NO embedded-only extras (no `wm`, no `rack`): the
    adapter must drive both modes through the shared client contract only.
    """

    def __init__(
        self,
        mode: str = "embedded",
        *,
        url: str | None = None,
        search_results=None,
        status=None,
        write_answer=None,
        ingest_answer=None,
        failing=(),
    ):
        self._mode = mode
        self._url = url
        self.calls: list = []
        self._search_results = (
            list(search_results) if search_results is not None else [hit()]
        )
        self._status = status
        self._write_answer = write_answer
        self._ingest_answer = ingest_answer
        self._failing = set(failing)
        self.closed = False

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def url(self) -> str | None:
        return self._url

    def _maybe_fail(self, name: str) -> None:
        if name in self._failing:
            raise RuntimeError(f"client {name} failed")

    def search(self, req, **kwargs):
        payload = req.as_dict() if hasattr(req, "as_dict") else dict(req or {})
        self.calls.append(("search", payload, dict(kwargs)))
        self._maybe_fail("search")
        query = payload.get("query", "")
        return SearchAnswer(query=query, results=list(self._search_results)).as_dict()

    def write(self, kind, content, **kwargs):
        self.calls.append(("write", kind, content, dict(kwargs)))
        self._maybe_fail("write")
        answer = self._write_answer
        if answer is None:
            return {"status": "stored", "target": f"base-db:{len(content)}"}
        if callable(answer):
            return answer(kind, content, kwargs)
        return dict(answer)

    def get(self, target, **kwargs):
        self.calls.append(("get", target, dict(kwargs)))
        self._maybe_fail("get")
        return None

    def ingest(self, source_ref, **kwargs):
        self.calls.append(("ingest", source_ref, dict(kwargs)))
        self._maybe_fail("ingest")
        if self._ingest_answer is not None:
            return dict(self._ingest_answer)
        return {
            "status": "ingested",
            "source_ref": source_ref,
            "chunks_total": 1,
            "chunks_done": 1,
        }

    def status(self):
        self.calls.append(("status",))
        self._maybe_fail("status")
        if self._status is not None:
            return dict(self._status)
        return {
            "ok": True,
            "mode": self._mode,
            "url": self._url,
            "rack": {
                "backends": ["base-db"],
                "cards": {
                    "base-db": {
                        "name": "base-db",
                        "best_for": "atomic facts",
                        "limits": "one sentence per row",
                        "modes": ["fts", "pointers"],
                        "write": True,
                        "built_in": True,
                    }
                },
                "counts": {"backends": 1, "cards": 1},
            },
            "telemetry": {},
            "load_errors": [],
        }

    def close(self):
        self.calls.append(("close",))
        self.closed = True


class StubMemoryProviderABC(ABC):
    """Minimal stub of the Hermes MemoryProvider ABC (abstract members only)."""

    @property
    @abstractmethod
    def name(self): ...

    @abstractmethod
    def is_available(self): ...

    @abstractmethod
    def initialize(self, session_id, **kwargs): ...

    @abstractmethod
    def get_tool_schemas(self): ...

    @abstractmethod
    def handle_tool_call(self, tool_name, args, **kwargs): ...


class StubContextEngineABC(ABC):
    """Minimal stub of the Hermes ContextEngine ABC (abstract members only)."""

    last_prompt_tokens = 0
    last_completion_tokens = 0
    last_total_tokens = 0
    threshold_tokens = 0
    context_length = 0
    compression_count = 0
    threshold_percent = 0.75
    protect_first_n = 3
    protect_last_n = 6

    @property
    @abstractmethod
    def name(self): ...

    @abstractmethod
    def update_from_response(self, usage): ...

    @abstractmethod
    def should_compress(self, prompt_tokens=None): ...

    @abstractmethod
    def compress(
        self,
        messages,
        current_tokens=None,
        focus_topic=None,
        force=False,
        memory_context="",
    ): ...
