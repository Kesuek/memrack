"""tests/core/ltm/test_cards.py — contract tests for Card derivation (L3)."""

from memrack_core.kernel.contracts import CARD_FIELDS, Card
from memrack_core.ltm.cards import card_for_backend
from memrack_core.ltm.sdk import MemrackBackend


class _CodeBackend(MemrackBackend):
    name = "fake"
    best_for = "facts"
    limits = "small"
    search_modes = ("fts",)
    built_in = True

    def search(self, query, mode, k, session_id=""):
        return []


class _FullBackend(MemrackBackend):
    name = "full"
    search_modes = ("fts",)

    def search(self, query, mode, k, session_id=""):
        return []

    def write(self, kind, content, **kwargs):
        return {}

    def get(self, target):
        return None

    def put(self, target, content, *, base_rev=None):
        return {}

    def add_source(self, source_ref, **kwargs):
        return {}


class _Plain:
    """Duck backend without the SDK base: only attributes + methods it owns."""

    name = "plain"
    best_for = "notes"
    limits = "tiny"
    search_modes = ("episodic",)

    def get(self, target):
        return None


# ── kernel Card additive fields ───────────────────────────────────────────────


def test_kernel_card_fields_append_get_pages_ingest():
    assert CARD_FIELDS[-3:] == ("get", "pages", "ingest")
    card = Card(name="x")
    assert card.get is False
    assert card.pages is False
    assert card.ingest is False
    payload = card.as_dict()
    assert list(payload) == list(CARD_FIELDS)
    assert payload["get"] is False
    assert payload["pages"] is False
    assert payload["ingest"] is False
    back = Card.from_dict(payload)
    assert back.get is False and back.pages is False and back.ingest is False


# ── card derivation ──────────────────────────────────────────────────────────


def test_card_minimal_code_backend():
    card = card_for_backend(_CodeBackend())
    assert card.name == "fake"
    assert card.best_for == "facts"
    assert card.limits == "small"
    assert card.modes == ["fts"]
    assert card.search is True
    assert card.write is False
    assert card.get is False
    assert card.pages is False
    assert card.ingest is False
    assert card.built_in is True
    assert card.origin == "code"
    assert card.declared == []
    assert card.env_gap is None
    assert card.draft is None
    assert card.pending_confirmation is None
    assert card.pending_hint is None
    assert card.mirrored_tools is None
    assert card.forward_turns is None
    assert card.forward_transcript is None


def test_card_wire_contains_new_capability_fields():
    payload = card_for_backend(_AllTrue()).as_dict()
    assert list(payload) == list(CARD_FIELDS)
    assert payload["get"] is True
    assert payload["pages"] is True
    assert payload["ingest"] is True


class _AllTrue(MemrackBackend):
    name = "all"
    search_modes = ("fts",)

    def search(self, query, mode, k, session_id=""):
        return []

    def write(self, kind, content, **kwargs):
        return {}

    def get(self, target):
        return None

    def put(self, target, content, *, base_rev=None):
        return {}

    def add_source(self, source_ref, **kwargs):
        return {}


def test_card_capability_matrix_from_methods():
    full = card_for_backend(_FullBackend())
    assert (full.search, full.write, full.get, full.pages, full.ingest) == (
        True, True, True, True, True
    )
    plain = card_for_backend(_Plain())
    assert (plain.search, plain.write, plain.get, plain.pages, plain.ingest) == (
        False, False, True, False, False
    )


def test_card_non_callable_capability_attribute_is_false():
    class Backend:
        name = "b"
        write = "true"

    card = card_for_backend(Backend())
    assert card.write is False


def test_card_manifest_overrides_best_for_limits_and_origin():
    manifest = {
        "name": "fake",
        "module": "fake_mod.py",
        "best_for": "manifest text",
        "limits": "manifest limits",
    }
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.name == "fake"
    assert card.best_for == "manifest text"
    assert card.limits == "manifest limits"
    assert card.origin == "fake_mod.py"


def test_card_manifest_search_declared_minus_live():
    manifest = {"name": "fake", "module": "m.py", "search": ["fts", "vec"]}
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.modes == ["fts"]
    assert card.declared == ["vec"]


def test_card_live_empty_modes_is_honest_not_overwritten():
    class EnvBackend(MemrackBackend):
        name = "env"
        search_modes = ("fts", "vec")
        _vec_gap = "no embedder configured"

        def search(self, query, mode, k, session_id=""):
            return []

        def card_modes(self):
            return ()

    manifest = {"name": "env", "module": "env.py", "search": ["fts", "vec"]}
    card = card_for_backend(EnvBackend(), manifest=manifest)
    assert card.modes == []
    assert card.declared == ["fts", "vec"]
    assert card.env_gap == "no embedder configured"


def test_card_fallback_search_modes_when_no_card_modes():
    card = card_for_backend(_Plain())
    assert card.modes == ["episodic"]
    assert card.declared == []


def test_card_fallback_manifest_search_when_no_modes_anywhere():
    class Bare:
        name = "bare"
        best_for = "x"
        limits = "y"

        def search(self, query, mode, k, session_id=""):
            return []

    manifest = {"name": "bare", "module": "b.py", "search": ["fts", "pointers"]}
    card = card_for_backend(Bare(), manifest=manifest)
    assert card.modes == ["fts", "pointers"]
    assert card.declared == []


def test_card_manifest_draft_carries_pending_confirmation_flags():
    manifest = {"name": "fake", "module": "m.py", "draft": True}
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.draft is True
    assert card.pending_confirmation is True
    assert isinstance(card.pending_hint, str) and card.pending_hint


def test_card_manifest_pending_slots_override_defaults():
    manifest = {
        "name": "fake",
        "module": "m.py",
        "draft": True,
        "pending_confirmation": False,
        "pending_hint": "custom hint",
    }
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.draft is True
    assert card.pending_confirmation is False
    assert card.pending_hint == "custom hint"


def test_card_reviewed_card_has_no_pending_flags():
    manifest = {"name": "fake", "module": "m.py"}
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.draft is None
    assert card.pending_confirmation is None
    assert card.pending_hint is None


def test_card_manifest_optional_slots():
    mirrors = {"fake_1": "memrack__fake__fake_1"}
    manifest = {
        "name": "fake",
        "module": "m.py",
        "mirror_tools": mirrors,
        "forward_turns": True,
        "forward_transcript": "true",
        "env_gap": "gap from manifest",
    }
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.mirrored_tools == mirrors
    assert card.mirrored_tools is not mirrors
    assert card.forward_turns is True
    assert card.forward_transcript is True
    assert card.env_gap == "gap from manifest"
    mirrors["fake_1"] = "mutated"
    assert card.mirrored_tools["fake_1"] == "memrack__fake__fake_1"


def test_card_truthy_strings_and_false_strings():
    manifest = {
        "name": "fake",
        "module": "m.py",
        "draft": "yes",
        "forward_turns": "off",
        "forward_transcript": "0",
    }
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.draft is True
    assert card.forward_turns is None
    assert card.forward_transcript is None


def test_card_uses_backend_manifest_attribute_when_param_missing():
    backend = _CodeBackend()
    backend.manifest = {"name": "fake", "module": "attr.py", "best_for": "attr"}
    card = card_for_backend(backend)
    assert card.best_for == "attr"
    assert card.origin == "attr.py"
    explicit = {"name": "fake", "module": "param.py", "best_for": "param"}
    assert card_for_backend(backend, manifest=explicit).best_for == "param"


def test_card_manifest_mirrored_tools_alias_key_supported():
    manifest = {"name": "fake", "module": "m.py", "mirrored_tools": {"a": "b"}}
    card = card_for_backend(_CodeBackend(), manifest=manifest)
    assert card.mirrored_tools == {"a": "b"}


def test_card_empty_manifest_dict_behaves_as_code_only():
    card = card_for_backend(_CodeBackend(), manifest={})
    assert card.origin == "code"
    assert card.modes == ["fts"]
