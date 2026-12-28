"""tests/adapter/test_catalog_loader.py — the catalog-proxy provider loader seam.

`catalog_loader.register_provider_loader()` installs the host loader into
`memrack_core.ltm.backends._catalog_proxy.set_provider_loader(...)`; the loader
loads one installed, inactive Hermes memory provider by name (host plugin
loader import stays lazy in this module). Failures degrade honestly to None.
"""

import pytest

from memrack_core.ltm.backends import _catalog_proxy

from memrack_hermes import catalog_loader


class StubProvider:
    """Duck-typed Hermes MemoryProvider (no real Hermes import)."""

    name = "demo"

    def __init__(self):
        self.initialized = []

    def is_available(self):
        return True

    def initialize(self, session_id="", **kwargs):
        self.initialized.append(session_id)

    def get_tool_schemas(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "recall",
                    "description": "recall something",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]


@pytest.fixture(autouse=True)
def _clean_provider_loader():
    _catalog_proxy.set_provider_loader(None)
    yield
    _catalog_proxy.set_provider_loader(None)


def _install_fake_host_loader(monkeypatch, seen=None):
    def fake_host_loader():
        def load(name, *, register_skills=None):
            if seen is not None:
                seen.append((name, register_skills))
            return StubProvider()

        return load

    monkeypatch.setattr(catalog_loader, "_host_loader", fake_host_loader)


def test_register_provider_loader_sets_the_proxy_seam(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        _catalog_proxy, "set_provider_loader", lambda fn: captured.setdefault("fn", fn)
    )
    fn = catalog_loader.register_provider_loader()
    assert captured["fn"] is fn
    assert callable(fn)


def test_load_provider_uses_the_host_loader_without_skills(monkeypatch):
    seen = []
    _install_fake_host_loader(monkeypatch, seen)
    provider = catalog_loader.load_provider("demo")
    assert isinstance(provider, StubProvider)
    assert seen == [("demo", False)]


def test_load_provider_blank_name_is_none(monkeypatch):
    seen = []
    _install_fake_host_loader(monkeypatch, seen)
    assert catalog_loader.load_provider("") is None
    assert catalog_loader.load_provider("   ") is None
    assert seen == []


def test_load_provider_host_import_error_is_honest_none(monkeypatch):
    def missing_host():
        raise ImportError("hermes tree is not importable here")

    monkeypatch.setattr(catalog_loader, "_host_loader", missing_host)
    assert catalog_loader.load_provider("demo") is None


def test_load_provider_host_loader_error_is_honest_none(monkeypatch):
    def fake_host_loader():
        def load(name, *, register_skills=None):
            raise RuntimeError("provider load failed")

        return load

    monkeypatch.setattr(catalog_loader, "_host_loader", fake_host_loader)
    assert catalog_loader.load_provider("demo") is None


def test_register_then_from_dock_resolves_the_installed_provider(monkeypatch):
    _install_fake_host_loader(monkeypatch)
    catalog_loader.register_provider_loader()
    backend = _catalog_proxy.from_dock("demo")
    assert backend.name == "demo"
    backend.initialize(session_id="s1", hermes_home="/tmp/h")
    assert isinstance(backend._provider, StubProvider)
    assert backend._provider.initialized == ["s1"]


def test_from_dock_without_a_registered_loader_degrades_honestly():
    backend = _catalog_proxy.from_dock("demo")
    backend.initialize(session_id="s1")
    assert backend._provider is None


def test_unregister_provider_loader_clears_the_seam():
    catalog_loader.register_provider_loader(lambda name: StubProvider())
    assert _catalog_proxy.get_provider_loader() is not None
    catalog_loader.unregister_provider_loader()
    assert _catalog_proxy.get_provider_loader() is None


def test_register_provider_loader_accepts_an_explicit_loader():
    sentinel = lambda name: StubProvider()  # noqa: E731
    fn = catalog_loader.register_provider_loader(sentinel)
    assert fn is sentinel
    assert _catalog_proxy.get_provider_loader() is sentinel
