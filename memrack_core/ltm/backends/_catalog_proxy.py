"""_catalog_proxy.py — wrap an installed, INACTIVE catalog memory provider
(duck-typed Hermes MemoryProvider surface) as a docked memrack backend.
Mirror, not rebuild.

Design contract (source of truth:
~/.hermes/projects/memrack/references/catalog-rack-adapter-design.md,
table "Proxy-Design: mirror-not-rebuild"): the provider never talks to the
host directly — memrack mirrors the ABC and bends four channels:

  ① prefetch(query, session)   the provider text enters memrack's ONE prefetch
                               fusion block — never a second, direct host
                               injection.
  ② system_prompt_block()      concat into memrack's block behind an origin
                               header line naming the provider.
  ③ get_tool_schemas           mirrored under the memrack namespace by the
                               64-cap name chain (docking.py) — or deliberately
                               NOT mirrored: a per-provider decision, recorded
                               in the card.
  pass-through for the rest    initialize/shutdown (the provider's own
                               store/deps/config stay with the provider);
                               on_turn -> sync_turn only through the card's
                               forward_turns gate (nothing sent without the
                               gate); on_memory_write forwarded only when the
                               card records forward_writes (otherwise the card
                               says "retrieval only").

The leading underscore keeps this file a LIBRARY (the registry skips `_*` in
`backends/`): it carries no dockable provider itself. The per-provider binding
happens through docking-generated shims beside the draft card, which call
`from_dock("<provider>")`.

Import law: stdlib + memrack_core only (no `plugins` / `hermes_*` / `memrack`
imports); PyYAML is never needed here. Host seams are injected: the provider
loader is registered by the adapter layer via `set_provider_loader()`, and the
proxy never imports a host provider hub.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from ..docking import (
    MirrorNameError,
    _ensure_unique,
    _mirror_tool_names,
    _tool_name_of,
)
from ..sdk import MemrackBackend

__all__ = [
    "CatalogProxyBackend",
    "MirrorNameError",
    "export_backend",
    "from_dock",
    "get_provider_loader",
    "set_provider_loader",
]

# The origin header of Umlenkung ②: line one of the fused prompt block names
# the provider — honest provenance.
_ORIGIN_HEADER = (
    "docked catalog provider: %s — the context below comes from the "
    "provider mirror"
)

_TRUTHY_STRINGS = ("true", "yes", "on", "1")

_provider_loader = None
"""Host seam: factory `provider_name -> provider instance` (adapter-registered)."""


def _truth(value, default=False):
    """Read-side truth for card toggles: booleans and "true"/"yes"/"on"/"1";
    an absent key resolves to ``default`` (fail-closed)."""
    if isinstance(value, bool) or value is None:
        return bool(value) if value is not None else default
    return str(value or "").strip().lower() in _TRUTHY_STRINGS


def _with_tool_name(schema, new_name):
    """A copy of one tool schema carrying the mirrored name (shape-preserving:
    only the name field changes; description/parameters travel untouched)."""
    if not isinstance(schema, Mapping):
        return schema
    function = schema.get("function")
    if isinstance(function, Mapping):
        out = dict(schema)
        function = dict(function)
        function["name"] = new_name
        out["function"] = function
        return out
    out = dict(schema)
    out["name"] = new_name
    return out


class CatalogProxyBackend(MemrackBackend):
    """A dockable backend card-shape around ONE catalog provider instance.

    Card placeholders: the code claims nothing — best_for/limits stay empty
    until the dock review fills the card file; search modes claim nothing by
    themselves (the card owns the claim). Conformance warns about empty card
    text honestly instead of shipping dummy copy.
    """

    name = ""
    best_for = ""
    limits = ""
    search_modes = ()
    built_in = False

    def __init__(
        self,
        provider=None,
        *,
        loader=None,
        mirror_tools=None,
        forward_writes=None,
        query_capable=None,
    ):
        """Bind ONE wrapped provider plus the per-provider decisions.

        ``provider``: a live provider instance (test doubles, probe wiring);
        ``loader``: callable () -> provider instance (zero-arg, the docking
        convention — resolved at initialize, fresh instance per load).

        The decision seams (None = UNDECIDED = fail-closed off):
        - ``mirror_tools``: Umlenkung ③ on/off.
        - ``forward_writes``: the on_memory_write forward decision.
        - ``query_capable``: the probe outcome (prefetch-only vs query-capable);
          recorded, never a generic mode claim.
        """
        super().__init__()
        self._provider = provider
        self._loader = loader
        self._dec_mirror = mirror_tools
        self._dec_writes = forward_writes
        self._dec_query = query_capable
        self._mirror_orig = {}
        self._mirrors = {}
        self._mirror_built = False
        self._docked = False
        self.manifest = None
        self.manifest_file = None
        if provider is not None:
            self.name = str(getattr(provider, "name", "") or "")

    # ── per-provider decisions: recorded decision data, never inferred ──

    def _mirror_enabled(self):
        """Umlenkung ③ on/off: constructor decision > the card's recorded
        ``mirror_decision`` (in {"mirror", "off"}) > a non-empty recorded
        ``mirror_tools`` mapping > undecided = fail-closed off."""
        if self._dec_mirror is not None:
            return bool(self._dec_mirror)
        man = getattr(self, "manifest", None)
        if isinstance(man, Mapping):
            decision = man.get("mirror_decision")
            if decision is not None:
                text = str(decision).strip().lower()
                if text in ("mirror", "off"):
                    return text == "mirror"
            tools = man.get("mirror_tools")
            if isinstance(tools, Mapping):
                return bool(tools)
        return False

    def _writes_enabled(self):
        """The on_memory_write forward decision: constructor > the card's
        ``forward_writes`` key (truthy) > undecided = retrieval-only."""
        if self._dec_writes is not None:
            return bool(self._dec_writes)
        man = getattr(self, "manifest", None)
        if isinstance(man, Mapping) and "forward_writes" in man:
            return _truth(man.get("forward_writes"), default=False)
        return False

    def _turns_enabled(self):
        """The on_turn -> sync_turn gate: the card's ``forward_turns`` key
        (truthy); an absent or false decision sends nothing."""
        man = getattr(self, "manifest", None)
        if isinstance(man, Mapping):
            return _truth(man.get("forward_turns"), default=False)
        return False

    def _available(self):
        """Provider availability (the card's honesty gate): claims nothing
        while the provider cannot serve; a failing gate degrades to False."""
        provider = self._provider
        if provider is None:
            return False
        gate = getattr(provider, "is_available", None)
        if not callable(gate):
            return False
        try:
            return bool(gate())
        except Exception:
            return False

    # ── mirror map (deterministic; built once on first resolve, cached) ──

    def _mirror_map_on(self, provider):
        """{original: effective} for the provider's CURRENT tool list through
        the shared name chain (docking.py). A set whose effective names
        collide raises MirrorNameError (fail-closed law)."""
        tools = []
        if provider is not None:
            schemas_fn = getattr(provider, "get_tool_schemas", None)
            if callable(schemas_fn):
                for schema in list(schemas_fn() or []):
                    tool = _tool_name_of(schema)
                    if tool:
                        tools.append(str(tool))
        mapping = _mirror_tool_names(self.name, tools)
        # per-OCCURRENCE names: the same tool registered twice is itself the
        # collision case (a dict would silently collapse that).
        _ensure_unique(
            [mapping[tool] for tool in tools],
            origin="provider %r tool mirror" % self.name,
        )
        return mapping

    def _mirror_maps(self):
        """(original->effective, effective->original); built on first resolve
        and cached until shutdown (or a mirror-off decision)."""
        with self._lock:
            if not self._mirror_enabled():
                self._mirror_orig, self._mirrors = {}, {}
                self._mirror_built = False
                return {}, {}
            if self._provider is None:
                return {}, {}      # nothing to map yet; never cache an empty map
            if not self._mirror_built:
                mapping = self._mirror_map_on(self._provider)
                self._mirror_orig = dict(mapping)
                self._mirrors = {eff: orig for orig, eff in mapping.items()}
                self._mirror_built = True
            return dict(self._mirror_orig), dict(self._mirrors)

    def _mirror_schemas(self):
        with self._lock:
            if not self._mirror_enabled():
                self._mirror_orig, self._mirrors = {}, {}
                self._mirror_built = False
                return []
            original_to_effective, _ = self._mirror_maps()
            provider = self._provider
        if provider is None:
            return []
        schemas_fn = getattr(provider, "get_tool_schemas", None)
        if not callable(schemas_fn):
            return []
        out = []
        for schema in list(schemas_fn() or []):
            tool = _tool_name_of(schema)
            if not tool:
                continue
            effective = original_to_effective.get(tool)
            if not effective:
                continue      # a schema that drifted off the chain maps nowhere
            out.append(_with_tool_name(schema, effective))
        return out

    def get_tool_schemas(self):
        """Umlenkung ③: the provider's tool schemas mirrored under the memrack
        namespace through the shared 64-cap name chain; mirror-off returns []."""
        return self._mirror_schemas()

    def tool_schemas(self):
        """Core-name alias for get_tool_schemas() (the frozen rack contract
        names the tool surface `tool_schemas`)."""
        return self.get_tool_schemas()

    def handle_tool_call(self, name, args=None, **kwargs):
        """Dispatch ONE mirrored call: the host-side mirrored name maps back
        to the provider's ORIGINAL tool name and hands provider.handle_tool_call
        the original name (the provider never sees the memrack namespace).
        Unknown names — including the original names themselves — fail closed
        (KeyError, never a guessed tool)."""
        _, mirrors = self._mirror_maps()
        original = mirrors.get(str(name or ""))
        if original is None:
            raise KeyError(
                "tool %r is not a registered mirrored name of %r (fail-closed: "
                "nothing dispatched)" % (str(name or ""), self.name)
            )
        provider = self._provider
        if provider is None:
            raise KeyError("catalog dock %r has no provider bound" % self.name)
        fn = getattr(provider, "handle_tool_call", None)
        if not callable(fn):
            raise KeyError("provider %r does not answer tool calls" % self.name)
        return fn(original, dict(args or {}), **kwargs)

    def handle_mirrored_call(self, name, args=None, **kwargs):
        """Old-name alias for handle_tool_call(name, args)."""
        return self.handle_tool_call(name, args, **kwargs)

    # ── lifecycle: pass-through (the provider keeps its own bindings) ──

    def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
        """Pass-through ABC binding: bind the provider instance (explicit or
        via the zero-arg loader once), set the card name, forward initialize.

        Without a provider (no loader, a loader returning None or raising) the
        proxy degrades honestly: provider stays None, nothing is invented and
        no exception travels through the card."""
        provider = self._provider
        if provider is None and callable(self._loader):
            try:
                provider = self._loader()
            except Exception:
                provider = None
        if provider is None:
            return None
        self._provider = provider
        if not self.name:
            self.name = str(getattr(provider, "name", "") or "")
        provider.initialize(
            session_id=session_id, hermes_home=hermes_home, **kwargs
        )
        return None

    def shutdown(self):
        """Pass-through provider shutdown; a broken provider shutdown is
        never fatal. Clears the proxy's own state (provider binding + mirror
        cache) so a later initialize starts clean."""
        provider = self._provider
        try:
            if provider is not None:
                fn = getattr(provider, "shutdown", None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass    # the rack shutdown logs per-backend failures
        finally:
            with self._lock:
                self._provider = None
                self._mirror_orig = {}
                self._mirrors = {}
                self._mirror_built = False
        return None

    # ── Umlenkung 1: prefetch fusion (never a direct host injection) ──

    def prefetch(self, query, *, session_id=""):
        """Kanal ①: the provider's own prefetch text; the proxy never talks to
        the host — memrack fuses the text into ONE prefetch block."""
        provider = self._provider
        if provider is None:
            return ""
        fn = getattr(provider, "prefetch", None)
        if not callable(fn):
            return ""
        return fn(query, session_id=session_id) or ""

    # ── Umlenkung 2: system prompt concat with origin line ──

    def system_prompt_block(self):
        """Kanal ②: the provider's static block enters behind an origin line
        naming the provider; an empty block contributes nothing."""
        provider = self._provider
        if provider is None:
            return ""
        fn = getattr(provider, "system_prompt_block", None)
        if not callable(fn):
            return ""
        block = str(fn() or "").strip()
        if not block:
            return ""
        return "\n".join([_ORIGIN_HEADER % self.name, "", block])

    # ── pass-through ingestion + capture hooks (the rest of the ABC) ──

    def on_turn(self, user, assistant, *, session_id=""):
        """Provider sync_turn ONLY when the card records forward_turns; a
        card carrying no gate receives nothing (fail-closed)."""
        if not self._turns_enabled():
            return None
        provider = self._provider
        if provider is None:
            return None
        fn = getattr(provider, "sync_turn", None)
        if not callable(fn):
            return None
        return fn(user, assistant, session_id=session_id)

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        """Forward — per provider decision (forward_writes). Undecided or
        refused means retrieval-only: the provider never receives the write."""
        if not self._writes_enabled():
            return None
        provider = self._provider
        if provider is None:
            return None
        fn = getattr(provider, "on_memory_write", None)
        if not callable(fn):
            return None     # decision says forward, provider cannot: honest no-op
        return fn(action, target, content, metadata=metadata)

    def on_session_end(self, messages, *, session_id=""):
        """Pass-through end-of-session capture (rest = pass-through)."""
        provider = self._provider
        if provider is None:
            return None
        fn = getattr(provider, "on_session_end", None)
        if not callable(fn):
            return None
        return fn(messages)

    # ── retrieval engine: card-recorded query bridge (no generic mode claim) ──

    def search(self, query, mode, k, session_id=""):
        """Fan-out hit source through the CARD-RECORDED query bridge.

        The proxy claims NO memrack mode generically: the manifest's recorded
        ``search`` modes own the claim (the probe outcome + human review wrote
        them). The per-provider bridge is deliberate card data: without a
        recorded ``query_bridge`` recipe the mode claim stays an honest error —
        the adapter never guesses a provider's query signature.

        Recipe (card data, all keys optional beyond via/tool):

            query_bridge:
              via: tool            # the execution rail
              tool: recall         # the provider's ORIGINAL tool name
              query_arg: query     # args key carrying the query (default)
              args: {...}          # additional static args (optional)
              results_key: results # list key in the tool's JSON answer
              content_key: content # item content key (default)
              kind: fact           # the hit kind label in the fused pool

        Failure discipline (honest-degrade law): a tool answering an error
        payload raises (the fan-out shows the engine error, never a silent
        zero); an empty results list is an honest zero.
        """
        man = getattr(self, "manifest", None)
        claimed = (
            tuple(str(m) for m in (man.get("search") or ()))
            if isinstance(man, Mapping)
            else tuple(self.search_modes)
        )
        if not claimed:
            raise ValueError(
                "backend %r carries no memrack search modes (retrieval runs over "
                "the prefetch rail and the mirrored tools — the card says so)"
                % self.name
            )
        if mode not in claimed:
            raise ValueError(
                "backend %r does not carry mode %r (card claims %r)"
                % (self.name, mode, list(claimed))
            )
        if not self._available():
            raise ValueError(
                "backend %r is not available right now (card modes degrade, "
                "never lie)" % self.name
            )
        recipe = self._bridge_recipe()
        if recipe is None:
            raise ValueError(
                "backend %r claims search mode(s) %r but the card records no "
                "query bridge (fail-closed: the adapter never guesses a "
                "provider's query signature)" % (self.name, list(claimed))
            )
        provider = self._provider
        if provider is None:
            raise ValueError("backend %r has no provider bound" % self.name)
        fn = getattr(provider, "handle_tool_call", None)
        if not callable(fn):
            raise ValueError(
                "backend %r's provider does not answer tool calls" % self.name
            )
        tool = str(recipe.get("tool") or "")
        if not tool:
            raise ValueError("backend %r's query_bridge records no tool" % self.name)
        args = {str(recipe.get("query_arg") or "query"): str(query)}
        args.update(dict(recipe.get("args") or {}))
        raw = fn(tool, args, session_id=session_id)
        if isinstance(raw, str):
            try:
                data = json.loads(raw)
            except ValueError as exc:
                raise ValueError(
                    "backend %r's bridge tool %r answered no JSON: %s"
                    % (self.name, tool, exc)
                ) from exc
        else:
            data = raw
        if isinstance(data, dict) and data.get("error"):
            raise ValueError(
                "backend %r's bridge tool %r refused: %s"
                % (self.name, tool, data.get("error"))
            )
        items = (
            data.get(str(recipe.get("results_key") or "results"))
            if isinstance(data, dict)
            else data
        )
        if not isinstance(items, list):
            items = []
        kind = str(recipe.get("kind") or "fact")
        content_key = str(recipe.get("content_key") or "content")
        hits = []
        for index, item in enumerate(items[: max(1, int(k))]):
            if isinstance(item, str):
                content, extra = item, {}
            elif isinstance(item, dict):
                content = str(item.get(content_key) or item.get("content") or "")
                extra = {
                    key: item.get(key)
                    for key in ("id", "target", "ts")
                    if item.get(key) is not None
                }
            else:
                continue
            if not content:
                continue
            hit = {
                "backend": self.name,
                "kind": kind,
                "rank": index + 1,
                "content": content,
            }
            hit.update(extra)
            hits.append(hit)
        return hits

    def _bridge_recipe(self):
        """The card's recorded query_bridge recipe, or None (fail-closed)."""
        man = getattr(self, "manifest", None)
        if not isinstance(man, Mapping):
            return None
        recipe = man.get("query_bridge")
        if not isinstance(recipe, Mapping) or not recipe:
            return None
        via = str(recipe.get("via") or "tool").strip().lower()
        if via != "tool":      # a recorded rail the executor cannot run = no bridge
            return None
        return recipe

    def card_modes(self):
        """Carried modes: the manifest's recorded search modes ONLY while the
        provider reports itself available (dead modes are never promised)."""
        if not self._available():
            return ()
        man = getattr(self, "manifest", None)
        if isinstance(man, Mapping) and man.get("search"):
            return tuple(str(mode) for mode in man["search"])
        return ()


# ── host seam: provider loader + docking-generated binding ───────────────────


def set_provider_loader(fn):
    """Register the host adapter's provider factory: `fn(provider_name)` ->
    provider instance (or None). ``None`` clears the seam."""
    global _provider_loader
    if fn is not None and not callable(fn):
        raise TypeError("provider loader must be callable or None")
    _provider_loader = fn
    return None


def get_provider_loader():
    """The registered provider factory (`None` when no adapter registered)."""
    return _provider_loader


def from_dock(provider_name):
    """The docking-generated binding entry (the shim's `export_backend()`
    calls this): name set, docked marked, provider unbound until initialize,
    and the registered provider loader bound to this provider name."""
    name = str(provider_name or "")
    backend = CatalogProxyBackend()
    backend.name = name
    backend._docked = True
    factory = get_provider_loader()
    if callable(factory):
        def _load():
            return factory(name)

        backend._loader = _load
    return backend


def export_backend():
    """Module-level contract note: this file is a LIBRARY, not a dockable
    backend (the leading `_` keeps it out of every rack).

    The REAL per-provider binding = the docking-generated shim beside the
    draft card: backends.d/<provider>.py exposes export_backend() that calls
    from_dock('<provider>')."""
    raise NotImplementedError(
        "the catalog adapter module itself is not a dockable backend — "
        "import CatalogProxyBackend/from_dock or generate a per-provider "
        "shim (memrack_core.ltm.docking.write_draft_card); design contract "
        "catalog-rack-adapter-design.md (mirror-not-rebuild)"
    )
