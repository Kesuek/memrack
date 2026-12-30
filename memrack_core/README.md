# memrack_core — Modulkarte (verbindlich)

Stand: 2026-12-30 · Branch `feature/core-prototype` · beschreibt den **tatsächlichen Code**.
Abweichungen zwischen Karte und Code sind unter §6 gelistet und werden abgearbeitet, nicht weggeschrieben.

**Abnahmefrage für jede Änderung:** Kann man die interne Implementierung eines Moduls austauschen,
ohne aufrufende Flows/Adapter anzupassen, solange der öffentliche Vertrag gleich bleibt? Wenn nein, ist
die Grenze verletzt.

Verwandte Dokumente: `docs/flow.html` (Abläufe), `~/.hermes/projects/memrack/references/write-page-ingest-contract-2026-12-27.md`
(Backend-Vertrag), `references/wm-recall-scheduler-design-2026-12-30.md` (Recall-Scheduler).

## 1. Begriffe

- **Fachliches Modul** — besitzt eine Aufgabe und die dazugehörigen Entscheidungen; veröffentlicht eine
  explizite API (`__all__`) und ist nur über diese ansprechbar. Kann Zustand besitzen (dann: einziger
  Schreiber, §4).
- **Zustandsloses Modul** — hält keinen veränderlichen Modulzustand (Wertobjekte, reine Funktionen);
  ausdrücklich mit „zustandslos" markiert.
- **Interne Hilfsdatei** — alles mit führendem `_` (`ltm/backends/_catalog_proxy.py`, private Helfer,
  `__init__.py`-Re-Exports). Nicht Teil der öffentlichen Fläche; darf sich ohne Ankündigung ändern.
- **Flow** — orchestriert: entscheidet *ob, in welcher Reihenfolge und unter welchen Bedingungen*
  Module beteiligt sind. Entscheidet **nicht**, *wie* ein Modul seine Aufgabe erfüllt.
- **Store-Eigentümer** — der Prozess, der die persistente Ablage exklusiv schreibt: im embedded-Modus
  der Plugin-Prozess (LocalMemoryClient), im Daemon-Modus der Daemon-Prozess. Das Arbeitsgedächtnis
  (WM) ist immer prozesslokal im Plugin.

## 2. Schichten und Importgesetze

| Layer | Pakete | Darf importieren | Import-Verbote (per Test erzwungen) |
|---|---|---|---|
| **L0** | `memrack_core/kernel/` | stdlib | nichts aus höheren Schichten; kein Hermes/Legacy; Dritt-Deps nur lazy |
| **L1** | `memrack_core/ltm/` (+ `ltm/backends/`) | L0, L1 | kein `wm`, kein `flows`, kein `client`, kein `tools` (Ausnahmen: `_catalog_proxy` → `tools.namechain/mirror`, `docking` → `tools.namechain`, §6 #1/#2), kein Hermes |
| **L2** | `memrack_core/wm/` | L0 | **kein `ltm`, kein `flows`, kein `client`** — Suche nur über injizierte Callables (`search_fn`, `run_job`) |
| **L3** | `memrack_core/flows/` | L0, L1, L2 | kein `tools`, kein `client`, kein Hermes |
| **L4** | `client.py`, `memrack_core/tools/` | L0–L3 (+ sich selbst) | kein Hermes |
| **L5** | `memrack_hermes/`, `daemon/` | alle `memrack_core`-Public-APIs, stdlib | `memrack_hermes` ist der **einzige** Ort mit `agent`/`hermes_*`/`plugins.*`-Imports; `daemon/` bleibt hermes-frei |

Zusätzlich: `memrack_core` importiert kein Legacy (`memrack`, `backends`, `buffer`, …), kein `print`.
Erzwungen durch `tests/core/kernel/test_import_law.py` + `tests/core/test_module_boundaries.py`.

## 3. Modulkarte

### L0 — Kernel (geteilt LTM + WM; alle **zustandslos** außer `config`, `events`, `telemetry`)

| Modul | Aufgabe & Entscheidungen | Öffentliche API | Ein-/Ausgabe, Fehler | Zustand | Erlaubte Abhängigkeiten |
|---|---|---|---|---|---|
| `kernel/contracts.py` | Wertobjekte + Rechenregeln: ScopeKey, SearchRequest, Hit, Card, SearchAnswer, IngestJob, Pin, Hint, SelectionPolicy, SelectionResult; `hit_key`, `union_modes`, `estimate_tokens`, `query_tokens`, `jaccard` | Dataclasses + `from_dict`/`as_dict` (goldene Wire: alle Felder, `None`→`null`), Helfer | wirft `ContractError` bei ungültigen Werten; keine I/O | **zustandslos** | stdlib |
| `kernel/paths.py` | Pfad-Law: Profile-Home → Store-Pfade, Rechte (Dirs 0700, Dateien 0600), Containment (Symlink-sicher), atomares Schreiben | `scope_paths`, `open_scope_dirs`, `safe_name`, `contained`, `assert_scope_contained`, `enforce_mode`, `atomic_write_text`, `read_text` | wirft `PathLawError`/`PathEscapeError`/`InvalidNameError` | **zustandslos** (kein Cache) | stdlib |
| `kernel/config.py` | Eine Config-Wahrheit (`<home>/memrack/config.json`): Defaults, Validierung, `ltm`+`wm`-Abschnitte (inkl. `wm.recall_backends`), strict/non-strict | `load_config`, `save_config`, `save_patch`, `default_config`, `known_keys`, `LtmConfig`, `WmConfig`, `Config` | `ConfigError`; unknown lossless; non-finite abgelehnt | besitzt Config-Datei; nur dieses Modul schreibt sie | contracts, paths, log |
| `kernel/log.py` | Log-Konvention (Logger-Namen, Level; keine Handler, kein `print`) | `get_logger`, `logger_name`, `apply_log_level` | — | **zustandslos** (stdlib-logging) | stdlib |
| `kernel/events.py` | Synchroner Event-Seam: geordnete Zustellung, Fehlerisolation je Subscriber, Rekursions-Cap; Event-Typen WriteCommitted, TurnCompleted, IngestEnqueued, MembershipChanged | `subscribe`, `unsubscribe`, `emit`, `EventBus` | Subscriber-Fehler verschluckt + geloggt | besitzt die Subscriber-Registry (einziger Schreiber) | contracts, log, telemetry |
| `kernel/telemetry.py` | Metrik-Registry Counter/Gauge/Timer in `ltm.*`/`wm.*`/`kernel.*`; deterministischer `snapshot()` (einzige Zahlenquelle für Dashboard/Adapter) | `counter`, `gauge`, `observe_ms`, `timer`, `value`, `names`, `snapshot`, `reset` | `MetricNameError`/`MetricKindError` (fail loud) | besitzt die Metrik-Werte (thread-safe) | stdlib |

### L1 — Long-Term Memory (`memrack_core/ltm/`)

| Modul | Aufgabe & Entscheidungen | Öffentliche API | Ein-/Ausgabe, Fehler | Zustand | Erlaubte Abhängigkeiten | Genutzt von |
|---|---|---|---|---|---|---|
| `ltm/sdk.py` | Backend-Basisklasse; Capability = `callable(...)`, keine Flags; `card_modes`; FTS-Helfer | `MemrackBackend`, `fts_match_tokens` | Hooks default no-op; `initialize` → NotImplementedError | Basis hält `_lock` je Instanz (Backend-Zustand) | kernel | backends, docking, conformance |
| `ltm/cards.py` | Card als Datum aus Backend + Manifest (Modi live > attr > declared; Capabilities aus callable) | `card_for_backend(backend, manifest=None) -> Card` | reine Funktion; `ContractError` aus contracts | **zustandslos** | kernel, sdk, capabilities | rack, tools, docking, client |
| `ltm/capabilities.py` | Abgeleitete Capabilities + deterministische Modus-Union | `capabilities_of`, `union_modes` | **zustandslos** | kernel | cards, rack, flows, tools |
| `ltm/registry.py` | Discovery: built-ins + docked Manifests (`disabled-`=park, 2-Pass ohne Doppel-Load, Orphan-Shim-Erkennung); pyyaml lazy | `discover_backends(...) -> (backends, load_errors)`, `load_manifest`, `load_backend_file` | je Eintrag isoliert, Fehler in `load_errors` | **zustandslos** (liest Store-Verzeichnis) | kernel, docking | client (Rack-Bau), tools |
| `ltm/docking.py` | Dock-Maschine für installierte, inaktive Katalog-Provider: probe, Draft-Card + Shim, dock/list/show/remove, drift_recheck, Uninstall-Grace/Retention, Mirror-Name-Helfer | siehe `__all__` (probe, dock*, draft_card, write_draft_card, drift_recheck, uninstall_probe, retention_cleanup, …) | ehrliche Report-Dicts bzw. `DockNameError`/`MirrorNameError` | **einziger Schreiber** der Card-/Shim-Dateien in `backends.d/` (+ Backups) | kernel, paths, sdk | tools (`memrack_dock`), registry, conformance |
| `ltm/conformance.py` | Ein Prüfpfad für den Backend-Vertrag (Pflichtfläche, Card-Delivery-Law, Capability-Proben nur wenn Methode da) | `check_backend`, `assert_conformant`, `run` | Report-Dict; Probe-Fehler isoliert | liest nur (erzeugt Wegwerf-Backends) | kernel, sdk, cards, capabilities | Tests, Dock-Probe |
| `ltm/rack.py` | Rack: Backends + Live-Cards, `search`, `status`, `replace_backend`; Lock um Map-Zugriffe | `Rack` | wirft Client-/Contract-Fehler aus Flows | **einziger Schreiber** der Rack-Map (backends/cards Paar unter RLock) | kernel, cards, search_flow, capabilities | client (Local), tools, flows |
| `ltm/executor.py` | Parallel-Fan-out: Daemon-Threads, `max_workers`-Gate, Gesamtbudget, Teilresultate, Fehlerisolierung, deterministische Reihenfolge | `fan_out(jobs, budget_s, max_workers) -> FanOut` | Fehler je Job in `errors`; nie Exception nach außen | **zustandslos** (Threads nur während des Aufrufs; hängende Jobs blockieren keinen Exit) | stdlib | search_flow, flows, client? (nur via search_flow) |
| `ltm/rrf.py` | Fusions-Law: RRF k=60, Collapse per Target, deterministischer Tiebreak, rank-Fallback 99 | `rrf_merge(runs, limit)`, `RRF_K` | wirft nie bei kaputten Ranks | **zustandslos** | kernel | search_flow |
| `ltm/search_flow.py` | Explizite Suche: Capability-Routing **nur aus Cards**, Fan-out, Fehler je Job, RRF, touch, `cache_scope` (T-056), ehrliche Fehler + Hint | `explicit_search(...)`, `cache_scope(...)`, `rack_status_slot(...)` | liefert SearchAnswer-as-dict (alle Felder) | berührt Backends nur über deren `search`/`touch` | kernel, cards, capabilities, executor, rrf | flows.explicit_search, client, tools, flows.automatic_recall (via search_fn) |
| `ltm/write.py` | Write-Flow: Zielwahl explizit > default > base-db > erstes writeable; kind-Validierung; `callable(write)`-Gate; `WriteCommitted`-Event; Memory-Mirror-Delegator | `write_fact`, `mirror_memory_write` | Fehler-dict; Event über `kernel.events` | ändert Store nur über die `write`-Methode des Ziel-Backends | kernel, capabilities, events | client.write, tools.memrack_write, flows? (maintenance-Trigger ist injiziert) |
| `ltm/ingest.py` | **Persistente** Ingest-Queue: enqueue, atomarer Claim (State-Recheck im UPDATE), Worker mit Checkpoints/Resume, Manifest-Fingerprint, einheitliche Stuck-Law, Replacement per source_ref | `IngestQueue`, `ensure_schema`, `ingest_status`, `ingest_async_enabled`, `running_job_is_stuck`, `manifest_fingerprint` | Status-Dicts; kein Crash nach außen | **einziger Schreiber** von `ingest_jobs` + `idx_meta`-Checkpoints im Store | kernel, paths | backends.vec (add_source), client (LocalMemoryClient.ingest), daemon.jobs, provider (ingest_fn) |
| `ltm/backends/base_db.py` | Built-in `base-db` (Stdlib-Floor): facts/pointers/FTS5, sha256-Dedupe, Mirror-Ownership, get/touch | `BaseDbBackend`, `export_backend` | `ValueError` bei ungültigem Input | **einziger Schreiber** seiner SQLite-Datei (`<home>/memrack/memrack.db`) | kernel, sdk | rack/registry-discovery; sucht über search_flow |
| `ltm/backends/wiki.py` | Built-in `wiki`: Index (stat-first, Tombstones), `search` fts, `get` (Seite), `put` (rev/conflict/created, Containment, atomar) | `WikiBackend`, `export_backend` | `ValueError`/`PathLawError` beim Put-Konflikt/Escape | **einziger Schreiber** via `put` (Dateien im Wiki-Root, `.md`); Index im Prozess | kernel, sdk | wie base_db; `put` über Client/Flows |
| `ltm/backends/vec.py` | Built-in `vec`: Chunking + Sidecar-Header, sqlite-vec (lazy), Embed-Client (injizierbar), `add_source`/`ingest_status`/`remove_source`/`get`/`touch` | `VecBackend`, `export_backend` | ehrliche Fehler; Degradation ohne Engine/Embedder (`card_modes` leer + env_gap) | **einziger Schreiber** seines Vektor-Stores (Chunks, embeddings, idx_meta-DBs) | kernel, sdk, ltm.ingest (Queue-Typen) | wie base_db |
| `ltm/backends/state_epi.py` | Built-in `state-episodic`: read-only Suche über Hermes `state.db` (mode episodic), `get` | `StateEpiBackend`, `export_backend` | ehrliche Degradation ohne state.db | **read-only** (nie schreiben!) | kernel, sdk | wie base_db |
| `ltm/backends/_catalog_proxy.py` | **interne** Bibliothek: `CatalogProxyBackend` (mirror-not-rebuild: prefetch-Fusion, Block mit Herkunfts-Header, Tool-Mirror, Decision-Laws fail-closed, Loader-Seam `set_provider_loader`) | `CatalogProxyBackend`, `from_dock`, `set_provider_loader`, `get_provider_loader`, `export_backend` (NotImplementedError) | ehrliche Fehler/leere Antworten | Instanzzustand (Provider, Spiegel-Map) — je gedocktem Provider | kernel, sdk, tools.mirror/namechain | Dock-Shims, catalog_loader |

### L2 — Arbeitsgedächtnis (`memrack_core/wm/`) — **store-free, nur Kernel-Imports**

| Modul | Aufgabe & Entscheidungen | Öffentliche API | Ein-/Ausgabe, Fehler | Zustand | Genutzt von |
|---|---|---|---|---|---|
| `wm/pinboard.py` | Pinnwand: Pins (ref/backend/content/source/activation/relevance/turn/tokens), Score 10, **Decay −1/Turn**, Refresh nur durch frische Treffer, Eviction (≤0, Cap 64), Scope-Bindung (Wechsel leert), `invalidate_targets` | `Pinboard` | report-Dicts | **einziger Schreiber** der Pins (thread-safe RLock) | wm.ops, wm.recall, wm.selection, wm.recall_scheduler (indirekt via ops) |
| `wm/selection.py` | Deterministische Auswahl: Dedupe (hit_key), Priorität, Tokenbudget, Hysterese (4/1), stabile Ordnung, `dropped` mit Gründen | `select(pins, policy) -> SelectionResult` | Contract-Objekte | **zustandslos** | wm.ops, flows.context_selection, flows.automatic_recall |
| `wm/recall.py` | Automatischer Recall: Query-Aufbereitung (Text + ≤3 Pins + Kontext, ≤400 Z.), gestufte Suche über injizierte `search_fn`/`vec_fn`, Generation-/Session-Guard | `prepare_query`, `make_hint`, `RecallEngine` | Ergebnis-Dict; wirft nie aus Guard-Pfaden | hält Generation, Grenzen, Hint (thread-safe) | wm.ops, flows.automatic_recall |
| `wm/recall_scheduler.py` | **Globaler** Scheduler je Client (nicht pro Session): je Backend single-flight, bounded Queue (newest wins, Dedupe), Cooldown, Ergebnis-Callback, Epoch-Guard, `close()` | `RecallScheduler` (+ Config `wm.recall_backends`) | Callbacks nur bei Epoche-Match; Fehler isoliert | besitzt Queue-/Cooldown-/In-Flight-Zustand (thread-safe) | client (Local+Daemon), flows.automatic_recall (via dispatcher) |
| `wm/ops.py` | Agentenneutrale Fläche je Session: observe/recall/publish/snapshot/select/advance_turn/reset/bind_scope, `epoch`, Telemetrie `wm.*` | `WmOps` | Dicts/SelectionResult | besitzt die Session-`Pinboard`-Referenz + Epoch; mutiert Pinboard nur über dessen API | flows, client, provider, context_engine, tools.buffer_read |

### L3 — Flows (`memrack_core/flows/`) — reine Orchestratoren

| Flow | Verantwortung des Flows | Module, die entscheiden | Öffentliche API |
|---|---|---|---|
| `flows/explicit_search.py` | Suchanfrage an LTM übergeben, Ergebnis zurückgeben; **kein** WM-Zugriff | LTM wählt Backends, sucht parallel, fusioniert (`search_flow`, `executor`, `rrf`) | `run(rack, req, *, budget_s, max_workers, touch)`, `rack_parts(rack)` |
| `flows/automatic_recall.py` | Suche mit `touch=False` einbinden, frische Treffer veröffentlichen, Kontext auswählen; optional Dispatcher-Pfad (einmal je Frage) | WM bereitet Query vor, verwirft Veraltetes (`recall`, `pinboard`, `selection`); LTM sucht/rankt (`search_flow`) | `run(rack, wm, query, *, limit, policy, search_fn, dispatcher)` |
| `flows/context_selection.py` | Snapshot und Auswahl für den Request verbinden; **keine** Suche, **keine** Historienänderung | WM bestimmt Priorität/Budget/Hysterese/Ordnung | `run(wm, policy)` |
| `flows/maintenance.py` | Pro Turn einmal altern lassen, bei frischen Treffern refreshen, optional Ingest auslösen, Telemetrie | WM besitzt Decay/Eviction; der Ingest-Dienst (`ingest_fn`) besitzt Job-Verarbeitung | `run(wm, *, turn_result, ingest_fn, telemetry)` |

Flows greifen nur über öffentliche APIs zu; injizierte Callables (`search_fn`, `ingest_fn`, `dispatcher`)
sind der Kopplungs-Seam. Interne Verarbeitungsschritte (RRF, Executor, Hysterese) sind **keine** Flows.

### L4 — Interfaces

| Modul | Aufgabe & Entscheidungen | Öffentliche API | Zustand | Erlaubte Abhängigkeiten |
|---|---|---|---|---|
| `client.py` | Transportgrenze: `MemoryClient`-Vertrag (`search`/`write`/`ingest`/`get`/`status`/`close`); `LocalMemoryClient` (in-process, Store-Eigentümer embedded, baut Rack, hält `WmOps` je Session, RecallScheduler global), `DaemonMemoryClient` (HTTP, kein Store-Zugriff), `DegradedMemoryClient`; **eine** Mode-Auflösung `resolve()` (Loopback `GET /health` → `("daemon", url)`, konfiguriert+unerreichbar → degraded, sonst embedded). `ingest(...)` ist der Store-Owner-Seam für die vec-Korpus: Local → vec-`add_source` aus dem eigenen Rack (`path` am Plugin-Host aufgelöst, `status: ingested|queued` unverändert durchgereicht); Daemon → `POST /v1/ingest` (Bearer, Job-Antwort `status: queued`, `job_id`; `path` wird unverändert übertragen und am **Daemon-Host** aufgelöst, nie lokal geöffnet; `pages` → ehrliches Fehler-dict „pages is only supported in embedded mode"); degraded → ehrliches Fehler-dict, **kein** lokaler Ersatz-Schreibvorgang | `MemoryClient`, `LocalMemoryClient`, `DaemonMemoryClient`, `DegradedMemoryClient`, `resolve`, `make_client`, Fehlerklassen | Local: Rack + WM-Dict + Scheduler; Daemon: nur Verbindungsdaten | kernel, ltm, wm, flows, tools(?) |
| `tools/registry.py` | Ein Tool-Vertrag: `ToolSpec(name, description, params_schema, handler)`; **8 Built-ins** (memrack_search, memrack_write, memrack_status, memrack_import, memrack_dock, memrack_vec_add, memrack_buffer_read, memrack_card_review) mit kompatibler Wire-Form. `memrack_vec_add` validiert `source_ref` + genau eines von `text`/`path` (`_VEC_ADD_KEYS`) und ruft `client.ingest(...)` — kein `client.rack`-Zugriff; `memrack_dock`/`memrack_card_review` sind lokale Hostprofil-Operationen (nehmen den Client nicht entgegen) | `ToolSpec`, `ToolRegistry`, `builtin_tool_specs`, `builtin_registry`, `schemas`, `review_card` | **zustandslos** (Registry-Objekt hält nur Specs) | kernel, ltm.docking (+ `TYPE_CHECKING` client) |
| `tools/namechain.py` | 64-Cap-Namenskette für gespiegelte Tools; fail-closed `MirrorNameError` | `mirror_tool_name(s)`, `ensure_unique`, `extract_tool_name`, `with_tool_name` | **zustandslos** | stdlib |
| `tools/mirror.py` | Mirror-Map effektiv↔Original, Schema-Rewrite, Dispatch zurück zum Provider; Decision-Law `mirror_enabled` (Card) | `MirrorMap`, `mirror_provider_tools`, `mirror_enabled` | hält Map je Instanz (immutable nach Bau) | kernel, tools.namechain |

### L5 — Adapter- und Daemon-Grenzen (außerhalb `memrack_core/`)

| Paket/Modul | Rolle | Darf | Darf nicht |
|---|---|---|---|
| `memrack_hermes/provider.py` | MemoryProvider-Bridge (Hooks → Client/Flows/Tools), `SessionWmStore` (WM je Session, nur mit Session-ID), Epoch-Guard | `memrack_core`-Public-APIs + Hermes-ABC | eigene Routing-/WM-Logik; LTM-Interna; Store-Zugriff im Daemon-Modus |
| `memrack_hermes/context_engine.py` | ContextEngine Form A: `select_context` = flows.context_selection, `on_turn_complete` = flows.maintenance, `compress` delegiert ans Built-in | Client/Flows + Hermes-ABC | zweite Injektionsschiene (Doppel-Injektion), eigene Selektion |
| `memrack_hermes/catalog_loader.py` | Registriert den Provider-Loader für `_catalog_proxy.set_provider_loader` | Hermes-Provider-Loader | eigene Proxy-Logik |
| `memrack_hermes/__init__.py` | Plugin-Einstieg, Mode-Auflösung via `client.resolve`, Tool-Schemas aus der Registry | Client/Tools/Registry | eigene Tool-Definitionen |
| `daemon/app.py` | REST v1 (Kanon, OpenAPI): `/health` (frei), `/v1/search|write|get|status|ingest|jobs/<id>`, Gate-Order Peer→Route→Auth→Größe→JSON→Handler, ScopeKey je Operation | `memrack_core`-Public-APIs | Hermes-Importe; eigene Such-/Write-Logik (nutzt Flows/Client) |
| `daemon/auth.py` | Loopback-Token (0600), Bearer-Check, Loopback-Guards | stdlib | Token-Logging |
| `daemon/jobs.py` | Ingest-Worker-Lifecycle im Daemon (Store-Eigentümer) | `ltm.ingest.IngestQueue` | eigene Chunk-/Queue-Logik |
| `daemon/mcp.py`, `daemon/tools_api.py` | MCP (`tools/list`/`call`) und `GET /v1/tools` über **derselben** Registry/Namechain | `tools/registry`, `tools/namechain` | zweite Tool-/Namens-Definition |
| `daemon/dashboard/` | Read-only-UI + `/api/overview`; liest nur Status + Queue-Summary + `kernel.telemetry.snapshot()` | kernel.telemetry, Status-JSON | Schreibaktionen, Secrets ausgeben |
| `daemon/store_migrate.py` | Store-Verzeichnis + Version-Marker | kernel.paths | Legacy-Migrationen |

## 4. Zustands-Eigentum (wer darf was ändern)

| Zustand | Fachlicher Eigentümer (mutiert) | Wer darf lesen | Prozess-/Store-Eigentümer | Zugriffsweg (öffentliche Operation) |
|---|---|---|---|---|
| Pinnwand-Pins, Turn-Zähler, Scope-Bindung | `wm/pinboard.py` (nur über `Pinboard`-Methoden; Aufrufer: `wm.ops`) | `wm.ops.snapshot()`, `pinboard.lookup/summary` (Kopien) | **immer Plugin-Prozess** (nie persistiert) | `WmOps.observe/recall/publish/snapshot/select/advance_turn/reset` |
| Session-WM (`WmOps`-Instanzen, Epoch) | `SessionWmStore` (Adapter) bzw. `LocalMemoryClient._wm` (Map) + `WmOps.epoch` | `wm(session_id)`-Accessor; `sessions`-Liste | Plugin-Prozess | `SessionWmStore.wm/forget`, `LocalMemoryClient.wm` (fail-closed ohne Session-ID) |
| Recall-Queue/Cooldown/In-Flight je Backend | `wm/recall_scheduler.py` | `stats()` | Plugin-Prozess, **global** über Sessions | `RecallScheduler.request(...)`, `client.recall_scheduler` |
| Rack-Mitgliedschaft (Backends + Cards) | `ltm/rack.py` (`Rack`-Methoden; Initialbefüllung durch `LocalMemoryClient.initialize` aus `registry.discover_backends` + `cards.card_for_backend`) | `client.status()` / `Rack.status()` (Snapshot), `rack.backends/cards` nur innerhalb L1/L4 | abgeleitet aus Code + Store-Verzeichnis; **je Prozess eine** Rack-Instanz (embedded: Plugin; daemon: Daemon) | `Rack.search/status/replace_backend` |
| Backend-Cards (Manifest-Dateien `backends.d/*.yaml`, Shims) | `ltm/docking.py` (`write_draft_card`, `dock_remove`, `flag_card`, …; Review-Schreiben über `tools.registry.review_card`) | `registry.discover_backends`, `dock_list/dock_show`, `cards.card_for_backend` | **lokales Hostprofil** (`hermes_home/plugins/memrack/backends.d/`), nicht der Daemon-Store | `memrack_dock`, `memrack_card_review` (lokale Profil-Operationen, ohne Client — identisch unter `DaemonMemoryClient`/`DegradedMemoryClient`) |
| Ingest-Jobs + Checkpoints (`ingest_jobs`, `idx_meta`) | `ltm/ingest.py` (`IngestQueue.enqueue/claim/commit/…`) | `IngestQueue.status`, `ingest_status`, `/v1/jobs/<id>` | **Store-Eigentümer**: embedded → Plugin-Prozess (`LocalMemoryClient` + vec-Backend); Daemon → `daemon/jobs.py` | `client.ingest(...)` / Tool `memrack_vec_add` / `POST /v1/ingest`; **`path` wird am Store-Eigentümer aufgelöst** (embedded: Plugin-Host; Daemon: Daemon-Host, Pfad unverändert übertragen, nie lokal geöffnet) |
| Persistente Stores (base-db facts/pointers, vec-Chunks/Embeddings, wiki-Dateien+Index, state.db) | jeweils das **Backend selbst** (base_db/vec/wiki via `write`/`put`/`add_source`/`touch`; state_epi **nie**) | nur über Backend-Methoden `search/get` und Client-Reads | eingebettet: Plugin-Prozess; Daemon: Daemon-Prozess. Wiki-Dateien: externer Wahrheitsstand (Agent-Edits via `put`/Dateitools) | `client.search/write/ingest/get`; `ltm.write.write_fact`; Ingest über Queue |
| Config (`config.json`) | `kernel/config.py` (`save_config`, `save_patch`) | `load_config` (Wahrheit je Aufruf) | Datei `<home>/memrack/config.json` — im Daemon-Modus schreibt der Daemon (Dashboard/API); Plugin hält nur `daemon_url` + Scope | `save_config`/`save_patch` |
| Telemetrie-Metriken | `kernel/telemetry.py` (jedes Modul inkrementiert via API) | `snapshot()` | Prozess-lokal (nicht persistiert) | `counter/gauge/timer/observe_ms` |
| Event-Subscriber | `kernel/events.py` (`subscribe/unsubscribe`) | `subscriber_count` | Prozess-lokal | `emit` durch Emitter (write, ingest, dock) |

**Regel:** Fremde Dictionaries, private Attribute (`_x`), Dateien oder DB-Tabellen werden **nie** direkt
verändert — Änderungen laufen über die öffentliche Operation des Eigentümers. Gemeinsame Infrastruktur
(`paths.atomic_write_text`, `paths.enforce_mode`, Locks je Modul) bleibt wiederverwendbar.

**Client-Grenze:** `client.rack` ist embedded-only (nur `LocalMemoryClient`); Tools/Adapter erreichen
Stores ausschließlich über Client-Operationen (`search`/`write`/`ingest`/`get`/`status`) — `memrack_vec_add`
geht über `client.ingest(...)`, nie über ein Rack. Die Store-Owner-Operation `ingest` allein entscheidet,
wohin geschrieben wird (embedded: eigenes Rack-vec; Daemon: `POST /v1/ingest`; degraded: ehrlicher Fehler).

**Store-Eigentümer vs. fachlicher Eigentümer** (zwei getrennte Fragen):
- *fachlich*: `ltm.ingest` entscheidet über Job-Zustände; *Prozess*: wer die DB-Datei öffnet (Daemon bzw.
  embedded Client).
- *fachlich*: `ltm.docking` schreibt Card-Manifeste; *Prozess*: das **lokale Hostprofil** (`hermes_home`),
  immer im aufrufenden Host-Prozess — kein Store-Thema.
- *fachlich*: `wm.pinboard` besitzt die Pins; *Prozess*: der Plugin-Prozess (WM gibt es im Daemon nicht).

## 5. Neues Modul / neuer Flow — Anleitung

**Neues fachliches Modul in `memrack_core/`:**
1. Datei im passenden Layer (`kernel/` nur wenn beide Gedächtnisse es brauchen und es stdlib-only ist).
2. `__all__` = öffentliche Fläche; alles andere `_`-privat. Kein `print`, Dritt-Deps nur lazy.
3. Modul + Layer in die Tabellen in `tests/core/test_module_boundaries.py` eintragen (neue Module, die
   nicht in der Zuordnung stehen, lassen den Test **fehlschlagen** — bewusst).
4. Modul in dieser Modulkarte (§3) mit Aufgabe/API/Fehlern/Zustand/Abhängigkeiten dokumentieren; wenn es
   Zustand besitzt, in §4 eintragen.
5. Eigene Tests unter `tests/core/<layer>/test_<modul>.py` (TDD) + ggf. Negativbeispiele für Grenzregeln.
6. Abhängigkeiten nur abwärts gemäß §2; Import in höheren Schichten nur über die öffentliche API.

**Neuer Flow in `memrack_core/flows/`:**
1. Reine Orchestrierung: importiert nur öffentliche APIs aus `ltm`/`wm` (nie Backend-Interna, nie `tools`,
   nie `client`). Externe Effekte nur über injizierte Callables (`search_fn`, `ingest_fn`, `dispatcher`).
2. Entscheidungen bleiben in den Modulen; der Flow entscheidet nur *ob/wann/welche Reihenfolge*, darf
   Module komplett überspringen.
3. Kein neuer globaler „Bus"/Host-Referenz-Objekt; Contracts (`kernel.contracts`) als Datenaustausch.
4. Tests: Reihenfolge/Überspringen/Fehlerisolierung mit Fakes; ein Verhaltenstest, der belegt, dass der
   Flow keine verbotenen Nebeneffekte hat (z. B. Context Selection löst keine Suche aus).
5. `docs/flow.html` um das Szenario ergänzen.

## 6. Offene Abweichungen (Stand 2026-12-30, werden abgearbeitet)

| # | Abweichung | Ort | Status |
|---|---|---|---|
| 1 | `ltm/backends/_catalog_proxy.py` (L1) importiert `tools.mirror` + `tools.namechain` (L4) — Aufwärts-Import; geduldet nur als schmale Bibliotheksnutzung, langfristig gehören Namechain/Mirror-Map in eine gemeinsame untere Schicht. | `_catalog_proxy.py:44-45` | dokumentiert, **offen** |
| 2 | `ltm/docking.py` (L1) importiert `tools.namechain` (L4) — Aufwärts-Import wie #1; seine privaten Namens-Helfer (`_tool_name_of`, `_mirror_tool_name`, `_mirror_tool_names`, `_ensure_unique`) delegieren an die eine Kette in `tools/namechain.py` (keine zweite Implementierung mehr). Langfristig gehört die Namenskette in eine gemeinsame untere Schicht (siehe #1). | `docking.py:35-36,246-266` | dokumentiert, **offen** |
| 3 | `flows/automatic_recall.run` wertet `_default_search(rack, limit)` eager aus, auch wenn `search_fn` injiziert ist → mit `rack=None` + `search_fn` `TypeError`. | `flows/automatic_recall.py` | **offen** |
| 4 | `_handle_dock` / `_handle_card_review` / `_handle_import` arbeiten direkt auf dem lokalen Hostprofil (`hermes_home`) statt über den Client — **beabsichtigt** (lokale Profil-/Card-Operationen, kein Store). Präzisierung nach Audit: `_handle_dock` und `_handle_card_review` nehmen den Client nicht einmal entgegen und sind darum unter `DaemonMemoryClient`/`DegradedMemoryClient` identisch (kein `client.rack`, kein HTTP/Store; Tests in `tests/core/tools/test_registry.py`); `_handle_import` liest die lokalen `MEMORY.md`/`USER.md` und schreibt die Einträge über `client.write` (Store-Eigentümer). | `tools/registry.py` | beabsichtigt |

Bekannt und **kein** Verstoß: `client.py` (L4) importiert L1–L3; `memrack_hermes`/`daemon` (L5) importieren
`memrack_core`-Public-APIs; LTM importiert nie WM/Flows; WM importiert nur den Kernel.
