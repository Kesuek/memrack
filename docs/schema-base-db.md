# base-db — storage schema (intentional)

`memrack.db` under `<hermes_home>/plugin-data/memrack/`, SQLite, 0600 dir.
Created automatically when the provider activates and the backend is enabled
(lazy: an enabled backend creates its tables at `initialize()`).

The schema is **intentional as-is** — one row = one atomic fact.

`write(kind, content, *, tags=None, target_hint=None, session_id="")` accepts
exactly the frozen contract types: `kind` ∈ `{"explicit", "curated"}` (legacy
`"curation"` is rejected — the Flow layer normalizes it), `content` non-empty
after `.strip()` and UTF-8 encodable, `tags` `list[str] | None`, `target_hint`
`str | None`, `session_id` `str`. Invalid arguments raise `ValueError` before
any transaction or row is written.

```sql
CREATE TABLE IF NOT EXISTS facts (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
                      -- fresh stores: a deleted id is never recycled; stores created
                      -- before AUTOINCREMENT keep their schema and rely on the
                      -- facts_vec prune at every delete (the id-reuse fix)
  ts      TEXT NOT NULL,          -- UTC-Z with microseconds (merge tiebreak law)
  kind    TEXT NOT NULL,          -- explicit | curated (exactly these two; the
                                  -- Flow layer normalizes legacy "curation")
  content TEXT NOT NULL,          -- ONE sentence per row (write law)
  target  TEXT,                   -- stable entry identity (RRF collapse law)
  source  TEXT NOT NULL,
  session_id TEXT,
  hash    TEXT NOT NULL,          -- sha256 of content = dedupe idempotence
  hits    INTEGER NOT NULL DEFAULT 0,  -- heat counter (report basis)
  meta    TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS fa_hash ON facts(hash);

CREATE TABLE IF NOT EXISTS fact_owners (
  fact_id INTEGER NOT NULL,
  owner   TEXT NOT NULL,       -- "write" for explicit facts; exact mirror source
                               -- identity ("builtin:memory") for memory writes
  PRIMARY KEY (fact_id, owner)
);

CREATE TABLE IF NOT EXISTS pointers (
  id       INTEGER PRIMARY KEY,
  subject  TEXT NOT NULL,
  location TEXT NOT NULL,
  kind     TEXT,
  ts       TEXT NOT NULL,
  checked  TEXT,                  -- pointer existence-check marker
  target   TEXT                   -- stored collision-safe target (migrated)
);
CREATE UNIQUE INDEX IF NOT EXISTS pointers_target
  ON pointers(target) WHERE target IS NOT NULL;

CREATE TABLE IF NOT EXISTS pointer_aliases (
  alias      TEXT PRIMARY KEY,    -- legacy target string
  pointer_id INTEGER NOT NULL     -- row id; -1 = irrecoverably ambiguous
);

CREATE TABLE IF NOT EXISTS store_meta (
  key   TEXT PRIMARY KEY,         -- owner_model, initialized
  value TEXT NOT NULL             -- durable migration/init markers
);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content, content='facts', content_rowid='id');      -- external-content
CREATE VIRTUAL TABLE IF NOT EXISTS pointers_fts USING fts5(
    subject, location, content='pointers', content_rowid='id');
```

Search = FTS5 `MATCH` over the external-content indexes, ranked by
`rank` (SQLite bm25). Advanced `col:term` filter syntax is honored only
when `col` names a real index column; stray colons in plain queries
(time `10:30`, URLs) are tokenized and quoted, never ridden raw.
Read-your-write is guaranteed for stored facts even when the fact's own
text looks like FTS syntax (`content:alpha NOT beta`, `alpha OR beta`,
quoted phrases, prefixes): exact full-content matches are merged ahead of
the parsed FTS hits, so a stored fact is always returned by searching its
own content. The exact-content lookup is unconditional: when FTS5 MATCH
fails on the literal (for example an embedded NUL or an unparsable
expression) or matches nothing, the exact `content = ?` rows followed by a
literal `instr()` scan still answer with `k` applying to the merged result
(including `k=1`), so read-your-write never depends on the parser accepting
the query.
`touch(ids)` increments `hits` on returned fact rows — one batched
transaction per search, and vec hits carry the fact `id`, so semantic
results burn heat too (one commit per search, never per row).

## Ownership and global dedupe

`facts.hash` stays unique: identical content is one row (write contract
`duplicate`). `fact_owners` records every owner separately — `write` for
explicit facts, and the exact mirror source identity (`builtin:<source>`,
including sources containing `#`, e.g. `builtin:memory#archive`) for
`on_memory_write`. A duplicate write from another source adds its owner to
the existing row; mirror remove deletes only the caller's owner and removes
the fact row only when no owner remains. Ownership is never inferred from a
caller-chosen `target_hint` or an 8-char hash alone.

Legacy migration (on `initialize`, idempotent) is deliberately conservative
because the pre-`fact_owners` schema cannot express every distinction:

- the first writer generation sent memory mirrors through the ordinary write
  path (`source='write'`, content-derived `builtin:<src>#<hash8>` target,
  but arbitrary hints were accepted too), so a `write`-sourced row with a
  mirror-looking target is **ambiguous**: it may be an explicit fact with a
  chosen hint or a mirror entry;
- the second generation recorded mirrors as `source='builtin:<src>'` while
  explicit facts kept `source='write'` and any target hint;
- the intermediate owner backfill (7afd169110) dropped the `write` claim for
  non-`write` sources and stripped whitespace from source identities into
  `fact_owners`, although the old `facts.source` column kept the exact string.

Conservative policy: **every** migrated row keeps the explicit `write` owner,
because the old schema recorded only the first writer (a later explicit
duplicate kept the mirror `source='builtin:<src>'`). A non-`write` source is
preserved **byte-for-byte** as an additional owner (no `.strip()`:
`builtin:memory ` is a distinct source from `builtin:memory`), and a
`source='write'` row whose target is the exact content-derived mirror target
also records that mirror claim (`write` + `<src>`). A mirror remove retracts
only its own claim; historical rows are never deleted. The cost is that an
old mirror-only row stays behind as a `write`-owned fact. Exact source
identity also means a `memory ` remove never matches a `memory` row.

Stores upgraded through the intermediate owner backfill are reconciled on
first open by the current owner model (`store_meta.owner_model = 2`): existing
owner rows are not trusted as complete. Every existing claim is preserved,
`write` is restored for every historical row, and a whitespace source that was
provably normalized to `source.strip()` (the row's only recorded owner is the
stripped form while `facts.source` differs) has the wrong normalized owner
removed and the exact source restored. Ambiguous rows are never assigned an
invented source as certain; they keep every claim plus the conservative
`write` claim, so a mirror remove retracts only the mirror claim and the data
row survives. Once stamped, the stamp makes reopen idempotent and stops
re-adding retracted owners; ownerless rows are still backfilled on every open.

Residual ambiguity: v1 (`29ebef0b99`) hashed the **raw** mirror input but
stored the `.strip()`ed content. When raw input had leading/trailing
whitespace the content-derived hash suffix cannot be reconstructed from the
stored content, so no mirror claim is invented (the row is kept as
`write`-owned and mirror remove returns `not_found`). Ownership duplicates the
old schema dropped (one row, one source column) cannot be reconstructed.

Exact mirror-remove identity requires BOTH the content hash (the row really
holds the needle) AND the owning identity: a matching target string never
qualifies a row with different content, and a needle that matches no owned
row falls through to the contained substring search.

## Pointer targets and legacy aliases

Pointer targets are **stored** in `pointers.target` (unique where non-null),
never recomputed from row counts. A new pointer prefers `pointer:<location>`
only when it is the earliest row for a plain location and that target is free
of every other row's location, canonical/legacy parse and alias; otherwise it
gets `pointer:#<id>` (or a `~N` suffixed variant if that is taken). Because
the target is stored, every `search()` target round-trips through `get()`
after later inserts and after reopen, even when a location later looks like
another scheme's target.

Migration of predecessor pointer stores (no `target` column) records a
legacy alias map in `pointer_aliases`: every target the old c0d518 scheme
(`pointer:<location>` / `pointer:<location>#<id>`) or the later canonical
`#<id>` scheme could resolve, with conflicts marked `-1`. `get()` resolves
an exact stored target first, then a unique legacy alias, then unambiguous
legacy parsing for new stores; a `-1`/conflicting alias returns `None` with a
warning (fail closed). Canonical target allocation refuses any target used by
another row's location, canonical/legacy parse, stored target or alias, so a
legacy alias can never silently reroute to a newly allocated canonical row
(e.g. an old c0d518 `pointer:#1` for location `#1` vs a canonical row id 1).

## Scope containment and threat model

`scope_paths()` resolves the home root **once**; every later open/check uses
that literal anchor with `O_DIRECTORY|O_NOFOLLOW` (never re-resolving, so a
home renamed and replaced by a symlink after anchoring is rejected without
touching the outside target). Directory creation/open walks components with
`dir_fd` + `O_DIRECTORY|O_NOFOLLOW` and pins the validated store directory fd
across `sqlite3.connect` (`/proc/self/fd/...`). The pinned fd is re-verified
against a fresh no-follow walk from the anchor (`assert_store_fd_current`) at
three checkpoints: before connect, immediately after connect, and before
publication.

The database file itself is also pinned: before connect the initializer
opens/creates `memrack.db` through the store fd with
`O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW` (or `O_RDWR|O_NOFOLLOW` for existing),
recording its inode, and connects with URI `mode=rw`. Immediately after
connect (before any schema/SQL) it verifies the canonical main database path
reported by SQLite resolves to that exact pinned inode and attributes newly
opened regular descriptors to SQLite by matching each descriptor's `/proc`
link path against that canonical database path (and its `-wal`/`-shm`/
`-journal` siblings); unrelated descriptors opened concurrently by other
threads are not attributed to SQLite. Those SQLite descriptors must be the
pinned inode or regular entries of the pinned store directory. A DB-file
symlink swap before connect — even one swapped back before the path check —
therefore fails closed without schema/SQL touching the outside file. After
setting WAL mode an empty transaction opens the WAL/SHM descriptors while
the pinned path is still valid, so a later ancestor rename cannot redirect
sidecar lookup.

A successful initialization commits a durable `store_meta.initialized`
marker. Initialization cleanup is ownership-safe across instances and
processes: `.memrack.lock` in the store dir is opened `O_NOFOLLOW`; every
live backend and every in-flight initializer holds a shared `flock`, while
removing a freshly created database requires a non-blocking exclusive `flock`
after releasing our own shared lock AND proving the database has no durable
state (no `initialized` marker and no committed fact/pointer rows; any
inspection error skips cleanup). A concurrently initialized/committed
database — whether the peer is still live, in flight, or already shut down
and its flock released — and its sidecars are therefore never unlinked.

Failed initialization on an existing DB validates required columns **before**
any DDL or journal-mode pragma, so an incomplete/invalid existing DB is left
unmodified (the predecessor's partial-schema mutation is gone). Schema DDL
runs one statement at a time inside an explicit transaction, and each
migration is its own transaction; DDL is additive, so if a later migration
or containment check fails after an earlier additive migration committed,
those forward-compatible schema objects remain (no data is deleted). If
`COMMIT` and `ROLLBACK` both fail, the connection is closed/poisoned and the
backend drops it: the failed row cannot be read through the connection and
the original exception is preserved.

Explicit trust limits (not claimed as mitigated; accepting these as
user-approved sandbox exclusions requires operator sign-off):

- **Home/root swap requires write access to the home parent.** Replacing the
  home path with a symlink is rejected (`O_NOFOLLOW` on the literal anchor).
  An actor with write access to the home parent can rename the home and create
  a different real directory at the same name; the resolved anchor then names
  a new root and initialization operates on it. That parent write is outside
  this implementation's trust model.
- **Ancestor/store/DB-component swap requires write access to the directory
  entries above or inside the store.** A swapped ancestor or store dir is
  detected by the no-follow chain/inode checks and fails closed; a swapped
  `memrack.db` entry is detected by the pinned-inode proof. An actor able
  to mutate entries inside the 0700 store directory already has
  database-level access; the pinned-inode proof still prevents a DB-component
  swap from publishing or writing schema outside, but the transient
  sidecar/journal open window between checkpoints requires the same store-dir
  write and is not claimed as a separate sandbox. Cleanup removes only names
  addressed through the pinned store fd under the exclusive flock; files an
  attacker relocates outside that directory are never followed or deleted.
- **Legacy pointer-target compatibility may be irrecoverable.** Predecessor
  c0d518 and canonical-id pointer schemes can emit the same legacy string for
  different rows (e.g. `pointer:#1`). When both interpretations exist in a
  migrated store, `get()` fails closed (`None` + warning) rather than
  guessing; the current backend's stored targets always round-trip. Preserving
  every historical ambiguous target simultaneously is not possible without a
  product/contract decision, and is reported as an explicit limitation rather
  than a compatibility PASS.

After publication, renames do not redirect the live connection (proven by
`test_swapped_ancestor_after_publish_never_redirects_writes`); a later
`initialize()` through the swapped chain fails closed.

## Deletes and the removed vec table (historical, pre-split stores)

Every delete removes by EXACT source-scoped identity first (owner identity +
dedupe hash); a needle that matches nothing falls back to a contained
substring search scoped to the same exact owner identity: ONE hit removes that
owner (and the row only when no other owner remains) and reports what went,
how many, and which match won — MULTIPLE hits delete NOTHING and return
`status: ambiguous` with the candidates (id/target/snippet), so a short or
partial needle can never swallow several rows in one sweep. Explicit facts
and other sources are never candidates for a mirror remove.
Each delete also prunes the optional vector table:

```sql
CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(embedding float[<dim>]);
```

- `facts_vec.rowid` IS the fact `id` it indexes — pruning at delete keeps a
  recycled id from handing back a stale embedding (works on existing stores).
- `<dim>` comes from a probe of the configured embedding model at
  initialize (never a hard-coded default). An existing table of another
  dimension, or a mismatch discovered at backfill, degrades honestly:
  the engine drops the vec mode with a visible gap note instead of failing
  inserts silently.
- Backfill is batched; the batch is configured via
  `plugins.memrack.vec_backfill_batch` (default 32). Rows still missing a
  vector after a batch are surfaced as `vec_backlog` in the search answer,
  not left as a silent remainder.
