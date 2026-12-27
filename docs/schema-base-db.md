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
  checked  TEXT                   -- pointer existence-check marker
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
  explicit facts kept `source='write'` and any target hint.

Conservative policy: a non-`write` source is owned by that exact mirror
identity (only); a `source='write'` row is **always** owned by `write`, so no
mirror operation can delete it, and when its target is the exact
content-derived mirror target the mirror claim is recorded alongside
(`write` + `<src>`): a mirror remove retracts only its own claim and the row
survives. Explicit data is therefore never lost to a historical hint, at the
cost that a first-generation mirror row stays behind as a `write`-owned fact
(raw contents can never be recreated once deleted). Ownership duplicates the
old schema dropped (one row, one source column) cannot be reconstructed and
remain single-owner.

Exact mirror-remove identity requires BOTH the content hash (the row really
holds the needle) AND the owning identity: a matching target string never
qualifies a row with different content, and a needle that matches no owned
row falls through to the contained substring search.

## Pointer targets and legacy aliases

New pointer targets are stable identity-based values: the earliest pointer
for a plain location keeps `pointer:<location>`, every other row uses the
canonical `pointer:#<id>`. The old scheme emitted `pointer:<location>` for a
unique location and `pointer:<location>#<id>` for duplicate locations, which
is inherently ambiguous against locations that themselves end in `#<digits>`
or `#<id>` (e.g. `pointer:loc#1` could be row id 1 at `loc` or location
`loc#1`; `pointer:#1` could be canonical row 1 or the old bare location
`#1`). `get()` resolves a target that exactly one row currently emits to
that row (so every delivered target round-trips, and the canonical form wins
over a shadowed legacy reading); otherwise it collects every row the alias
could denote under the old and new scheme and returns the row only when that
set is unambiguous. A genuinely conflicting alias returns `None` (with a
warning log) rather than silently returning the wrong row; the affected rows
stay reachable through their newly emitted targets. Aliases can become
ambiguous when later inserts introduce the conflicting location — the
conservative answer is `None` again, never a guess.

## Scope containment and threat model

Scope directory creation/open walks components with `dir_fd` +
`O_DIRECTORY|O_NOFOLLOW` and pins the validated store directory fd across
`sqlite3.connect` (`/proc/self/fd/...`). The pinned fd is re-verified against
a fresh no-follow walk of the whole chain from the resolved home
(`assert_store_fd_current`) — never `os.stat` on the joined path, which would
follow a symlinked ancestor — at three checkpoints: before connect,
immediately after connect (sqlite resolves the path once; before any schema
or SQL), and immediately before the connection is published. A swapped
ancestor (`<home>/plugin-data` renamed out of the home and symlinked back) or
a replaced store directory raises `PathEscapeError`: initialization fails
closed with no connection published, and when this run created the database
file(s) they are unlinked through the pinned fd so no database is left behind.

Enforceable trust boundary: every path used for opening is resolved through
`O_NOFOLLOW` components, and all writes go through the pinned directory fd /
the live connection's open descriptors (SQLite resolves the `/proc/self/fd`
path once at connect and keeps the database, WAL and SHM open), so no write
ever lands in an unvalidated inode or through a symlinked ancestor. An actor
with write access to an ancestor of the store (e.g. the home directory) can
still *rename* an already-validated directory between two checkpoints; that
relocates the very same 0700 store inode this process validated, which is
detected at the next checkpoint and fails initialization closed. After
publication, renames do not redirect the live connection (proven by
`test_swapped_ancestor_after_publish_never_redirects_writes`); a later
`initialize()` through the swapped chain fails closed. Entries inside the
verified 0700 store directory are trusted: an actor able to mutate them
already has database-level access (trusted-directory threat model).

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
