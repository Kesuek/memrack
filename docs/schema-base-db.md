# base-db — storage schema (intentional)

`memrack.db` under `<hermes_home>/plugin-data/memrack/`, SQLite, 0600 dir.
Created automatically when the provider activates and the backend is enabled
(lazy: an enabled backend creates its tables at `initialize()`).

The schema is **intentional as-is** — one row = one atomic fact.

```sql
CREATE TABLE IF NOT EXISTS facts (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
                      -- fresh stores: a deleted id is never recycled; stores created
                      -- before AUTOINCREMENT keep their schema and rely on the
                      -- facts_vec prune at every delete (the id-reuse fix)
  ts      TEXT NOT NULL,          -- UTC-Z with microseconds (merge tiebreak law)
  kind    TEXT NOT NULL,          -- explicit | curated (legacy input "curation"
                                  -- is tolerated and stored as curated)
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
own content.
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

Legacy migration (on `initialize`, idempotent): a `builtin:<src>#<hash8>`
row whose suffix matches `sha256(content)[:8]` gets owner `<src>`
(verified legacy mirrors); every other ownerless row gets its `source`
column value (`write` for explicit facts). Duplicate ownership lost by the
old schema cannot be reconstructed and remains single-owner.

Pointer targets are stable identity-based values: the earliest pointer for a
location keeps `pointer:<location>`, all other rows use `pointer:#<id>`, and
`get()` still resolves legacy `pointer:<location>#<id>` and `pointer:<location>`
forms without misrouting later inserts.

## Scope containment and threat model

Scope directory creation/open walks components with `dir_fd` +
`O_DIRECTORY|O_NOFOLLOW` and pins the validated store directory fd across
`sqlite3.connect` (`/proc/self/fd/...`), so swapping a component for a
symlink before open/connect is rejected or stays inside the pinned inode —
never creates a database outside the home. Once the verified 0700 store
directory is opened, its entries are trusted: an actor able to mutate entries
inside the store directory already has database-level access
(trusted-directory threat model).

## Deletes and the removed vec table (historical, pre-split stores)

Every delete removes by EXACT source-scoped identity first (owner identity +
dedupe hash, or the legacy `builtin:<src>#<hash8>` target whose hash suffix
matches the content); a needle that matches nothing falls back to a contained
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
