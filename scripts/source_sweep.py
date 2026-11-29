#!/usr/bin/env python3
"""memrack source sweep (T-052, 2026-11-29): the self-healing raw-sources pass.

Scans ``<wiki_root>/raw/sources/*.pdf`` and verifies, per document:
  1. a sibling ``<stem>-kontext.md`` sidecar (semantic name/context recall),
  2. a memrack pointer/fact row mentioning the slug (ms-fast fts recall).

On ``--fix`` it writes what is mechanically derivable WITHOUT an LLM:
  - a base-db fact row (mechanical: title hint from page 1, pages, sha256,
    paths) and a pointer row (subject → wiki path),
  - the sidecar gap is only REPORTED (context text is agent/dreaming work —
    this script never invents content).

Idempotent: base-db dedupes over sha256(content); reruns are no-ops.
Exit 0 always (a watchdog cron); findings go to the log + stdout.
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

_HERMES_HOME = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
_LOG = _HERMES_HOME / "plugin-data" / "memrack" / "source_sweep.log"


def _log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg)
    print(line)
    try:
        _LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(_LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _backends_module():
    """Import the BASE-DB backend from the INSTALLED plugin (cron runs the
    installed stack, not a dev checkout)."""
    plugin = Path(__file__).resolve().parent.parent
    if not (plugin / "backends" / "base_db.py").is_file():
        plugin = _HERMES_HOME / "plugins" / "memrack"
    spec_path = plugin / "backends" / "base_db.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "memrack_source_sweep_base_db", spec_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pointer_exists(db_path, slug):
    """True when any fact/pointer row already references the slug."""
    if not db_path.is_file():
        return False
    con = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    try:
        hits = con.execute(
            "SELECT COUNT(*) FROM facts WHERE content LIKE ?",
            ("%" + slug + "%",)).fetchone()[0]
        if not hits:
            hits = con.execute(
                "SELECT COUNT(*) FROM pointers WHERE subject LIKE ? OR location LIKE ?",
                ("%" + slug + "%", "%" + slug + "%")).fetchone()[0]
        return hits > 0
    finally:
        con.close()


def _pdf_ident(path):
    """Mechanical identity (no LLM): pages, sha256-16, one-line title hint."""
    ident = {"pages": None, "sha": None, "title": None}
    ident["sha"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        ident["pages"] = len(reader.pages)
        text = (reader.pages[0].extract_text() or "").strip()
        text = re.sub(r"\s+", " ", text)[:120]
        ident["title"] = text or None
    except Exception as exc:
        _log("  pypdf ident failed for %s: %s" % (path.name, exc))
    return ident


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wiki-root", default=str(Path.home() / "wiki" / "main"))
    ap.add_argument("--fix", action="store_true",
                    help="write missing pointer rows (default: dry run)")
    args = ap.parse_args()

    sources = Path(args.wiki_root).expanduser() / "raw" / "sources"
    if not sources.is_dir():
        _log("source sweep: no raw/sources dir at %s" % sources)
        return 0
    db = _HERMES_HOME / "plugin-data" / "memrack" / "memrack.db"
    base_db = _backends_module()
    engine = base_db.BaseDbBackend()
    engine.initialize(session_id="source-sweep",
                      hermes_home=str(_HERMES_HOME),
                      provider_config={})

    pdfs = sorted(sources.glob("*.pdf"))
    _log("source sweep: %d PDF(s) under %s (mode=%s)"
         % (len(pdfs), sources, "fix" if args.fix else "dry-run"))
    for pdf in pdfs:
        slug = pdf.stem
        sidecar = pdf.parent / (slug + "-kontext.md")
        has_sidecar = sidecar.is_file()
        has_pointer = _pointer_exists(db, slug)
        if has_sidecar and has_pointer:
            _log("  ok        %s" % slug)
            continue
        ident = _pdf_ident(pdf)
        if has_pointer and not has_sidecar:
            _log("  sidecar?  %s — pointer present, kontext.md missing"
                 " (agent/dreaming task)" % slug)
            continue

        location = "wiki:sources/%s" % pdf.name
        fact = ("Document %s — %d page(s) (mechanical sweep, no LLM): title hint: %s; "
                "sha256 %s; full text %s; pointer location %s."
                % (slug, ident["pages"] or 0, ident["title"] or "(no text layer)",
                   ident["sha"], location, location))
        if args.fix:
            try:
                r1 = engine.write("explicit", fact,
                                  tags=["source-sweep", "raw",
                                        "pdf", "mechanical"])
                r2 = engine.write_pointer(
                    (ident["title"] or slug),
                    location, kind="document")
                _log("  pointer+  %s → fact %s, pointer row written"
                     % (slug, r1.get("target") or r1.get("status")))
            except Exception as exc:
                _log("  FAILED    %s: %s: %s"
                     % (slug, type(exc).__name__, exc))
        else:
            _log("  would-fix %s (sidecar=%s)" % (slug, has_sidecar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
