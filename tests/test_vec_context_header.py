"""Unit tests: T-051 chunk-level context prefix (backends/vec._sidecar_context).

The header must exist when a sibling `<stem>-kontext.md` exists, prefer the
`#` heading over the frontmatter title, carry the first key line, cap its
length, and fail-soft to "" in every absence/error case — an ingest must
never break on sidecar metadata.
"""
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("memrack", _ROOT / "__init__.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
sys.modules["memrack"] = mr

VEC = importlib.util.spec_from_file_location(
    "memrack_backends_vec", pathlib.Path(_ROOT / "backends" / "vec.py"))
vec = importlib.util.module_from_spec(VEC)
VEC.loader.exec_module(vec)


def _write(tmp_path, doc_name, sidecar=None):
    doc = tmp_path / doc_name
    doc.write_text("Inhalt ohne Bedeutung.", encoding="utf-8")
    if sidecar is not None:
        (tmp_path / (doc.stem + "-kontext.md")).write_text(sidecar, encoding="utf-8")
    return doc


def test_sidecar_yields_heading_and_key_line(tmp_path):
    doc = _write(tmp_path, "26-o-9884-25-geschwarzt.pdf", sidecar=(
        "---\ntitle: kontext-26-o-9884-25-geschwarzt\ntype: source\n---\n\n"
        "# Urteil LG München I, Az. 26 O 9884/25 — Ostermann gegen ZDF (geschwärzt)\n\n"
        "**Verfahren.** Landgericht München I, 26. Zivilkammer, Az 26 O 9884/25.\n\n"
        "restlicher Text\n"))
    h = vec._sidecar_context(str(doc), "wiki:sources/x.pdf")
    assert "LG München I" in h
    assert "26 O 9884/25" in h
    assert "kontext-26-o-9884-25" not in h  # heading wins over title
    assert h.startswith("Urteil LG München I")  # heading text, no '# ' prefix


def test_no_sidecar_returns_empty(tmp_path):
    doc = _write(tmp_path, "plain-doc.md")
    assert vec._sidecar_context(str(doc), "wiki:sources/plain-doc.md") == ""


def test_fail_soft_on_unreadable_sidecar(tmp_path):
    # sibling "sidecar" is a directory → the read raises → must yield ""
    doc = tmp_path / "doc.md"
    doc.write_text("x", encoding="utf-8")
    (tmp_path / "doc-kontext.md").mkdir()
    assert vec._sidecar_context(str(doc), "r") == ""


def test_title_fallback_without_heading(tmp_path):
    doc = _write(tmp_path, "report.md", sidecar=(
        "---\ntitle: ILO Global Employment Trends Youth 2026\ntype: source\n---\n\n"
        "kein Heading, nur Fließtext\n"))
    h = vec._sidecar_context(str(doc), "wiki:sources/report.md")
    assert "ILO Global Employment Trends" in h
    assert h.startswith("ILO ")  # title fallback


def test_key_line_cap(tmp_path):
    long_key = "**Verfahren.** " + ("Az." * 200)
    doc = _write(tmp_path, "case.md", sidecar=(
        "---\ntitle: t\n---\n\n# Fall\n\n" + long_key + "\n"))
    h = vec._sidecar_context(str(doc), "wiki:sources/case.md")
    assert len(h) <= 280


def test_text_ingest_no_sidecar_lookup(tmp_path):
    # add_source applies the header only for path ingests; the helper itself
    # must refuse non-file paths gracefully (text ingests pass path=None and
    # never reach the helper — this pins the fail-soft contract for odd inputs)
    assert vec._sidecar_context("", "ref") == ""
    assert vec._sidecar_context(None, "ref") == ""
