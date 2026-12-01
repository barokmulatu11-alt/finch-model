"""Tests for the licence/provenance checks in scripts/download_data.py (no network access)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)

SRC = {"id": 1260, "title": "Jane Eyre", "author": "Charlotte Brontë"}
RDF = """<?xml version="1.0" encoding="utf-8"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:dcterms="http://purl.org/dc/terms/"
         xmlns:pgterms="http://www.gutenberg.org/2009/pgterms/">
  <pgterms:ebook rdf:about="ebooks/1260">
    <dcterms:title>Jane Eyre: An Autobiography</dcterms:title>
    <dcterms:creator><pgterms:agent><pgterms:name>Brontë, Charlotte</pgterms:name>
      <pgterms:birthdate>1816</pgterms:birthdate><pgterms:deathdate>1855</pgterms:deathdate></pgterms:agent></dcterms:creator>
    <dcterms:rights>{rights}</dcterms:rights>
    <dcterms:language><rdf:Description><rdf:value>{lang}</rdf:value></rdf:Description></dcterms:language>
    <dcterms:issued>1998-03-01</dcterms:issued>
  </pgterms:ebook>
</rdf:RDF>"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_gutenberg_path():
    assert dd.gutenberg_path(1260) == "1/2/6/1260"
    assert dd.gutenberg_path(98) == "9/98"
    assert dd.gutenberg_path(7) == "0/7"


def test_metadata_accepts_public_domain_english(tmp_path):
    problems, info = dd.check_metadata(write(tmp_path, "a.rdf", RDF.format(rights="Public domain in the USA.", lang="en")), SRC)
    assert problems == []
    assert info["creators"] == ["Brontë, Charlotte (1816-1855)"]


@pytest.mark.parametrize("rights,lang,src,expected", [
    ("Copyrighted. Read the copyright notice inside this book for details.", "en", SRC, "rights"),
    ("Public domain in the USA.", "fr", SRC, "language"),
    ("Public domain in the USA.", "en", {**SRC, "title": "Villette"}, "title mismatch"),
    ("Public domain in the USA.", "en", {**SRC, "author": "Emily Brontë", "id": 1260, "title": "Jane Eyre"}, None),
    ("Public domain in the USA.", "en", {**SRC, "author": "Charles Dickens"}, "author mismatch"),
    ("Public domain in the USA.", "en", {**SRC, "id": 768}, "record is for"),
])
def test_metadata_rejections(tmp_path, rights, lang, src, expected):
    problems, _ = dd.check_metadata(write(tmp_path, "a.rdf", RDF.format(rights=rights, lang=lang)), src)
    if expected is None:  # same surname: accepted (the check is deliberately lenient on given names)
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


def test_text_checks_stripped_and_full_header(tmp_path):
    stripped = write(tmp_path, "s.txt", "*** START OF THE PROJECT GUTENBERG EBOOK 1260 ***\nText\n*** END OF THE PROJECT GUTENBERG EBOOK 1260 ***\n")
    assert dd.check_text(stripped, SRC) == []
    wrong = write(tmp_path, "w.txt", "*** START OF THE PROJECT GUTENBERG EBOOK 768 ***\nText\n")
    assert any("different ebook" in p for p in dd.check_text(wrong, SRC))
    header = ("This eBook is for the use of anyone anywhere in the United States and most other parts of the world "
              "at no cost and with almost no restrictions whatsoever.\nTitle: Jane Eyre\nLanguage: English\n\n")
    full = write(tmp_path, "f.txt", header + "*** START OF THE PROJECT GUTENBERG EBOOK JANE EYRE ***\nText\n")
    assert dd.check_text(full, SRC) == []
    bad = write(tmp_path, "b.txt", header.replace("English", "French") + "Copyright 2001 by someone\n*** START OF X ***\n")
    problems = dd.check_text(bad, SRC)
    assert any("language" in p for p in problems) and any("copyright" in p for p in problems)


def test_pin_replaces_only_the_named_entry(tmp_path):
    manifest = write(tmp_path, "m.yaml", "sources:\n  - id: 12\n    file: a.txt\n    sha256: PENDING\n"
                                          "  - id: 1260\n    file: b.txt\n    sha256: PENDING\n")
    dd.pin(manifest, 1260, "ABC")
    text = manifest.read_text(encoding="utf-8")
    assert "id: 12\n    file: a.txt\n    sha256: PENDING" in text
    assert "id: 1260\n    file: b.txt\n    sha256: ABC" in text
