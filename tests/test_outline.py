"""tests/test_outline.py

Outline-numbered documents ('I.' / 'A.' / '1.' / 'a.', ``ingestion/outline.py``), as in the Hino SQAM.
"""

from __future__ import annotations

from pathlib import Path

from csr_lab.config import ChunkingSettings
from csr_lab.ingestion import outline
from csr_lab.ingestion.chapters import split_chapters
from csr_lab.ingestion.loader import load_document
from csr_lab.ingestion.outline import OutlineStyle, outline_starts
from csr_lab.ingestion.segmentation import line_spans

# The Hino SQAM layout: sections, then I. / A. / 1. with a. as list items.
HINO = """\
HINO MOTOR MANUFACTURING SQAM

SECTION 1-1 – INTRODUCTION
PURPOSE: The purpose of this section is to introduce the manual.
RESPONSIBILITIES:
I. HINO
A. HMM SPD manages & oversees the SQAM revision process.
B. HMM SPD maintains the master control revision record.
II. Supplier
A. Understand the appropriate application of this manual.
SUPPLIER REPRESENTATIVES:
I. The supplier shall provide the Quality Assurance contacts information to Hino & HNAMC QC
using Designation of Supplier Representative sheet. (APPENDIX A)
Note: HNAMC QC is the primary contact for quality issues.
A. Supplier Representative:
1. This person is the primary contact for all quality matters. Typically, this position is
assigned to a Quality Manager or Engineer. Typical responsibilities include:
a. Maintaining operating systems to current SQAM requirements.
b. Problem resolution and reporting (e.g. receiving and replying to QPRs).
B. Upper Management Contact:
1. This person will serve as a critical contact in case HINO needs to escalate an urgent
situation. There should be AT LEAST 1 upper mgmt. contact.
C. SQAM Contact:
1. SQAM Management Representative is a permanent management level position and
must be designated as the executive management representative.
D. Quality Manager:
1. This person is responsible for quality matters.
E. Quality Engineer:
1. This person carries out quality assurance activities.
F. Shift Contact:
1. These are mass production QC staff personnel.
G. Product Return Contact:
1. This person is the contact point for returning rejected materials.
H. New Project Quality Contact:
1. This individual coordinates new project Pilot QC activity.
I. Quality Resident Engineer (QRE):
1. This person is dispatched to the HNAMC, at their request.
II. The supplier shall provide the Warranty parts contact to Hino.

SECTION 2-1 – MILESTONE OVERVIEW
I. Phase 1 – Planning
A. Supplier Responsibilities
1. Study and establish design quality requirements.
2. Develop Checking Fixtures, Gages and Test Equipment (Section 2-7)
3. Develop Part Inspection Standard (Section 2-5).
"""


def _doc(tmp_path: Path, text: str, name: str = "HINO-SQAM.txt"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return load_document(path)


def _units(doc):
    segs, notes = split_chapters(doc, ChunkingSettings())
    return {s.chapter: s for s in segs if s.chapter}, notes


def test_outline_clauses_get_their_full_path(tmp_path):
    units, notes = _units(_doc(tmp_path, HINO))
    assert "outline numbering (section-roman-letter-number)" in notes[0]
    # The two '1.' clauses under A. and B. no longer collide.
    assert units["1-1.P2-I.A.1"].text.startswith("This person is the primary contact")
    assert units["1-1.P2-I.B.1"].text.startswith("This person will serve as a critical contact")
    # Lowercase items stay inside their clause.
    assert "a. Maintaining operating systems" in units["1-1.P2-I.A.1"].text and "1-1.P2-I.A.1.a" not in units
    # Headings with clauses under them; their words are the title.
    a = units["1-1.P2-I.A"]
    assert a.title == "Supplier Representative" and a.kind == "heading"
    assert units["1-1.P2-I.A.1"].section_path == ["1-1 INTRODUCTION", "1-1.P2-I", "1-1.P2-I.A Supplier Representative"]
    # A numbered paragraph: its text starts after the marker and runs over the wrapped line.
    assert units["1-1.P2-I"].text.startswith("The supplier shall provide") and "(APPENDIX A)" in units["1-1.P2-I"].text
    # 'I.' after 'H.' is the letter I, not Roman one.
    assert units["1-1.P2-I.I"].title == "Quality Resident Engineer (QRE)"
    assert units["1-1.P2-II"].text.startswith("The supplier shall provide the Warranty")
    # The first run of section 1-1 (before 'SUPPLIER REPRESENTATIVES:') keeps its own labels.
    assert units["1-1.I.A"].text.startswith("HMM SPD manages") and units["1-1.I"].title == "HINO"


def test_wrapped_sentences_and_one_line_items(tmp_path):
    units, _ = _units(_doc(tmp_path, HINO))
    # '... position and' / 'must be designated ...' is one sentence, not a heading.
    c1 = units["1-1.P2-I.C.1"]
    assert c1.title is None and c1.text.startswith("SQAM Management Representative") and "must be designated" in c1.text
    # A short item without a full stop, followed by its sibling, is a requirement, not an empty heading.
    two = units["2-1.I.A.2"]
    assert two.is_candidate and two.text == "Develop Checking Fixtures, Gages and Test Equipment (Section 2-7)"
    assert units["2-1.I.A"].kind == "heading"  # it has clauses under it
    labels = [s for s in units]
    assert len(labels) == len(set(labels))


def test_decimal_documents_are_left_alone(tmp_path):
    text = "1 Scope\nThis applies.\n1.1 General\nThe supplier shall comply.\n1.2 Records\nA. Keep them.\nB. Store them.\n2 Delivery\n2.1 Labels\nUse labels.\n"
    doc = _doc(tmp_path, text, "DEC-1.txt")
    assert outline_starts(text, line_spans(text)) is None
    units, notes = _units(doc)
    assert "outline" not in notes[0] and {"1", "1.1", "1.2", "2", "2.1"} <= set(units)


def test_levels_are_detected_when_no_style_fits(tmp_path, monkeypatch):
    monkeypatch.setattr(outline, "OUTLINE_STYLES", [OutlineStyle("other", ("paren_number", "upper"), 2)])
    text = "Intro\nA. Ordering\n(a) Orders must be confirmed.\n(b) Changes must be agreed.\nB. Delivery\n(a) Deliveries must be on time.\n"
    found = outline_starts(text, line_spans(text))
    assert found is not None and found.style.startswith("detected: upper")
    assert [s.label for s in found.starts] == ["A", "B"]  # (a) items are list items inside A and B
