"""tests/test_clauses.py

Cutting chapters into their clauses (``chunking.clause_split``): the model names the heading lines,
the chapter is cut locally, and the review writes the units as an outline.
"""

from __future__ import annotations

from pathlib import Path

from helpers import ScriptedProvider

from csr_lab.config import ChunkingSettings, LLMSettings
from csr_lab.ingestion.chapters import split_chapters
from csr_lab.ingestion.clauses import find_cuts, split_clauses
from csr_lab.ingestion.loader import load_document
from csr_lab.llm.interface import CallRecorder, StructuredLLM
from csr_lab.pipelines.review import ReviewedRequirement
from csr_lab.pipelines.review_output import outline

# CVS10 (2024-08) chapter 4.4.1 as extracted from the PDF: the contents stop at 4.4.1, so every
# clause below it was one unit before clause splitting.
CVS10_4_4_1 = """\
See Formel Q Konkret. No additional Q requirements in regard to Formel Q
4.4.1.1 0km complaints
See Formel Q Konkret. No additional Q requirements in regard to Formel Q
4.4.1.1.1 Further details for the handling of product quality deviations from Suppliers
MAN: eQ2 system is used for communication and processing of 0km complains. MAN shall
check whether the goods correspond to the quantity and type ordered.
Navistar: At Navistar, the Global 8D (G8D) reporting process is the standard way to resolve
problems.
4.4.1.2 Reworking and sorting activities
See Formel Q Konkret. No additional Q requirements in regard to Formel Q.
4.4.1.3 Field complaints
See Formel Q Konkret. No additional Q requirements in regard to Formel Q
4.4.1.3.1 Analysis of defective parts
The analysis of defect parts is essential for the allocation of the responsibility.
4.4.1.3.3 Disposal of defective field parts
MAN: Following approval by MAN – at the earliest after 90 days – any defective parts held by the
Supplier are to be disposed of properly.
Navistar: Supplier will retain defective field parts for a period of thirty (30) days.
4.4.1.4 Analysis parts with export or transport restrictions
See Formel Q Konkret. No additional Q requirements in regard to Formel Q.
4.4.1.5 Exemption from requirement
In exceptional cases a request can be submitted. Reworked parts shall fulfil all specifications.
"""

DOCUMENT = (
    "Contents\n"
    "4 Quality in series production ............ 19\n"
    "4.4 Product quality deviations ............ 19\n"
    "4.4.1 Complaint management ............ 19\n"
    "4.5 Escalation ............ 21\n"
    "4 Quality in series production\n"
    "4.4 Product quality deviations\n"
    "4.4.1 Complaint management\n"
    f"{CVS10_4_4_1}"
    "4.5 Escalation\n"
    "The supplier shall escalate according to the escalation model.\n"
)

# What a model answers: the heading lines only. One is retyped ('0 km'), so it is found by its
# number; one is not in the chapter at all; customer labels ('MAN:') are not headings.
HEADINGS = [
    "4.4.1.1 0 km complaints",
    "4.4.1.1.1 Further details for the handling of product quality deviations from Suppliers",
    "4.4.1.2 Reworking and sorting activities",
    "4.4.1.3 Field complaints",
    "4.4.1.3.1 Analysis of defective parts",
    "4.4.1.3.2 Return of defective field parts",
    "4.4.1.3.3 Disposal of defective field parts",
    "4.4.1.4 Analysis parts with export or transport restrictions",
    "4.4.1.5 Exemption from requirement",
]


def _setup(tmp_path: Path, respond):
    path = tmp_path / "CVS10_2024-08.txt"
    path.write_text(DOCUMENT, encoding="utf-8")
    doc = load_document(path)
    segments, _ = split_chapters(doc, ChunkingSettings())
    provider = ScriptedProvider(respond)
    llm = StructuredLLM(provider, LLMSettings(provider="mock", max_validation_retries=0), CallRecorder())
    return doc, segments, provider, llm


def test_a_chapter_is_cut_at_the_headings_the_model_names(tmp_path):
    doc, segments, provider, llm = _setup(tmp_path, lambda task, payload, req: {"headings": HEADINGS})
    made = split_clauses(llm, [doc], segments, ChunkingSettings())

    # Only 4.4.1 has clause numbers in it: one call, and the model sends back headings, not text.
    assert [r.task for r in provider.requests] == ["clause_splitting"] and made.chapters_sent == 1
    units = {s.chapter: s for s in made.segments if s.is_candidate}
    assert list(units) == ["4.4.1", "4.4.1.1", "4.4.1.1.1", "4.4.1.2", "4.4.1.3", "4.4.1.3.1", "4.4.1.3.3", "4.4.1.4", "4.4.1.5", "4.5"]
    text = doc.text or ""
    assert all(text[s.start_offset : s.end_offset] == s.text for s in units.values())  # exact source slices
    assert units["4.4.1"].text.startswith("See Formel Q Konkret") and "4.4.1.1" not in units["4.4.1"].text
    assert units["4.4.1.4"].title == "Analysis parts with export or transport restrictions"
    assert units["4.4.1.4"].text == "See Formel Q Konkret. No additional Q requirements in regard to Formel Q."
    # Customer paragraphs stay inside their clause.
    assert units["4.4.1.3.3"].text.startswith("MAN: Following approval") and "Navistar: Supplier will retain" in units["4.4.1.3.3"].text
    # Parents, like folders.
    top = ["4 Quality in series production", "4.4 Product quality deviations", "4.4.1 Complaint management"]
    assert units["4.4.1.4"].section_path == top
    assert units["4.4.1.1.1"].section_path == [*top, "4.4.1.1 0km complaints"]
    assert units["4.4.1.3.3"].section_path == [*top, "4.4.1.3 Field complaints"]
    assert units["4.5"].section_path == ["4 Quality in series production"]
    # A retyped heading is found by its number; a heading that is not there is not cut at.
    assert any("matched by its number only" in n and "4.4.1.1" in n for n in made.notes)
    assert any("4.4.1.3.2" in n and "not in the chapter" in n for n in made.notes)
    ids = [s.segment_id for s in made.segments]
    assert len(set(ids)) == len(ids)


def test_find_cuts_ignores_order_and_spacing():
    text = "Intro\n1.2  Second   clause\nbody\n1.1 First clause\nbody"
    assert find_cuts(text, ["1.1 First clause", "1.2 Second clause"]) == ([(1, 1), (3, 1)], [])
    assert find_cuts(text, []) == ([], [])


def test_a_wrapped_heading_keeps_both_lines(tmp_path):
    # Formel Q Konkret 7th edition, 4.3.1.2: the heading runs onto a second line.
    chapter = "Intro.\n4.3.1.2 Self-audit – products subject to mandatory documentation (D/TLD self-\naudit) \nTo check the implementation.\n"
    heading = "4.3.1.2 Self-audit – products subject to mandatory documentation (D/TLD self-audit)"
    assert find_cuts(chapter, [heading]) == ([(1, 2)], [])
    path = tmp_path / "FQK_2025-03.txt"
    path.write_text(f"Contents\n4 A .... 1\n4.3 B .... 1\n4.3.1 C .... 1\n4 A\n4.3 B\n4.3.1 C\n{chapter}", encoding="utf-8")
    doc = load_document(path)
    segments, _ = split_chapters(doc, ChunkingSettings())
    llm = StructuredLLM(ScriptedProvider(lambda task, payload, req: {"headings": [heading]}), LLMSettings(provider="mock"), CallRecorder())
    clause = next(s for s in split_clauses(llm, [doc], segments, ChunkingSettings()).segments if s.chapter == "4.3.1.2")
    assert clause.title == "Self-audit – products subject to mandatory documentation (D/TLD self-audit)"
    assert clause.text == "To check the implementation."


def test_a_failed_call_keeps_the_chapter_whole(tmp_path):
    doc, segments, _provider, llm = _setup(tmp_path, lambda task, payload, req: "not json")
    made = split_clauses(llm, [doc], segments, ChunkingSettings())
    assert [s.chapter for s in made.segments] == [s.chapter for s in segments]
    assert made.failed and made.failed[0][1] == "4.4.1"


def test_long_chapters_are_sent_in_parts(tmp_path):
    seen = []

    def respond(task, payload, req):
        seen.append(payload["text"])
        return {"headings": [h for h in HEADINGS if h in payload["text"]]}

    doc, segments, _provider, llm = _setup(tmp_path, respond)
    made = split_clauses(llm, [doc], segments, ChunkingSettings(clause_split_max_chars=1000))
    assert len(seen) > 1 and "".join(seen) == next(s.text for s in segments if s.chapter == "4.4.1")
    assert {"4.4.1.4", "4.4.1.5"} <= {s.chapter for s in made.segments}


def test_outline_groups_clauses_under_their_chapters():
    def req(chapter, title=None, path=()):
        return ReviewedRequirement(unit_id=chapter, chapter=chapter, pages="", text="x", title=title, section_path=list(path))

    rows = outline([req("4.4.1", "Complaints", ["4 Quality", "4.4 Deviations"]), req("4.4.1.4", "Analysis parts", ["4 Quality", "4.4 Deviations", "4.4.1 Complaints"]), req("4.4.10")])
    assert [(r.chapter, r.level, r.requirement is None, r.section) for r in rows] == [
        ("4", 1, True, "4 Quality"),
        ("4.4", 2, True, "4 Quality"),
        ("4.4.1", 3, False, "4 Quality"),
        ("4.4.1.4", 4, False, "4 Quality"),
        ("4.4.10", 3, False, "4"),  # a graph built before clause splitting: parents from the number
    ]
    assert rows[3].path == ["4", "4.4", "4.4.1", "4.4.1.4"]
