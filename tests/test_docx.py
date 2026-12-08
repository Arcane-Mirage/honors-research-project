"""tests/test_docx.py

Word documents (``ingestion/docx.py``): automatic numbering written out, contents entries, tables,
footnotes, tracked changes, hidden text, headers; an image becomes '[image]' in the text.
"""

from __future__ import annotations

import zipfile

import pytest

from csr_lab.config import ChunkingSettings
from csr_lab.ingestion.chapters import split_chapters
from csr_lab.ingestion.loader import expand_inputs, load_document
from csr_lab.pipelines.run import run_analysis

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)


def p(text: str = "", style: str | None = None, num: tuple[int, int] | None = None, extra: str = "") -> str:
    ppr = ""
    if style or num:
        ppr = "<w:pPr>" + (f'<w:pStyle w:val="{style}"/>' if style else "")
        ppr += (f'<w:numPr><w:ilvl w:val="{num[1]}"/><w:numId w:val="{num[0]}"/></w:numPr>' if num else "") + "</w:pPr>"
    runs ="<w:r><w:tab/></w:r>".join(f'<w:r><w:t xml:space="preserve">{part}</w:t></w:r>' for part in text.split("\t")) if text else ""
    return f"<w:p>{ppr}{runs}{extra}</w:p>"


IMAGE = (
    '<w:r><w:drawing><wp:inline><wp:extent cx="1" cy="1"/><wp:docPr id="1" name="Picture 1"/><a:graphic><a:graphicData '
    'uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:blipFill><a:blip r:embed="rIdImg"/>'
    "</pic:blipFill></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"
)
BODY = "".join(
    [
        p("Docx Requirements"),
        p("Document ID: DOCX-1"),
        p("Revision: A"),
        p("Contents"),
        p("1\tScope\t2", "TOC1"),
        p("2\tRequirements\t2", "TOC1"),
        p("2.1\tTesting\t3", "TOC1"),
        p("2.2\tRecords\t4", "TOC1"),
        p("Scope", "Heading1"),
        p("This document applies to all suppliers."),
        p("Requirements", "Heading1"),
        p("Testing", "Heading2"),
        p("Parts shall be tested according to HVG-TM-320.", extra='<w:r><w:footnoteReference w:id="2"/></w:r>'),
        p("the first step", num=(2, 0)),
        p("the second step", num=(2, 0)),
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Cell A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Cell B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
        p("", extra=IMAGE),
        p("Kept text.", extra='<w:del><w:r><w:delText>Deleted text.</w:delText></w:r></w:del>'
          '<w:r><w:rPr><w:vanish/></w:rPr><w:t>Hidden text.</w:t></w:r>'),
        p("Records", "Heading2"),
        p("The supplier shall keep records for five years."),
    ]
)
STYLES = f"""<w:styles {NS}>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Heading1"/><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC1"><w:name w:val="toc 1"/></w:style>
</w:styles>"""
NUMBERING = f"""<w:numbering {NS}>
<w:abstractNum w:abstractNumId="0">
 <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1"/><w:pStyle w:val="Heading1"/></w:lvl>
 <w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1.%2"/><w:pStyle w:val="Heading2"/></w:lvl>
</w:abstractNum>
<w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="lowerLetter"/><w:lvlText w:val="%1)"/></w:lvl></w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
<w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
</w:numbering>"""
FOOTNOTES = f"""<w:footnotes {NS}><w:footnote w:id="2"><w:p><w:r><w:t>See also HVG-QS-110.</w:t></w:r></w:p></w:footnote></w:footnotes>"""
HEADER = f"""<w:hdr {NS}><w:p><w:r><w:t>Halvard Motors Docx Requirements</w:t></w:r></w:p></w:hdr>"""
RELS = """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rIdImg" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image1.png"/>
<Relationship Id="rIdHdr" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>
</Relationships>"""


def make_docx(path, body: str = BODY, image: bytes | None = None) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", f"<w:document {NS}><w:body>{body}</w:body></w:document>")
        zf.writestr("word/styles.xml", STYLES)
        zf.writestr("word/numbering.xml", NUMBERING)
        zf.writestr("word/footnotes.xml", FOOTNOTES)
        zf.writestr("word/header1.xml", HEADER)
        zf.writestr("word/_rels/document.xml.rels", RELS)
        zf.writestr("word/media/image1.png", image if image is not None else b"not an image")


@pytest.fixture
def docx_path(tmp_path):
    path = tmp_path / "requirements.docx"
    make_docx(path)
    return path


def test_word_text_is_rendered_like_a_pdf(docx_path):
    doc = load_document(docx_path)
    lines = doc.text.split("\n")
    assert doc.format == "docx" and doc.parse_status == "ok"
    assert (doc.canonical_identifier, doc.revision, doc.title) == ("DOCX-1", "A", "Docx Requirements")
    assert {"1 Scope", "2 Requirements", "2.1 Testing", "2.2 Records"} <= set(lines)  # numbers Word does not store as text
    assert "2.1 Testing ........ 3" in lines  # a contents entry, with the dot leader chapters.py looks for
    assert "Parts shall be tested according to HVG-TM-320.[1]" in lines
    assert lines[lines.index("Parts shall be tested according to HVG-TM-320.[1]") + 1] == "[1] See also HVG-QS-110."
    assert {"a) the first step", "b) the second step", "Cell A | Cell B", "[image]", "Kept text."} <= set(lines)
    assert "Deleted" not in doc.text and "Hidden" not in doc.text
    assert doc.running_lines == ["Halvard Motors Docx Requirements"]


def test_word_chapters_come_from_the_contents(docx_path, config):
    doc = load_document(docx_path)
    segments, notes = split_chapters(doc, ChunkingSettings())
    assert notes[0].startswith("chapters from the table of contents: 4 of 4")
    assert [s.chapter for s in segments if s.is_candidate] == ["1", "2.1", "2.2"]
    result = run_analysis([doc], strategy="staged", config=config)
    refs = {r.chapter: sorted(r.referenced_document_ids) for r in result.requirements}
    assert refs["2.1"] == ["DOC-HVG-QS-110", "DOC-HVG-TM-320"]  # the footnote's reference stays in its chapter


def row(*cells: str) -> str:
    return "<w:tr>" + "".join(f"<w:tc>{p(c)}</w:tc>" for c in cells) + "</w:tr>"


SECTION_END = "<w:p><w:pPr><w:sectPr/></w:pPr></w:p>"  # a section break: one per page in a converted scan


def test_a_converted_scan_loses_its_page_lines_and_its_clause_rows_are_chapters(tmp_path):
    """A scan translated to Word: one section per page, the page footer and a 'Copy' stamp as body
    paragraphs, and a table with the clause number in its first cell."""
    clauses = [
        ("0.1", "Applicable documents", "Specific safeguard clauses take precedence over the general rule of Formula Q."),
        ("1.2", "Potential analyses", "Proof of the quality capability of the supplier is required before the allocation of new parts."),
        ("1.5 in Section 2.2 of new revision", "Target agreement", "A re-audit after unsuccessful measures is charged to the supplier."),
        ("3.2", "Implementation", "The self-audit must be carried out by certified VDA 6.3 auditors."),
        ("3.2", "Implementation", "The product audit is part of the process audit."),
        ("4.2", "Implementation and measures", "Product audits are carried out in parallel with series production."),
    ]
    body = [p("Protocol of understanding between MAN and Knorr-Bremse"), p("Date: 08. Jan. 2019")]
    for page, chunk in enumerate([clauses[:2], clauses[2:4], clauses[4:]], start=1):
        body += [p("Copy"), "<w:tbl>" + row("Cape.", "Topic", "Original text") + "".join(row(*c) for c in chunk) + "</w:tbl>"]
        body += [p("Protocol of understanding of Formula Q, quality assurance agreement"), p(f"Page {page}/3"),
                 p("e762139, United States - Avon, e-NORM Knorr-Bremse"), SECTION_END]
    path = tmp_path / "protocol.docx"
    make_docx(path, body="".join(body))

    kept = load_document(path)  # the PDF setting is off: nothing is removed
    assert kept.text.count("Copy") == 3
    doc = load_document(path, pdf_strip_repeated_lines=True)
    assert "Copy" not in doc.text and "Page " not in doc.text and "e762139" not in doc.text
    assert "Page 1/3" in doc.running_lines and "Copy" in doc.running_lines
    assert "Protocol of understanding between MAN and Knorr-Bremse" in doc.text  # printed once: kept

    segments, _ = split_chapters(doc, ChunkingSettings())
    units = [s for s in segments if s.is_candidate]
    assert [(s.chapter, s.title) for s in units] == [
        ("0.1", "Applicable documents"), ("1.2", "Potential analyses"), ("1.5", "Target agreement"),
        ("3.2", "Implementation"), ("3.2", "Implementation"), ("4.2", "Implementation and measures"),
    ]
    assert units[0].text == "0.1 | Applicable documents | Specific safeguard clauses take precedence over the general rule of Formula Q."
    assert all(s.text == doc.text[s.start_offset : s.end_offset] for s in segments)


def test_bad_word_files(tmp_path):
    bad = tmp_path / "old.docx"
    bad.write_bytes(b"\xd0\xcf\x11\xe0 an old binary .doc renamed")
    doc = load_document(bad)
    assert doc.parse_status == "failed" and "not .doc" in doc.warnings[0]
    (tmp_path / "~$old.docx").write_bytes(b"lock")  # Word's lock file while a document is open
    assert [f.name for f in expand_inputs([tmp_path])] == ["old.docx"]


def test_number_formats():
    from csr_lab.ingestion.docx import format_number

    assert [format_number(n, "upperRoman") for n in (1, 4, 9, 14)] == ["I", "IV", "IX", "XIV"]
    assert [format_number(n, "lowerLetter") for n in (1, 26, 27)] == ["a", "z", "aa"]
    assert format_number(3, "decimalZero") == "03" and format_number(1, "bullet") == "•"
