"""tests/test_xlsx.py

Excel workbooks (``ingestion/xlsx.py``, ``ingestion/forms.py``): table rows as units with their
column names, one unit per sheet, blank forms analysed whole with their purpose, images by row.
"""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from csr_lab.config import ChunkingSettings, load_config
from csr_lab.ingestion.chapters import split_chapters
from csr_lab.ingestion.loader import load_document, processing_load_options
from csr_lab.ingestion.xlsx import format_kind, format_number, header_footer_lines
from csr_lab.pipelines.run import load_inputs, run_analysis

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
XDR = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
DML = "http://schemas.openxmlformats.org/drawingml/2006/main"
RT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _cell(ref: str, value) -> str:
    if isinstance(value, tuple):  # (number, style index)
        return f'<c r="{ref}" s="{value[1]}"><v>{value[0]}</v></c>'
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"><v>{value}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{_esc(value)}</t></is></c>'


def make_xlsx(path, sheets: dict[str, dict], images: dict[str, list[tuple[int, bytes]]] | None = None, hidden: tuple[str, ...] = ()) -> None:
    """``sheets``: name -> {"rows": {row: [values from column A]}, "merges": ["A5:A6"], "hidden_rows": [..], "footer": "..."}.
    ``images``: name -> [(row, image bytes)]."""
    images = images or {}
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("_rels/.rels", f'<Relationships xmlns="{PKG}"><Relationship Id="r1" Type="{RT}officeDocument" Target="xl/workbook.xml"/></Relationships>')
        entries, rels = [], [f'<Relationship Id="rSt" Type="{RT}styles" Target="styles.xml"/>']
        for i, (name, spec) in enumerate(sheets.items(), start=1):
            state = ' state="hidden"' if name in hidden else ""
            entries.append(f'<sheet name="{_esc(name)}" sheetId="{i}" r:id="rS{i}"{state}/>')
            rels.append(f'<Relationship Id="rS{i}" Type="{RT}worksheet" Target="worksheets/sheet{i}.xml"/>')
            rows = []
            for r, values in sorted(spec["rows"].items()):
                hide = ' hidden="1"' if r in spec.get("hidden_rows", []) else ""
                cells = "".join(_cell(f"{chr(65 + k)}{r}", v) for k, v in enumerate(values) if v not in (None, ""))
                rows.append(f'<row r="{r}"{hide}>{cells}</row>')
            merges = "".join(f'<mergeCell ref="{m}"/>' for m in spec.get("merges", []))
            merges = f"<mergeCells>{merges}</mergeCells>" if merges else ""
            footer = f"<headerFooter><oddFooter>{_esc(spec['footer'])}</oddFooter></headerFooter>" if spec.get("footer") else ""
            drawing = f'<drawing r:id="rD{i}"/>' if name in images else ""
            zf.writestr(f"xl/worksheets/sheet{i}.xml", f'<worksheet xmlns="{MAIN}" xmlns:r="{REL}"><sheetData>{"".join(rows)}</sheetData>{merges}{footer}{drawing}</worksheet>')
            if name in images:
                zf.writestr(f"xl/worksheets/_rels/sheet{i}.xml.rels", f'<Relationships xmlns="{PKG}"><Relationship Id="rD{i}" Type="{RT}drawing" Target="../drawings/drawing{i}.xml"/></Relationships>')
                anchors, drels = [], []
                for k, (row, data) in enumerate(images[name], start=1):
                    zf.writestr(f"xl/media/s{i}img{k}.png", data)
                    drels.append(f'<Relationship Id="rI{k}" Type="{RT}image" Target="../media/s{i}img{k}.png"/>')
                    anchors.append(
                        f'<xdr:oneCellAnchor><xdr:from><xdr:col>0</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>{row - 1}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>'
                        f'<xdr:pic><xdr:blipFill><a:blip r:embed="rI{k}"/></xdr:blipFill></xdr:pic></xdr:oneCellAnchor>'
                    )
                zf.writestr(f"xl/drawings/drawing{i}.xml", f'<xdr:wsDr xmlns:xdr="{XDR}" xmlns:a="{DML}" xmlns:r="{REL}">{"".join(anchors)}</xdr:wsDr>')
                zf.writestr(f"xl/drawings/_rels/drawing{i}.xml.rels", f'<Relationships xmlns="{PKG}">{"".join(drels)}</Relationships>')
        zf.writestr("xl/workbook.xml", f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>{"".join(entries)}</sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PKG}">{"".join(rels)}</Relationships>')
        # style 1: a date; style 2: a percentage
        zf.writestr("xl/styles.xml", f'<styleSheet xmlns="{MAIN}"><cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="9"/></cellXfs></styleSheet>')


MATRIX = {
    "rows": {
        1: ["Halvard Supplier Requirements Matrix"],
        2: ["Document No.", "HVG-MX-7", "Revision", "C"],
        4: ["No.", "Requirement", "Supplier response", "Due"],
        5: ["4.1", "The supplier shall comply with Specification HVG-QS-110.", "Agreed", (45519, 1)],
        6: ["", "Records shall be kept according to HVG-REC-200.", "Agreed with deviation"],
        7: ["4.2", "Parts shall be tested according to HVG-TM-320 at 85 °C.", (0.25, 2)],
        8: [],
    },
    "merges": ["A5:A6"],
    "footer": "&LHalvard Motors&RPage &P of &N",
}


def png(size: int, color: str = "red") -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (size, size), color).save(out, "PNG")
    return out.getvalue()


def test_a_table_sheet_is_cut_into_rows_that_keep_their_column_names(tmp_path):
    path = tmp_path / "matrix.xlsx"
    make_xlsx(path, {"Matrix": MATRIX})
    doc = load_document(path)
    assert doc.format == "xlsx" and doc.parse_status == "ok"
    assert (doc.canonical_identifier, doc.revision) == ("HVG-MX-7", "C")  # 'Document No.' | 'HVG-MX-7' in the top rows
    assert doc.running_lines == ["Halvard Motors", "Page of"]
    [sheet] = doc.sheets
    assert (sheet.layout, sheet.header_row) == ("table", 4)
    lines = doc.text.split("\n")
    assert "No. | Requirement | Supplier response | Due" in lines
    assert "No.: 4.1 | Requirement: The supplier shall comply with Specification HVG-QS-110. | Supplier response: Agreed | Due: 2024-08-15" in lines
    assert "No.: 4.1 | Requirement: Records shall be kept according to HVG-REC-200. | Supplier response: Agreed with deviation" in lines  # merged down
    assert any(line.endswith("Supplier response: 25%") for line in lines)

    segments, notes = split_chapters(doc, ChunkingSettings())
    units = [s for s in segments if s.is_candidate]
    assert [s.chapter for s in units] == ["Matrix row 5", "Matrix row 6", "Matrix row 7"]
    assert all(s.text == doc.text[s.start_offset : s.end_offset] for s in segments)
    assert segments[0].kind == "front_matter" and "No. | Requirement" in segments[0].text
    assert notes[-1] == "table sheet 'Matrix': 3 rows, one unit each (header row 4)"


def test_rows_are_analysed_as_requirements(tmp_path, config):
    path = tmp_path / "matrix.xlsx"
    make_xlsx(path, {"Matrix": MATRIX})
    docs, _ = load_inputs([path], config)
    result = run_analysis(docs, strategy="staged", config=config)
    refs = {r.chapter: sorted(r.referenced_document_ids) for r in result.requirements}
    assert refs == {"Matrix row 5": ["DOC-HVG-QS-110"], "Matrix row 6": ["DOC-HVG-REC-200"], "Matrix row 7": ["DOC-HVG-TM-320"]}


HANDBOOK = "The supplier shall maintain a documented quality management system according to IATF 16949 at every site."


def test_several_sheets_table_rows_and_text_pieces_are_units(tmp_path):
    path = tmp_path / "handbook.xlsx"
    long_rows = {r: [f"{r}. {HANDBOOK}"] for r in range(1, 41)}
    make_xlsx(path, {
        "Cover": {"rows": {1: ["Supplier Handbook"], 2: ["Document ID: SHB-1"], 3: ["Revision: 4"]}},
        "Quality": {"rows": {1: ["Quality"], 2: [HANDBOOK], 3: [HANDBOOK.replace("quality", "environmental")], 4: [HANDBOOK]}},
        "Matrix": MATRIX,
        "Logistics": {"rows": long_rows},
        "Hidden": {"rows": {1: [HANDBOOK]}},
    }, hidden=("Hidden",))
    doc = load_document(path)
    assert (doc.canonical_identifier, doc.revision) == ("SHB-1", "4")
    assert [(s.name, s.layout) for s in doc.sheets] == [("Cover", "form"), ("Quality", "text"), ("Matrix", "table"), ("Logistics", "text")]
    assert "1 hidden sheets were left out" in doc.warnings
    segments, notes = split_chapters(doc, ChunkingSettings(sheet_max_chars=2000))
    assert [(s.kind, s.chapter) for s in segments[:6]] == [
        ("passage", None),  # the cover is a form sheet
        ("numbered_paragraph", "Quality"),  # a text sheet without clause headings, short enough
        ("front_matter", None),  # the matrix's title and header rows
        ("numbered_paragraph", "Matrix row 5"),  # table sheets are cut into rows in every workbook
        ("numbered_paragraph", "Matrix row 6"),
        ("numbered_paragraph", "Matrix row 7"),
    ]
    parts = segments[6:]
    assert [s.chapter for s in parts] == ["Logistics part 1", "Logistics part 2", "Logistics part 3"]  # no headings: by size
    assert all(len(s.text) <= 2000 for s in parts) and parts[0].text.startswith("Sheet: Logistics\n1. The supplier")
    assert segments[1].text.startswith("Sheet: Quality\nQuality\nThe supplier shall")
    assert segments[5].text.startswith("No.: 4.2 | Requirement: Parts shall")
    assert all(s.text == doc.text[s.start_offset : s.end_offset] for s in segments)
    assert "text sheet 'Logistics': no clause headings in its cells; cut by size (sheet_max_chars=2000)" in notes


def test_clause_numbers_in_cells_start_units(tmp_path):
    """AM General style: '#', section column, requirement column. A row without '#' that brings a
    new clause is a requirement of its own; a clause heading inside a cell starts another; a heading
    row goes with the row after it; units are named after their clause numbers."""
    path = tmp_path / "amg.xlsx"
    section4 = "SECTION 4.0 Supplier Site Assessment and Audit:"
    rows = {
        1: ["#", "SPQAM §", "CSR", "Remarks"],
        2: [5, f"{section4}\n4.3 Software Development and Quality Assurance Audits: pg 04",
            "AMG requires suppliers who provide products with embedded software to conduct audits per ISO/IEC 33001.", "No issues here."],
        3: ["", f"{section4}\n4.4 Source Inspection and Surveillance:: pg 04",
            "AMG and/or the Government may also send a representative to the supplier's facilities to inspect parts.", "Informative."],
        4: [6, "SECTION 5.0 Records", "", ""],
        5: [7, "5.1 Quality Records", "Records shall be kept for ten years after the end of production of the part.", "No issues here."],
        6: [8, "SUPPLEMENT 1 PPAP",
            "3.2. PPAP submission content shall be provided using the AMG PPAP workbook as described below.\n"
            "3.3.1. Design Record, Print, Specification\nThe design record shall be submitted with each PPAP to AMG.", "Y"],
        7: [9, "10.1 Consequences of a Below Satisfactory Classification\n10.2 Consequences of Poor Classification",
            "Suppliers with a poor classification shall submit a corrective action plan within thirty days.", "Y"],
    }
    make_xlsx(path, {"AMG": {"rows": rows}})
    doc = load_document(path)
    segments, notes = split_chapters(doc, ChunkingSettings())
    units = [s for s in segments if s.is_candidate]
    assert [(s.chapter, s.title) for s in units] == [
        ("4.3", "Software Development and Quality Assurance Audits"),
        ("4.4", "Source Inspection and Surveillance"),  # no '#', but a new clause
        ("5.1", "Quality Records"),  # the 'SECTION 5.0 Records' row heads it
        ("3.2", None),
        ("3.3.1", "Design Record, Print, Specification"),  # a heading inside the CSR cell
        ("10.1", "Consequences of a Below Satisfactory Classification"),  # headings listed together: one unit
    ]
    assert units[2].text.startswith("#: 6 | SPQAM §: SECTION 5.0 Records\n#: 7")
    assert units[3].text.endswith("as described below.") and units[4].text.startswith("3.3.1. Design Record")
    assert units[4].text.endswith("Remarks: Y") or units[4].text.endswith("| Remarks: Y")
    assert all(s.text == doc.text[s.start_offset : s.end_offset] for s in segments)
    assert "1 rows without a key value start a new clause" in notes[-1] and "1 heading rows go with the row after them" in notes[-1]


def test_a_data_table_is_cut_into_runs_of_rows(tmp_path):
    path = tmp_path / "codes.xlsx"
    rows = {1: ["Code", "Product group", "Plant"], **{r: [100000 + r, f"Group {r % 7}", "Avon"] for r in range(2, 302)}}
    make_xlsx(path, {"Codes": {"rows": rows}, "Matrix": MATRIX})
    doc = load_document(path)
    segments, notes = split_chapters(doc, ChunkingSettings(sheet_max_chars=4000))
    codes = [s for s in segments if s.is_candidate and s.chapter.startswith("Codes")]
    assert 2 <= len(codes) <= 5 and codes[0].chapter.startswith("Codes rows 2-")
    assert any("a data table" in n for n in notes)
    assert [s.chapter for s in segments if s.is_candidate and s.chapter.startswith("Matrix")] == ["Matrix row 5", "Matrix row 6", "Matrix row 7"]


def test_a_text_sheet_among_others_is_cut_at_clause_headings_in_its_cells(tmp_path):
    path = tmp_path / "manual.xlsx"
    make_xlsx(path, {
        "Cover": {"rows": {1: ["Supplier Manual"], 2: ["Document ID: SM-9"]}},
        "Manual": {"rows": {1: [f"1 Scope\n{HANDBOOK}\n{HANDBOOK}"], 2: [HANDBOOK], 3: [f"2 Quality Planning\n{HANDBOOK}"], 4: [HANDBOOK]}},
    })
    doc = load_document(path)
    assert [s.layout for s in doc.sheets] == ["form", "text"]
    segments, _ = split_chapters(doc, ChunkingSettings())
    units = [s for s in segments if s.is_candidate and s.kind != "passage"]
    assert [(s.chapter, s.title) for s in units] == [("1", "Scope"), ("2", "Quality Planning")]
    assert units[0].text.startswith("1 Scope\n") and units[1].text.endswith(HANDBOOK)


def test_a_single_text_sheet_is_cut_into_chapters(tmp_path):
    path = tmp_path / "text.xlsx"
    make_xlsx(path, {"Handbook": {"rows": {1: ["1 Scope"], 2: [HANDBOOK], 3: ["2 Quality"], 4: [HANDBOOK], 5: [HANDBOOK]}}})
    doc = load_document(path)
    segments, _ = split_chapters(doc, ChunkingSettings())
    assert [s.chapter for s in segments if s.is_candidate] == ["1", "2"]


FORM = {
    "rows": {
        1: ["PPAP Submission Warrant"],
        3: ["Part name:", "", "Part number:"],
        4: ["Supplier name:", "", "Supplier code:"],
        6: ["Reason for submission:"],
        7: ["Initial submission", "Engineering change", "Tooling transfer"],
        9: ["Signature:", "", "Date:"],
    }
}


def test_a_workbook_of_blank_forms_is_one_passage_with_its_purpose(tmp_path, config):
    path = tmp_path / "PPAP warrant.xlsx"
    make_xlsx(path, {"Warrant": FORM, "Checklist": {"rows": {1: ["Item:", "OK / NOK:"], 2: ["Drawing:"], 3: ["Control plan:"]}}})
    docs, _ = load_inputs([path], config)
    [doc] = docs
    assert [s.layout for s in doc.sheets] == ["form", "form"]
    assert doc.form_purpose == "Blank form (2 sheets; mock reading)."
    segments, notes = split_chapters(doc, ChunkingSettings())
    assert [(s.kind, s.start_offset, s.end_offset) for s in segments] == [("passage", 0, len(doc.text))]
    assert notes == ["workbook of blank forms (2 sheets): analysed as one passage"]
    result = run_analysis(docs, strategy="staged", config=config)
    assert result.requirements == [] or all(r.unit_kind == "passage" for r in result.requirements)


def test_form_purpose_is_cached_and_the_printed_name_becomes_the_title(tmp_path, monkeypatch):
    from csr_lab.ingestion import forms

    calls = []

    class Reader(forms.FormReader):
        def read(self, documents):
            calls.append(len(documents))
            return super().read(documents)

    monkeypatch.setattr(forms, "FormReader", Reader)
    config = load_config(overrides={"processing": {"spreadsheets": {"purpose_cache": str(tmp_path / "cache")}}})
    path = tmp_path / "warrant.xlsx"
    make_xlsx(path, {"Warrant": FORM})
    monkeypatch.setattr(
        "csr_lab.llm.mock_provider.MockProvider.generate",
        lambda self, request: __import__("csr_lab.llm.interface", fromlist=["GenerationResponse"]).GenerationResponse(
            text=json.dumps({"purpose": "Supplier declares a part ready for production approval.", "form_name": "PPAP Submission Warrant"})
        ),
    )
    [doc], _ = load_inputs([path], config)
    assert (doc.title, doc.title_source) == ("PPAP Submission Warrant", "form")
    assert list((tmp_path / "cache").iterdir())
    monkeypatch.setattr("csr_lab.llm.mock_provider.MockProvider.generate", lambda self, request: pytest.fail("not cached"))
    [again], _ = load_inputs([path], config)
    assert again.form_purpose == "Supplier declares a part ready for production approval."

    off = load_config(overrides={"processing": {"spreadsheets": {"form_purpose": False}}})
    [plain], _ = load_inputs([path], off)
    assert plain.form_purpose is None


def test_images_go_with_their_row_and_logos_on_every_sheet_are_left_out(tmp_path):
    pytest.importorskip("PIL")
    path = tmp_path / "pictures.xlsx"
    logo, figure = png(200, "blue"), png(300)
    make_xlsx(
        path,
        {"Matrix": MATRIX, "Other": {"rows": {1: [HANDBOOK], 2: [HANDBOOK], 3: [HANDBOOK]}}},
        images={"Matrix": [(1, logo), (7, figure), (8, png(20))], "Other": [(1, logo)]},
    )
    config = load_config(overrides={"processing": {"images": {"chapter_figures": True}}})
    doc = load_document(path, **processing_load_options(config.processing))
    assert "No.: 4.2 | Requirement: Parts shall be tested according to HVG-TM-320 at 85 °C. | Supplier response: 25% | [image]" in doc.text
    [fig] = doc.images  # the logo repeats on both sheets; the 20 px icon is too small
    assert doc.text[fig.offset : fig.offset + 7] == "[image]"
    assert any("repeated on many sheets" in w for w in doc.warnings) and any("smaller than" in w for w in doc.warnings)

    one = tmp_path / "one.xlsx"
    make_xlsx(one, {"Matrix": MATRIX}, images={"Matrix": [(7, figure), (9, png(250, "green"))]})
    doc = load_document(one, **processing_load_options(config.processing))
    units = [s for s in split_chapters(doc, ChunkingSettings())[0] if s.is_candidate]
    assert units[-1].chapter == "Matrix row 7" and units[-1].text.endswith("| [image]\n[image]")  # an image-only row joins the row above
    assert all(any(u.start_offset <= f.offset <= u.end_offset for u in units[-1:]) for f in doc.images)


def test_rows_without_the_key_column_continue_the_record_above(tmp_path):
    """A handbook kept in a sheet: '#', section, requirement; bullet items on rows of their own, and
    numbered empty rows left over from the template."""
    path = tmp_path / "handbook.xlsx"
    rows = {
        1: ["Halvard Direct Supplier Handbook"],
        3: ["#", "Section\nreference", "Requirement", "Review done?\nY/N"],
        4: [1, "4.4", "Suppliers shall comply with HVG-QS-110 and keep the following:", "Y"],
        5: ["", "", "i. records of every inspection performed on incoming material for ten years"],
        6: ["", "", "ii. records of every calibration of the gauges used in production for ten years"],
        7: [2, "8.2.3", "Parts shall be tested according to HVG-TM-320.", "N"],
        **{r: [r - 5] for r in range(8, 20)},
    }
    make_xlsx(path, {"Handbook": {"rows": rows}})
    doc = load_document(path)
    assert (doc.sheets[0].layout, doc.sheets[0].header_row) == ("table", 3)
    assert "# | Section\nreference | Requirement | Review done?\nY/N" in doc.text
    assert "#: 1 | Section reference: 4.4 | Requirement: Suppliers shall" in doc.text  # names on one line
    segments, notes = split_chapters(doc, ChunkingSettings())
    units = [s for s in segments if s.is_candidate]
    assert [s.chapter for s in units] == ["Handbook row 4", "Handbook row 7"]  # numbered empty rows are no units
    assert "ii. records of every calibration" in units[0].text
    assert "rows continue the row above" in notes[-1]


def test_hidden_rows_and_bad_files(tmp_path):
    path = tmp_path / "hidden.xlsx"
    spec = {"rows": {**MATRIX["rows"], 6: ["4.1b", "Secret row text."]}, "hidden_rows": [6]}
    make_xlsx(path, {"Matrix": spec})
    assert "Secret" not in load_document(path).text
    bad = tmp_path / "old.xlsx"
    bad.write_bytes(b"\xd0\xcf\x11\xe0 an old binary .xls renamed")
    doc = load_document(bad)
    assert doc.parse_status == "failed" and "not .xls" in doc.warnings[0]


def test_documents_yaml_can_set_the_layout(tmp_path, config):
    folder = tmp_path / "lib"
    folder.mkdir()
    make_xlsx(folder / "matrix.xlsx", {"Matrix": MATRIX})
    (folder / "documents.yaml").write_text("documents:\n  - file: matrix.xlsx\n    sheet_layout: {'*': form}\n", encoding="utf-8")
    [doc], _ = load_inputs([folder], config)
    assert [s.layout for s in doc.sheets] == ["form"] and doc.form_purpose


def test_cell_formats():
    assert [format_kind(c) for c in ("General", "0.00%", "dd/mm/yyyy", "h:mm", "yyyy-mm-dd hh:mm", '"Day" 0')] == [
        "number", "percent", "date", "time", "datetime", "number",
    ]
    assert format_number("3.2999999999999998") == "3.3" and format_number("12.0") == "12"
    assert format_number("45519.5", "datetime") == "2024-08-15 12:00" and format_number("0.07", "percent") == "7%"
    assert header_footer_lines('&L&"Arial,Bold"QF-12 Rev B&C&12Confidential&RPage &P') == ["QF-12 Rev B", "Confidential", "Page"]
