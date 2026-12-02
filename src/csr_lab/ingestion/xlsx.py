"""src/csr_lab/ingestion/xlsx.py

Text of Excel workbooks (.xlsx, .xlsm), read straight from the file's XML (no extra dependency),
and the units they are cut into.

**Rendering.** Every visible worksheet with content becomes a block of lines, in workbook order,
headed 'Sheet: <name>' and separated by a blank line. One line per row; cells are separated by
' | ', and a cell with line breaks keeps them. What a cell shows is what Excel displays for it,
roughly: the cached result of a formula, dates as ISO dates (2024-08-15), percentages as '7%',
numbers without float noise. Hidden sheets, rows and columns are left out.

**Layout of a sheet** (``SheetSpan.layout``), decided from its cells:

* ``table``: a header row (two or more short text cells near the top) with records below it
  (at least two rows with two or more cells under the header's columns). Every record row is
  written with its column names, 'No.: 4.1 | Requirement: The supplier shall ... | Response: Yes',
  so a row read on its own still says what each value is. A value merged down over several
  rows is repeated in each of them.
* ``text``: prose without a header, such as a handbook kept in a workbook (most of its text is
  in cells of eight words or more).
* ``form``: labels and empty fields: no table and little prose.

``documents.yaml`` can set the layout when the guess is wrong (``sheet_layout``: per sheet name,
or ``'*'`` for every sheet).

**Images** anchored on a sheet (drawings) become the text '[image]' at the end of the row they are
anchored to (a line of their own when that row is empty), so with
``processing.images.chapter_figures`` they are shown to the model with the unit containing that
row (``images.py``). An image repeated on many sheets (a logo) is left out. Charts are not shown.

**Units** (``split_sheets``; ``chapters.split_chapters`` calls it):

* a workbook of **blank forms only** is one unit, analysed for references and conflicts (a
  passage, not a requirement: forms rarely state requirements); ``ingestion/forms.py`` asks the
  model once what the form is for (``InputDocument.form_purpose``);
* **table sheets** (in any workbook): one unit per record row; the rows above the records (title,
  header row) are front matter. A row holding only an image, or without a value in the table's
  key column (the leftmost column filled in nearly every record, such as '#': a bullet list kept
  one item per row), or with one short value (the number of an empty template row) goes with the
  row above it, unless a cell of it brings a new clause number of two levels or more ('4.4 Source
  Inspection', '1.5.9. ELECTRICAL ...'). A clause heading further inside a cell ('3.3.1 Design
  Record ...' after the text of clause 3.2) starts a unit of its own. A heading row ('Section: 1.4
  Special Processes', 'Nr.: P5: Supplier Management') goes with the row after it. A unit is named
  after its clause number when that number is unique in the workbook ('4.3'; else 'Sheet 4.3',
  else 'Matrix row 12'). A **data table** (fewer than 30% of its rows hold a value of eight words
  or more: code lists, auditor lists) is cut into runs of whole rows up to
  ``chunking.sheet_max_chars`` instead ('Codes rows 2-180');
* **text sheets** in a workbook of several sheets: cut at the clause headings inside their cells
  ('4.4 Source Inspection and Surveillance'), pieces longer than ``sheet_max_chars`` into runs of
  lines; one text sheet alone is cut into chapters like any other text (``chapters.py``);
* **form sheets** among other sheets are passages.

Requirement text is verbatim relative to this rendering, not to the workbook's layout. Old binary
.xls and .xlsb files are not read (save them as .xlsx).
"""

from __future__ import annotations

import datetime as dt
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from csr_lab.ingestion.docx import IMAGE_MARK, DocxFigure, _relationships
from csr_lab.schemas import SheetRow, SheetSpan

if TYPE_CHECKING:
    from csr_lab.config import ChunkingSettings
    from csr_lab.ingestion.segmentation import Segment
    from csr_lab.schemas import InputDocument

LAYOUTS = ("table", "text", "form")
_HEADER_SCAN_ROWS = 15
_HEADER_MAX_CHARS = 80
_LONG_CELL_WORDS = 8
_TEXT_MIN_LONG_CELLS = 3
_TEXT_MIN_LONG_SHARE = 0.5  # share of a sheet's characters in long cells
_HEADER_TEXT_ROWS = 12  # rows read for 'Document No.: ...' header fields


# ---------------------------------------------------------------------------
# XML helpers (namespaces are dropped: transitional and strict files read alike)
# ---------------------------------------------------------------------------


def _parse(zf: zipfile.ZipFile, member: str) -> ET.Element | None:
    if member not in zf.namelist():
        return None
    root = ET.fromstring(zf.read(member))
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.rsplit("}", 1)[1]
        if any("}" in k for k in el.attrib):
            el.attrib = {k.rsplit("}", 1)[-1]: v for k, v in el.attrib.items()}
    return root


def _rich_text(el: ET.Element) -> str:
    """Text of a shared string or inline string: its runs, without phonetic guides."""
    parts: list[str] = []
    for child in el:
        if child.tag == "t":
            parts.append(child.text or "")
        elif child.tag == "r":
            parts += [t.text or "" for t in child.iter("t")]
    return "".join(parts)


_ESCAPE_RE = re.compile(r"_x([0-9A-Fa-f]{4})_")


def _clean(value: str) -> str:
    value = _ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in value.split("\n")).strip()


_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")


def _col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def col_letter(n: int) -> str:
    out = ""
    while n:
        n, rest = divmod(n - 1, 26)
        out = chr(65 + rest) + out
    return out


def _ref(ref: str) -> tuple[int, int] | None:
    """'C12' -> (row 12, column 3)."""
    m = _REF_RE.match(ref.replace("$", "").upper())
    return (int(m.group(2)), _col_index(m.group(1))) if m else None


# ---------------------------------------------------------------------------
# Number formats
# ---------------------------------------------------------------------------

_BUILTIN_FORMATS = {
    **{i: "date" for i in (14, 15, 16, 17, *range(27, 37), *range(50, 59))},
    **{i: "time" for i in (18, 19, 20, 21, 45, 46, 47)},
    22: "datetime",
    9: "percent",
    10: "percent",
}


def format_kind(code: str) -> str:
    """'date', 'time', 'datetime', 'percent' or 'number' for a number format code."""
    bare = re.sub(r'"[^"]*"|\\.|\[[^\]]*\]', "", code.split(";")[0]).lower()
    if "%" in bare:
        return "percent"
    has_date = "d" in bare or "y" in bare
    has_time = "h" in bare or "s" in bare
    if has_date:
        return "datetime" if has_time else "date"
    return "time" if has_time else "number"


def format_number(raw: str, kind: str = "number", date1904: bool = False) -> str:
    """A stored cell number as Excel would roughly display it."""
    try:
        x = float(raw)
    except ValueError:
        return raw
    if kind in ("date", "time", "datetime"):
        base = dt.datetime(1904, 1, 1) if date1904 else dt.datetime(1899, 12, 30)
        try:
            moment = base + dt.timedelta(seconds=round(x * 86400))
        except OverflowError:
            return _plain(x)
        clock = moment.strftime("%H:%M:%S" if moment.second else "%H:%M")
        if kind == "date" or (kind == "datetime" and clock == "00:00"):
            return moment.date().isoformat()
        return clock if kind == "time" else f"{moment.date().isoformat()} {clock}"
    if kind == "percent":
        return f"{_plain(x * 100)}%"
    return _plain(x)


def _plain(x: float) -> str:
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return format(x, ".15g")


# ---------------------------------------------------------------------------
# Reading a workbook
# ---------------------------------------------------------------------------


@dataclass
class _Cell:
    text: str
    numeric: bool = False


@dataclass
class _Sheet:
    name: str
    cells: dict[int, dict[int, _Cell]] = field(default_factory=dict)  # row -> column -> cell
    merges: list[tuple[int, int, int, int]] = field(default_factory=list)  # first row, first col, last row, last col
    images: dict[int, list[str]] = field(default_factory=dict)  # row -> zip members of the images anchored there
    charts: int = 0

    def text_cells(self) -> list[str]:
        return [c.text for row in self.cells.values() for c in row.values()]


_HF_SECTION_RE = re.compile(r"&[LCR]")
_HF_CODE_RE = re.compile(r'&"[^"]*"|&K[0-9A-Fa-f]{6}|&K\d{2}[+-]\d{3}|&\d+|&[PNDTZFABIUESXYGOH]')


def header_footer_lines(text: str) -> list[str]:
    """Printed text of an Excel page header/footer ('&LQF-12 Rev B&RPage &P' -> ['QF-12 Rev B', 'Page'])."""
    text = text.replace("&&", "\x00")
    out = []
    for part in _HF_SECTION_RE.split(text):
        part = " ".join(_HF_CODE_RE.sub(" ", part).replace("\x00", "&").split())
        if part:
            out.append(part)
    return out


class _Workbook:
    def __init__(self, zf: zipfile.ZipFile):
        self.zf = zf
        office = next((m for t, m, ext in _relationships(zf, "").values() if t == "officeDocument" and not ext), "xl/workbook.xml")
        self.part = office
        self.root = _parse(zf, office)
        if self.root is None:
            raise ValueError("not an Excel workbook (no xl/workbook.xml); old .xls files are not supported, save them as .xlsx")
        self.rels = _relationships(zf, office)
        pr = self.root.find("workbookPr")
        self.date1904 = pr is not None and pr.get("date1904") in ("1", "true")
        self.strings = self._shared_strings()
        self.formats = self._formats()
        self.hidden_sheets = 0
        self.chart_sheets = 0
        self.running: list[str] = []
        self.external_images = 0

    def _member(self, kind: str) -> str | None:
        return next((m for t, m, ext in self.rels.values() if t == kind and not ext), None)

    def _shared_strings(self) -> list[str]:
        member = self._member("sharedStrings")
        root = _parse(self.zf, member) if member else None
        return [_rich_text(si) for si in root.findall("si")] if root is not None else []

    def _formats(self) -> list[str]:
        """Number format kind per cell style index."""
        member = self._member("styles")
        root = _parse(self.zf, member) if member else None
        if root is None:
            return []
        custom = {int(f.get("numFmtId", "0")): format_kind(f.get("formatCode", "")) for f in root.iter("numFmt")}
        xfs = root.find("cellXfs")
        kinds = []
        for xf in xfs.findall("xf") if xfs is not None else []:
            fid = int(xf.get("numFmtId", "0"))
            kinds.append(custom.get(fid) or _BUILTIN_FORMATS.get(fid, "number"))
        return kinds

    def sheets(self) -> list[_Sheet]:
        out = []
        sheets = self.root.find("sheets")
        for el in sheets.findall("sheet") if sheets is not None else []:
            name = el.get("name") or "Sheet"
            kind, member, external = self.rels.get(el.get("id") or "", ("", "", True))
            if external:
                continue
            if el.get("state") in ("hidden", "veryHidden"):
                self.hidden_sheets += 1
                continue
            if kind != "worksheet":
                self.chart_sheets += kind == "chartsheet"
                continue
            root = _parse(self.zf, member)
            if root is not None:
                out.append(self._sheet(name, member, root))
        return out

    def _value(self, c: ET.Element) -> _Cell | None:
        t = c.get("t", "n")
        if t == "inlineStr":
            el = c.find("is")
            return _Cell(_clean(_rich_text(el))) if el is not None else None
        v = c.find("v")
        if v is None or v.text is None:
            return None
        raw = v.text
        if t == "s":
            idx = int(raw)
            return _Cell(_clean(self.strings[idx])) if 0 <= idx < len(self.strings) else None
        if t == "b":
            return _Cell("TRUE" if raw.strip() == "1" else "FALSE")
        if t in ("str", "e"):
            return _Cell(_clean(raw))
        style = int(c.get("s", "0"))
        kind = self.formats[style] if 0 <= style < len(self.formats) else "number"
        return _Cell(format_number(raw, kind, self.date1904), numeric=True)

    def _sheet(self, name: str, member: str, root: ET.Element) -> _Sheet:
        sheet = _Sheet(name)
        hidden_cols: set[int] = set()
        for col in root.iter("col"):
            if col.get("hidden") in ("1", "true"):
                hidden_cols |= set(range(int(col.get("min", "1")), int(col.get("max", "1")) + 1))
        data = root.find("sheetData")
        row_no = 0
        for row in data.findall("row") if data is not None else []:
            row_no = int(row.get("r") or row_no + 1)
            if row.get("hidden") in ("1", "true"):
                continue
            col_no = 0
            for c in row.findall("c"):
                pos = _ref(c.get("r") or "")
                col_no = pos[1] if pos else col_no + 1
                if col_no in hidden_cols:
                    continue
                cell = self._value(c)
                if cell is not None and cell.text:
                    sheet.cells.setdefault(row_no, {})[col_no] = cell
        for m in root.iter("mergeCell"):
            first, _, last = (m.get("ref") or "").partition(":")
            a, b = _ref(first), _ref(last or first)
            if a and b:
                sheet.merges.append((a[0], a[1], b[0], b[1]))
        for hf in root.iter("headerFooter"):
            for part in hf:
                self.running += [line for line in header_footer_lines(part.text or "") if line not in self.running]
        rels = _relationships(self.zf, member)
        for d in root.iter("drawing"):
            kind, drawing, external = rels.get(d.get("id") or "", ("", "", True))
            if kind == "drawing" and not external:
                self._drawing(sheet, drawing)
        return sheet

    def _drawing(self, sheet: _Sheet, member: str) -> None:
        root = _parse(self.zf, member)
        if root is None:
            return
        rels = _relationships(self.zf, member)
        for anchor in root:
            if anchor.tag not in ("twoCellAnchor", "oneCellAnchor", "absoluteAnchor"):
                continue
            row_el = anchor.find("from/row")
            row = int(row_el.text or "0") + 1 if row_el is not None else 1
            sheet.charts += sum(1 for _ in anchor.iter("chart"))
            for blip in anchor.iter("blip"):
                kind, target, external = rels.get(blip.get("embed") or "", ("", "", True))
                if external or kind != "image":
                    self.external_images += external
                    continue
                sheet.images.setdefault(row, []).append(target)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _labels(sheet: _Sheet, r: int) -> bool:
    """Two or more different short text cells: what a header row looks like."""
    cells = sheet.cells.get(r, {}).values()
    if len(cells) < 2 or len({c.text for c in cells}) < 2:
        return False
    return not any(
        c.numeric or len(c.text) > _HEADER_MAX_CHARS or len(c.text.split()) >= _LONG_CELL_WORDS or c.text.endswith(":")
        for c in cells
    )


def _records(sheet: _Sheet, header: int) -> list[int]:
    """Rows below the header with two or more cells under its columns."""
    columns = _header_columns(sheet, header)
    return [b for b in sheet.cells if b > header and sum(1 for col in sheet.cells[b] if col in columns) >= 2]


def _has_records(sheet: _Sheet, rows: list[int], i: int) -> bool:
    """At least two records below row ``rows[i]``, and with the rows of prose that continue them
    (one long cell: a bullet list kept one item per row) at least half of the rows below. Rows with
    one short value (the numbers of empty template rows) are not counted."""
    single = {b: next(iter(sheet.cells[b].values())) for b in rows[i + 1 :] if len(sheet.cells[b]) == 1}
    below = [b for b in rows[i + 1 :] if b not in single or not (single[b].numeric or len(single[b].text.split()) <= 2)]
    records = _records(sheet, rows[i])
    prose = [b for b in below if b in single and len(single[b].text.split()) >= _LONG_CELL_WORDS]
    labels_only = all(c.text.endswith(":") for b in records for c in sheet.cells[b].values())
    return len(records) >= 2 and len(records) + len(prose) >= 0.5 * len(below) and not labels_only


def _key_column(sheet: _Sheet, header: int) -> int | None:
    """The leftmost column filled in (nearly) every record: a row without it continues the record above."""
    records = _records(sheet, header)
    for col in sorted(_header_columns(sheet, header)):
        if records and sum(1 for r in records if col in sheet.cells[r]) >= 0.8 * len(records):
            return col
    return None


def _header_row(sheet: _Sheet) -> int | None:
    """The row with the column names of a table, or None. Of consecutive label rows ('Document No. |
    HVG-MX-7' above 'No. | Requirement | Response') the last one is the header."""
    rows = sorted(sheet.cells)
    for i, r in enumerate(rows[:_HEADER_SCAN_ROWS]):
        if not _labels(sheet, r) or not _has_records(sheet, rows, i):
            continue
        while i + 1 < len(rows) and _labels(sheet, rows[i + 1]) and _has_records(sheet, rows, i + 1):
            i += 1
        return rows[i]
    return None


def _header_columns(sheet: _Sheet, header: int) -> dict[int, str]:
    """Column -> column name (on one line); a name merged across several columns names each of them."""
    names = {col: " ".join(c.text.split()) for col, c in sheet.cells.get(header, {}).items()}
    for r1, c1, r2, c2 in sheet.merges:
        if r1 <= header <= r2 and (name := sheet.cells.get(r1, {}).get(c1)):
            for col in range(c1, c2 + 1):
                names.setdefault(col, " ".join(name.text.split()))
    return names


def sheet_layout(sheet: _Sheet) -> tuple[str, int | None]:
    header = _header_row(sheet)
    if header is not None:
        return "table", header
    texts = sheet.text_cells()
    long = [t for t in texts if len(t.split()) >= _LONG_CELL_WORDS]
    total = sum(len(t) for t in texts)
    if len(long) >= _TEXT_MIN_LONG_CELLS and sum(len(t) for t in long) >= _TEXT_MIN_LONG_SHARE * total:
        return "text", None
    return "form", None


# A clause number at the start of a line in a cell: '4.3 Software Development ...', 'SECTION 4.0 Supplier
# ...', 'Sub Section 2.1 ...', '1.5.9. ELECTRICAL COMPONENTS ...'. What follows starts with a capital
# ('10 years after' is not a clause), and must read as a heading or open a cell (``cell_chapters``).
_CHAPTER_RE = re.compile(
    r"^(?:(?:SECTION|Section|Sub[- ]?[Ss]ection|CHAPTER|Chapter|Clause|§)[ \t]*)?"
    r"(?P<label>\d{1,3}(?:\.\d{1,3}){0,5})\.?[ \t]+(?P<rest>[A-Z(\"'“„][^\n]*)$"
)
_MODAL_RE = re.compile(r"\b(shall|must|is required to|are required to|is required|are required)\b", re.IGNORECASE)
_SMALL_WORDS = {"and", "of", "for", "the", "to", "in", "on", "a", "an", "or", "with", "pg"}


def chapter_depth(label: str) -> int:
    """Levels of a clause number; a trailing '.0' adds none ('SECTION 4.0' is section 4)."""
    return label.removesuffix(".0").count(".") + 1


def is_parent(a: str, b: str) -> bool:
    """Clause ``a`` contains clause ``b`` ('4.0' and '4' contain '4.3')."""
    return b.startswith(a.removesuffix(".0") + ".")


def _heading_like(rest: str) -> bool:
    """A heading: up to twelve words (a final '.' only up to six), mostly capitalised, without 'shall'."""
    words = rest.split()
    if len(words) == 1:  # '3.10 Records', '6.3.2 Warranty'; not '1.5 h'
        return words[0].isalpha() and len(words[0]) >= 4 and words[0][0].isupper()
    if not 2 <= len(words) <= 12 or rest.rstrip().endswith((";", ",")) or _MODAL_RE.search(rest):
        return False
    if rest.rstrip().endswith(".") and len(words) > 6:
        return False
    caps = sum(1 for w in words if w[:1].isupper() or w[:1].isdigit() or w.lower() in _SMALL_WORDS)
    return caps / len(words) >= 0.6


def heading_title(rest: str) -> str:
    """'Source Inspection and Surveillance:: pg 04' -> 'Source Inspection and Surveillance'."""
    rest = re.sub(r"\s*\bpg\.?\s*\d[\d\s/-]*$", "", rest.strip(), flags=re.IGNORECASE)
    return rest.rstrip(" :").strip()


def cell_chapters(text: str, headings_only: bool = False) -> list[tuple[int, str, str | None]]:
    """(position in ``text``, clause number, heading title or None) of each line of a cell that
    starts with a clause number. A cell's first line counts whatever follows the number ('1.3. All
    parts shall ...': a clause of a requirements table); a later line only when it reads as a
    heading (a numbered list inside a requirement is not a chapter). ``headings_only``: every line
    must read as a heading (prose)."""
    out: list[tuple[int, str, str | None]] = []
    pos = 0
    for i, line in enumerate(text.split("\n")):
        m = _CHAPTER_RE.match(line.strip())
        if m:
            heading = _heading_like(heading_title(m["rest"]))
            if heading or (i == 0 and not headings_only and len(m["rest"].split()) >= 2):
                out.append((pos + len(line) - len(line.lstrip()), m["label"], heading_title(m["rest"]) if heading else None))
        pos += len(line) + 1
    return out


def row_clauses(
    found: list[tuple[int, str, str | None]], text: str = "", base: int = 0
) -> tuple[str | None, str | None, list[tuple[int, str, str | None]]]:
    """The clause of a row and the clauses that start later in it, from the clause numbers in its
    cells in reading order (positions are offsets of ``text``, which starts at ``base``). The row's
    clause is the first one that is not the section of the next ('SECTION 4.0 ...' then '4.3
    Software ...' -> 4.3). A later heading starts a clause of its own when it is not a section of
    the clause before it and that clause has text of its own ('3.2. PPAP submission content shall
    ...' then '3.3.1 Design Record ...'); headings listed together ('10.1 ...' then '10.2 ...' in
    the section column, one requirement next to them) do not. Returns (clause, title, [(position,
    clause, title) of the later clauses])."""
    if not found:
        return None, None, []
    i = next((k for k in range(len(found) - 1) if not is_parent(found[k][1], found[k + 1][1])), len(found) - 1)
    start, current, current_title = found[i]
    later = []
    for pos, label, title in found[i + 1 :]:
        between = text[start - base : pos - base].split("\n")
        has_body = current_title is None or any(line.strip() for line in between[1:])
        if title is not None and label != current and not is_parent(label, current) and has_body:
            later.append((pos, label, title))
            start, current, current_title = pos, label, title
    return found[i][1], found[i][2], later


def _fill_merged_down(sheet: _Sheet, below: int) -> None:
    """Table records: a value merged down over several rows is repeated in each of them."""
    for r1, c1, r2, _c2 in sheet.merges:
        cell = sheet.cells.get(r1, {}).get(c1)
        if cell is None or r1 <= below or r2 <= r1:
            continue
        for r in range(r1 + 1, r2 + 1):
            if r in sheet.cells:
                sheet.cells[r].setdefault(c1, cell)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass
class XlsxContent:
    text: str
    sheets: list[SheetSpan] = field(default_factory=list)
    running_lines: list[str] = field(default_factory=list)
    header_text: str = ""  # field lines for the document header ('Document No.: QF-12')
    title: str | None = None  # the workbook's title property
    figures: list[DocxFigure] = field(default_factory=list)
    figure_sheets: list[str] = field(default_factory=list)  # the sheet of each figure (logos repeat across sheets)
    warnings: list[str] = field(default_factory=list)


def _header_lines(sheet: _Sheet, header: int | None) -> list[str]:
    """'Document No.: QF-12' from the top rows: each cell, and each label cell with the value after it
    (a value has a digit or is at most three characters: 'Revision | Date' are two labels of a form)."""
    out: list[str] = []
    for r in sorted(sheet.cells)[:_HEADER_TEXT_ROWS]:
        if header is not None and r >= header:
            break
        values = [c.text.replace("\n", " ") for _, c in sorted(sheet.cells[r].items())]
        out += values
        out += [f"{a.rstrip(': ')}: {b}" for a, b in zip(values, values[1:], strict=False) if any(ch.isdigit() for ch in b) or len(b) <= 3]
    return out


def read_xlsx(path, layouts: dict[str, str] | None = None) -> XlsxContent:
    """The rendered text of a workbook (see the module docstring). ``layouts``: layout per sheet name
    (``'*'``: every sheet), from ``documents.yaml``; other sheets are classified from their cells."""
    layouts = layouts or {}
    with zipfile.ZipFile(path) as zf:
        book = _Workbook(zf)
        sheets = book.sheets()
        core = _parse(zf, "docProps/core.xml")
        title_el = core.find("title") if core is not None else None
        title = (title_el.text or "").strip() or None if title_el is not None else None

    lines: list[str] = []
    offset = 0
    spans: list[SheetSpan] = []
    figures: list[DocxFigure] = []
    figure_sheets: list[str] = []
    header_lines: list[str] = []
    charts = 0

    def add(line: str) -> tuple[int, int]:
        nonlocal offset
        start = offset
        lines.append(line)
        offset += len(line) + 1
        return start, start + len(line)

    for sheet in sheets:
        charts += sheet.charts
        if not sheet.cells and not sheet.images:
            continue
        layout, header = sheet_layout(sheet)
        forced = layouts.get(sheet.name) or layouts.get("*")
        if forced and forced != layout:
            layout = forced
            header = (_header_row(sheet) or min(sheet.cells, default=None)) if layout == "table" else None
        if not spans:  # the first sheet is the cover
            header_lines = _header_lines(sheet, header)
        if header is not None:
            _fill_merged_down(sheet, header)
        names = _header_columns(sheet, header) if header is not None else {}
        key = _key_column(sheet, header) if header is not None else None
        if lines:
            add("")
        start, _ = add(f"Sheet: {sheet.name}")
        rows: list[SheetRow] = []
        for r in sorted(set(sheet.cells) | set(sheet.images)):
            cells = sorted(sheet.cells.get(r, {}).items())
            if header is not None and r > header:
                parts = [f"{names.get(col) or col_letter(col)}: {c.text}" for col, c in cells]
            else:
                parts = [c.text for _, c in cells]
            parts += [IMAGE_MARK] * len(sheet.images.get(r, []))
            line = " | ".join(parts)
            # A cell line that happens to start like a sheet heading must not read as one.
            escaped = re.sub(r"(?m)^Sheet: ", " Sheet: ", line)
            row_start, row_end = add(escaped)
            # Clause numbers in the cells, with their place in the text (each cell's text ends its part).
            found: list[tuple[int, str, str | None]] = []
            at = 0
            for (_, c), part in zip(cells, parts, strict=False):
                if not c.numeric and escaped == line:
                    base = row_start + at + len(part) - len(c.text)
                    found += [(base + p, label, title) for p, label, title in cell_chapters(c.text)]
                at += len(part) + 3
            chapter, chapter_title, later = row_clauses(found, escaped, row_start)
            line = escaped
            # An image-only row, a table row without a value in the key column, or a row with one
            # short value (the number of an empty template row) continues the row above.
            stub = len(cells) == 1 and (cells[0][1].numeric or len(cells[0][1].text.split()) <= 2)
            continues = not cells or stub or (key is not None and header is not None and r > header and key not in sheet.cells.get(r, {}))
            rows.append(SheetRow(row=r, start_offset=row_start, end_offset=row_end, continues=continues,
                                 chapter=chapter, title=chapter_title, clauses=later))
            mark = row_end
            for member in reversed(sheet.images.get(r, [])):
                mark = line.rfind(IMAGE_MARK, 0, mark - row_start) + row_start
                figures.append(DocxFigure(offset=mark, part=member))
                figure_sheets.append(sheet.name)
        spans.append(SheetSpan(name=sheet.name, layout=layout, header_row=header, start_offset=start, end_offset=offset - 1, rows=rows))  # type: ignore[arg-type]

    warnings = []
    if book.hidden_sheets:
        warnings.append(f"{book.hidden_sheets} hidden sheets were left out")
    if charts or book.chart_sheets:
        warnings.append(f"{charts + book.chart_sheets} charts are not shown to the model")
    if book.external_images:
        warnings.append(f"{book.external_images} linked (not embedded) images were left out")
    order = sorted(range(len(figures)), key=lambda i: figures[i].offset)
    return XlsxContent(
        text="\n".join(lines),
        sheets=spans,
        running_lines=book.running,
        header_text="\n".join(header_lines),
        title=title,
        figures=[figures[i] for i in order],
        figure_sheets=[figure_sheets[i] for i in order],
        warnings=warnings,
    )


def is_form_workbook(doc: InputDocument) -> bool:
    return bool(doc.sheets) and all(s.layout == "form" for s in doc.sheets)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def split_sheets(doc: InputDocument, settings: ChunkingSettings) -> tuple[list[Segment], list[str]] | None:
    """Units of a workbook (see the module docstring); None: cut it like any other text (one text
    sheet, or a document read back without row positions)."""
    from csr_lab.ingestion.segmentation import MODAL_RE, Segment

    sheets = doc.sheets
    text = doc.text or ""
    if not sheets or not all(s.rows for s in sheets):
        return None
    segments: list[Segment] = []

    def add(kind: str, start: int, end: int, chapter: str | None, title: str | None, note: str) -> None:
        body = text[start:end]
        start += len(body) - len(body.lstrip())
        end = start + len(text[start:end].rstrip())
        body = text[start:end]
        if not body:
            return
        passage = kind == "passage"
        segments.append(
            Segment(
                segment_id=f"SEG-{doc.document_id[4:]}-{len(segments) + 1:04d}",
                document_id=doc.document_id,
                kind=kind,  # type: ignore[arg-type]
                chapter=chapter,
                label=f"P{sum(s.kind == 'passage' for s in segments) + 1:03d}" if passage else chapter,
                title=title,
                text=body,
                start_offset=start,
                end_offset=end,
                line_start_offset=start,
                has_modal=bool(MODAL_RE.search(body)),
                confidence="low" if passage else "high",
                notes=[note],
            )
        )

    if is_form_workbook(doc):
        add("passage", 0, len(text), None, "Blank form", "blank form: the whole workbook is one passage (references and conflicts only, no requirements)")
        return segments, [f"workbook of blank forms ({len(sheets)} sheets): analysed as one passage"]

    if len(sheets) == 1 and sheets[0].layout == "text":
        return None

    limit = settings.sheet_max_chars
    plans: list[_Plan] = []
    notes: list[str] = []

    def runs(start: int, end: int) -> list[tuple[int, int]]:
        """Whole lines, at most ``sheet_max_chars`` each (a longer line stays whole)."""
        if end - start <= limit:
            return [(start, end)]
        out, s, pos = [], start, start
        for line in text[start:end].split("\n"):
            if pos + len(line) - s > limit and pos > s:
                out.append((s, pos - 1))
                s = pos
            pos += len(line) + 1
        out.append((s, end))
        return out

    for sheet in sheets:
        if sheet.layout == "form":
            plans.append(_Plan("passage", sheet.start_offset, sheet.end_offset, None, sheet.name, sheet.name, sheet.name,
                               f"form sheet '{sheet.name}': a passage (references and conflicts only)"))
            continue
        if sheet.layout == "table":
            records = [r for r in sheet.rows if r.row > (sheet.header_row or 0)]
            first = records[0].start_offset if records else sheet.end_offset
            plans.append(_Plan("front_matter", sheet.start_offset, first, None, None, None, sheet.name, "sheet name, title rows and header row"))
            units: list[list[SheetRow]] = []
            current: str | None = None  # the clause the unit being built ends in
            by_clause = 0
            for r in records:
                # A row without its key value still starts a requirement of its own when a cell
                # brings a new clause number ('4.4 Source Inspection ...', '1.5.9. ELECTRICAL ...').
                new_clause = bool(r.chapter and chapter_depth(r.chapter) >= 2 and r.chapter != current)
                if r.continues and units and not new_clause:
                    units[-1].append(r)  # a bullet list kept one item per row, or an image illustrating the row above
                else:
                    by_clause += bool(r.continues and units)
                    units.append([r])
                    current = r.chapter
                if r.clauses:
                    current = r.clauses[-1][1]
            # A heading row ('Section: 1.4 Special Processes', 'Nr.: P5: Supplier Management') goes
            # with the row after it: it names that requirement and states none of its own.
            headed: list[list[SheetRow]] = []
            carry: list[SheetRow] = []
            for unit in units:
                unit = carry + unit
                carry = unit if _heading_only(text, unit) else []
                if not carry:
                    headed.append(unit)
            if carry:
                headed.append(carry)
            moved = len(units) - len(headed)
            joined = len(records) - len(units)
            units = headed
            if units and _prose_share(text, units) < _PROSE_ROW_SHARE:
                # A data table (codes, names, part numbers): runs of whole rows, as many as fit.
                parts = runs(units[0][0].start_offset, units[-1][-1].end_offset)
                for k, (s, e) in enumerate(parts):
                    a = next(r.row for r in records if r.end_offset >= s)
                    b = max(r.row for r in records if r.start_offset <= e)
                    plans.append(_Plan("numbered_paragraph", s, e, None, f"{sheet.name} rows {a}-{b}", sheet.name, sheet.name,
                                       f"data table '{sheet.name}': rows {a}-{b} (part {k + 1} of {len(parts)})"))
                notes.append(f"table sheet '{sheet.name}': a data table (few rows hold sentences), cut into {len(parts)} runs of rows "
                             f"(sheet_max_chars={limit})")
                continue
            inner = 0
            for unit in units:
                # A clause heading inside a cell ('3.3.1 Design Record ...' in the cell of clause 3.2)
                # starts a unit of its own, up to the next one or the end of the row(s).
                cuts = [c for r in unit for c in r.clauses]
                inner += len(cuts)
                bounds = [(unit[0].start_offset, *_unit_clause(unit)), *cuts]
                for k, (start, label, title) in enumerate(bounds):
                    end = bounds[k + 1][0] - 1 if k + 1 < len(bounds) else unit[-1].end_offset
                    if k == 0:
                        note = "one table row; each value is written with its column name"
                        note += f"; clause {label} found in its cells" if label else ""
                        note += f"; rows {unit[1].row}-{unit[-1].row} continue it" if len(unit) > 1 else ""
                        note += f"; clause {bounds[1][1]} inside it is a unit of its own" if len(bounds) > 1 else ""
                        fallback = f"{sheet.name} row {unit[0].row}"
                    else:
                        note = f"clause {label}, a heading inside a cell of {sheet.name} row {unit[0].row}"
                        fallback = f"{sheet.name} row {unit[0].row} {label}"
                    plans.append(_Plan("numbered_paragraph", start, end, label, fallback, title, sheet.name, note))
            notes.append(f"table sheet '{sheet.name}': {len(units)} rows, one unit each (header row {sheet.header_row})"
                         + (f"; {joined} rows continue the row above" if joined else "")
                         + (f"; {by_clause} rows without a key value start a new clause" if by_clause else "")
                         + (f"; {inner} clause headings inside cells start units of their own" if inner else "")
                         + (f"; {moved} heading rows go with the row after them" if moved else ""))
            continue
        # Prose: cut at the clause headings inside its cells ('4.4 Source Inspection and Surveillance').
        starts: list[tuple[int, str, str | None]] = []
        pos = sheet.start_offset
        for line in text[sheet.start_offset : sheet.end_offset].split("\n"):
            if pos > sheet.start_offset:  # not the 'Sheet:' line
                for part in line.split(" | "):
                    if found := cell_chapters(part, headings_only=True):
                        starts.append((pos, found[0][1], found[0][2]))
                        break
            pos += len(line) + 1
        bounds = [(sheet.start_offset, None, None), *starts]
        for k, (start, label, title) in enumerate(bounds):
            end = bounds[k + 1][0] - 1 if k + 1 < len(bounds) else sheet.end_offset
            if k == 0 and starts and "\n" not in text[start:end].strip():  # only the 'Sheet:' line before the first clause
                plans.append(_Plan("front_matter", start, end, None, None, None, sheet.name, "sheet name"))
                continue
            pieces = runs(start, end)
            for j, (s, e) in enumerate(pieces):
                name = label if k else None
                fallback = f"{sheet.name} {label}" if k else sheet.name
                if len(pieces) > 1:
                    name = f"{name} part {j + 1}" if name else None
                    fallback += f" part {j + 1}"
                note = f"text sheet '{sheet.name}'" + (f": clause {label}" if k else "") + (f", part {j + 1} of {len(pieces)} (longer than sheet_max_chars={limit})" if len(pieces) > 1 else "")
                plans.append(_Plan("numbered_paragraph", s, e, name, fallback, title if k else sheet.name, sheet.name, note))
        notes.append(f"text sheet '{sheet.name}': {len(starts)} clause headings found in its cells" if starts
                     else f"text sheet '{sheet.name}': no clause headings in its cells; cut by size (sheet_max_chars={limit})")

    # A clause number names its unit when no other unit of the workbook has it; else the sheet name
    # is put in front, else the row.
    plain = Counter(p.label for p in plans if p.label)
    qualified = Counter(f"{p.sheet} {p.label}" for p in plans if p.label)
    for p in plans:
        if p.kind in ("front_matter", "passage"):
            chapter = None
        elif p.label and plain[p.label] == 1:
            chapter = p.label
        elif p.label and qualified[f"{p.sheet} {p.label}"] == 1:
            chapter = f"{p.sheet} {p.label}"
        else:
            chapter = p.fallback
        add(p.kind, p.start, p.end, chapter, p.title, p.note)
    layouts = ", ".join(f"{s.name}: {s.layout}" for s in sheets)
    return segments, [f"{len(sheets)} sheets ({layouts}): table rows and text clauses are units, form sheets passages", *notes]


_PROSE_ROW_SHARE = 0.3  # share of a table's rows with a sentence for one unit per row


def _values(text: str, unit: list[SheetRow]) -> list[str]:
    """The cell values of a unit's rows ('Section: 1.4 Special Processes' -> '1.4 Special Processes')."""
    body = text[unit[0].start_offset : unit[-1].end_offset]
    return [v.split(": ", 1)[-1].strip() for v in re.split(r" \| |\n", body) if v.strip()]


def _heading_only(text: str, unit: list[SheetRow]) -> bool:
    """A row that only heads the rows after it: no value of eight words or more and no clause
    inside it, and either a clause heading ('1.4 Special Processes', next to a 'Compliance: 100%')
    or a single short value that is not a question ('P5: Supplier Management')."""
    if len(unit) > 1 or unit[0].clauses:
        return False
    values = _values(text, unit)
    if not values or any(len(v.split()) >= _LONG_CELL_WORDS for v in values):
        return False
    if unit[0].title is not None:
        return True
    return len(values) == 1 and len(values[0].split()) >= 2 and not values[0].endswith("?") and values[0] != IMAGE_MARK


def _unit_clause(unit: list[SheetRow]) -> tuple[str | None, str | None]:
    """The clause of a unit: of its rows' clauses, the first that is not the section of the next
    (a heading row '1.4 Special Processes' before '1.4.1 AIAG Special Processes' -> 1.4.1)."""
    found = [(r.chapter, r.title) for r in unit if r.chapter]
    if not found:
        return None, None
    i = next((k for k in range(len(found) - 1) if not is_parent(found[k][0], found[k + 1][0])), len(found) - 1)
    return found[i]


def _prose_share(text: str, units: list[list[SheetRow]]) -> float:
    """Share of a table's units with a value of eight words or more (a written requirement)."""
    def prose(unit: list[SheetRow]) -> bool:
        body = text[unit[0].start_offset : unit[-1].end_offset]
        return any(len(v.split(": ", 1)[-1].split()) >= _LONG_CELL_WORDS for v in re.split(r" \| |\n", body))
    return sum(map(prose, units)) / len(units)


@dataclass
class _Plan:
    kind: str
    start: int
    end: int
    label: str | None  # clause number found in the cells
    fallback: str | None  # name when the clause number is missing or not unique
    title: str | None
    sheet: str
    note: str
