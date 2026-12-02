"""src/csr_lab/ingestion/docx.py

Text of Word documents (.docx), read straight from the file's XML (no extra dependency).

A .docx is a zip of XML parts. The text is rendered so that the rest of the pipeline (header
detection, chapter splitting, grounding) treats it like a PDF's text:

* **One line per paragraph**, in body order. Line breaks inside a paragraph become new lines.
* **Automatic numbering is written out.** Word stores heading and list numbers ('4.2', 'a)')
  as list definitions, not as text, so ``Numbering`` counts them the way Word does
  (``numbering.xml``: levels, start values, restarts, numbering linked from paragraph styles)
  and puts the number before the paragraph: '4.2 Delivery'. Without this no chapter would be
  found. Bullets become '•'.
* **Contents entries** (paragraph styles 'toc 1' ... 'toc 9') are written with a dot leader
  before the page number, as a PDF prints them ('1.1 Scope ........ 4'), so the chapter list
  is taken from the table of contents as for PDFs (``chapters.py``).
* **Tables**: one line per row, cells separated by ' | '.
* **Footnotes and endnotes**: the reference becomes '[n]' and the note's text follows the
  paragraph as a line '[n] ...', so a document a footnote cites stays in its chapter.
* **Images** in the body become the text '[image]' where they stand; with
  ``processing.images.chapter_figures`` they are shown to the model with the chapter that
  contains that text (``images.py``). Word files have no pages, so position decides, not page.
* Left out: deleted text (tracked changes; inserted text is kept), hidden text, field codes
  (the field's displayed result is kept), and the duplicate fallback copy of text boxes.
* **Headers and footers** become ``InputDocument.running_lines`` (as for PDFs): a 'Document
  Number: ...' printed there identifies the document.
* **Page furniture in the body** (with ``processing.pdf_strip_repeated_lines``): a document with
  page or section breaks (a scan converted to Word has one section per page) is cut into pages
  at them, and lines repeated at the top or bottom of most pages ('Page 3/15', a 'Copy' stamp, a
  title printed on every page) are removed, as for PDFs, and kept as running lines.

Requirement text is therefore verbatim relative to this rendering, not to the Word layout. Old
binary .doc files are not supported (save them as .docx).
"""

from __future__ import annotations

import bisect
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
V = "urn:schemas-microsoft-com:vml"
IMAGE_MARK = "[image]"
_TOC_STYLE_RE = re.compile(r"^toc\s*\d", re.IGNORECASE)
_TOC_PAGE_RE = re.compile(r"[\t ]*\t[\t ]*(\S+)\s*$")


def _w(tag: str) -> str:
    return f"{{{W}}}{tag}"


def _val(el: ET.Element | None, attr: str = "val") -> str | None:
    return None if el is None else el.get(_w(attr))


# ---------------------------------------------------------------------------
# Automatic numbering
# ---------------------------------------------------------------------------


def _roman(n: int) -> str:
    out = ""
    for value, letters in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + letters, n - value
    return out


def _letters(n: int) -> str:
    """1 -> a, 26 -> z, 27 -> aa (Word repeats the letter)."""
    return chr(ord("a") + (n - 1) % 26) * ((n - 1) // 26 + 1) if n > 0 else ""


def format_number(n: int, fmt: str) -> str:
    if fmt in ("none", ""):
        return ""
    if fmt == "bullet":
        return "•"
    if fmt == "decimalZero":
        return f"{n:02d}"
    if fmt == "upperRoman":
        return _roman(n).upper()
    if fmt == "lowerRoman":
        return _roman(n)
    if fmt == "upperLetter":
        return _letters(n).upper()
    if fmt == "lowerLetter":
        return _letters(n)
    return str(n)  # decimal and every format not listed (ordinal, cardinalText, ...)


@dataclass
class _Level:
    start: int = 1
    fmt: str = "decimal"
    text: str = ""
    suffix: str = "tab"
    legal: bool = False  # isLgl: every level written as a decimal number
    style: str | None = None  # paragraph style linked to this level


class Numbering:
    """Counts automatic numbers in document order (``label``)."""

    def __init__(self, numbering: ET.Element | None, styles: Styles):
        self.levels: dict[str, dict[int, _Level]] = {}  # abstractNumId -> level -> definition
        self.nums: dict[str, tuple[str, dict[int, int]]] = {}  # numId -> (abstractNumId, start overrides)
        self.counters: dict[str, list[int | None]] = {}
        self.started: set[str] = set()
        links: dict[str, str] = {}  # abstractNumId -> numbering style it takes its levels from
        if numbering is None:
            return
        for absn in numbering.findall(_w("abstractNum")):
            aid = _val(absn, "abstractNumId") or ""
            if (link := _val(absn.find(_w("numStyleLink")))) is not None:
                links[aid] = link
            levels = {}
            for lvl in absn.findall(_w("lvl")):
                levels[int(_val(lvl, "ilvl") or 0)] = _Level(
                    start=int(_val(lvl.find(_w("start"))) or 1),
                    fmt=_val(lvl.find(_w("numFmt"))) or "decimal",
                    text=_val(lvl.find(_w("lvlText"))) or "",
                    suffix=_val(lvl.find(_w("suff"))) or "tab",
                    legal=lvl.find(_w("isLgl")) is not None and _val(lvl.find(_w("isLgl"))) not in ("0", "false"),
                    style=_val(lvl.find(_w("pStyle"))),
                )
            self.levels[aid] = levels
        for num in numbering.findall(_w("num")):
            overrides = {
                int(_val(o, "ilvl") or 0): int(_val(o.find(_w("startOverride"))))  # type: ignore[arg-type]
                for o in num.findall(_w("lvlOverride"))
                if o.find(_w("startOverride")) is not None
            }
            self.nums[_val(num, "numId") or ""] = (_val(num.find(_w("abstractNumId"))) or "", overrides)
        for aid, style in links.items():  # a list that takes its levels from a numbering style
            num_id = styles.num_pr(style)[0]
            if num_id in self.nums and self.nums[num_id][0] in self.levels:
                self.levels[aid] = self.levels[self.nums[num_id][0]]

    def level_for_style(self, num_id: str, style: str | None) -> int:
        aid = self.nums.get(num_id, ("", {}))[0]
        return next((i for i, lvl in self.levels.get(aid, {}).items() if style and lvl.style == style), 0)

    def label(self, num_id: str | None, ilvl: int) -> tuple[str, str]:
        """(number text, suffix: tab | space | nothing) of the next paragraph in list ``num_id``."""
        if not num_id or num_id == "0" or num_id not in self.nums:
            return "", "nothing"
        aid, overrides = self.nums[num_id]
        levels = self.levels.get(aid, {})
        if ilvl not in levels:
            return "", "nothing"
        counts = self.counters.setdefault(aid, [None] * 10)
        if num_id not in self.started:
            self.started.add(num_id)
            for lvl, start in overrides.items():  # a restarted list
                counts[lvl] = start - 1
                for deeper in range(lvl + 1, len(counts)):
                    counts[deeper] = None
        current = counts[ilvl]
        counts[ilvl] = (current if current is not None else levels[ilvl].start - 1) + 1
        for deeper in range(ilvl + 1, len(counts)):
            counts[deeper] = None
        level = levels[ilvl]

        def number(match: re.Match) -> str:
            k = int(match.group(1)) - 1
            lvl = levels.get(k, _Level())
            n = counts[k] if counts[k] is not None else lvl.start
            return format_number(n, "decimal" if level.legal and lvl.fmt != "bullet" else lvl.fmt)  # type: ignore[arg-type]

        text = "•" if level.fmt == "bullet" else re.sub(r"%([1-9])", number, level.text)
        return text.strip(), level.suffix


@dataclass
class _Style:
    name: str = ""
    based_on: str | None = None
    num_id: str | None = None
    ilvl: int | None = None


class Styles:
    def __init__(self, styles: ET.Element | None):
        self.styles: dict[str, _Style] = {}
        if styles is None:
            return
        for st in styles.findall(_w("style")):
            num = st.find(f"{_w('pPr')}/{_w('numPr')}")
            ilvl = _val(num.find(_w("ilvl"))) if num is not None else None
            self.styles[st.get(_w("styleId")) or ""] = _Style(
                name=_val(st.find(_w("name"))) or "",
                based_on=_val(st.find(_w("basedOn"))),
                num_id=_val(num.find(_w("numId"))) if num is not None else None,
                ilvl=int(ilvl) if ilvl is not None else None,
            )

    def name(self, style_id: str | None) -> str:
        return self.styles[style_id].name if style_id in self.styles else (style_id or "")

    def num_pr(self, style_id: str | None) -> tuple[str | None, int | None]:
        """(numId, ilvl) of a paragraph style, following ``basedOn``."""
        seen: set[str] = set()
        while style_id and style_id in self.styles and style_id not in seen:
            seen.add(style_id)
            st = self.styles[style_id]
            if st.num_id is not None:
                return st.num_id, st.ilvl
            style_id = st.based_on
        return None, None


# ---------------------------------------------------------------------------
# Reading the document
# ---------------------------------------------------------------------------


@dataclass
class DocxFigure:
    offset: int  # where its IMAGE_MARK is in the text
    part: str  # zip member, e.g. 'word/media/image3.png'


@dataclass
class DocxContent:
    text: str
    running_lines: list[str] = field(default_factory=list)
    figures: list[DocxFigure] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _relationships(zf: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str, bool]]:
    """rId -> (type, zip member, external) for a part such as 'word/document.xml'."""
    folder, name = posixpath.split(part)
    rels = posixpath.join(folder, "_rels", f"{name}.rels")
    if rels not in zf.namelist():
        return {}
    out = {}
    for rel in ET.fromstring(zf.read(rels)).findall(f"{{{PR}}}Relationship"):
        target = rel.get("Target") or ""
        external = rel.get("TargetMode") == "External"
        member = target if external else posixpath.normpath(posixpath.join(folder, target)).lstrip("/")
        out[rel.get("Id") or ""] = ((rel.get("Type") or "").rsplit("/", 1)[-1], member, external)
    return out


def _xml(zf: zipfile.ZipFile, member: str) -> ET.Element | None:
    return ET.fromstring(zf.read(member)) if member in zf.namelist() else None


class _Reader:
    def __init__(self, zf: zipfile.ZipFile):
        self.zf = zf
        self.rels = _relationships(zf, "word/document.xml")
        self.styles = Styles(_xml(zf, "word/styles.xml"))
        self.numbering = Numbering(_xml(zf, "word/numbering.xml"), self.styles)
        self.notes = {kind: self._notes(f"word/{kind}s.xml", kind) for kind in ("footnote", "endnote")}
        self.lines: list[str] = []
        self.length = 0  # characters so far, including line breaks
        self.figures: list[DocxFigure] = []
        self.note_count = 0
        self.external_images = 0
        self.page_starts: list[int] = [0]  # index of the first line of each page (section or page break)

    def _notes(self, member: str, kind: str) -> dict[str, str]:
        root = _xml(self.zf, member)
        if root is None:
            return {}
        out = {}
        for note in root.findall(_w(kind)):
            text = " ".join(" ".join(self._runs(p, figures=False).split()) for p in note.iter(_w("p")))
            out[_val(note, "id") or ""] = text.strip()
        return out

    def _emit(self, line: str) -> int:
        """Add a line; returns its start offset."""
        start = self.length
        self.lines.append(line)
        self.length += len(line) + 1
        return start

    # -- runs ---------------------------------------------------------------

    def _runs(self, el: ET.Element, *, figures: bool = True, out: list | None = None, pending: list | None = None) -> str:
        """The text of a paragraph (or note). Figures found are put in ``out`` as (position in
        the returned text, zip member); footnote texts in ``pending``."""
        parts: list[str] = []

        def walk(node: ET.Element) -> None:
            tag = node.tag
            if tag in (f"{{{MC}}}Fallback", _w("del"), _w("instrText"), _w("delText"), _w("pPr"), _w("rPr"), _w("moveFrom")):
                return
            if tag == _w("r"):
                rpr = node.find(_w("rPr"))
                if rpr is not None and rpr.find(_w("vanish")) is not None and _val(rpr.find(_w("vanish"))) not in ("0", "false"):
                    return  # hidden text
            if tag == _w("t"):
                parts.append(node.text or "")
            elif tag == _w("tab"):
                parts.append("\t")
            elif tag in (_w("br"), _w("cr")):
                parts.append("\n")
            elif tag == _w("noBreakHyphen"):
                parts.append("-")
            elif tag in (_w("footnoteReference"), _w("endnoteReference")) and pending is not None:
                kind = "footnote" if tag == _w("footnoteReference") else "endnote"
                self.note_count += 1
                parts.append(f"[{self.note_count}]")
                if text := self.notes[kind].get(_val(node, "id") or ""):
                    pending.append(f"[{self.note_count}] {text}")
            elif figures and tag in (f"{{{A}}}blip", f"{{{V}}}imagedata"):
                rid = node.get(f"{{{R}}}embed") or node.get(f"{{{R}}}id") or node.get(f"{{{R}}}link")
                kind, member, external = self.rels.get(rid or "", ("", "", True))
                if external or kind != "image":
                    self.external_images += 1
                    return
                if out is not None:
                    out.append((len("".join(parts)), member))
                parts.append(IMAGE_MARK)
            for child in node:
                walk(child)

        walk(el)
        return "".join(parts)

    # -- paragraphs and tables ------------------------------------------------

    def _number(self, p: ET.Element, style: str | None) -> str:
        num = p.find(f"{_w('pPr')}/{_w('numPr')}")
        num_id = _val(num.find(_w("numId"))) if num is not None else None
        ilvl_text = _val(num.find(_w("ilvl"))) if num is not None else None
        style_num, style_ilvl = self.styles.num_pr(style)
        if num_id is None:
            num_id = style_num
        if num_id is None:
            return ""
        ilvl = int(ilvl_text) if ilvl_text is not None else (style_ilvl if style_ilvl is not None else self.numbering.level_for_style(num_id, style))
        label, suffix = self.numbering.label(num_id, ilvl)
        return f"{label}{'' if suffix == 'nothing' else ' '}" if label else ""

    def paragraph(self, p: ET.Element) -> tuple[str, list, list[str]]:
        """(line, figures as (position in the line, member), footnote lines)."""
        style = _val(p.find(f"{_w('pPr')}/{_w('pStyle')}"))
        figures: list = []
        pending: list[str] = []
        text = self._runs(p, out=figures, pending=pending)
        prefix = self._number(p, style)
        if _TOC_STYLE_RE.match(self.styles.name(style)):
            text = _TOC_PAGE_RE.sub(r" ........ \1", text.rstrip())  # a contents entry, as a PDF prints it
        text = text.replace("\t", " ")
        return prefix + text, [(pos + len(prefix), m) for pos, m in figures], pending

    def _add_paragraph(self, p: ET.Element) -> None:
        line, figures, pending = self.paragraph(p)
        pieces = line.split("\n")
        start = self.length
        for piece in pieces:
            self._emit(piece)
        for pos, member in figures:  # a position in 'line' is the same in the joined pieces
            self.figures.append(DocxFigure(offset=start + pos, part=member))
        for note in pending:
            self._emit(note)

    def _cell_text(self, tc: ET.Element, figures: list[str]) -> str:
        texts: list[str] = []
        for child in self._blocks(tc):
            if child.tag == _w("p"):
                line, figs, pending = self.paragraph(child)
                figures += [m for _pos, m in figs]
                texts.append(" ".join([line.replace("\n", " "), *pending]).strip())
            else:  # a nested table
                texts += [self._row_text(row, figures) for row in child.findall(_w("tr"))]
        return " ".join(t for t in texts if t)

    def _row_text(self, tr: ET.Element, figures: list[str]) -> str:
        cells: list[str] = []
        for tc in tr.findall(_w("tc")):
            merge = tc.find(f"{_w('tcPr')}/{_w('vMerge')}")
            if merge is not None and _val(merge) != "restart":
                cells.append("")  # a merged cell continued from the row above
                continue
            cells.append(self._cell_text(tc, figures))
        return " | ".join(cells)

    def _add_table(self, tbl: ET.Element) -> None:
        """One line per row; a figure in a row is placed at the row's start (the row is in one chapter)."""
        for tr in tbl.findall(_w("tr")):
            figures: list[str] = []
            line = self._row_text(tr, figures)
            if not line.strip(" |"):
                continue
            start = self._emit(line)
            self.figures += [DocxFigure(offset=start, part=m) for m in figures]

    def _blocks(self, container: ET.Element):
        """Paragraphs and tables of a body or cell, also inside content controls."""
        for child in container:
            if child.tag in (_w("p"), _w("tbl")):
                yield child
            elif child.tag in (_w("sdt"), _w("customXml"), _w("ins")):
                content = child.find(_w("sdtContent")) if child.tag == _w("sdt") else child
                if content is not None:
                    yield from self._blocks(content)

    def body(self) -> None:
        root = _xml(self.zf, "word/document.xml")
        body = root.find(_w("body")) if root is not None else None
        if body is None:
            raise ValueError("no word/document.xml body (not a Word document?)")
        for block in self._blocks(body):
            if block.tag == _w("p"):
                ppr = block.find(_w("pPr"))
                before = (ppr is not None and ppr.find(_w("pageBreakBefore")) is not None) or block.find(f".//{_w('lastRenderedPageBreak')}") is not None
                if before:
                    self._page_break()
                self._add_paragraph(block)
                page_br = any(br.get(_w("type")) == "page" for br in block.iter(_w("br")))
                if (ppr is not None and ppr.find(_w("sectPr")) is not None) or page_br:
                    self._page_break()  # a section break (one per page in converted scans) or a page break
            else:
                self._add_table(block)

    def _page_break(self) -> None:
        if self.page_starts[-1] != len(self.lines):
            self.page_starts.append(len(self.lines))

    def running_lines(self) -> list[str]:
        lines: list[str] = []
        for kind, member, external in self.rels.values():
            if external or kind not in ("header", "footer"):
                continue
            root = _xml(self.zf, member)
            if root is None:
                continue
            for p in root.iter(_w("p")):
                text = " ".join(self._runs(p, figures=False).split())
                if text and text not in lines:
                    lines.append(text)
        return lines


def _strip_page_lines(lines: list[str], page_starts: list[int], figures: list[DocxFigure], min_share: float):
    """Lines repeated at the top or bottom of many pages (a page header, 'Page 3/15', a 'Copy' stamp
    of a converted scan) are removed, as ``loader.strip_running_lines`` does for PDFs. Returns the
    kept lines, the figures with their offsets moved, and the removed lines as first printed."""
    from csr_lab.ingestion.loader import _EDGE_LINES, _line_key

    bounds = [*page_starts, len(lines)]
    pages = [range(a, b) for a, b in zip(bounds, bounds[1:], strict=False) if b > a]
    edges = []
    for page in pages:
        filled = [i for i in page if lines[i].strip()]
        edges.append(set(filled[:_EDGE_LINES] + filled[-_EDGE_LINES:]))
    counts: dict[str, int] = {}
    for edge in edges:
        for key in {_line_key(lines[i]) for i in edge}:
            counts[key] = counts.get(key, 0) + 1
    everywhere: dict[str, int] = {}
    for line in lines:
        everywhere[_line_key(line)] = everywhere.get(_line_key(line), 0) + 1
    # Sections are not always whole pages (a converted scan can have two on a page), so half the
    # PDF share is enough, for lines that (almost) only ever stand at the top or bottom of one.
    needed = max(3, int(min_share * len(pages) / 2 + 0.999))
    repeated = {k for k, n in counts.items() if k and n >= needed and n >= 0.9 * everywhere[k]}
    drop = {i for edge in edges for i in edge if _line_key(lines[i]) in repeated and " | " not in lines[i]}
    if not drop:
        return lines, figures, []
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    new_start, kept, pos = {}, [], 0
    for i, line in enumerate(lines):
        if i in drop:
            continue
        new_start[i] = pos
        kept.append(line)
        pos += len(line) + 1
    moved = []
    for f in figures:
        i = bisect.bisect_right(starts, f.offset) - 1
        if i in new_start:
            moved.append(DocxFigure(offset=new_start[i] + f.offset - starts[i], part=f.part))
    removed: dict[str, str] = {}  # pattern -> the line as first printed ('Page 1/15' for 'page /')
    for i in sorted(drop):
        text = " ".join(lines[i].split())
        if text and not text.isdigit():
            removed.setdefault(_line_key(text), text)
    return kept, moved, list(removed.values())


def read_docx(path, strip_repeated: bool = False, repeated_min_share: float = 0.5) -> DocxContent:
    """The rendered text of a .docx (see the module docstring). ``strip_repeated``: remove lines
    repeated at the top or bottom of most pages, where the document has page or section breaks."""
    with zipfile.ZipFile(path) as zf:
        reader = _Reader(zf)
        reader.body()
        warnings = []
        if reader.external_images:
            warnings.append(f"{reader.external_images} linked (not embedded) images were left out")
        lines, figures, removed = reader.lines, reader.figures, []
        if strip_repeated and len(reader.page_starts) >= 3:
            lines, figures, removed = _strip_page_lines(lines, reader.page_starts, figures, repeated_min_share)
            if removed:
                warnings.append(f"{len(removed)} lines repeated at the top or bottom of the {len(reader.page_starts)} pages were removed as page furniture")
        text = "\n".join(lines).rstrip("\n")
        return DocxContent(
            text=text,
            running_lines=[*reader.running_lines(), *(r for r in removed if r)],
            figures=[f for f in figures if f.offset < len(text)],
            warnings=warnings,
        )


def media_bytes(path, members: list[str] | None = None) -> dict[str, bytes]:
    """Zip members (images) of a .docx or .xlsx by name; by default every file in its media folder."""
    with zipfile.ZipFile(path) as zf:
        names = members if members is not None else [n for n in zf.namelist() if n.startswith(("word/media/", "xl/media/"))]
        return {n: zf.read(n) for n in names if n in zf.namelist()}
