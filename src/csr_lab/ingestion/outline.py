"""src/csr_lab/ingestion/outline.py

Documents numbered in outline style ('I.' / 'A.' / '1.' / 'a.') instead of decimal numbers ('4.4.1').

Decimal numbering ('4', '4.4', '4.4.1') is handled by ``chapters.py`` and stays the default, and a
usable table of contents always wins. A document without one whose lines start with outline
markers is cut here instead, at every marker of a unit
level; the clause label is the path of markers, so the two '1.' clauses under 'A.' and 'B.' become
'I.A.1' and 'I.B.1' rather than colliding as '1'::

    SECTION 1-8 – CONFIDENTIALITY        -> 1-8      (title CONFIDENTIALITY)
    I. The supplier shall provide ...    -> 1-8.I    (a numbered paragraph: its text starts after 'I.')
    A. Supplier Representative:          -> 1-8.I.A  (a heading: its text starts on the next line)
    1. This person is the primary ...    -> 1-8.I.A.1
    a. Maintaining operating systems ... -> a list item inside 1-8.I.A.1 (not a unit)

**Styles** (``OUTLINE_STYLES``) are tried in order; a style fits when its first two levels each start
at least two lines. Add a style there when a new layout comes in: its levels, top first, from
``MARKERS``, and how many of them start units (deeper levels are list items inside a unit).

**No style fits**: the levels are detected. Marker kinds that start at least two lines are ranked by
where they first appear, and the list-like kinds (lowercase letters and numerals, bracketed markers)
become list items. Detection is used only when the top level is a section, Roman or capital-letter
level ('1.' then 'A.' is common in laws); otherwise the document is left to decimal numbering.

**Decimal wins** when the document has at least as many decimal labels ('4.4 Title') as lines at its
outline style's top two levels, so decimal documents are cut as before.

Ambiguous markers ('I.' is Roman one or the letter I, 'C.' Roman 100 or the letter C) take the level
where they are the next value in sequence: 'I.' after 'H.' is the letter I. A level that starts
again under the same parent (after an unnumbered heading) is a new part: 'P2-' goes before its marker
('1-1.P2-I.C'), so its labels never repeat the first run's and keep the same depth.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from csr_lab.ingestion.segmentation import MODAL_RE

_REST = r"[ \t]+(?P<rest>[A-Z0-9(\"'“„*\[].*?)[ \t]*$"  # what follows a marker: a heading or a sentence


def _roman_value(s: str) -> int | None:
    if not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", s.upper()) or not s:
        return None
    total, values = 0, {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    s = s.upper()
    for i, ch in enumerate(s):
        v = values[ch]
        total += -v if i + 1 < len(s) and values[s[i + 1]] > v else v
    return total


@dataclass(frozen=True)
class Marker:
    """One kind of outline marker: how it looks at the start of a line, and its value in sequence
    (None: not counted in sequence, e.g. 'SECTION 1-8')."""

    pattern: str  # must contain a group 'm' (the marker itself)
    value: Callable[[str], int | None]
    list_like: bool = False  # detection: a list item, not a unit, unless the style says otherwise

    def regex(self) -> re.Pattern:
        return re.compile(r"^[ \t]*" + self.pattern + _REST)


MARKERS: dict[str, Marker] = {
    # 'SECTION 1-8 – CONFIDENTIALITY'
    "section_dash": Marker(r"(?i:section)[ \t]+(?P<m>\d{1,2}[ \t]*-[ \t]*\d{1,2})[ \t]*[–—-]", lambda m: None),
    "roman": Marker(r"(?P<m>[IVXLC]{1,7})\.", _roman_value),
    "upper": Marker(r"(?P<m>[A-Z])\.", lambda m: ord(m) - 64),
    "number": Marker(r"(?P<m>\d{1,3})\.(?!\d)", int),
    "lower": Marker(r"(?P<m>[a-z])\.", lambda m: ord(m) - 96, list_like=True),
    "lower_roman": Marker(r"(?P<m>[ivxl]{1,6})\.", _roman_value, list_like=True),
    "paren_number": Marker(r"\((?P<m>\d{1,3})\)", int, list_like=True),
    "paren_lower": Marker(r"\((?P<m>[a-z])\)", lambda m: ord(m) - 96, list_like=True),
}


@dataclass(frozen=True)
class OutlineStyle:
    name: str
    levels: tuple[str, ...]  # MARKERS keys, top level first
    unit_levels: int  # the first this many levels start units; deeper ones are list items


# Tried in this order: put the more specific style first. Add new layouts here.
OUTLINE_STYLES: list[OutlineStyle] = [
    # Hino SQAM: 'SECTION 1-8 – CONFIDENTIALITY', then I. / A. / 1. ; a. are list items
    OutlineStyle("section-roman-letter-number", ("section_dash", "roman", "upper", "number", "lower"), unit_levels=4),
    # I. / A. / 1. ; a. are list items
    OutlineStyle("roman-letter-number", ("roman", "upper", "number", "lower"), unit_levels=3),
]

_DECIMAL_RE = re.compile(r"^[ \t]*\d{1,3}(?:\.\d{1,3})+\.?[ \t]+[A-Z]")
_MIN_LINES = 2
_STRUCTURAL = {"section_dash", "roman", "upper"}  # detection needs one of these to call a document outline-style
_MAX_TITLE_WORDS = 14


@dataclass
class OutlineStart:
    line_start: int
    body_start: int
    label: str
    title: str | None


@dataclass
class Outline:
    style: str  # a style name, or 'detected: roman > upper > number'
    starts: list[OutlineStart] = field(default_factory=list)

    @property
    def note(self) -> str:
        return f"outline numbering ({self.style}): {len(self.starts)} chapters and clauses from its markers"


_CONNECTOR_END_RE = re.compile(r"\b(?:and|or|the|of|to|a|an|for|with|in|on|at|by|from|as|that|which|is|are|be)$", re.IGNORECASE)


def _is_title(rest: str, next_line: str) -> bool:
    """The words after a marker are a heading ('Supplier Representative:'), not a numbered paragraph.
    A line whose sentence goes on in the next line ('... position and' / 'must be designated') is not."""
    rest = rest.strip()
    if rest.endswith(":"):
        return True
    if len(rest.split()) > _MAX_TITLE_WORDS or MODAL_RE.search(rest) or rest.endswith((".", ";", ",")):
        return False
    return not _CONNECTOR_END_RE.search(rest) and not next_line[:1].islower()


_COMPILED: dict[str, re.Pattern] = {}


def _rx(kind: str) -> re.Pattern:
    if kind not in _COMPILED:
        _COMPILED[kind] = MARKERS[kind].regex()
    return _COMPILED[kind]


def _candidates(line: str, kinds: tuple[str, ...]) -> list[tuple[int, str, str]]:
    """(level index, marker, rest) for every level whose marker the line starts with."""
    out = []
    for i, kind in enumerate(kinds):
        m = _rx(kind).match(line)
        if m and (kind != "roman" or _roman_value(m["m"])) and (kind != "lower_roman" or _roman_value(m["m"])):
            out.append((i, m["m"], m["rest"]))
    return out


def _lines_with(kind: str, lines, skip) -> list[int]:
    rx = _rx(kind)
    return [k for k, (start, _end, content) in enumerate(lines) if not skip(start) and (m := rx.match(content))
            and (kind not in ("roman", "lower_roman") or _roman_value(m["m"]))]


def choose_style(lines, skip) -> OutlineStyle | None:
    """The document's outline style, or None when it is numbered decimally (or not at all)."""
    hits = {kind: _lines_with(kind, lines, skip) for kind in MARKERS}
    decimal = sum(1 for start, _e, content in lines if not skip(start) and _DECIMAL_RE.match(content))
    for style in OUTLINE_STYLES:
        top = style.levels[:2]
        if all(len(hits[k]) >= _MIN_LINES for k in top):
            return style if sum(len(hits[k]) for k in top) > decimal else None
    present = sorted((k for k in MARKERS if len(hits[k]) >= _MIN_LINES), key=lambda k: hits[k][0])
    units = [k for k in present if not MARKERS[k].list_like]
    # Only a section, Roman or capital-letter top level: '1.' then 'A.' is too common in laws and
    # numbered paragraphs to call a document outline-numbered.
    if not units or units[0] not in _STRUCTURAL or sum(len(hits[k]) for k in units if k in _STRUCTURAL) <= decimal:
        return None
    listed = [k for k in present if MARKERS[k].list_like]
    return OutlineStyle("detected: " + " > ".join(units), tuple(units + listed), unit_levels=len(units))


def outline_starts(text: str, lines, skip_span: tuple[int, int] | None = None) -> Outline | None:
    """Chapter and clause starts of an outline-numbered document, or None for any other document.
    ``lines``: ``segmentation.line_spans(text)``; ``skip_span``: the contents pages, not searched."""
    skip = (lambda pos: skip_span[0] <= pos <= skip_span[1]) if skip_span else (lambda pos: False)
    style = choose_style(lines, skip)
    if style is None:
        return None
    state: list[tuple[str, int | None] | None] = [None] * len(style.levels)  # (marker, value) per level
    part: list[int | None] = [None] * len(style.levels)  # a level that started again under the same parent
    out = Outline(style=style.name)
    rests: list[int] = []  # where each start's words after the marker begin
    for k, (start, end, content) in enumerate(lines):
        if skip(start):
            continue
        cands = _candidates(content, style.levels)
        if not cands:
            continue

        def expected(level: int, marker: str) -> bool:
            value = MARKERS[style.levels[level]].value(marker)
            if value is None:
                return True
            last = state[level]
            return value == (last[1] + 1 if last and last[1] is not None else 1)

        # An ambiguous marker takes the level where it is next in sequence; else the shallowest.
        level, marker, rest = next((c for c in cands if expected(c[0], c[1])), cands[0])
        value = MARKERS[style.levels[level]].value(marker)
        if value == 1 and state[level] is not None and state[level][1] is not None:
            # The level starts again without a new parent (after an unnumbered heading such as
            # 'SUPPLIER REPRESENTATIVES:'): a new part, so 'I.C' of both runs stay apart ('P2-I.C'),
            # at the same depth as the first run's.
            part[level] = (part[level] or 1) + 1
        state[level] = (re.sub(r"[ \t]+", "", marker), value)
        for deeper in range(level + 1, len(state)):
            state[deeper] = None
            part[deeper] = None
        if level >= style.unit_levels:
            continue  # a list item: stays inside its unit
        label = ".".join(f"P{part[i]}-{s[0]}" if part[i] else s[0] for i, s in enumerate(state[: level + 1]) if s is not None)
        rest = rest.strip()
        rest_at = start + content.index(rest)
        next_line = next((c.strip() for _s, _e, c in lines[k + 1 :] if c.strip()), "")
        rests.append(rest_at)
        if _is_title(rest, next_line):
            out.starts.append(OutlineStart(start, min(end + 1, len(text)), label, rest.rstrip(":").strip() or None))
        else:  # a numbered paragraph: its text starts after the marker
            out.starts.append(OutlineStart(start, rest_at, label, None))
    # A 'heading' with no text and no clauses of its own is a one-line item ('5. Develop Checking
    # Fixtures (Section 2-7)' followed by '6. ...'): its words are its text.
    for i, s in enumerate(out.starts):
        nxt = out.starts[i + 1] if i + 1 < len(out.starts) else None
        if s.title is None or (nxt is not None and nxt.label.startswith(s.label + ".")):
            continue
        if not text[s.body_start : nxt.line_start if nxt else len(text)].strip():
            out.starts[i] = OutlineStart(s.line_start, rests[i], s.label, None)
    return out if len(out.starts) >= _MIN_LINES else None
