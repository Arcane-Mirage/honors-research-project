"""src/csr_lab/ingestion/clauses.py

Cut chapters into their clauses (``chunking.clause_split``).

Chapters come from the table of contents (``ingestion/chapters.py``), which often lists only the
upper levels: CVS10's contents stop at '4.4.1', so '4.4.1.1 0km complaints' ... '4.4.1.5 Exemption
from requirement' all stay inside chapter 4.4.1. Numbered lines cannot be trusted on their own
(a list item '1. Customer Requirements XS-10', a wrapped '10 years after ...'), so the model decides
which lines are clause headings::

    chapter text  ->  model: ["4.4.1.1 0km complaints", "4.4.1.1.1 Further details ...", ...]
                  ->  each heading line is found in the chapter text and the chapter is cut there

The model returns only the heading lines, never the text, so its answer is a few tokens per clause;
the cutting is done here and every unit stays an exact slice of the source. A heading line is found
by its words (spacing ignored), else by its number alone (noted); a heading that is not found is not
cut at (noted). A failed call keeps the chapter whole.

Each clause becomes its own unit (and requirement): ``chapter`` is its number ('4.4.1.4'), ``title``
its heading words, ``section_path`` its parent chapters and clauses ('4 ...', '4.4 ...', '4.4.1 ...').
The chapter keeps the text before its first clause; without any, it becomes a ``heading`` segment.

Only chapters with a line that starts with a clause number ('4.1', 'A.2') are sent
(``clause_split_numbered_only``). Excel workbooks are not cut (their rows are already units).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from csr_lab.config import ChunkingSettings
from csr_lab.ingestion.segmentation import MODAL_RE, Segment, line_spans, page_range
from csr_lab.llm.interface import StructuredLLM
from csr_lab.prompts import clauses as clause_prompt
from csr_lab.schemas import InputDocument

# A line that starts with a clause number: '4.4.1.4 ...', 'HVG 2.1 ...', 'A.1 ...' (not '1. ...').
_CLAUSE_NUMBER_LINE_RE = re.compile(r"^[ \t]*(?:[A-Z]{2,6}[ \t])?(?:\d{1,3}|[A-Z])(?:\.\d{1,3})+\.?[ \t]+\S")
# A heading line: its number (if any) and the words after it.
_HEADING_RE = re.compile(
    r"^(?P<label>(?:[A-Z]{2,6}[ \t])?\d{1,3}(?:\.\d{1,3})*|[A-Z](?:\.\d{1,3})+)\.?(?:[ \t]+(?P<rest>\S.*?))?[ \t]*$"
)
_MAX_TITLE_WORDS = 14
_MIN_JOINED_LINE_CHARS = 8  # a heading the model joined from two lines matches its first line only if this long


def worth_asking(seg: Segment, settings: ChunkingSettings) -> bool:
    """Whether a chapter is sent to the model at all."""
    if not seg.is_candidate or seg.kind == "passage" or not seg.text_is_source_slice:
        return False
    return not settings.clause_split_numbered_only or any(_CLAUSE_NUMBER_LINE_RE.match(line) for line in seg.text.split("\n"))


def _squash(text: str) -> str:
    return " ".join(text.split())


def _label_depth(label: str) -> int:
    return label.split()[-1].count(".") + 1


def _entry_depth(entry: str, fallback: int) -> int:
    """Depth of a section-path entry '4.4.1 Title' (its number), or ``fallback`` when it has none."""
    m = _HEADING_RE.match(entry.strip()) or re.match(r"^(?P<label>\S+)", entry)
    label = m["label"] if m else ""
    return _label_depth(label) if re.search(r"\d", label) else fallback


def find_cuts(text: str, headings: list[str]) -> tuple[list[tuple[int, int]], list[str]]:
    """Where the named headings are in ``text``, in text order: (index of the heading's first line,
    number of lines it takes: 2 for a heading wrapped onto the next line), and notes on headings
    matched by number only or not found."""
    lines = [_squash(c) for _, _, c in line_spans(text)]
    cuts: dict[int, int] = {}
    notes: list[str] = []
    pos = 0

    def wrapped(k: int, want: str) -> int:
        """Lines the heading takes: its first line, plus whole lines that continue it ('... self-' / 'audit)')."""
        n, rest = 1, want[len(lines[k]) :].strip()
        while rest and k + n < len(lines) and n < 3 and lines[k + n] and rest.startswith(lines[k + n]):
            rest = rest[len(lines[k + n]) :].strip()
            n += 1
        return n

    def by_words(want: str, lo: int) -> int | None:
        for k in range(lo, len(lines)):
            line = lines[k]
            if k in cuts or not line:
                continue
            if line.startswith(want) or (len(line) >= _MIN_JOINED_LINE_CHARS and want.startswith(line)):
                return k
        return None

    def by_number(label: str, lo: int) -> int | None:
        rx = re.compile(rf"^{re.escape(label)}\.?(?:\s|$)")
        return next((k for k in range(lo, len(lines)) if k not in cuts and rx.match(lines[k])), None)

    for heading in headings:
        want = _squash(heading)
        if not want:
            continue
        k = by_words(want, pos)
        if k is None:
            k = by_words(want, 0)  # named out of order
        span = wrapped(k, want) if k is not None else 1
        if k is None and (m := _HEADING_RE.match(want)):
            k = by_number(m["label"], pos)
            if k is None:
                k = by_number(m["label"], 0)
            if k is not None:
                notes.append(f"clause heading '{want}' matched by its number only (line: '{lines[k]}')")
        if k is None:
            notes.append(f"clause heading '{want}' named by the model is not in the chapter; not cut there")
            continue
        cuts[k] = span
        pos = k + span
    out = sorted(cuts.items())
    # A wrapped heading's second line is never also a cut of its own.
    ends = [k for k, _ in out[1:]] + [len(lines)]
    return [(k, min(n, nxt - k)) for (k, n), nxt in zip(out, ends[: len(out)], strict=True)], notes


def _is_title(rest: str) -> bool:
    """The words after a number are a heading ('0km complaints'), not a numbered paragraph."""
    return len(rest.split()) <= _MAX_TITLE_WORDS and not MODAL_RE.search(rest) and not rest.endswith((".", ";", ","))


def _segment(doc: InputDocument, kind: str, start: int, end: int, line_start: int, chapter: str | None, title: str | None, path: list[str], notes: list[str]) -> Segment:
    """A unit over ``text[start:end]`` with surrounding whitespace trimmed (as ``chapters.split_chapters``)."""
    text = doc.text or ""
    body = text[start:end]
    end = start + len(body.rstrip())
    lead = len(body) - len(body.lstrip())
    if start + lead < end:
        start += lead
    body = text[start:end] if end > start else ""
    if not body.strip():
        kind = "heading"
    has_modal = bool(MODAL_RE.search(body))
    notes = [n for n in notes if not n.startswith("no modal verb")]
    if kind in ("numbered_paragraph", "paragraph") and not has_modal:
        notes.append("no modal verb (shall/must/required); may be informational")
    heading = kind == "heading"
    p_start, p_end = page_range(line_start if heading else start, max(start, end, line_start), doc.pages)
    return Segment(
        segment_id="",  # numbered by split_clauses
        document_id=doc.document_id,
        kind=kind,  # type: ignore[arg-type]
        chapter=chapter,
        label=chapter,
        title=title,
        section_path=path,
        text=(title or chapter or "") if heading else body,
        start_offset=line_start if heading else start,
        end_offset=max(line_start, end) if heading else end,
        line_start_offset=line_start,
        page_start=p_start,
        page_end=p_end,
        has_modal=has_modal,
        confidence="high" if chapter else "low",
        notes=notes,
    )


def cut_chapter(doc: InputDocument, seg: Segment, cut_lines: list[tuple[int, int]]) -> list[Segment]:
    """``seg`` (a chapter) cut at the given headings of its text ((first line, number of lines), from
    ``find_cuts``): the chapter's own text, then one unit per clause."""
    lines = line_spans(seg.text)
    base = seg.start_offset
    starts = [base + lines[j][0] for j, _n in cut_lines]
    name = seg.chapter or seg.title or ""
    own = f"{seg.chapter} {seg.title}" if seg.chapter and seg.title and seg.title != seg.chapter else name
    parent_depth = _entry_depth(own, len(seg.section_path) + 1)
    stack: list[tuple[int, str]] = [(_entry_depth(e, i + 1), e) for i, e in enumerate(seg.section_path)]
    if own:
        stack.append((parent_depth, own))

    out = [
        _segment(
            doc, seg.kind, seg.start_offset, starts[0], seg.line_start_offset, seg.chapter, seg.title, list(seg.section_path),
            [*seg.notes, f"cut into its {len(cut_lines)} clauses at the headings the model named"],
        )
    ]
    for i, (j, n_lines) in enumerate(cut_lines):
        line_off, _line_end, content = lines[j]
        line_start = base + line_off
        end = starts[i + 1] if i + 1 < len(starts) else seg.end_offset
        m = _HEADING_RE.match(content.strip())
        label, rest = (m["label"], m["rest"] or "") if m else (None, content.strip())
        if label and rest and not _is_title(rest):  # '4.2.1 The supplier shall ...': the text starts on the heading line
            title, body_start = None, line_start + content.index(rest)
        else:
            for _o, _e, more in lines[j + 1 : j + n_lines]:  # a wrapped heading: '... (D/TLD self-' / 'audit)'
                more = more.strip()
                rest = f"{rest}{more}" if rest.endswith("-") else f"{rest} {more}".strip()
            title, body_start = rest or None, min(base + lines[j + n_lines - 1][1] + 1, seg.end_offset)
        depth = _label_depth(label) if label else parent_depth + 1
        while stack and stack[-1][0] >= depth:
            stack.pop()
        path = [e for _, e in stack]
        chapter = label or title
        out.append(
            _segment(
                doc, "numbered_paragraph" if label else "paragraph", body_start, max(body_start, end), line_start, chapter, title, path,
                [f"clause of chapter {name}, cut at the heading the model named"],
            )
        )
        stack.append((depth, f"{label} {title}" if label and title else (chapter or "")))
    return out


def _parts(text: str, max_chars: int) -> list[str]:
    """``text`` in pieces of at most ``max_chars`` characters, cut at line ends."""
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text) and (nl := text.rfind("\n", start, end)) > start:
            end = nl + 1
        out.append(text[start:end])
        start = end
    return out or [text]


@dataclass
class ClauseSplit:
    segments: list[Segment]
    notes: list[str] = field(default_factory=list)
    failed: list[tuple[str, str, str]] = field(default_factory=list)  # (document_id, chapter, error)
    chapters_sent: int = 0
    chapters_cut: int = 0
    clauses: int = 0


def split_clauses(llm: StructuredLLM, documents: list[InputDocument], segments: list[Segment], settings: ChunkingSettings) -> ClauseSplit:
    """``segments`` with every chapter that has clauses cut into them (one model call per chapter)."""
    docs = {d.document_id: d for d in documents}
    jobs: list[tuple[int, Segment, str]] = []
    for i, seg in enumerate(segments):
        doc = docs.get(seg.document_id)
        if doc is None or doc.sheets or not worth_asking(seg, settings):
            continue
        if (doc.text or "")[seg.start_offset : seg.end_offset] != seg.text:
            continue  # offsets are not real: the cut could not be placed
        jobs += [(i, seg, part) for part in _parts(seg.text, settings.clause_split_max_chars)]

    def run(job: tuple[int, Segment, str]):
        _i, seg, part = job
        payload = {"document_id": seg.document_id, "chapter": seg.chapter, "title": seg.title, "text": part}
        system, user = clause_prompt.SPEC.render(payload)
        return job, llm.call(
            task="clause_splitting",
            stage="split_clauses",
            system=system,
            user=user,
            response_model=clause_prompt.ClauseHeadingsResponse,
            prompt_version=clause_prompt.SPEC.fingerprint,
        )

    out = ClauseSplit(segments=[], chapters_sent=len({i for i, _, _ in jobs}))
    headings: dict[int, list[str]] = {}
    failed: set[int] = set()
    for (i, seg, _part), result in llm.map(run, jobs):
        if not result.ok or result.value is None:
            if i not in failed:
                out.failed.append((seg.document_id, seg.chapter or seg.title or "?", "; ".join(result.errors)[:200]))
            failed.add(i)
            continue
        headings.setdefault(i, []).extend(result.value.headings)

    cut: list[Segment] = []
    changed: set[str] = set()
    for i, seg in enumerate(segments):
        if i in failed or not headings.get(i):
            cut.append(seg)  # a chapter with a failed part is kept whole
            continue
        lines, notes = find_cuts(seg.text, headings[i])
        out.notes += [f"{seg.document_id} {seg.chapter or seg.title}: {n}" for n in notes]
        if not lines:
            cut.append(seg)
            continue
        parts = cut_chapter(docs[seg.document_id], seg, lines)
        out.chapters_cut += 1
        out.clauses += len(parts) - 1
        changed.add(seg.document_id)
        cut += parts
    out.segments = _renumber(cut, changed)
    return out


def _renumber(segments: list[Segment], documents: set[str]) -> list[Segment]:
    """Segment IDs of ``documents`` in order ('SEG-CVS10-REV-2024-08-0001', ...); others are kept."""
    seen: dict[str, int] = {}
    out = []
    for s in segments:
        if s.document_id not in documents:
            out.append(s)
            continue
        seen[s.document_id] = seen.get(s.document_id, 0) + 1
        out.append(s.model_copy(update={"segment_id": f"SEG-{s.document_id[4:]}-{seen[s.document_id]:04d}"}))
    return out
