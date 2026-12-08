"""src/csr_lab/pipelines/review_output.py

Files of a review (``pipelines/review.py``): Markdown to read, JSON with everything, and the
potential conflicts as CSV. (A requirements CSV was dropped 2026-12-08: with clauses it was unreadable.)

In the Markdown, requirements are an outline, like folders (``outline``): in document order, each
parent chapter once above its clauses ('4' > '4.4' > '4.4.1' > '4.4.1.4'), as a heading when it has
no text of its own. In the JSON every requirement carries ``title`` and ``section_path`` (its parents).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from csr_lab.pipelines.review import Review, ReviewedRequirement


def _cell(value: Any) -> str:
    """A spreadsheet cell: text that starts like a formula is shown as text."""
    text = str(value)
    return f"'{text}" if text[:1] in ("=", "+", "-", "@") else text


# The number at the start of a section-path entry: '4.4.1 Complaint management' -> '4.4.1'.
# Outline labels (ingestion/outline.py): '1-8', '1-1.P2-I.A.1', 'I.B'.
_OUTLINE_PART = r"(?:P\d+-)?(?:[IVXLC]{1,7}|[A-Z]|\d{1,3})"
_ENTRY_LABEL_RE = re.compile(
    r"^(?P<label>(?:[A-Z]{2,6} )?\d{1,3}(?:\.\d{1,3})*|[A-Z](?:\.\d{1,3})+"
    rf"|(?:\d{{1,2}}-\d{{1,2}}|{_OUTLINE_PART})(?:\.{_OUTLINE_PART})*)\.?(?:\s+(?P<title>\S.*))?$"
)


@dataclass
class OutlineRow:
    """One row of the outline: a requirement, or a parent chapter that has no text of its own."""

    level: int  # 1 = top-level chapter
    path: list[str]  # chapter numbers from the top down, ending with this row's own
    section: str  # the top-level chapter this row belongs to
    chapter: str
    heading: str
    requirement: ReviewedRequirement | None = None  # None: a heading row


def _split_entry(entry: str) -> tuple[str, str]:
    """('4.4.1', 'Complaint management') for '4.4.1 Complaint management'; (entry, '') without a number."""
    m = _ENTRY_LABEL_RE.match(entry.strip())
    return (m["label"], m["title"] or "") if m else (entry.strip(), "")


def _parents(q: ReviewedRequirement) -> list[str]:
    """Parent entries of a requirement: its stored section path, else the numbers above its own
    ('4.4.1.4' -> '4', '4.4', '4.4.1'; graphs built before clause splitting have no path)."""
    if q.section_path:
        return q.section_path
    label = q.chapter or ""
    if not re.fullmatch(r"\d{1,3}(?:\.\d{1,3})+", label):
        return []
    parts = label.split(".")
    return [".".join(parts[:n]) for n in range(1, len(parts))]


def outline(requirements: list[ReviewedRequirement]) -> list[OutlineRow]:
    """Requirements in document order, grouped like folders: every parent chapter appears once,
    above its clauses, as a heading row when it has no text of its own."""
    rows: list[OutlineRow] = []
    shown: set[str] = set()
    for q in requirements:
        if q.chapter is None:  # a passage of a document without chapters
            rows.append(OutlineRow(1, [], "", "", "", q))
            continue
        entries = [_split_entry(e) for e in _parents(q)]
        labels = [label for label, _ in entries]
        section = " ".join(filter(None, entries[0])) if entries else " ".join(filter(None, (q.chapter, q.title if q.title != q.chapter else None)))
        for depth, (label, title) in enumerate(entries):
            if label not in shown:
                shown.add(label)
                rows.append(OutlineRow(depth + 1, labels[: depth + 1], section, label, title))
        shown.add(q.chapter)
        rows.append(OutlineRow(len(entries) + 1, [*labels, q.chapter], section, q.chapter, q.title if q.title and q.title != q.chapter else "", q))
    return rows


def _ref_text(x: dict[str, Any]) -> str:
    where = f" §{', §'.join(x['locations'])}" if x["locations"] else ""
    rel = "" if x["relation"] == "refers to" else f" ({x['relation']})"
    return f"{x['document']}{where}{rel} [{x['issuer']}]"


def review_markdown(r: Review) -> str:
    i = r.info
    lines = [
        f"# {r.identifier}{f' Rev {r.revision}' if r.revision else ''}: requirements and potential conflicts",
        "",
        f"- Title: {r.title or '–'}" + (f"; library folder: {i['category']}" if i.get("category") else ""),
        f"- Model: {i['model']} ({i['provider']}); {i['llm_calls']} calls ({i['failed_calls']} failed), {i['tokens']:,} tokens" + (f", about ${i['estimated_cost_usd']:.2f}" if i.get("estimated_cost_usd") is not None else ""),
        f"- Created: {i['created_at']} from graph {i['graph_fingerprint']}",
        "- Summaries and conflicts are written by a model and need human review. Quotes are checked against the document; ⚠ marks one that was not found.",
    ]
    if i["provider"] == "mock":
        lines.append("- **Offline mock model: this shows the format, not real results.**")
    if i["problems"]:
        lines += ["", "## Not done", "", *[f"- {p}" for p in i["problems"]]]
    if i["conflicts_checked"]:
        groups = [("conflict", "Second check: conflict"), ("unclear", "Second check: unclear"), ("not checked", "Not checked a second time"), ("not_a_conflict", "Second check: probably not a conflict")]
        lines += ["", f"## Potential conflicts ({len(r.conflicts)})", "", *[f"- {n}" for n in i["notes"]]]
        for key, title in groups:
            some = [c for c in r.conflicts if c["second_check"] == key]
            if not some:
                continue
            lines += ["", f"### {title} ({len(some)})", ""]
            for c in some:
                a, b = c["sides"]
                lines.append(f"**{c['id']}. {a['document']} §{a['chapter'] or '–'} vs {b['document']} §{b['chapter'] or '–'}** ({c['type'].replace('_', ' ')}{', uncertain' if c['ambiguous'] else ''})")
                lines.append(f"- {c['description']}")
                for s in (a, b):
                    for q in s["quotes"]:
                        lines.append(f"- {s['document']}: “{' '.join(q.split())}”{'' if s['quotes_found'] else ' ⚠'}")
                if c["second_check_reason"]:
                    lines.append(f"- Second check: {c['second_check_reason']}")
                if c["stated_precedence"] in ("resolved_by_precedence", "mutual_precedence_claims"):
                    lines.append(f"- Stated precedence: {c['stated_precedence'].replace('_', ' ')} ({'; '.join(c['stated_precedence_basis'])})")
                if c["implied_by_issuer_tier"] == "implied_by_issuer_tier":
                    lines.append(f"- Implied by issuer tier, not stated: {'; '.join(c['issuer_tier_basis'])}")
                lines.append("")
    lines += ["", f"## Requirements ({len(r.requirements)})", ""]
    for row in outline(r.requirements):
        q = row.requirement
        marks = "#" * min(6, 2 + row.level)
        name = " ".join(filter(None, (row.chapter, row.heading)))
        if q is None:
            lines += [f"{marks} {name}", ""]
            continue
        lines.append(f"{marks} {name or q.unit_id}" + (f" (p. {q.pages})" if q.pages else ""))
        lines.append("")
        lines.append(q.summary or "**Not summarised.**")
        if q.obligations:
            lines += ["", *[f"- {o['statement']}{'' if o['quote_found'] else ' ⚠'}" for o in q.obligations]]
        extra = []
        if q.references:
            extra.append("Refers to: " + "; ".join(map(_ref_text, q.references)))
        if q.linked_chapters:
            extra.append("Linked chapters: " + "; ".join(q.linked_chapters))
        if q.customers:
            extra.append("Has paragraphs for: " + ", ".join(q.customers))
        if q.hidden:
            extra.append("Left out (non-customers only): " + ", ".join(q.hidden))
        if q.conflict_ids:
            extra.append("Potential conflicts: " + ", ".join(q.conflict_ids))
        if extra:
            lines += ["", *[f"*{x}*  " for x in extra]]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_review(r: Review, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js, cf = (out_dir / n for n in ("review.md", "review.json", "conflicts.csv"))
    md.write_text(review_markdown(r), encoding="utf-8")
    data = {"info": r.info, "identifier": r.identifier, "title": r.title, "revision": r.revision, "requirements": [q.__dict__ for q in r.requirements], "conflicts": r.conflicts}
    js.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    with cf.open("w", newline="", encoding="utf-8-sig") as fh:  # -sig: Excel recognises UTF-8
        w = csv.writer(fh)
        w.writerow(["id", "second_check", "document_a", "chapter_a", "quote_a", "document_b", "chapter_b", "quote_b", "type", "description", "second_check_reason", "stated_precedence", "implied_by_issuer_tier", "review_status"])
        for c in r.conflicts:
            a, b = c["sides"]
            w.writerow(
                [c["id"], c["second_check"], a["document"], _cell(a["chapter"] or ""), _cell(" | ".join(a["quotes"])), b["document"], _cell(b["chapter"] or ""), _cell(" | ".join(b["quotes"])),
                 c["type"], _cell(c["description"]), _cell(c["second_check_reason"]), c["stated_precedence"], c["implied_by_issuer_tier"], c["review_status"]]
            )
    return [md, cf, js]
