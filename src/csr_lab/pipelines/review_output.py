"""src/csr_lab/pipelines/review_output.py

Files of a review (``pipelines/review.py``): Markdown to read, CSV for a spreadsheet, JSON with everything.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from csr_lab.pipelines.review import Review


def _cell(value: Any) -> str:
    """A spreadsheet cell: text that starts like a formula is shown as text."""
    text = str(value)
    return f"'{text}" if text[:1] in ("=", "+", "-", "@") else text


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
    for q in r.requirements:
        lines.append(f"### {q.chapter or q.unit_id}" + (f" (p. {q.pages})" if q.pages else "") + (" – information only" if q.kind == "information" else ""))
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
    md, js, rq, cf = (out_dir / n for n in ("review.md", "review.json", "requirements.csv", "conflicts.csv"))
    md.write_text(review_markdown(r), encoding="utf-8")
    data = {"info": r.info, "identifier": r.identifier, "title": r.title, "revision": r.revision, "requirements": [q.__dict__ for q in r.requirements], "conflicts": r.conflicts}
    js.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    with rq.open("w", newline="", encoding="utf-8-sig") as fh:  # -sig: Excel recognises UTF-8
        w = csv.writer(fh)
        w.writerow(["chapter", "pages", "kind", "summary", "obligations", "quotes_not_found", "documents_referred_to", "linked_chapters", "customer_paragraphs", "left_out_non_customers", "potential_conflicts", "requirement_text"])
        for q in r.requirements:
            w.writerow(
                [
                    _cell(q.chapter or q.unit_id), _cell(q.pages), q.kind, _cell(q.summary), _cell("\n".join(f"{n}. {o['statement']}" for n, o in enumerate(q.obligations, 1))),
                    sum(1 for o in q.obligations if not o["quote_found"]), _cell("; ".join(map(_ref_text, q.references))), _cell("; ".join(q.linked_chapters)),
                    ", ".join(q.customers), ", ".join(q.hidden), ", ".join(q.conflict_ids), _cell(q.text),
                ]
            )
    with cf.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "second_check", "document_a", "chapter_a", "quote_a", "document_b", "chapter_b", "quote_b", "type", "description", "second_check_reason", "stated_precedence", "implied_by_issuer_tier", "review_status"])
        for c in r.conflicts:
            a, b = c["sides"]
            w.writerow(
                [c["id"], c["second_check"], a["document"], _cell(a["chapter"] or ""), _cell(" | ".join(a["quotes"])), b["document"], _cell(b["chapter"] or ""), _cell(" | ".join(b["quotes"])),
                 c["type"], _cell(c["description"]), _cell(c["second_check_reason"]), c["stated_precedence"], c["implied_by_issuer_tier"], c["review_status"]]
            )
    return [md, rq, cf, js]
