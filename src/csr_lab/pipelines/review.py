"""src/csr_lab/pipelines/review.py

Review one document out of a saved graph (``csr-lab review CVS10 --graph graphs/library.json``).

The graph is the guide: the document's chapters, what each refers to, who issued those documents and
which chapters of other documents it is linked to were all worked out when the graph was built, so
nothing is extracted again. The model is asked only for

1. a summary of each requirement with its obligations (each with a quote that is located in the
   stored text; a quote that is not found is marked);
2. potential conflicts: between chapters of the document, and between its chapters and chapters of
   other documents in the graph that it is linked to (references, aligned or cited chapters);
3. a second look at each flagged pair (``confirm``), which sorts the list and drops nothing.

Text labelled only for non-customers is hidden from the model (``customer_scoping: filter``).
The graph file is not changed. Every conflict is a hypothesis for human review.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from csr_lab.config import AppConfig, ConflictSettings
from csr_lab.conflicts.candidate_selection import select_candidates
from csr_lab.conflicts.detector import (
    analyze_pairs,
    classify_conflicts,
    classify_issuer_tiers,
    graph_context_for_pair,
    merge_conflicts,
    saved_graph_candidates,
    saved_unit_evidence,
)
from csr_lab.drafts import CandidatePair, ConflictDraft, RequirementDraft, ordered_pair
from csr_lab.extraction.grounding import SourceIndex, phrase_pattern
from csr_lab.extraction.normalization import canonical_input_identifier
from csr_lab.ids import document_family_id
from csr_lab.ingestion.segmentation import CustomerMatcher, find_blocks, hide_other_customers
from csr_lab.llm.interface import CallRecorder, LLMProvider, StructuredLLM
from csr_lab.llm.provider import create_provider
from csr_lab.pipelines.assembly import conflict_records
from csr_lab.pipelines.base import PipelineContext
from csr_lab.pipelines.registry import get_strategy
from csr_lab.prompts import review as prompt
from csr_lab.prompts import system_prompt
from csr_lab.relationships.issuers import node_issuer
from csr_lab.relationships.store import GraphStore, SavedUnit
from csr_lab.schemas import PotentialConflict, RelationshipType

_RELATION_WORDS = {
    RelationshipType.REFERENCES: "refers to",
    RelationshipType.EXPLICITLY_EXCLUDES: "says it does not apply",
    RelationshipType.EXPLICITLY_SUPERSEDES: "supersedes",
    RelationshipType.EXPLICITLY_DEPENDS_ON: "to be used together with",
    RelationshipType.EXPLICITLY_TAKES_PRECEDENCE_OVER: "takes precedence over",
}
SUMMARY_MAX_CHARS = 12_000  # text per summary call


@dataclass
class ReviewedRequirement:
    unit_id: str
    chapter: str | None
    pages: str
    text: str
    title: str | None = None  # heading words after the chapter or clause number
    section_path: list[str] = field(default_factory=list)  # parent chapters and clauses, outermost first
    kind: str = "not summarised"
    summary: str = ""
    obligations: list[dict[str, Any]] = field(default_factory=list)  # statement, quoted_text, quote_found
    references: list[dict[str, Any]] = field(default_factory=list)  # document, issuer, relation, locations
    linked_chapters: list[str] = field(default_factory=list)  # 'adds to or changes FORMEL-Q-KONKRET §4.4'
    customers: list[str] = field(default_factory=list)  # customers with their own paragraphs in this chapter
    hidden: list[str] = field(default_factory=list)  # non-customers whose paragraphs the model did not see
    conflict_ids: list[str] = field(default_factory=list)


@dataclass
class Review:
    identifier: str
    title: str | None
    revision: str | None
    requirements: list[ReviewedRequirement]
    conflicts: list[dict[str, Any]]
    info: dict[str, Any]


def find_document(store: GraphStore, name: str) -> str:
    """The document (family) node for 'CVS10', 'CVS 10' or a title; it must have analysed content."""
    analysed = {u.family_id for u in store.saved_units().values()}
    squash = lambda s: re.sub(r"[^0-9a-z]+", "", s.casefold())
    exact = document_family_id(canonical_input_identifier(name))
    if exact in analysed:
        return exact
    hits = {
        fam
        for fam in analysed
        for label in [store.nodes[fam].attributes.get("canonical_identifier"), store.nodes[fam].attributes.get("title"), *store.nodes[fam].attributes.get("names", [])]
        if label and squash(label) == squash(name)
    }
    if len(hits) == 1:
        return hits.pop()
    have = ", ".join(sorted(store.nodes[f].attributes.get("canonical_identifier") or f for f in analysed)) or "none"
    raise ValueError(f"{name!r} is {'ambiguous' if hits else 'not an analysed document'} in this graph. Analysed documents: {have}")


def _pages(attrs: dict[str, Any]) -> str:
    a, b = attrs.get("page_start"), attrs.get("page_end")
    return "" if a is None else (f"{a}" if b in (None, a) else f"{a}–{b}")


def _draft(unit: SavedUnit, matcher: CustomerMatcher | None) -> RequirementDraft:
    d = RequirementDraft(
        requirement_id=unit.unit_id, document_id=unit.document_id, chapter=unit.chapter, text=unit.text,
        start_offset=unit.start_offset or 0, unit_kind=unit.kind,
    )
    if matcher is not None:
        d.scope_blocks = find_blocks(d.text, d.start_offset or 0, matcher)
        if any(not b.applies_to_target for b in d.scope_blocks):
            d.model_text = hide_other_customers(d.text, d.start_offset or 0, d.scope_blocks)
    return d


def _quote_found(text: str, quote: str) -> bool:
    quote = quote.strip()
    return bool(quote) and bool(re.search(phrase_pattern(quote), text, re.IGNORECASE))


def review_document(
    store: GraphStore,
    name: str,
    config: AppConfig,
    *,
    conflicts: bool = True,
    confirm: bool = True,
    max_pairs: int = 160,
    provider: LLMProvider | None = None,
    progress=None,
) -> Review:
    say = progress or (lambda _m: None)
    family = find_document(store, name)
    graph = store.to_graph(include_superseded=False)
    all_units = store.saved_units()
    own = {k: u for k, u in all_units.items() if u.family_id == family}
    versions = sorted({u.document_id for u in own.values()})
    if len(versions) > 1:
        raise ValueError(f"{name}: several revisions are in the graph and none is known to be current ({', '.join(versions)}); run `csr-lab graph-store set-revision-order`")
    doc = graph.node(versions[0])
    identifier = doc.attributes.get("canonical_identifier") or family
    matcher = CustomerMatcher.from_settings(config.system_prompt) if config.system_prompt.non_customers == "skip" else None
    drafts = {k: _draft(u, matcher) for k, u in all_units.items()}
    order = sorted(own, key=lambda k: (own[k].start_offset or 0, k))

    reqs: dict[str, ReviewedRequirement] = {}
    doc_edges = graph.out_edges(versions[0])
    passages = {p["passage_id"]: p for p in doc.attributes.get("passages") or []}
    for k in order:
        u = own[k]
        node = graph.node(k)
        edges = graph.out_edges(k) if node is not None else [e for e in doc_edges if k in (e.metadata.get("passage_ids") or [])]
        r = ReviewedRequirement(
            unit_id=k, chapter=u.chapter, pages=_pages(node.attributes if node else passages.get(k, {})), text=u.text, title=u.title, section_path=u.section_path
        )
        refs: dict[str, dict[str, Any]] = {}
        for e in edges:
            target = graph.node(e.target_node_id)
            if target is None:
                continue
            if target.node_type == "requirement":
                kind = {RelationshipType.AMENDS: "adds to or changes", RelationshipType.INHERITS_FROM: "adopts unchanged", RelationshipType.REFERENCES_CHAPTER: "refers to"}.get(e.relationship_type)
                if kind:
                    holder = graph.node(graph.container_of(target.node_id) or "")
                    r.linked_chapters.append(f"{kind} {holder.label if holder else '?'} §{target.attributes.get('chapter')}")
            elif e.relationship_type in _RELATION_WORDS:
                x = refs.setdefault(target.node_id, {"document": target.label, "issuer": node_issuer(graph, target.node_id) or "unknown", "relation": "refers to", "locations": []})
                if e.relationship_type != RelationshipType.REFERENCES:
                    x["relation"] = _RELATION_WORDS[e.relationship_type]
                x["locations"] = sorted({*x["locations"], *(e.metadata.get("locations") or [])})
        r.references = sorted(refs.values(), key=lambda x: x["document"])
        for b in drafts[k].scope_blocks:
            target_list = r.customers if b.applies_to_target else r.hidden
            target_list += [c for c in b.customers if c not in target_list]
        reqs[k] = r

    own_provider = provider is None
    provider = provider or create_provider(config.llm, run_seed=config.llm.seed)
    recorder = CallRecorder()
    spec = get_strategy("graph_assisted")
    ctx = PipelineContext(
        config=config, strategy=spec, provider=provider, recorder=recorder, sources=SourceIndex([]), run_seed=config.llm.seed, case_id=f"review:{identifier}",
        llm=StructuredLLM(
            provider, config.llm, recorder, seed=config.llm.seed, extra_system=system_prompt.render(config.system_prompt), extra_system_tasks=system_prompt.TASKS
        ),
    )
    problems: list[str] = []
    notes: list[str] = []
    records: list[dict[str, Any]] = []
    try:
        say(f"{identifier}: summarising {len(order)} requirements")
        _summarise(ctx, order, drafts, reqs, problems)
        if conflicts:
            records, more = _conflicts(ctx, store, graph, family, order, drafts, all_units, reqs, max_pairs, confirm, problems, say)
            notes += more
    finally:
        if own_provider:
            provider.close()
    by_id = {r.unit_id: r for r in reqs.values()}
    for c in records:
        for unit in c["unit_ids"]:
            if unit in by_id:
                by_id[unit].conflict_ids.append(c["id"])
    stats = recorder.stats(config.llm.pricing.input_usd_per_million_tokens, config.llm.pricing.output_usd_per_million_tokens)
    path = doc.attributes.get("source_path")
    if path and path in store.incomplete_files():
        problems.append(f"{path} is incomplete in the graph: some chapters' references are missing (build-graph --retry-incomplete)")
    info = {
        "document": identifier,
        "source_path": path,
        "category": doc.attributes.get("category"),
        "graph_fingerprint": store.fingerprint(),
        "provider": config.llm.provider,
        "model": config.llm.model,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prompt_versions": {prompt.SUMMARY_SPEC.name: prompt.SUMMARY_SPEC.fingerprint, prompt.CONFIRM_SPEC.name: prompt.CONFIRM_SPEC.fingerprint, "system_prompt": system_prompt.fingerprint(config.system_prompt)},
        "llm_calls": stats.llm_calls,
        "failed_calls": stats.llm_failed_calls,
        "tokens": stats.estimated_tokens,
        "token_source": stats.token_source,
        "estimated_cost_usd": stats.estimated_cost_usd,
        "stage_tokens": {k: v.estimated_tokens for k, v in stats.stage_costs.items()},
        "conflicts_checked": conflicts,
        "confirmed": confirm,
        "notes": notes,
        "problems": problems,
    }
    return Review(identifier, doc.attributes.get("title"), doc.attributes.get("revision"), list(reqs.values()), records, info)


def _summarise(ctx: PipelineContext, order: list[str], drafts: dict[str, RequirementDraft], reqs: dict[str, ReviewedRequirement], problems: list[str]) -> None:
    batches: list[list[str]] = []
    size = 0
    for k in order:
        n = len(drafts[k].prompt_text)
        if not batches or len(batches[-1]) >= ctx.options.reference_batch_size or size + n > SUMMARY_MAX_CHARS:
            batches.append([])
            size = 0
        batches[-1].append(k)
        size += n

    def run(batch: list[str]):
        keys = {f"R{i}": k for i, k in enumerate(batch, start=1)}
        payload = {
            "requirements": [
                {
                    "key": key,
                    "chapter": reqs[k].chapter,
                    **({"heading": reqs[k].title} if reqs[k].title and reqs[k].title != reqs[k].chapter else {}),
                    "text": drafts[k].prompt_text,
                    "refers_to": [{"document": x["document"], "issuer": x["issuer"], "relation": x["relation"]} for x in reqs[k].references],
                }
                for key, k in keys.items()
            ]
        }
        system, user = prompt.SUMMARY_SPEC.render(payload)
        return keys, ctx.llm.call(
            task="requirement_summary", stage="summarise_requirements", system=system, user=user,
            response_model=prompt.RequirementSummaryResponse, prompt_version=prompt.SUMMARY_SPEC.fingerprint, graph_informed=True,
        )

    for keys, result in ctx.llm.map(run, batches):
        answers = {a.key: a for a in result.value.results} if result.ok and result.value else {}
        for key, k in keys.items():
            a = answers.get(key)
            if a is None:
                why = "; ".join(result.errors)[:200] if not result.ok else "the model returned no summary"
                problems.append(f"{reqs[k].chapter or k}: not summarised ({why})")
                continue
            reqs[k].kind, reqs[k].summary = a.kind, " ".join(a.summary.split())
            reqs[k].obligations = [
                {"statement": " ".join(o.statement.split()), "quoted_text": " ".join(o.quoted_text.split()), "quote_found": _quote_found(reqs[k].text, o.quoted_text)}
                for o in a.obligations
            ]


def _conflicts(ctx, store, graph, family, order, drafts, all_units, reqs, max_pairs, confirm, problems, say) -> tuple[list[dict[str, Any]], list[str]]:
    gs = ctx.options.graph
    own = [drafts[k] for k in order]
    others = {k: u for k, u in all_units.items() if u.family_id != family}
    settings = ConflictSettings(all_pairs_max=min(max_pairs, 100), max_candidate_pairs=max_pairs)
    inside, total, notes, _ = select_candidates(own, settings, graph=graph, graph_settings=gs)
    inside = sorted(inside, key=lambda c: not c.graph_derived)[:max_pairs]
    follows: dict[str, str] = {}
    cited: dict[tuple[str, str], list[str]] = {}
    for d in own:
        for e in graph.out_edges(d.requirement_id) + graph.in_edges(d.requirement_id):
            if e.relationship_type not in (RelationshipType.AMENDS, RelationshipType.REFERENCES_CHAPTER):
                continue
            other = e.target_node_id if e.source_node_id == d.requirement_id else e.source_node_id
            if other not in others:
                continue
            if e.relationship_type == RelationshipType.AMENDS and e.source_node_id == d.requirement_id:
                follows[d.document_id] = others[other].family_id
            cited.setdefault(ordered_pair(d.requirement_id, other), []).append(f"{e.relationship_type.value}:{e.metadata.get('chapter')}")
    across, more = saved_graph_candidates(
        own, {k: all_units[k].referenced for k in order}, others, max_pairs=max_pairs, min_score=gs.saved_min_score, max_fanout=gs.max_shared_reference_fanout,
        families={d.document_id: family for d in own}, follows=follows,
        issuers={d.document_id: all_units[d.requirement_id].issuer for d in own if all_units[d.requirement_id].issuer}, same_issuer=gs.saved_same_issuer,
    )
    have = {c.requirement_ids for c in across}
    linked = [CandidatePair(requirement_ids=p, selectors=s, graph_derived=True) for p, s in sorted(cited.items()) if p not in have]
    across = (linked + across)[: max(max_pairs, len(linked))]
    candidates = [*inside, *across]
    notes = [*notes, *more, f"{len(inside)} pairs inside the document (of {total} possible) and {len(across)} pairs with other documents in the graph were checked; other pairs were not"]
    say(f"checking {len(candidates)} pairs for potential conflicts")
    units = all_units
    found, _, failed, errs = analyze_pairs(
        ctx, candidates, drafts, pairs_per_call=ctx.options.conflicts.pairs_per_call,
        context_for=functools.partial(graph_context_for_pair, graph, max_items=gs.max_context_items, context_format=gs.context_format),
        graph_informed=True,
        evidence_for=lambda quotes: saved_unit_evidence(quotes, drafts, ctx.sources, units),
        document_info={u.document_id: (u.identifier, u.revision) for u in units.values()},
        stage="review_conflicts", method="graph_review",
    )
    problems += errs
    if failed:
        problems.append(f"{failed} pairs could not be checked for conflicts")
    drafts_found = merge_conflicts(found)
    verdicts = _confirm(ctx, drafts_found, drafts, units, problems, say) if confirm and drafts_found else {}
    conflicts: list[PotentialConflict] = conflict_records(drafts_found, kinds=dict.fromkeys(units, "saved"))
    _label_precedence(conflicts, store, graph, units, ctx)
    rows = []
    for i, c in enumerate(sorted(conflicts, key=lambda c: c.conflict_id), start=1):
        verdict = verdicts.get(ordered_pair(*c.unit_ids[:2]))
        rows.append(
            {
                "id": f"C{i}",
                "unit_ids": c.unit_ids,
                "sides": [
                    {
                        "document": units[u].identifier,
                        "chapter": units[u].chapter,
                        "in_this_document": units[u].family_id == family,
                        "quotes": [e.quoted_text for e in c.evidence if e.requirement_id == u],
                        "quotes_found": all(e.verified for e in c.evidence if e.requirement_id == u) and any(e.requirement_id == u for e in c.evidence),
                    }
                    for u in c.unit_ids[:2]
                ],
                "type": c.conflict_type.value,
                "description": c.description,
                "ambiguous": c.assessment == "ambiguous",
                "second_check": verdict[0] if verdict else "not checked",
                "second_check_reason": verdict[1] if verdict else "",
                "stated_precedence": c.precedence_status,
                "stated_precedence_basis": c.precedence_basis,
                "implied_by_issuer_tier": c.issuer_tier_status,
                "issuer_tier_basis": c.issuer_tier_basis,
                "why_compared": c.metadata.get("selectors", []),
                "review_status": c.review_status,
            }
        )
    rank = {"conflict": 0, "unclear": 1, "not checked": 2, "not_a_conflict": 3}
    rows.sort(key=lambda r: (rank[r["second_check"]], r["id"]))
    for i, r in enumerate(rows, start=1):
        r["id"] = f"C{i}"
    return rows, notes


def _confirm(ctx, found: list[ConflictDraft], drafts, units, problems: list[str], say) -> dict[tuple[str, str], tuple[str, str]]:
    say(f"second look at {len(found)} flagged pairs")
    batches = [found[i : i + 4] for i in range(0, len(found), 4)]

    def run(batch):
        keys = {f"F{i}": c for i, c in enumerate(batch, start=1)}
        side = lambda u: {"document": units[u].identifier, "chapter": units[u].chapter, "text": drafts[u].prompt_text}
        payload = {"conflicts": [{"key": k, "A": side(c.requirement_ids[0]), "B": side(c.requirement_ids[1]), "reported": c.description} for k, c in keys.items()]}
        system, user = prompt.CONFIRM_SPEC.render(payload)
        return keys, ctx.llm.call(
            task="conflict_confirmation", stage="confirm_conflicts", system=system, user=user,
            response_model=prompt.ConflictConfirmationResponse, prompt_version=prompt.CONFIRM_SPEC.fingerprint,
        )

    out: dict[tuple[str, str], tuple[str, str]] = {}
    for keys, result in ctx.llm.map(run, batches):
        if not result.ok or result.value is None:
            problems.append(f"second look failed for {len(keys)} flagged pairs; they stay listed as not checked")
            continue
        for a in result.value.results:
            if a.key in keys:
                out[ordered_pair(*keys[a.key].requirement_ids)] = (a.verdict, " ".join(a.reason.split()))
    return out


def _label_precedence(conflicts, store: GraphStore, graph, units: dict[str, SavedUnit], ctx) -> None:
    facts: dict[tuple[str, str], list[str]] = {}
    for n in store.nodes.values():
        for ident in n.attributes.get("takes_precedence_over") or []:
            pair = (graph.family_of(n.node_id), document_family_id(canonical_input_identifier(ident)))
            facts.setdefault(pair, []).append(f"documents.yaml: {n.attributes.get('canonical_identifier')} takes precedence over {ident}")
    for e in graph.edges:
        if e.relationship_type == RelationshipType.EXPLICITLY_TAKES_PRECEDENCE_OVER:
            holder = graph.container_of(e.source_node_id) or e.source_node_id
            quote = e.evidence[0].quoted_text[:160] if e.evidence else ""
            facts.setdefault((graph.family_of(holder), graph.family_of(e.target_node_id)), []).append(f"{e.source_node_id}: {quote}")
    family = {k: u.family_id for k, u in units.items()}
    classify_conflicts(conflicts, family, facts)
    classify_issuer_tiers(
        conflicts, family, {u.family_id: u.issuer for u in units.values() if u.issuer},
        {s.name: s.tier for s in ctx.config.issuers.known if s.tier}, ctx.config.issuers.tier_order, {u.family_id: u.identifier or u.family_id for u in units.values()},
    )
