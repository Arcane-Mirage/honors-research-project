"""src/csr_lab/pipelines/assembly.py

Convert working drafts into the exported ``AnalysisResult`` (same code for every strategy).

This step also builds the exported relationship graph from the *final*
predictions. That graph is output only: nothing here feeds back into
predictions, so building it for every strategy does not give non-graph
strategies access to graph information.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version

from csr_lab.conflicts.detector import classify_conflicts, classify_issuer_tiers, precedence_facts
from csr_lab.drafts import ConflictDraft, MentionDraft, RequirementDraft
from csr_lab.extraction.fidelity import FidelityReport, source_gaps, summarize
from csr_lab.extraction.merging import merge_spacing_variants
from csr_lab.extraction.normalization import reference_key
from csr_lab.extraction.references import find_mention_span
from csr_lab.ids import conflict_id, document_family_id, stable_hash
from csr_lab.ingestion.chunking import ChunkPlan
from csr_lab.ingestion.segmentation import Segment, block_at
from csr_lab.prompts import prompt_versions, system_prompt
from csr_lab.relationships.builder import DocumentIndex, RelationshipGraph, annotate_structure, build_graph, saved_documents
from csr_lab.relationships.issuers import MAX_EXAMPLES, summarize_issuers
from csr_lab.relationships.validation import validate_graph
from csr_lab.schemas import (
    AnalysisMetadata,
    AnalysisResult,
    CandidatePairRecord,
    ConflictCoverage,
    Coverage,
    CoverageLimitation,
    CustomerScopeCoverage,
    CustomerSpecificMention,
    DocumentCoverage,
    DocumentPassage,
    DocumentType,
    InputDocument,
    IssuerAssignment,
    IssuerGroup,
    IssuerLink,
    IssuerReport,
    PotentialConflict,
    ReferenceCoverage,
    ReferencedDocument,
    ReferencedDocumentCoverage,
    ReferenceMention,
    ReferenceVerificationReport,
    Requirement,
    RequirementExtractionMetadata,
    SourceLocation,
)


def package_version() -> str:
    try:
        return version("csr-relationship-lab")
    except PackageNotFoundError:
        return "0.0.0+local"


def to_reference_mention(m: MentionDraft, applies_to: dict[str, list[str]] | None = None) -> ReferenceMention:
    return ReferenceMention(
        mention_id=m.mention_id,
        document_id=m.document_id,
        raw_identifier=m.raw_identifier,
        relation=m.relation,
        location=m.location,
        applies_to=(applies_to or {}).get(m.mention_id, []),
        evidence=m.evidence,
        status=m.status,
        resolution=m.resolution,
        verified=m.verified,
    )


def mention_scope(units: list[RequirementDraft], mentions: list[MentionDraft]) -> tuple[dict[str, list[str]], int]:
    """Customers each mention applies to (from the labelled block it sits in), and how many
    active mentions sit in blocks that apply only to other customers."""
    by_id = {u.requirement_id: u for u in units}
    applies: dict[str, list[str]] = {}
    others = 0
    for m in mentions:
        unit = by_id.get(m.requirement_id)
        if not m.active or unit is None or not unit.scope_blocks:
            continue
        pos = m.evidence.start_offset if m.evidence.verified else None
        if pos is None and unit.start_offset is not None and (span := find_mention_span(m, unit.text)):
            pos = unit.start_offset + span[0]
        block = block_at(unit.scope_blocks, pos)
        if block is not None:
            applies[m.mention_id] = block.customers
            others += int(not block.applies_to_target)
    return applies, others


def scope_coverage(units: list[RequirementDraft], ctx) -> CustomerScopeCoverage:
    mode = ctx.options.customer_scoping
    names = ctx.config.system_prompt.customer_names
    cov = CustomerScopeCoverage(mode=mode, target=", ".join(names) if mode != "off" and names else None)
    for u in units:
        if u.scope_blocks:
            cov.units_with_blocks += 1
            cov.blocks += len(u.scope_blocks)
            cov.other_customer_blocks += sum(1 for b in u.scope_blocks if not b.applies_to_target)
        if u.model_text is not None:
            cov.chars_hidden += sum(b.end_offset - b.start_offset for b in u.scope_blocks if not b.applies_to_target)
    return cov


def requirement_records(
    requirements: list[RequirementDraft], mentions: list[MentionDraft], strategy: str, applies_to: dict[str, list[str]] | None = None
) -> list[Requirement]:
    by_req: dict[str, list[MentionDraft]] = {}
    for m in mentions:
        if m.active:
            by_req.setdefault(m.requirement_id, []).append(m)
    out = []
    for r in requirements:
        req_mentions = by_req.get(r.requirement_id, [])
        out.append(
            Requirement(
                requirement_id=r.requirement_id,
                source_document_id=r.document_id,
                chapter=r.chapter,
                title=r.title,
                requirement_text=r.text,
                source_location=SourceLocation(
                    source_document_id=r.document_id,
                    chapter=r.chapter,
                    section_path=r.section_path,
                    page_start=r.page_start,
                    page_end=r.page_end,
                    start_offset=r.start_offset,
                    end_offset=r.end_offset,
                    match=r.match,
                ),
                referenced_document_ids=list(dict.fromkeys(m.document_id for m in req_mentions)),
                reference_mentions=[to_reference_mention(m, applies_to) for m in req_mentions],
                customer_scope=r.scope_blocks,
                extraction_metadata=RequirementExtractionMetadata(
                    strategy=strategy,
                    chunk_ids=r.chunk_ids,
                    segment_ids=r.segment_ids,
                    verbatim_match=r.match,
                    segmentation_confidence=r.segmentation_confidence,
                    reference_analysis_status=r.reference_status,
                    notes=r.notes,
                ),
            )
        )
    return out


def passage_records(passages: list[RequirementDraft], mentions: list[MentionDraft], applies_to: dict[str, list[str]] | None = None) -> list[DocumentPassage]:
    """Passages of documents without chapters: analysed like chapters, exported apart from requirements."""
    by_unit: dict[str, list[MentionDraft]] = {}
    for m in mentions:
        if m.active:
            by_unit.setdefault(m.requirement_id, []).append(m)
    out = []
    for p in passages:
        ms = by_unit.get(p.requirement_id, [])
        out.append(
            DocumentPassage(
                passage_id=p.requirement_id,
                source_document_id=p.document_id,
                text=p.text,
                source_location=SourceLocation(
                    source_document_id=p.document_id,
                    page_start=p.page_start,
                    page_end=p.page_end,
                    start_offset=p.start_offset,
                    end_offset=p.end_offset,
                    match=p.match,
                ),
                referenced_document_ids=list(dict.fromkeys(m.document_id for m in ms)),
                reference_mentions=[to_reference_mention(m, applies_to) for m in ms],
                reference_analysis_status=p.reference_status,
            )
        )
    return out


def referenced_document_records(mentions: list[MentionDraft], documents: list[InputDocument]) -> list[ReferencedDocument]:
    """One record per referenced document node.

    Content is available when the exact node was provided, or when an unrevisioned
    reference ("HVG-CVS-20") names a document of which one revision was provided.
    A reference to a *different* revision than the one provided is not available.
    """
    inputs = {d.document_id: d for d in documents}
    by_family: dict[str, list[InputDocument]] = {}
    for d in documents:
        if d.canonical_identifier:
            by_family.setdefault(document_family_id(d.canonical_identifier), []).append(d)
    for family, docs in by_family.items():
        if family not in inputs and len(docs) == 1:
            inputs[family] = docs[0]
    available = {doc_id for doc_id, d in inputs.items() if d.parse_status in ("ok", "partial")}
    grouped: dict[str, list[MentionDraft]] = {}
    for m in mentions:
        if m.active:
            grouped.setdefault(m.document_id, []).append(m)
    out = []
    for doc_id, ms in grouped.items():
        first = ms[0]
        types = Counter(m.document_type for m in ms if m.document_type != DocumentType.UNKNOWN)
        names = list(dict.fromkeys(m.name for m in ms if m.name))
        input_doc = inputs.get(doc_id)
        out.append(
            ReferencedDocument(
                document_id=doc_id,
                raw_identifiers=list(dict.fromkeys(m.raw_identifier for m in ms)),
                canonical_identifier=first.canonical,
                document_name=names[0] if names else (input_doc.title if input_doc else None),
                revision=first.revision,
                document_type=types.most_common(1)[0][0] if types else DocumentType.UNKNOWN,
                content_available=doc_id in available,
                metadata={
                    "key": reference_key(first.canonical, first.revision, first.name),
                    "names": names,
                    "is_input_document": input_doc is not None,
                    "resolution": sorted({m.resolution.value for m in ms}),
                    "referencing_requirement_ids": sorted({m.requirement_id for m in ms}),
                },
            )
        )
    return sorted(out, key=lambda d: d.document_id)


def conflict_records(
    conflicts: list[ConflictDraft], relationship_ids: set[str] | None = None, kinds: dict[str, str] | None = None
) -> list[PotentialConflict]:
    """``kinds``: unit ID -> chapter | passage | saved (missing: chapter)."""
    kinds = kinds or {}
    out = []
    for c in conflicts:
        rel_ids = [r for r in c.related_relationship_ids if relationship_ids is None or r in relationship_ids]
        ids = sorted(c.requirement_ids)
        out.append(
            PotentialConflict(
                conflict_id=conflict_id(c.requirement_ids),
                related_requirement_ids=[i for i in ids if kinds.get(i, "chapter") == "chapter"],
                related_passage_ids=[i for i in ids if kinds.get(i) == "passage"],
                related_saved_ids=[i for i in ids if kinds.get(i) == "saved"],
                related_document_ids=c.related_document_ids,
                related_relationship_ids=rel_ids,
                conflict_type=c.conflict_type,
                description=c.description,
                evidence=c.evidence,
                reason_for_review=c.reason_for_review or "Requires human review.",
                assessment=c.assessment,
                detection_methods=c.detection_methods,
                evidence_valid=c.evidence_valid,
                metadata={**c.metadata, "graph_informed": c.graph_informed},
            )
        )
    return out


def provisional_graph(
    documents: list[InputDocument],
    requirements: list[RequirementDraft],
    mentions: list[MentionDraft],
    *,
    structure_mode: str = "detect",
    names=None,
) -> RelationshipGraph:
    """Graph of the current predictions, used mid-pipeline by graph-assisted strategies."""
    reqs = requirement_records(requirements, mentions, "provisional")
    documents = annotate_structure(documents, requirements, mentions, mode=structure_mode, names=names)
    return build_graph(documents, reqs, referenced_document_records(mentions, documents))


def apply_issuers(
    documents: list[InputDocument], referenced: list[ReferencedDocument], assignments: list[IssuerAssignment]
) -> tuple[list[InputDocument], list[ReferencedDocument]]:
    """Copy each document's issuer (``classify_issuers``) onto the exported records."""
    by_node = {i: a for a in assignments if a.issuer for i in a.document_ids}
    if not by_node:
        return documents, referenced

    def lookup(document_id: str, canonical: str | None) -> IssuerAssignment | None:
        return by_node.get(document_id) or (by_node.get(document_family_id(canonical)) if canonical else None)

    docs = []
    for d in documents:
        a = lookup(d.document_id, d.canonical_identifier)
        docs.append(d.model_copy(update={"issuer": a.issuer, "issuer_source": a.source}) if a else d)
    refs = []
    for r in referenced:
        a = lookup(r.document_id, r.canonical_identifier)
        refs.append(r.model_copy(update={"issuer": a.issuer, "issuer_source": a.source}) if a else r)
    return docs, refs


def issuer_report(graph: RelationshipGraph, documents: list[InputDocument], assignments: list[IssuerAssignment] | None, new_issuers: list[str], ctx) -> IssuerReport:
    """Groups and cross-group references of this result (``relationships/issuers.py``)."""
    settings = ctx.options.issuer_classification
    if assignments is None:  # the stage did not run (disabled, or the input was unusable)
        return IssuerReport(enabled=settings.enabled, method=settings.method if settings.enabled else None)
    known = [s.name for s in ctx.config.issuers.known]
    summary = summarize_issuers(graph)
    inputs = {document_family_id(d.canonical_identifier) if d.canonical_identifier else d.document_id for d in documents}
    groups = [
        IssuerGroup(issuer=issuer, known=issuer in known, document_ids=ids, input_document_ids=[i for i in ids if i in inputs])
        for issuer, ids in sorted(summary.groups.items(), key=lambda kv: (kv[0] not in known, known.index(kv[0]) if kv[0] in known else 0, kv[0] or ""))
        if issuer is not None
    ]
    links = [
        IssuerLink(source_issuer=a, target_issuer=b, document_pairs=len(pairs), examples=[list(p) for p in pairs[:MAX_EXAMPLES]])
        for (a, b), pairs in summary.cross_links.items()
    ]
    by_source: dict[str, int] = {}
    for a in assignments:
        by_source[a.source or "none"] = by_source.get(a.source or "none", 0) + 1
    return IssuerReport(
        enabled=True,
        method=settings.method,
        known_issuers=known,
        new_issuers=new_issuers,
        groups=groups,
        links=links,
        unclassified_document_ids=sorted(a.document_id for a in assignments if not a.issuer),
        by_source=dict(sorted(by_source.items())),
        assignments=assignments,
    )


def classify_precedence(conflicts: list[PotentialConflict], documents: list[InputDocument], requirements: list[Requirement], units: list[RequirementDraft], ctx) -> None:
    """Label each conflict with what stated precedence says about it (``conflicts.detector.classify_conflicts``)."""
    docs = DocumentIndex(documents)
    unit_family = {u.requirement_id: docs.family_of(u.document_id) for u in units}
    unit_family |= {uid: u.family_id for uid, u in ctx.saved_units.items()}
    classify_conflicts(conflicts, unit_family, precedence_facts(documents, requirements))


def classify_tiers(conflicts: list[PotentialConflict], documents: list[InputDocument], units: list[RequirementDraft], assignments: list[IssuerAssignment], ctx) -> None:
    """The 'implied by issuer tier' label (``conflicts.detector.classify_issuer_tiers``); separate from stated precedence."""
    docs = DocumentIndex(documents)
    unit_document = {u.requirement_id: docs.family_of(u.document_id) for u in units}
    unit_document |= {uid: u.family_id for uid, u in ctx.saved_units.items()}
    issuer_of = {i: a.issuer for a in assignments if a.issuer for i in a.document_ids}
    issuer_of |= {u.family_id: u.issuer for u in ctx.saved_units.values() if u.issuer and u.family_id not in issuer_of}
    tiers = {s.name: s.tier for s in ctx.config.issuers.known if s.tier}
    labels = {docs.family_of(d.document_id): d.canonical_identifier or d.filename for d in documents}
    labels |= {u.family_id: u.identifier or u.family_id for u in ctx.saved_units.values()}
    classify_issuer_tiers(conflicts, unit_document, issuer_of, tiers, ctx.config.issuers.tier_order, labels)


def with_customer_specific(
    cov: ReferenceCoverage,
    units: list[RequirementDraft],
    mentions: list[MentionDraft],
    applies_to: dict[str, list[str]],
    documents: list[InputDocument],
    referenced: list[ReferencedDocument],
    ctx,
    *,
    enabled: bool,
) -> ReferenceCoverage:
    """Flag references in unlabelled text to a document of a customer's (or a listed non-customer's)
    issuer other than the citing document's issuer (``ReferenceCoverage.customer_specific_unlabelled``):
    a possible missed label.

    Only documents that use customer labels somewhere are checked (others have nothing to miss)."""
    if not enabled:
        return cov
    customers_of: dict[str, list[str]] = {}
    for c in ctx.config.system_prompt.customers:
        if c.issuer:
            customers_of.setdefault(c.issuer, []).append(c.name)
    # Non-customers too ('Standard MAN 239' in unlabelled text may be MAN-only text missing its label,
    # which would then wrongly apply): an issuer whose name or alias is one of the non-customer's names.
    for company, aliases in ctx.config.system_prompt.non_customer_names.items():
        names = {n.casefold() for n in [company, *(aliases or [])]}
        for issuer in ctx.config.issuers.known:
            if names & {n.casefold() for n in [issuer.name, *issuer.aliases]}:
                customers_of.setdefault(issuer.name, []).append(company)
    issuer_of = {d.document_id: d.issuer for d in documents if d.issuer}
    issuer_of |= {r.document_id: r.issuer for r in referenced if r.issuer}
    by_unit = {u.requirement_id: u for u in units}
    labelled_docs = {u.document_id for u in units if u.scope_blocks}
    flagged = []
    for m in mentions:
        unit = by_unit.get(m.requirement_id)
        if not m.active or unit is None or unit.document_id not in labelled_docs or m.mention_id in applies_to:
            continue
        cited = issuer_of.get(m.document_id)
        own = issuer_of.get(unit.document_id)
        if not cited or cited == own or cited not in customers_of:
            continue
        flagged.append(
            CustomerSpecificMention(
                mention_id=m.mention_id,
                unit_id=m.requirement_id,
                cited_document_id=m.document_id,
                cited_issuer=cited,
                customers=customers_of[cited],
                quoted_text=m.evidence.quoted_text,
            )
        )
    cov.customer_specific_unlabelled = len(flagged)
    cov.customer_specific_mentions = flagged
    return cov


def reference_coverage(
    documents: list[InputDocument], units: list[RequirementDraft], mentions: list[MentionDraft], from_other_customers: int | None = None
) -> ReferenceCoverage:
    """How the active mentions resolve (``coverage.references``)."""
    docs = DocumentIndex(documents)
    inputs = set(docs.family) | set(docs.by_family)
    unit_doc = {u.requirement_id: u.document_id for u in units}
    active = [m for m in mentions if m.active]
    cov = ReferenceCoverage(mentions=len(active))
    for m in active:
        doc_id = m.document_id
        target_family = document_family_id(m.canonical) if m.canonical else doc_id
        if doc_id in inputs or target_family in inputs:
            cov.to_input_documents += 1
            own = unit_doc.get(m.requirement_id)
            if own is not None and target_family in (docs.family_of(own), own):
                cov.self_references += 1
        cov.to_identified_documents += int(m.canonical is not None)
        cov.name_only += int(m.canonical is None)
        cov.with_location += int(m.location is not None)
        cov.by_resolution[m.resolution.value] = cov.by_resolution.get(m.resolution.value, 0) + 1
        kind = m.evidence.verification
        cov.evidence_matches[kind] = cov.evidence_matches.get(kind, 0) + 1
    cov.input_resolution_rate = round(cov.to_input_documents / cov.mentions, 4) if cov.mentions else None
    cov.from_other_customer_blocks = from_other_customers
    return cov


def _coverage(
    documents: list[InputDocument],
    segments: list[Segment],
    plan: ChunkPlan | None,
    referenced: list[ReferencedDocument],
    conflict_stats: dict,
    conflicts_enabled: bool,
    n_conflicts: int,
    limitations: list[CoverageLimitation],
    fatal: str | None,
    references: ReferenceCoverage | None = None,
    customer_scope: CustomerScopeCoverage | None = None,
) -> Coverage:
    processed = set(plan.processed_segment_ids) if plan else set()
    doc_cov = []
    for d in documents:
        segs = [s for s in segments if s.document_id == d.document_id]
        done = [s for s in segs if s.segment_id in processed]
        chars_done = sum(s.end_offset - s.line_start_offset for s in done)
        if d.parse_status in ("unsupported", "failed"):
            status = d.parse_status
        elif len(done) < len(segs) or d.parse_status == "partial" or (fatal and not done):
            status = "partially_analyzed" if done else "failed"
        else:
            status = "analyzed"
        doc_cov.append(
            DocumentCoverage(
                document_id=d.document_id,
                status=status,  # type: ignore[arg-type]
                chars_total=d.char_count,
                chars_processed=chars_done,
                segments_total=len(segs),
                segments_processed=len(done),
                notes=d.warnings,
            )
        )

    ref_cov = [
        ReferencedDocumentCoverage(
            document_id=r.document_id,
            content_available=r.content_available,
            conflict_analysis_status="examined" if r.content_available else "not_examined_source_unavailable",
        )
        for r in referenced
    ]
    limits = list(limitations)
    for r in referenced:
        if not r.content_available:
            limits.append(
                CoverageLimitation(
                    kind="unavailable_referenced_document",
                    document_id=r.document_id,
                    message=(
                        f"{r.canonical_identifier or r.document_name} is referenced but its content was not "
                        "provided; it was not examined for conflicts"
                    ),
                )
            )
        if r.canonical_identifier is None:
            limits.append(
                CoverageLimitation(
                    kind="unresolved_identifier",
                    document_id=r.document_id,
                    message=f"document named '{r.document_name}' has no identifier that could be resolved",
                )
            )

    if not conflicts_enabled:
        cc = ConflictCoverage(status="disabled", outcome="not_examined")
    else:
        total = conflict_stats.get("total_pairs", 0)
        analysed = conflict_stats.get("pairs_analyzed", 0)
        failed = conflict_stats.get("pairs_failed", 0)
        if fatal or (failed and not analysed):
            status = "failed"
        elif failed or analysed < total:
            status = "partial"
        else:
            status = "completed"
        if n_conflicts:
            outcome = "potential_conflicts_found"
        elif status in ("completed", "partial"):
            outcome = "no_conflicts_detected_in_available_text"
        else:
            outcome = "not_examined"
        cc = ConflictCoverage(
            status=status,  # type: ignore[arg-type]
            outcome=outcome,  # type: ignore[arg-type]
            candidate_pairs=conflict_stats.get("candidate_pairs", 0),
            pairs_analyzed=analysed,
            pairs_failed=failed,
            total_possible_pairs=total,
            notes=conflict_stats.get("notes", []),
        )
    unresolved = sorted({i for r in referenced if r.canonical_identifier is None for i in r.raw_identifiers})
    return Coverage(
        documents=doc_cov,
        references=references or ReferenceCoverage(),
        customer_scope=customer_scope or CustomerScopeCoverage(),
        referenced_documents=ref_cov,
        unresolved_identifiers=unresolved,
        conflict_analysis=cc,
        limitations=limits,
    )


CHARS_PER_PAGE = 3000  # a typical page of a text-heavy specification; used only for text input


def add_unit_costs(stats, documents: list[InputDocument], n_requirements: int) -> None:
    """Per-page and per-requirement cost, so pipelines of different shapes compare fairly."""
    usable = [d for d in documents if d.parse_status in ("ok", "partial")]
    pdf = [d for d in usable if d.pages]
    text = [d for d in usable if not d.pages]
    pages = sum(len(d.pages) for d in pdf) + sum(d.char_count for d in text) / CHARS_PER_PAGE
    stats.pages = round(pages, 2) if usable else None
    stats.pages_source = "none" if not usable else ("pdf" if not text else ("estimated" if not pdf else "mixed"))
    stats.requirements = n_requirements
    if stats.pages:
        stats.calls_per_page = round(stats.llm_calls / stats.pages, 3)
        stats.tokens_per_page = round(stats.estimated_tokens / stats.pages, 1)
    if n_requirements:
        stats.calls_per_requirement = round(stats.llm_calls / n_requirements, 3)
        stats.tokens_per_requirement = round(stats.estimated_tokens / n_requirements, 1)


def fidelity_report(state: dict) -> FidelityReport | None:
    """How model-made chunks matched the source text."""
    checks = state.get("chunk_checks", [])
    if not checks:
        return None
    docs = {d.document_id: d for d in state["documents"]}
    origins = sorted({s.origin for s in state.get("segments", []) if s.origin != "deterministic"})
    gaps = []
    covered_words = total_words = 0
    for doc_id in dict.fromkeys(c.document_id for c in checks):
        text = (docs[doc_id].text or "") if doc_id in docs else ""
        located = [(c.start_offset, c.end_offset) for c in checks if c.document_id == doc_id and c.start_offset is not None]
        doc_gaps, coverage = source_gaps(text, located, document_id=doc_id)  # type: ignore[arg-type]
        gaps += doc_gaps
        n = len(text.split())
        total_words += n
        covered_words += round((coverage or 0) * n)
    coverage = round(covered_words / total_words, 4) if total_words else None
    return FidelityReport(origin="+".join(origins) or "chunks", fragments=checks, gaps=gaps, summary=summarize(checks, gaps, coverage))


def assemble(state: dict, ctx) -> AnalysisResult:
    """Build and validate the final result from workflow state."""
    from csr_lab.extraction.verification import verification_counts

    options = ctx.options
    documents: list[InputDocument] = state["documents"]
    requirements: list[RequirementDraft] = state.get("requirements", [])
    mentions: list[MentionDraft] = state.get("mentions", [])
    fatal = state.get("fatal")

    merges = list(state.get("merge_decisions", []))
    if options.reference_merging.merge_spacing_variants:  # mentions added after the merge stage (graph audit)
        mentions = [m.model_copy(deep=True) for m in mentions]
        merges += merge_spacing_variants(mentions, documents)
    applies_to, from_other_customers = mention_scope(requirements, mentions)
    reqs = requirement_records([r for r in requirements if r.unit_kind == "chapter"], mentions, ctx.strategy.name, applies_to)
    passages = passage_records([r for r in requirements if r.unit_kind == "passage"], mentions, applies_to)
    kinds = {r.requirement_id: r.unit_kind for r in requirements} | {u: "saved" for u in ctx.saved_units}
    referenced = referenced_document_records(mentions, documents)
    assignments = state.get("issuer_assignments")
    documents, referenced = apply_issuers(documents, referenced, assignments or [])
    documents = annotate_structure(
        documents, requirements, mentions, mode=options.structure_links, names=ctx.sources.names, known=saved_documents(ctx.saved_graph)
    )
    conflicts_preview = conflict_records(state.get("conflicts", []), kinds=kinds)
    graph = build_graph(documents, reqs, referenced, conflicts_preview, passages)
    edge_ids = {e.relationship_id for e in graph.edges}
    conflicts = conflict_records(state.get("conflicts", []), edge_ids, kinds)
    if options.conflicts.precedence_classification:
        classify_precedence(conflicts, documents, reqs, requirements, ctx)
    if options.conflicts.issuer_tier_precedence and assignments is not None:
        classify_tiers(conflicts, documents, requirements, assignments, ctx)
    graph_report = validate_graph(graph)

    errors = [f"[{e.stage}] {e.message}" for e in state.get("errors", [])]
    if fatal:
        errors.insert(0, f"[fatal] {fatal}")
    if not graph_report.valid:
        errors.append(f"[graph] structural validation failed: {graph_report.model_dump(exclude_defaults=True)}")

    initial = state.get("initial_mentions", [])
    events = state.get("verification_events", [])
    verification = None
    if options.workflow == "staged":
        verification = ReferenceVerificationReport(
            enabled=options.verification.enabled,
            attempts_used=state.get("verification_attempts", 0),
            initial_mentions=[to_reference_mention(m) for m in initial],
            events=events,
            counts=verification_counts(initial, mentions, events) if options.verification.enabled else {},
        )

    stats = ctx.recorder.stats(
        ctx.config.llm.pricing.input_usd_per_million_tokens, ctx.config.llm.pricing.output_usd_per_million_tokens
    )
    stats.stage_seconds = state.get("stage_seconds", {})
    add_unit_costs(stats, documents, len(reqs))

    include_text = ctx.config.processing.include_source_text
    exported_docs = [d if include_text else d.model_copy(update={"text": None}) for d in documents]
    options_dump = options.model_dump(mode="json")
    analysis_id = "ANL-" + stable_hash(
        ctx.strategy.name,
        ctx.case_id,
        ctx.run_seed,
        json.dumps(options_dump, sort_keys=True),
        system_prompt.fingerprint(ctx.config.system_prompt),
        *[d.sha256 for d in documents],
        *([ctx.saved_graph_info["fingerprint"]] if ctx.saved_graph_info else []),
        length=16,
    )
    metadata = AnalysisMetadata(
        strategy=ctx.strategy.name,
        strategy_description=ctx.strategy.description,
        strategy_options=options_dump,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        package_version=package_version(),
        provider=ctx.provider.describe(),
        provider_is_mock=ctx.provider.is_mock,
        prompt_versions={**prompt_versions(), "system_prompt": system_prompt.fingerprint(ctx.config.system_prompt)},
        run_seed=ctx.run_seed,
        case_id=ctx.case_id,
        operational=stats,
        reference_verification=verification,
        conflict_candidates=[
            CandidatePairRecord(
                requirement_ids=list(c.requirement_ids),
                selectors=c.selectors,
                graph_derived=c.graph_derived,
                analyzed=c.analyzed,
            )
            for c in state.get("conflict_candidates", [])
        ],
        graph_decisions=state.get("graph_decisions", []),
        reference_merges=merges,
        input_fidelity=fidelity_report(state),
        saved_graph=ctx.saved_graph_info,
        llm_calls=list(ctx.recorder.calls),
        warnings=[*ctx.recorder.warnings, *state.get("warnings", [])],
        errors=errors,
    )
    status = "failed" if fatal else ("completed_with_errors" if errors else "completed")
    return AnalysisResult(
        analysis_id=analysis_id,
        status=status,  # type: ignore[arg-type]
        input_documents=exported_docs,
        requirements=reqs,
        document_passages=passages,
        referenced_documents=referenced,
        relationships=graph.edges,
        potential_conflicts=conflicts,
        issuers=issuer_report(graph, documents, assignments, state.get("new_issuers", []), ctx),
        coverage=_coverage(
            documents,
            state.get("segments", []),
            state.get("chunk_plan"),
            referenced,
            state.get("conflict_stats", {}),
            options.conflicts.enabled,
            len(conflicts),
            state.get("limitations", []),
            fatal,
            with_customer_specific(
                reference_coverage(documents, requirements, mentions, from_other_customers if options.customer_scoping != "off" else None),
                requirements, mentions, applies_to, documents, referenced, ctx, enabled=options.customer_scoping != "off" and assignments is not None,
            ),
            scope_coverage(requirements, ctx),
        ),
        metadata=metadata,
    )
