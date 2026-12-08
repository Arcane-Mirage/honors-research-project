"""src/csr_lab/schemas.py

Pydantic models for the exported analysis JSON and the gold-standard annotations.

Two groups of models live here:

* The **export schema** (``AnalysisResult`` and everything it contains). This is
  the integration contract with downstream consumers such as an industrial CSR
  evaluator. Bump ``SCHEMA_VERSION`` whenever it changes in a way consumers can see.
* The **ground-truth schema** (``CaseGold``). Gold files are written by the
  synthetic data generator and read only by the evaluator. Pipelines never see them.

Every strategy, including the single-pass baseline, must produce an
``AnalysisResult`` so all strategies are scored by the same code.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from csr_lab.extraction.fidelity import FidelityReport
from csr_lab.ids import document_family_id

# 0.2.0: revision-specific document IDs, content-based requirement IDs
# 0.3.0: input fidelity report, reference-merge decisions, per-stage cost (all additive)
# 0.4.0: one requirement per chapter; document_passages (documents without chapters);
#        conflicts may involve passages and saved-graph units (additive)
# 0.5.0: real-document support (additive): input title_source/aliases/running_lines, identifier_source
#        'registry', mention location, artifact_normalized evidence, coverage.references,
#        customer scope, chapter alignment edges, conflict precedence status
# 0.6.0: issuer groups (additive): issuer / issuer_source on input and referenced documents,
#        top-level `issuers` (groups, references between groups, how each document was classified)
# 0.7.0: Word and Excel input (additive): input format docx/xlsx, transcribed_pages, images, sheets,
#        form_purpose; title_source 'form'
# 0.8.0: clauses (additive): a chapter may be cut into its clauses (chunking.clause_split);
#        Requirement.title (the heading words); section_path holds the parent chapters and clauses
SCHEMA_VERSION = "0.8.0"
# Gold 0.2.0 plus optional fields, written only when a case uses them (so older gold files are
# unchanged): GoldReference.applies_to / location, GoldConflict.precedence / prevailing_document_id,
# CaseGold.chapter_links.
GOLD_SCHEMA_VERSION = "0.2.0"


class _Model(BaseModel):
    """Base model: unknown fields are errors, so schema drift is caught early."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class DocumentType(StrEnum):
    STANDARD = "standard"
    TECHNICAL_SPECIFICATION = "technical_specification"
    ENGINEERING_DRAWING = "engineering_drawing"
    PROCEDURE = "procedure"
    QUALITY_MANUAL = "quality_manual"
    CUSTOMER_SPECIFICATION = "customer_specification"
    FORM = "form"
    UNKNOWN = "unknown"


class ReferenceRelation(StrEnum):
    """How a requirement relates to a document it mentions.

    Every mention is a reference. The other values record an *explicit*
    qualifier stated in the source text; they are never inferred from
    revision numbers or dates.
    """

    REFERENCES = "references"
    EXCLUDES = "excludes"  # "X does not apply", "X shall not be used"
    SUPERSEDES = "supersedes"  # "this document supersedes X"
    DEPENDS_ON = "depends_on"  # "to be used in conjunction with X"
    TAKES_PRECEDENCE_OVER = "takes_precedence_over"  # "this document takes precedence over X"


class RelationshipType(StrEnum):
    CONTAINS = "contains"
    REFERENCES = "references"
    EXPLICITLY_EXCLUDES = "explicitly_excludes"
    EXPLICITLY_SUPERSEDES = "explicitly_supersedes"
    EXPLICITLY_DEPENDS_ON = "explicitly_depends_on"
    EXPLICITLY_TAKES_PRECEDENCE_OVER = "explicitly_takes_precedence_over"
    POTENTIALLY_CONFLICTS_WITH = "potentially_conflicts_with"
    # Document structure (relationships/builder.py):
    AMENDS = "amends"  # delta-document chapter -> same-numbered chapter of the base document it changes
    INHERITS_FROM = "inherits_from"  # delta-document chapter that only points to the base chapter (no own text)
    REFERENCES_CHAPTER = "references_chapter"  # requirement -> the chapter a reference names ('CVS10, Chapter 4.6')
    # Revision tracking (derived from document headers, never from requirement text):
    HAS_REVISION = "has_revision"  # document -> one revision of it
    SUPERSEDED_BY = "superseded_by"  # older revision -> newer revision; older requirement -> its newer version


RELATION_EDGE_TYPES: dict[ReferenceRelation, RelationshipType] = {
    ReferenceRelation.EXCLUDES: RelationshipType.EXPLICITLY_EXCLUDES,
    ReferenceRelation.SUPERSEDES: RelationshipType.EXPLICITLY_SUPERSEDES,
    ReferenceRelation.DEPENDS_ON: RelationshipType.EXPLICITLY_DEPENDS_ON,
    ReferenceRelation.TAKES_PRECEDENCE_OVER: RelationshipType.EXPLICITLY_TAKES_PRECEDENCE_OVER,
}


class ConflictType(StrEnum):
    CONTRADICTORY_OBLIGATION = "contradictory_obligation"
    NUMERIC_INCOMPATIBILITY = "numeric_incompatibility"
    TIMING_INCOMPATIBILITY = "timing_incompatibility"
    PROCESS_INCOMPATIBILITY = "process_incompatibility"
    POTENTIAL_PRECEDENCE_CONFLICT = "potential_precedence_conflict"
    APPLICABILITY_CONFLICT = "applicability_conflict"
    OTHER_OR_UNCERTAIN = "other_or_uncertain"


class MentionStatus(StrEnum):
    """Where a reference came from. Lets experiments separate stages."""

    FOUND_INITIALLY = "found_initially"
    ADDED_DURING_VERIFICATION = "added_during_verification"
    ADDED_BY_GRAPH_AUDIT = "added_by_graph_audit"


class ResolutionMethod(StrEnum):
    IDENTIFIER = "identifier"  # resolved from an explicit identifier in the text
    NAME_ALIAS = "name_alias"  # a document name resolved to a known identifier
    UNRESOLVED_NAME = "unresolved_name"  # a document name with no known identifier
    REGISTRY = "registry"  # a document name listed in documents.yaml (title or alias of an identifier)
    MERGED = "merged"  # renamed by the reference-merging stage (see metadata.reference_merges)


# Where a document's issuer came from (extraction/issuers.py): documents.yaml, the saved graph,
# the issuers' identifier patterns, or the model.
IssuerSource = Literal["registry", "saved_graph", "rules", "llm"]

# How a piece of quoted text was located in the extracted source text.
# artifact_normalized: found only when whitespace and dashes are ignored (PDF extraction artifacts).
TextMatch = Literal["exact", "whitespace_normalized", "artifact_normalized", "not_found", "not_checked"]


# ---------------------------------------------------------------------------
# Source traceability
# ---------------------------------------------------------------------------


class PageSpan(_Model):
    page_number: int = Field(ge=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)


class DocumentImage(_Model):
    """An image of an input document (``ingestion/images.py``), shown to the model with its chapter:
    a PDF figure with the chapters on its page, a Word figure with the chapter containing its
    position. Only metadata is stored; the bytes are read from the file when a prompt needs them."""

    image_id: str
    page_number: int | None = Field(default=None, ge=1, description="PDF: the page it is printed on")
    offset: int | None = Field(default=None, ge=0, description="Word: where it stands in the text (its '[image]' mark)")
    sha256: str
    width: int
    height: int
    mime: str


class SheetRow(_Model):
    """Where one spreadsheet row is in the rendered text (``ingestion/xlsx.py``)."""

    row: int = Field(ge=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    continues: bool = Field(default=False, description="an image-only row, or a table row without its key column: part of the row above")
    chapter: str | None = Field(default=None, description="clause number found in the row's cells ('4.3', '1.5.9')")
    title: str | None = Field(default=None, description="heading text after that clause number, when it reads as a heading")
    clauses: list[tuple[int, str, str | None]] = Field(
        default_factory=list, description="later clause headings inside the row's cells: (offset, clause number, title); each starts a unit"
    )


class SheetSpan(_Model):
    """One worksheet of an Excel workbook, as rendered into ``InputDocument.text`` (``ingestion/xlsx.py``).

    ``layout``: ``table`` (a header row and records below it), ``text`` (prose, e.g. a handbook
    chapter) or ``form`` (labels and empty fields)."""

    name: str
    layout: Literal["table", "text", "form"]
    header_row: int | None = Field(default=None, description="table: the worksheet row holding the column names")
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    rows: list[SheetRow] = Field(default_factory=list, exclude=True, description="row positions, for cutting units; not stored")


class SourceLocation(_Model):
    """Where something sits in the *extracted* text of an input document.

    Offsets are character offsets into ``InputDocument.text``. They are ``None``
    when the location could not be established; the pipeline never guesses.
    """

    source_document_id: str
    chapter: str | None = None
    section_path: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    match: TextMatch = "not_checked"

    @model_validator(mode="after")
    def _offsets_consistent(self) -> SourceLocation:
        if (self.start_offset is None) != (self.end_offset is None):
            raise ValueError("start_offset and end_offset must both be set or both be null")
        if self.start_offset is not None and self.end_offset < self.start_offset:  # type: ignore[operator]
            raise ValueError("end_offset must not be smaller than start_offset")
        return self


class Evidence(_Model):
    """A quotation from the source text that supports a claim.

    ``verified`` is True only when ``quoted_text`` was found in the extracted
    source text. Model explanations are never stored here.
    """

    source_document_id: str
    requirement_id: str | None = None
    quoted_text: str = Field(min_length=1)
    source_location: SourceLocation | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    verified: bool | None = None
    verification: TextMatch = "not_checked"
    repaired: bool = Field(
        default=False,
        description="True when a verification step replaced an unlocatable model quote with source text.",
    )

    @model_validator(mode="after")
    def _verified_has_offsets(self) -> Evidence:
        if (self.start_offset is None) != (self.end_offset is None):
            raise ValueError("start_offset and end_offset must both be set or both be null")
        if self.verified and self.start_offset is None:
            raise ValueError("verified evidence must carry source offsets")
        return self


# ---------------------------------------------------------------------------
# Input documents
# ---------------------------------------------------------------------------


class InputDocument(_Model):
    document_id: str
    canonical_identifier: str | None
    identifier_source: Literal["header", "filename", "manifest", "registry"]
    filename: str
    title: str | None = None
    title_source: Literal["explicit", "header", "registry", "running_line", "form"] | None = Field(
        default=None,
        description="Where the title came from; running_line: a repeated page header/footer; form: the name printed on a blank form, as the model read it.",
    )
    aliases: list[str] = Field(default_factory=list, description="Other names of the document (from documents.yaml).")
    running_lines: list[str] = Field(
        default_factory=list, description="PDF header/footer lines removed from the text (as first printed); kept as metadata."
    )
    follows_structure_of: str | None = Field(
        default=None, description="Identifier of the document whose chapter numbering this one follows (a delta document)."
    )
    structure_source: Literal["registry", "text"] | None = None
    structure_evidence: str | None = Field(default=None, description="The sentence that states the structure, when found in the text.")
    takes_precedence_over: list[str] = Field(default_factory=list, description="Identifiers this document takes precedence over (documents.yaml).")
    issuer: str | None = Field(default=None, description="Who issued the document (a customer, an industry body, a standards body, a government).")
    issuer_source: IssuerSource | None = None
    category: str | None = Field(
        default=None, description="Library folder the file is in, relative to the library ('TRATON/CVS'); a nested folder is a sub-category of its parent."
    )
    source_path: str | None = Field(default=None, description="Path of the file relative to the library.")
    revision: str | None = None
    effective_date: str | None = Field(default=None, description="As stated in the header; ISO dates are used to order revisions.")
    format: Literal["txt", "pdf", "json", "docx", "xlsx"]
    sha256: str
    char_count: int
    pages: list[PageSpan] = Field(default_factory=list)
    transcribed_pages: list[int] = Field(
        default_factory=list,
        description="Pages without a text layer (scans) whose text was transcribed from the page image by a vision model; "
        "their text is verbatim relative to that transcription, not to the PDF.",
    )
    images: list[DocumentImage] = Field(default_factory=list, description="Figures shown to the model with the chapters on their page.")
    sheets: list[SheetSpan] = Field(default_factory=list, description="Excel: the worksheets, in workbook order, and their layout.")
    form_purpose: str | None = Field(
        default=None, description="Excel workbook of blank forms only: what the form is for, as the model read it (ingestion/forms.py)."
    )
    file_path: str | None = Field(default=None, exclude=True, description="Absolute path of the loaded file, for reading images; not stored.")
    parse_status: Literal["ok", "partial", "unsupported", "failed"]
    warnings: list[str] = Field(default_factory=list)
    text: str | None = Field(
        default=None,
        description="Extracted text. Verbatim relative to the parser's output; offsets refer to it.",
    )


# ---------------------------------------------------------------------------
# Requirements and references
# ---------------------------------------------------------------------------


class CustomerBlock(_Model):
    """A part of a unit that applies only to the named customers (``ingestion/segmentation.py``, customer scoping).

    Offsets are absolute offsets into the document text."""

    start_offset: int
    end_offset: int
    customers: list[str]
    label: str = Field(description="The label as printed ('Scania/Navistar') or the chapter title.")
    applies_to_target: bool = Field(description="True when one of the supplier's customers is among the customers (false: only companies that are not customers).")


class ReferenceMention(_Model):
    """One occurrence of a document reference inside one requirement."""

    mention_id: str
    document_id: str
    raw_identifier: str
    relation: ReferenceRelation = ReferenceRelation.REFERENCES
    location: str | None = Field(default=None, description="Chapter/section of the referenced document the text points to ('4.6').")
    applies_to: list[str] = Field(
        default_factory=list, description="Customers whose labelled block holds this reference; empty: unlabelled text (every customer)."
    )
    evidence: Evidence
    status: MentionStatus
    resolution: ResolutionMethod
    verified: bool = Field(description="Passed the verification stage. False when no verification ran.")


class RequirementExtractionMetadata(_Model):
    strategy: str
    chunk_ids: list[str] = Field(default_factory=list)
    segment_ids: list[str] = Field(default_factory=list)
    verbatim_match: TextMatch = "not_checked"
    segmentation_confidence: Literal["high", "low", "not_segmented"] = "not_segmented"
    reference_analysis_status: Literal["verified", "unverified", "failed", "not_run"] = Field(
        description=(
            "'verified' + empty reference list means no explicit reference was found and the "
            "result was checked. 'unverified' means the extractor ran without verification. "
            "'failed' means reference analysis did not complete for this requirement."
        )
    )
    notes: list[str] = Field(default_factory=list)


class Requirement(_Model):
    requirement_id: str
    source_document_id: str
    chapter: str | None
    title: str | None = Field(default=None, description="The heading words after the chapter or clause number")
    requirement_text: str = Field(min_length=1)
    source_location: SourceLocation
    referenced_document_ids: list[str] = Field(default_factory=list)
    reference_mentions: list[ReferenceMention] = Field(default_factory=list)
    department: str | None = None
    department_status: Literal["deferred", "assigned"] = "deferred"
    customer_scope: list[CustomerBlock] = Field(
        default_factory=list, description="Labelled blocks of this chapter that apply only to some customers (customer_scoping tag/filter)."
    )
    extraction_metadata: RequirementExtractionMetadata

    @model_validator(mode="after")
    def _consistency(self) -> Requirement:
        if self.department_status == "deferred" and self.department is not None:
            raise ValueError("department must be null while department assignment is deferred")
        if len(set(self.referenced_document_ids)) != len(self.referenced_document_ids):
            raise ValueError("referenced_document_ids must not contain duplicates")
        mention_docs = {m.document_id for m in self.reference_mentions}
        if mention_docs != set(self.referenced_document_ids):
            raise ValueError("referenced_document_ids must match the documents in reference_mentions")
        return self


class DocumentPassage(_Model):
    """A passage of a document without chapters (a contract, a form ...).

    Analysed for references and conflicts like a chapter, but not a requirement: it has no
    requirement node in the graph. Its references and conflicts attach to its document.
    """

    passage_id: str
    source_document_id: str
    text: str = Field(min_length=1)
    source_location: SourceLocation
    referenced_document_ids: list[str] = Field(default_factory=list)
    reference_mentions: list[ReferenceMention] = Field(default_factory=list)
    reference_analysis_status: Literal["verified", "unverified", "failed", "not_run"] = "not_run"

    @model_validator(mode="after")
    def _consistency(self) -> DocumentPassage:
        if {m.document_id for m in self.reference_mentions} != set(self.referenced_document_ids):
            raise ValueError("referenced_document_ids must match the documents in reference_mentions")
        return self


class ReferencedDocument(_Model):
    document_id: str
    raw_identifiers: list[str]
    canonical_identifier: str | None
    document_name: str | None = None
    revision: str | None = None
    document_type: DocumentType = DocumentType.UNKNOWN
    issuer: str | None = None
    issuer_source: IssuerSource | None = None
    content_available: bool
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Relationship graph edges and conflicts
# ---------------------------------------------------------------------------


class Relationship(_Model):
    relationship_id: str
    source_node_id: str
    target_node_id: str
    relationship_type: RelationshipType
    evidence: list[Evidence] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="origin: document_structure | extraction | aggregation | analysis. "
        "analytical_hypothesis: true for generated (not source-stated) relationships.",
    )


class PotentialConflict(_Model):
    """Two units whose obligations may be incompatible. A unit is a requirement of this result,
    a passage of this result, or a requirement/passage already in the saved graph."""

    conflict_id: str
    related_requirement_ids: list[str] = Field(default_factory=list)
    related_passage_ids: list[str] = Field(default_factory=list)
    related_saved_ids: list[str] = Field(
        default_factory=list, description="Units that live in the saved graph (from earlier analyses), by node or passage ID."
    )
    related_document_ids: list[str] = Field(default_factory=list)
    related_relationship_ids: list[str] = Field(default_factory=list)
    conflict_type: ConflictType
    description: str
    evidence: list[Evidence] = Field(default_factory=list)
    # Deliberately a single-value Literal: the system never marks a conflict resolved.
    review_status: Literal["requires_human_review"] = "requires_human_review"
    reason_for_review: str
    assessment: Literal["apparent_incompatibility", "ambiguous"] = "apparent_incompatibility"
    detection_methods: list[str] = Field(default_factory=list)
    evidence_valid: bool | None = None
    precedence_status: Literal["resolved_by_precedence", "mutual_precedence_claims", "unresolved", "not_assessed"] = Field(
        default="not_assessed",
        description="resolved_by_precedence: a stated precedence decides which text prevails (still for human review).",
    )
    prevailing_document_id: str | None = Field(default=None, description="With resolved_by_precedence: the document whose text prevails.")
    precedence_basis: list[str] = Field(default_factory=list, description="The precedence statements used (documents.yaml or quoted text).")
    # Implied by the issuers' tiers (issuers.tier_order), never stated in the documents: kept apart from
    # precedence_status so a reader can always tell a stated precedence from an implied one.
    issuer_tier_status: Literal["implied_by_issuer_tier", "same_tier", "not_assessed"] = Field(
        default="not_assessed",
        description="implied_by_issuer_tier: the two documents' issuers are in different tiers (law > customer > industry "
        "standard); an implication for review, not a statement of the documents. not_assessed: an issuer or tier is unknown.",
    )
    issuer_tier_prevailing_document_id: str | None = Field(default=None, description="With implied_by_issuer_tier: the document of the higher tier.")
    issuer_tier_basis: list[str] = Field(default_factory=list, description="Each side's document, issuer and tier.")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _two_distinct_units(self) -> PotentialConflict:
        units = self.unit_ids
        if len(set(units)) != len(units) or len(units) < 2:
            raise ValueError("a conflict needs at least two distinct units")
        return self

    @property
    def unit_ids(self) -> list[str]:
        return [*self.related_requirement_ids, *self.related_passage_ids, *self.related_saved_ids]


# ---------------------------------------------------------------------------
# Coverage: what was and was not examined
# ---------------------------------------------------------------------------


class DocumentCoverage(_Model):
    document_id: str
    status: Literal["analyzed", "partially_analyzed", "unsupported", "failed"]
    chars_total: int
    chars_processed: int
    segments_total: int
    segments_processed: int
    notes: list[str] = Field(default_factory=list)


class ReferencedDocumentCoverage(_Model):
    document_id: str
    content_available: bool
    conflict_analysis_status: Literal["examined", "not_examined_source_unavailable"]


class CoverageLimitation(_Model):
    kind: Literal[
        "unavailable_referenced_document",
        "unparsed_section",
        "unresolved_identifier",
        "truncated_input",
        "unsupported_input",
        "llm_call_failed",
        "conflict_analysis_incomplete",
        "segmentation_uncertain",
        "oversized_segment",
    ]
    message: str
    document_id: str | None = None
    requirement_id: str | None = None
    chunk_id: str | None = None


class ConflictCoverage(_Model):
    status: Literal["completed", "partial", "disabled", "failed"]
    outcome: Literal[
        "potential_conflicts_found",
        "no_conflicts_detected_in_available_text",
        "not_examined",
    ]
    candidate_pairs: int = 0
    pairs_analyzed: int = 0
    pairs_failed: int = 0
    total_possible_pairs: int = 0
    notes: list[str] = Field(default_factory=list)


class CustomerSpecificMention(_Model):
    """A reference in unlabelled text to a document of a customer's issuer that is not the citing
    document's issuer: the paragraph may be missing a customer label ('MAN: ...'). A hint for review."""

    mention_id: str
    unit_id: str = Field(description="The requirement or passage holding the reference.")
    cited_document_id: str
    cited_issuer: str
    customers: list[str] = Field(description="The cited issuer's customers: whom the paragraph may really be for.")
    quoted_text: str


class ReferenceCoverage(_Model):
    """How the result's references are resolved. Needs no gold, so it works on real documents."""

    mentions: int = Field(0, description="Active reference mentions (requirements and passages).")
    to_input_documents: int = Field(0, description="Mentions that resolve to a document of this analysis (or a revision of one).")
    self_references: int = Field(0, description="... of which point at the mentioning unit's own document.")
    input_resolution_rate: float | None = Field(None, description="to_input_documents / mentions.")
    to_identified_documents: int = Field(0, description="Mentions with an identifier (not a bare name).")
    name_only: int = Field(0, description="Mentions left as a bare name (no identifier could be resolved).")
    with_location: int = Field(0, description="Mentions that name a chapter/section of the referenced document.")
    by_resolution: dict[str, int] = Field(default_factory=dict, description="Mentions per ResolutionMethod.")
    evidence_matches: dict[str, int] = Field(
        default_factory=dict, description="Mention evidence per match kind (exact, whitespace_normalized, artifact_normalized, not_found ...)."
    )
    customer_specific_unlabelled: int | None = Field(
        None,
        description="References in unlabelled text of a document that uses customer labels, to a document of a customer's issuer "
        "other than the citing document's issuer (possible missed label). None: customer scoping or issuer classification off.",
    )
    customer_specific_mentions: list[CustomerSpecificMention] = Field(default_factory=list)
    from_other_customer_blocks: int | None = Field(
        None, description="Mentions inside blocks that apply only to companies that are not customers (None: customer scoping off)."
    )


class CustomerScopeCoverage(_Model):
    mode: Literal["off", "tag", "filter"] = "off"
    target: str | None = Field(default=None, description="The supplier's customers, comma-separated (all treated alike).")
    units_with_blocks: int = 0
    blocks: int = 0
    other_customer_blocks: int = Field(0, description="Blocks that apply only to companies that are not customers (system_prompt.non_customer_names).")
    chars_hidden: int = Field(0, description="Characters of non-customer blocks the model did not see (filter mode).")


class Coverage(_Model):
    documents: list[DocumentCoverage] = Field(default_factory=list)
    references: ReferenceCoverage = Field(default_factory=ReferenceCoverage)
    customer_scope: CustomerScopeCoverage = Field(default_factory=CustomerScopeCoverage)
    referenced_documents: list[ReferencedDocumentCoverage] = Field(default_factory=list)
    unresolved_identifiers: list[str] = Field(default_factory=list)
    conflict_analysis: ConflictCoverage
    limitations: list[CoverageLimitation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------


class StageCost(_Model):
    """Model usage of one pipeline stage."""

    calls: int = 0
    failed_calls: int = 0
    input_chars: int = 0
    output_chars: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_tokens: int = Field(0, description="input+output tokens; reported counts when available, else characters / 4")


class OperationalStats(_Model):
    """Cost and effort measures. ``None`` means not measurable, never zero-filled."""

    total_seconds: float | None = None
    stage_seconds: dict[str, float] = Field(default_factory=dict)
    llm_calls: int = 0
    llm_failed_calls: int = 0
    json_validation_failures: int = 0
    retries: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    input_chars: int = 0
    output_chars: int = 0
    estimated_cost_usd: float | None = None
    graph_informed_calls: int = 0
    # Per-stage and per-unit cost (for comparing pipelines of different shapes).
    stage_costs: dict[str, StageCost] = Field(default_factory=dict)
    token_source: Literal["reported", "estimated_from_chars", "none"] = "none"
    estimated_tokens: int = Field(0, description="Total input+output tokens (reported, or characters / 4 when the server reports none).")
    pages: float | None = Field(default=None, description="PDF pages; for text input, characters / 3000 (see pages_source).")
    pages_source: Literal["pdf", "estimated", "mixed", "none"] = "none"
    requirements: int = Field(0, description="Requirement units in the result (the denominator of the per-requirement figures).")
    calls_per_page: float | None = None
    tokens_per_page: float | None = None
    calls_per_requirement: float | None = None
    tokens_per_requirement: float | None = None


class LLMCallSummary(_Model):
    call_id: str
    stage: str
    task: str
    prompt_version: str
    success: bool
    attempts: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    input_chars: int
    output_chars: int
    latency_seconds: float
    graph_informed: bool = False
    images: int = Field(default=0, description="Images sent with the prompt.")
    errors: list[str] = Field(default_factory=list)


class VerificationEvent(_Model):
    requirement_id: str
    raw_identifier: str
    action: Literal[
        "kept",
        "rejected",
        "added",
        "merged_duplicate",
        "evidence_repaired",
        "flagged_near_duplicate",
        "candidate_rejected",
        "candidate_unresolved",
        "resolved_by_alias",
    ]
    reason: str
    attempt: int = 0
    mention_id: str | None = None


class ReferenceVerificationReport(_Model):
    """Initial predictions are kept next to the verified ones for analysis."""

    enabled: bool
    attempts_used: int = 0
    initial_mentions: list[ReferenceMention] = Field(default_factory=list)
    events: list[VerificationEvent] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)


class CandidatePairRecord(_Model):
    requirement_ids: list[str] = Field(min_length=2, max_length=2)
    selectors: list[str]
    graph_derived: bool = False
    analyzed: bool = False


class GraphDecision(_Model):
    """A processing decision that used the relationship graph (graph_assisted only)."""

    decision_type: Literal[
        "alias_resolved",
        "audit_candidate",
        "conflict_candidate_added",
        "context_retrieved",
        "rule_flagged_conflict",
        "saved_graph_conflict_check",
    ]
    detail: str
    node_ids: list[str] = Field(default_factory=list)


class ReferenceMergeDecision(_Model):
    """One grouping decision of the reference-merging stage."""

    method: Literal["llm", "hybrid", "spacing"]
    members: list[str] = Field(description="Reference labels (as extracted) the decision covers.")
    canonical: str = Field(description="Label the members were renamed to.")
    applied: bool
    reason: str = ""
    mention_ids: list[str] = Field(default_factory=list)


class AnalysisMetadata(_Model):
    strategy: str
    strategy_description: str = ""
    strategy_options: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    package_version: str
    provider: dict[str, Any] = Field(default_factory=dict)
    provider_is_mock: bool
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    run_seed: int | None = None
    case_id: str | None = None
    operational: OperationalStats = Field(default_factory=OperationalStats)
    reference_verification: ReferenceVerificationReport | None = None
    conflict_candidates: list[CandidatePairRecord] = Field(default_factory=list)
    graph_decisions: list[GraphDecision] = Field(default_factory=list)
    reference_merges: list[ReferenceMergeDecision] = Field(default_factory=list)
    input_fidelity: FidelityReport | None = Field(
        default=None,
        description="How model-made chunks matched the source text (llm_chunked strategies).",
    )
    saved_graph: dict[str, Any] | None = Field(
        default=None,
        description="Set when a graph-assisted run started from a saved (persistent) graph: its path, fingerprint and size.",
    )
    llm_calls: list[LLMCallSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Issuer groups
# ---------------------------------------------------------------------------


class IssuerAssignment(_Model):
    """How one document (all its revisions) got its issuer."""

    document_id: str = Field(description="The document (family) node, e.g. DOC-CVS10.")
    document_ids: list[str] = Field(default_factory=list, description="Every node of the document in this result (revisions included).")
    issuer: str | None = Field(default=None, description="None: not identified.")
    source: IssuerSource | None = None
    new_issuer: bool = Field(default=False, description="The model named an issuer that was not in the known list.")
    model_answer: str | None = Field(default=None, description="The model's answer as written, when it differs from `issuer`.")


class IssuerGroup(_Model):
    issuer: str
    known: bool = Field(description="True: from issuers.known in the config; false: added by the model or documents.yaml.")
    document_ids: list[str] = Field(default_factory=list, description="Document (family) nodes issued by it.")
    input_document_ids: list[str] = Field(default_factory=list, description="... of which were analysed in this run.")


class IssuerLink(_Model):
    """Documents of one issuer that refer to documents of another (from document-to-document references)."""

    source_issuer: str = Field(description="'unknown' for documents whose issuer was not identified.")
    target_issuer: str
    document_pairs: int = Field(description="Distinct (citing document, cited document) pairs.")
    examples: list[list[str]] = Field(default_factory=list, description="Up to five [citing, cited] document IDs.")


class IssuerReport(_Model):
    enabled: bool = False
    method: Literal["llm", "hybrid", "rules"] | None = None
    known_issuers: list[str] = Field(default_factory=list, description="The issuers offered to the model, in order.")
    new_issuers: list[str] = Field(default_factory=list, description="Issuers the model added in this run.")
    groups: list[IssuerGroup] = Field(default_factory=list)
    links: list[IssuerLink] = Field(default_factory=list, description="References between different issuers (cross-group).")
    unclassified_document_ids: list[str] = Field(default_factory=list)
    by_source: dict[str, int] = Field(default_factory=dict, description="Documents per IssuerSource ('none': not identified).")
    assignments: list[IssuerAssignment] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level result
# ---------------------------------------------------------------------------


class AnalysisResult(_Model):
    schema_version: str = SCHEMA_VERSION
    analysis_id: str
    status: Literal["completed", "completed_with_errors", "failed"]
    input_documents: list[InputDocument]
    requirements: list[Requirement] = Field(default_factory=list)
    document_passages: list[DocumentPassage] = Field(default_factory=list)
    referenced_documents: list[ReferencedDocument] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    potential_conflicts: list[PotentialConflict] = Field(default_factory=list)
    issuers: IssuerReport = Field(default_factory=IssuerReport)
    coverage: Coverage
    metadata: AnalysisMetadata

    @model_validator(mode="after")
    def _referential_integrity(self) -> AnalysisResult:
        req_ids = [r.requirement_id for r in self.requirements]
        if len(set(req_ids)) != len(req_ids):
            raise ValueError("requirement_id values must be unique")
        doc_ids = [d.document_id for d in self.referenced_documents]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("referenced document_id values must be unique")
        known_docs = set(doc_ids)
        for unit in [*self.requirements, *self.document_passages]:
            missing = set(unit.referenced_document_ids) - known_docs
            if missing:
                unit_id = getattr(unit, "requirement_id", None) or unit.passage_id
                raise ValueError(f"{unit_id} references unknown documents: {sorted(missing)}")
        known_reqs = set(req_ids)
        known_passages = {p.passage_id for p in self.document_passages}
        for conflict in self.potential_conflicts:
            missing = (set(conflict.related_requirement_ids) - known_reqs) | (set(conflict.related_passage_ids) - known_passages)
            if missing:
                raise ValueError(f"{conflict.conflict_id} names unknown requirements or passages: {sorted(missing)}")
        node_ids = known_reqs | known_docs | {d.document_id for d in self.input_documents}
        # Document-level nodes of provided revisions ('DOC-X' for 'DOC-X-REV-D').
        node_ids |= {document_family_id(d.canonical_identifier) for d in self.input_documents if d.canonical_identifier}
        for rel in self.relationships:
            if rel.source_node_id not in node_ids or rel.target_node_id not in node_ids:
                raise ValueError(f"{rel.relationship_id} has an endpoint that is not a known node")
        return self


# ---------------------------------------------------------------------------
# Ground truth (evaluator-only)
# ---------------------------------------------------------------------------


def _unset(value: Any) -> bool:
    return value is None or value == []


class GoldReference(_Model):
    canonical_identifier: str
    revision: str | None = None
    mention_text: str = Field(description="Exact substring of the requirement text that names the document.")
    relation: ReferenceRelation = ReferenceRelation.REFERENCES
    resolution: Literal["identifier", "name_alias"] = "identifier"
    applies_to: list[str] = Field(
        default_factory=list,
        exclude_if=_unset,
        description="The reference sits in a block labelled for these customers only ('MAN: ...'); empty: every customer. "
        "With evaluation.customer set, a reference for other customers is not expected (predicting it is an 'other_customer' error).",
    )
    location: str | None = Field(default=None, exclude_if=_unset, description="Chapter of the referenced document the text names ('4.6').")


class GoldRequirement(_Model):
    gold_id: str
    source_document_id: str
    chapter: str
    requirement_text: str
    start_offset: int
    end_offset: int
    references: list[GoldReference] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class GoldEvidence(_Model):
    requirement_id: str
    quoted_text: str


class GoldConflict(_Model):
    gold_conflict_id: str
    requirement_ids: list[str] = Field(min_length=2, max_length=2)
    conflict_type: ConflictType
    category: Literal["conflict", "ambiguous"] = "conflict"
    cross_document: bool = False
    evidence: list[GoldEvidence] = Field(default_factory=list)
    note: str = ""
    precedence: Literal["resolved_by_precedence", "mutual_precedence_claims", "unresolved"] | None = Field(
        default=None, exclude_if=_unset, description="What the documents' stated precedence says about this conflict (None: not annotated)."
    )
    prevailing_document_id: str | None = Field(default=None, exclude_if=_unset)


class GoldChapterLink(_Model):
    """A structure edge between two gold requirements (relationships/builder.py, structure_edges)."""

    source: str
    target: str
    kind: Literal["inherits_from", "amends", "references_chapter"]


class GoldPair(_Model):
    requirement_ids: list[str] = Field(min_length=2, max_length=2)
    note: str = ""


class GoldInputDocument(_Model):
    document_id: str
    canonical_identifier: str
    filename: str
    title: str
    revision: str | None = None


class GoldReferencedDocument(_Model):
    canonical_identifier: str
    revision: str | None = None
    content_available: bool
    document_type: DocumentType = DocumentType.UNKNOWN


class CaseGold(_Model):
    schema_version: str = GOLD_SCHEMA_VERSION
    dataset_name: str
    dataset_version: str
    case_id: str
    split: Literal["dev", "heldout"]
    description: str
    documents: list[GoldInputDocument]
    graph_documents: list[GoldInputDocument] = Field(
        default_factory=list,
        description="Documents already in the saved graph, not in the case input. Their requirements stay in "
        "`requirements` so conflicts with them can be scored; requirement and reference scores ignore them.",
    )
    requirements: list[GoldRequirement]
    referenced_documents: list[GoldReferencedDocument]
    conflicts: list[GoldConflict] = Field(default_factory=list)
    non_conflicting_pairs: list[GoldPair] = Field(
        default_factory=list,
        description="Hard negatives: related requirements that should NOT be flagged.",
    )
    chapter_links: list[GoldChapterLink] = Field(default_factory=list, exclude_if=_unset)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ids_known(self) -> CaseGold:
        ids = {r.gold_id for r in self.requirements}
        for link in self.chapter_links:
            if not {link.source, link.target} <= ids:
                raise ValueError(f"chapter link {link.source} -> {link.target} names unknown requirements")
        for c in self.conflicts:
            if not set(c.requirement_ids) <= ids:
                raise ValueError(f"gold conflict {c.gold_conflict_id} names unknown requirements")
        for p in self.non_conflicting_pairs:
            if not set(p.requirement_ids) <= ids:
                raise ValueError("non_conflicting_pairs names unknown requirements")
        return self
