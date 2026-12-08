"""src/csr_lab/config.py

Typed configuration loaded from YAML files and environment variables.

All experimental knobs live here so a run's full configuration can be stored
with its results. ``PipelineOptions`` holds the per-strategy settings; the
strategy registry (``csr_lab.pipelines.registry``) defines named presets.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_EXPERIMENTS_PATH = PROJECT_ROOT / "configs" / "experiments.yaml"
DEFAULT_LLMS_PATH = PROJECT_ROOT / "configs" / "llms.yaml"
# Your own settings, git-ignored: configs/default.local.yaml and configs/llms.local.yaml are laid over
# the files of the same name.
USE_LOCAL_FILES = True
LLM_ENV_VAR = "CSR_LAB_LLM"  # names the default LLM profile; wins over `default:` in llms.yaml
AUTO_MODEL = "auto"  # model name meaning "ask the server which model is loaded"
# Used when no folder is given (command line or `input:`): the synthetic demo documents, built into
# their own graph so they never mix with a graph of real documents.
DEMO_DOCUMENTS = "data/synthetic/pdf/documents"
DEMO_GRAPH = "graphs/demo.json"


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------


class MockSettings(_Settings):
    """Error injection for the offline mock model.

    The mock applies these rates per *task* (for example per reference mention),
    never per strategy, so it cannot favour one strategy by design. Each model
    "look" is an independent seeded draw.
    """

    reference_miss_rate: float = Field(default=0.15, ge=0, le=1)
    hallucination_rate: float = Field(default=0.08, ge=0, le=1)
    quote_paraphrase_rate: float = Field(default=0.10, ge=0, le=1)
    conflict_miss_rate: float = Field(default=0.20, ge=0, le=1)
    conflict_false_positive_rate: float = Field(default=0.05, ge=0, le=1)
    invalid_json_rate: float = Field(default=0.0, ge=0, le=1)
    # Reference merging (tasks: reference_merging, reference_alias_check).
    merge_confusion_rate: float = Field(default=0.3, ge=0, le=1, description="two similar identifiers merged as one document")
    merge_revision_drop_rate: float = Field(default=0.5, ge=0, le=1, description="revision variants merged under one name without the revision")
    merge_alias_miss_rate: float = Field(default=0.2, ge=0, le=1, description="a document name not linked to its identifier")
    quote_cleanup_rate: float = Field(
        default=0.8, ge=0, le=1,
        description="quotes in which the mock repairs PDF artifacts as a real model does: a split-off letter "
        "('s upplier' -> 'supplier') and line-end hyphenation ('require-\\nments' -> 'requirements')",
    )
    seed: int = 0


class PricingSettings(_Settings):
    input_usd_per_million_tokens: float | None = None
    output_usd_per_million_tokens: float | None = None


class AuthSettings(_Settings):
    """How requests are authenticated. The default sends ``Authorization: Bearer <$api_key_env>``.

    * ``env``: the value of the ``api_key_env`` variable, sent as ``{header}: {scheme} {key}``.
      Azure OpenAI key auth: ``header: api-key``, ``scheme: null``.
    * ``command``: run ``command`` and send its standard output as the token (cached for
      ``refresh_seconds``), e.g. ``az account get-access-token --resource
      https://cognitiveservices.azure.com --query accessToken -o tsv``.
    * ``azure_identity``: Microsoft Entra ID token from ``azure.identity.DefaultAzureCredential``
      for ``scope`` (needs ``pip install azure-identity``; not a dependency of this package).
    * ``none``: no credentials (local servers).
    """

    method: Literal["env", "command", "azure_identity", "none"] = "env"
    header: str = "Authorization"
    scheme: str | None = "Bearer"
    command: list[str] | str | None = None
    scope: str = "https://cognitiveservices.azure.com/.default"
    refresh_seconds: float = Field(default=2700, ge=0)


class LLMSettings(_Settings):
    provider: Literal["mock", "openai_compatible"] = "mock"
    model: str = "mock-heuristic-v1"
    base_url: str | None = None
    api_key_env: str | None = "OPENAI_API_KEY"
    auth: AuthSettings = Field(default_factory=AuthSettings)
    chat_path: str = Field(default="/chat/completions", description="Appended to base_url.")
    query_params: dict[str, str] = Field(default_factory=dict, description="e.g. {api-version: 2024-10-21} for Azure OpenAI deployment URLs")
    temperature: float | None = 0.0
    max_output_tokens: int | None = 4096
    max_tokens_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    timeout_seconds: float = 120.0
    max_transport_retries: int = Field(default=2, ge=0)
    retry_backoff_seconds: float = Field(default=2.0, ge=0)
    max_validation_retries: int = Field(default=2, ge=0)
    seed: int | None = 1234
    send_seed: bool = True
    structured_output: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    fallback_to_prompt_mode: bool = True
    max_concurrency: int = Field(default=1, ge=1)
    vision: bool = Field(
        default=False,
        description="The model accepts images (OpenAI-style image_url parts). Needed for processing.images; "
        "without it no image is ever sent, so a text-only model is never sent one.",
    )
    extra_body: dict[str, Any] = Field(default_factory=dict)
    pricing: PricingSettings = Field(default_factory=PricingSettings)
    max_run_tokens: int | None = Field(
        default=None, ge=1,
        description="Stop making model calls once a run has used this many tokens (input + output). Calls already under way "
        "finish, so a run can go slightly over. What was not analysed is recorded as failed, and can be retried.",
    )
    mock: MockSettings = Field(default_factory=MockSettings)

    def connection_problems(self) -> list[str]:
        """What must be filled in before this profile may be used: placeholders left in the profile
        (a document must never go to somebody else's address) and a missing key."""
        if self.provider == "mock":
            return []
        problems = [f"{name} is still a placeholder ({value})" for name, value in (("base_url", self.base_url), ("model", self.model)) if value and ("REPLACE" in value or "YOUR-" in value)]
        if self.auth.method == "env" and self.auth.header != "Authorization" and self.api_key() is None:
            problems.append(f"{self.api_key_env} is not set in .env")
        return problems

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env) or None

    def public_dict(self) -> dict[str, Any]:
        """Settings safe to store with results (no secrets)."""
        data = self.model_dump(mode="json")
        data["api_key_present"] = self.api_key() is not None
        if isinstance(data["auth"].get("command"), (list, str)):
            data["auth"]["command"] = "(set)"
        return data


# ---------------------------------------------------------------------------
# Processing and pipeline settings
# ---------------------------------------------------------------------------


class ImageSettings(_Settings):
    """Images of PDF input (``ingestion/images.py``, ``ingestion/transcription.py``). Both need a
    model with ``llm.vision: true`` and ``pip install pillow``.

    * ``scanned_pages``: ``transcribe`` sends each page without a text layer (a scan) to the model
      as an image and uses the transcription as the page's text, when the document is loaded.
      Transcriptions are cached by file content, model and prompt (``transcription_cache``), so
      every strategy and every later run sees the same text. ``skip``: such pages are not analysed.
    * ``chapter_figures``: show the figures on a chapter's pages to the model with that chapter
      (single-pass, reference extraction and conflict analysis), as context for what the chapter
      says. Quotes must still come from the text. Small images (``min_pixels``) and images printed
      on many pages (logos, ``repeated_min_share``) are left out.
    """

    scanned_pages: Literal["skip", "transcribe"] = "skip"
    chapter_figures: bool = False
    render_dpi: int = Field(default=150, ge=50, le=600, description="page renders for transcription (with pymupdf; else the page's scan image is used)")
    max_side: int = Field(default=1600, ge=256, description="images are scaled down to at most this many pixels on the longer side")
    min_pixels: int = Field(default=120, ge=1, description="figures smaller than this on either side are left out (icons, bullets)")
    repeated_min_share: float = Field(default=0.5, gt=0, le=1, description="a figure on at least this share of pages (2 or more) is page furniture")
    max_per_call: int = Field(default=4, ge=0, description="most figures sent with one model call; the rest are named in a note")
    transcription_cache: str = "outputs/cache/transcriptions"


class SpreadsheetSettings(_Settings):
    """Excel workbooks (``ingestion/xlsx.py``, ``ingestion/forms.py``).

    * ``form_purpose``: a workbook of blank forms only is sent to the model once, when it is
      loaded, to say what the form is for (``InputDocument.form_purpose``, shown on its graph
      node). Cached by file content, model and prompt (``purpose_cache``).
    """

    form_purpose: bool = True
    form_max_chars: int = Field(default=40_000, ge=1000, description="most characters of a form sent to the model")
    purpose_cache: str = "outputs/cache/form_purposes"


class ProcessingSettings(_Settings):
    """Input preparation. Shared by every strategy in an experiment."""

    max_document_chars: int = Field(default=200_000, ge=1000)
    chunk_max_chars: int = Field(default=24_000, ge=500)
    chunk_overlap_segments: int = Field(default=1, ge=0)
    include_source_text: bool = True
    pdf_min_chars_per_page: int = 20
    pdf_backend: Literal["pypdf", "pypdf_layout", "pymupdf"] = Field(
        default="pypdf", description="pypdf_layout keeps column positions; pymupdf needs `pip install pymupdf`."
    )
    pdf_strip_repeated_lines: bool = Field(
        default=False, description="Remove header/footer lines that repeat at the top or bottom of many pages."
    )
    pdf_repeated_line_min_share: float = Field(default=0.5, gt=0, le=1, description="Share of pages a line must appear on to count as a header/footer.")
    images: ImageSettings = Field(default_factory=ImageSettings)
    spreadsheets: SpreadsheetSettings = Field(default_factory=SpreadsheetSettings)
    document_registry: bool = Field(
        default=True,
        description="read documents.yaml next to the input files (identifiers, titles, aliases; ingestion/loader.py)",
    )
    name_aliases: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Other spellings of words in document names, {preferred: [aliases]}, e.g. {Formel Q: [Formula Q]}: "
        "names are compared with the aliases replaced (extraction/normalization.py)",
    )
    grounding_artifact_match: bool = Field(
        default=True,
        description="Quotes that differ from the source only by spaces and dashes ('s upplier', 'require-\\nments') "
        "still count as found (match kind artifact_normalized). False: whitespace differences only.",
    )

    @field_validator("name_aliases")
    @classmethod
    def _aliases_unambiguous(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        from csr_lab.extraction.normalization import name_alias_table  # lazy: normalization imports schemas

        name_alias_table(value)  # raises ValueError for an ambiguous or chained alias
        return value


class VerificationSettings(_Settings):
    enabled: bool = False
    audit_enabled: bool = True
    max_attempts: int = Field(default=2, ge=0)
    max_candidates_per_requirement: int = Field(default=8, ge=1)
    repair_evidence: bool = True
    reject_distractors: bool = True


class ConflictSettings(_Settings):
    enabled: bool = True
    all_pairs_max: int = Field(
        default=400,
        ge=0,
        description="Compare every pair when the pair count is at most this; otherwise select candidates.",
    )
    pairs_per_call: int = Field(default=8, ge=1)
    attribute_min_score: float = Field(default=0.12, ge=0)
    max_candidate_pairs: int = Field(default=400, ge=1)
    validate_evidence: bool = False
    precedence_classification: bool = Field(
        default=True, description="label each conflict resolved_by_precedence / mutual_precedence_claims / unresolved from stated precedence"
    )
    issuer_tier_precedence: bool = Field(
        default=True,
        description="also label which side the issuers' tiers would favour (issuers.tier_order, e.g. law > customer > industry "
        "standard); kept apart from stated precedence: an implication, never stated in the documents",
    )


class GraphSettings(_Settings):
    """Graph-informed processing. Only strategies with ``enabled: true`` may use the graph."""

    enabled: bool = False
    alias_resolution: bool = True
    reference_audit: bool = True
    candidate_selection: bool = True
    context_retrieval: bool = True
    applicability_rules: bool = True
    precedence_rules: bool = True
    structure_candidates: bool = Field(
        default=True, description="conflict candidates from amends edges (delta chapters) and references_chapter edges"
    )
    related_document_hops: int = Field(default=1, ge=0)
    max_context_items: int = Field(default=6, ge=0)
    context_format: Literal["sentences", "triples", "json", "ids"] = Field(
        default="sentences",
        description=(
            "How graph context is shown to the conflict model: plain sentences, 'subject | relation | object' "
            "triples, JSON objects, or 'ids' (the original rendering with raw requirement IDs and relation codes)."
        ),
    )
    max_shared_reference_fanout: int = Field(default=8, ge=2)
    use_saved: bool = Field(default=True, description="use a saved graph when the run is given one (False: analyse alone, the A/B arm)")
    saved_conflicts: bool = Field(
        default=True,
        description="with a saved graph: also check the new units against units already in the graph "
        "(documents linked by references), so adding a document finds conflicts with earlier ones",
    )
    saved_max_pairs: int = Field(default=200, ge=0, description="saved-graph conflict check: most pairs sent to the model")
    saved_min_score: float = Field(default=0.08, ge=0, description="saved-graph conflict check: least topic overlap of a linked pair")
    saved_same_issuer: bool = Field(
        default=False,
        description="saved-graph conflict check: also pair new units with saved units of documents from the same issuer "
        "(a new CVS revision against every stored TRATON document), not only with documents linked by references",
    )


class ChunkingSettings(_Settings):
    """What the analysed units are. Every unit is one requirement.

    * ``method``: ``chapter`` (default) cuts each document at its chapter headings
      (``ingestion/chapters.py``); ``llm`` asks the model to split word-count batches into
      semantic chunks (the industry approach, for the ``llm_chunked`` baselines).
    * ``repair`` (llm): ``source_slice`` replaces a chunk whose wording differs from the
      source with the source text it was aligned to; ``none`` analyses the chunk as given.
    * ``clause_split`` (chapter): every chapter is then cut into its clauses. The model names the
      heading lines; the cutting is done locally, so unit text stays an exact source slice.
    """

    method: Literal["chapter", "llm"] = "chapter"
    chapter_use_toc: bool = Field(default=True, description="take the chapter list from the table of contents when there is one")
    chapter_toc_fallback: bool = Field(
        default=True,
        description="a contents entry worded differently in the body is found by its number alone, or by its title under another number",
    )
    chapter_max_depth: int = Field(default=0, ge=0, description="deepest heading level that starts a chapter (0 = every level); deeper headings stay in their parent")
    chapter_include_front_matter: bool = Field(default=False, description="analyse the text before the first chapter (cover page) as one more unit")
    chapter_min_count: int = Field(
        default=2, ge=1, description="fewer chapters than this: the document has no chapters and is cut into passages (no requirements)"
    )
    passage_words: int = Field(default=300, ge=50, description="documents without chapters: words per passage")
    clause_split: bool = Field(
        default=True,
        description="chapter: ask the model where the clauses inside each chapter start ('4.4.1.4 ...' inside chapter "
        "4.4.1); the model returns only the heading lines and the chapter is cut locally (ingestion/clauses.py)",
    )
    clause_split_numbered_only: bool = Field(
        default=True, description="clause_split: send only chapters with a line that starts with a number (no call for the rest)"
    )
    clause_split_max_chars: int = Field(default=30_000, ge=1000, description="clause_split: a longer chapter is sent in parts cut at line ends")
    sheet_max_chars: int = Field(
        default=20_000, ge=500, description="Excel workbooks with several sheets: one unit per sheet; a longer sheet is cut into runs of whole rows"
    )
    repair: Literal["none", "source_slice"] = "none"
    batch_words: int = Field(default=2500, ge=50, description="llm: words per chunking request")
    target_chunk_words: int = Field(default=500, ge=20, description="llm: requested chunk size")
    min_match_ratio: float = Field(default=0.6, ge=0, le=1, description="llm: below this word ratio a chunk counts as not found in the source")


class MergingSettings(_Settings):
    """Reference merging after extraction (and verification).

    * ``deterministic``: identifier normalisation only (``extraction/normalization.py``); no model call.
    * ``llm``: one model call per document bundle groups all reference labels and picks a
      canonical name per group; the model's grouping is applied as given.
    * ``hybrid``: deterministic keys stay; the model is asked only about candidate groups
      (a document *name* that may belong to a known identifier, near-duplicate identifiers),
      and guard rules veto merges across different identifiers or revisions.
    """

    method: Literal["deterministic", "llm", "hybrid"] = "deterministic"
    merge_spacing_variants: bool = Field(
        default=True, description="every method: merge identifiers that differ only by spaces ('CVS 10' / 'CVS10'); deterministic"
    )
    protect_revisions: bool = Field(default=True, description="hybrid: never merge references with different explicit revisions")
    protect_identifiers: bool = Field(default=True, description="hybrid: never merge two different explicit identifiers")
    max_candidates_per_name: int = Field(default=5, ge=1)


class IssuerClassificationSettings(_Settings):
    """Who issued each document (``extraction/issuers.py``); the known issuers are ``issuers:`` in default.yaml.

    * ``method``: ``llm`` asks the model about every document not settled by documents.yaml or the
      saved graph; ``hybrid`` (default) first applies the issuers' identifier ``patterns`` and asks the model
      only about the rest; ``rules`` uses the patterns only (no model call).
    * ``allow_new``: the model may name an issuer that is not in the list (otherwise: unknown).
    """

    enabled: bool = True
    # hybrid since 2026-11-16: on 75 labelled real documents (csr-lab issuer-eval, qwen3.5-9b) it matched llm's
    # accuracy (68/75; every miss a label outside the list) with 57% fewer tokens.
    method: Literal["llm", "hybrid", "rules"] = "hybrid"
    allow_new: bool = True
    batch_size: int = Field(default=40, ge=1, description="documents per model call; calls run one after another so new issuers carry over")
    header_chars: int = Field(default=400, ge=0, description="characters of an input document's first text shown to the model")
    context_chars: int = Field(default=200, ge=0, description="characters of the sentence citing a referenced document shown to the model")
    reuse_saved: bool = Field(default=True, description="with a saved graph: documents it already has an issuer for are not asked again")
    use_registry: bool = Field(
        default=True,
        description="use `issuer:` from documents.yaml. False: classify those documents too (the labels stay available as "
        "gold for `csr-lab issuer-eval`); identifiers, titles and aliases from documents.yaml are still used",
    )


class PipelineOptions(_Settings):
    workflow: Literal["single_pass", "staged"] = "staged"
    structure_links: Literal["off", "registry", "detect"] = Field(
        default="detect",
        description="delta documents (relationships/builder.py, 'Document structure'): off; registry (documents.yaml follows_structure_of only); "
        "detect (also sentences such as 'follows the ... document structure')",
    )
    customer_scoping: Literal["off", "tag", "filter"] = Field(
        default="tag",
        description="customer-labelled blocks ('MAN: ...'): off; tag (record which customers each block and reference "
        "applies to); filter (also hide blocks for non-customers from the model). See ingestion/segmentation.py (Customer scoping).",
    )
    reference_batch_size: int = Field(default=8, ge=1)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    reference_merging: MergingSettings = Field(default_factory=MergingSettings)
    verification: VerificationSettings = Field(default_factory=VerificationSettings)
    conflicts: ConflictSettings = Field(default_factory=ConflictSettings)
    graph: GraphSettings = Field(default_factory=GraphSettings)
    issuer_classification: IssuerClassificationSettings = Field(default_factory=IssuerClassificationSettings)

    @field_validator("customer_scoping", "structure_links", mode="before")
    @classmethod
    def _yaml_off(cls, value: Any) -> Any:
        """YAML reads an unquoted `off` as false."""
        return "off" if value is False else value


class ReferenceOnlySettings(_Settings):
    """Files ``build-graph`` does not analyse: laws, which a customer document may cite but which are
    not customer requirements. They stay out of the model calls and become leaf nodes wherever an
    analysed document cites them. Never guessed from a title or identifier alone."""

    tiers: list[str] = Field(default_factory=list, description="files whose documents.yaml issuer has one of these tiers (issuers.known[*].tier)")
    text_markers: list[str] = Field(default_factory=list, description="regular expressions looked for in a file's first text (case-insensitive)")
    folders: list[str] = Field(default_factory=list, description="folder patterns relative to the library, e.g. 'Legislation' or '*/Laws' (subfolders included)")

    @field_validator("text_markers")
    @classmethod
    def _compiles(cls, value: list[str]) -> list[str]:
        import re

        for p in value:
            try:
                re.compile(p)
            except re.error as exc:
                raise ValueError(f"text marker {p!r} is not a valid regular expression: {exc}") from exc
        return value


class GraphStoreSettings(_Settings):
    """The saved graph that ``csr-lab build-graph`` (and ``analyze --graph``) work on.

    * ``use``: graph-assisted strategies start from the saved graph: its documents (identifiers,
      names, revisions) for alias resolution, and its requirements and passages for the
      saved-graph conflict check (``graph.saved_conflicts``). Other strategies ignore it.
    * ``update``: each run's result is merged into the saved graph.
    * ``write_views``: after an update, also write ``<graph>.mmd`` (Mermaid, for people)
      and ``<graph>.md`` (plain Markdown, for an LLM) next to the graph file.

    Experiments use a saved graph only when they ask for one (``ExperimentConfig.saved_graph``),
    and then only read it.
    """

    path: str = "graphs/main.json"
    use: bool = True
    update: bool = True
    write_views: bool = True
    prune_superseded_conflicts: bool = Field(
        default=True, description="after an update, drop conflicts that involve requirements of superseded revisions"
    )
    reference_only: ReferenceOnlySettings = Field(default_factory=ReferenceOnlySettings)
    resolve_names: bool = Field(
        default=True, description="after a build, join a document known only by name to the one identified document with that name"
    )


class EvaluationSettings(_Settings):
    requirement_match_threshold: float = Field(default=0.75, ge=0, le=1)
    baseline_strategy: str = "single_pass"
    customer: str | None = Field(
        default=None,
        description="Score from this customer's point of view: gold references in blocks labelled only for other customers "
        "are not expected, and predicting them counts as an 'other_customer' error. None: every reference is expected.",
    )


class CustomerSpec(_Settings):
    """One customer of the supplier. Every customer belongs to an issuer (``issuer``): customers are
    listed under their issuer in ``issuers.known``, so being a customer makes the company an issuer.

    * ``aliases``: other names (also used to recognise label lines such as 'Navistar: ...');
    * ``ambiguous_aliases``: aliases that are also ordinary words ('International'), which get an
      extra sentence in the system prompt.
    """

    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    ambiguous_aliases: list[str] = Field(default_factory=list)
    issuer: str | None = Field(default=None, description="Set from the issuer the customer is listed under; None: its own name.")


class SystemPromptSettings(_Settings):
    """Extra system-prompt text: who the documents are read for (``prompts/system_prompt.py``).

    * ``enabled``: append it to the reference, verification, conflict and single-pass prompts.
    * ``supplier``: the company the documents are read for.
    * ``customers``: the supplier's known customers, all treated alike; not a complete list, so a
      company that is not listed is never treated as a non-customer. Empty in default.yaml: set your
      own in default.local.yaml (or under ``issuers.known[*].customers``). A dataset's reader sets its own.
    * ``non_customer_names``: companies stated to be non-customers, with their other names, so
      their label lines ('Brennic: ...') are recognised by customer scoping; ``non_customers``:
      ``skip`` or ``keep`` text that applies only to them. Nothing else counts as a non-customer.

    ``analyze`` and ``build-graph`` use these settings. Experiments use the dataset's own reader
    instead (``reader`` in its manifest, see ``apply_experiment``). The older single-customer form
    (``customer``, ``customer_aliases``, ``ambiguous_aliases``, ``other_customers``,
    ``other_customers_names``), still written by the synthetic manifests, is read as one customer.
    """

    enabled: bool = False
    supplier: str = "the supplier"
    customers: list[CustomerSpec] = Field(default_factory=list)
    non_customers: Literal["skip", "keep"] = "skip"
    non_customer_names: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Companies stated to be non-customers (never inferred), with their other names. Lines labelled only with them "
        "('Brennic: ...') are found by customer scoping (PipelineOptions.customer_scoping).",
    )

    @model_validator(mode="before")
    @classmethod
    def _single_customer_form(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not ({"customer", "customer_aliases", "ambiguous_aliases", "other_customers", "other_customers_names"} & set(data)):
            return data
        data = dict(data)
        name = data.pop("customer", None)
        aliases = data.pop("customer_aliases", None) or []
        ambiguous = data.pop("ambiguous_aliases", None) or []
        if name and not data.get("customers"):
            data["customers"] = [{"name": name, "aliases": aliases, "ambiguous_aliases": ambiguous}]
        if "other_customers" in data:  # the older names win: whoever wrote them meant them
            data["non_customers"] = data.pop("other_customers")
        if "other_customers_names" in data:
            data["non_customer_names"] = data.pop("other_customers_names") or {}
        return data

    @property
    def customer_names(self) -> list[str]:
        return [c.name for c in self.customers]


class IssuerSpec(_Settings):
    """One known issuer (``issuers.known`` in default.yaml).

    ``description`` and ``examples`` are shown to the model; ``aliases`` are other spellings of the
    issuer's name that are mapped back to ``name``; ``patterns`` (regular expressions, case-insensitive)
    are matched against identifiers and names by the ``rules`` and ``hybrid`` methods and are not
    shown to the model. ``customers``: the supplier's customers that belong to this issuer; their
    names also map back to it ('Audi' -> Volkswagen Group).
    """

    name: str = Field(min_length=1)
    description: str = ""
    examples: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)
    customers: list[CustomerSpec] = Field(
        default_factory=list, description="The supplier's customers that belong to this issuer (an issuer need not be a customer)."
    )
    tier: str | None = Field(default=None, description="Precedence tier (one of issuers.tier_order); None: not assessed.")

    @field_validator("patterns")
    @classmethod
    def _compiles(cls, value: list[str]) -> list[str]:
        import re

        for p in value:
            try:
                re.compile(p)
            except re.error as exc:
                raise ValueError(f"issuer pattern {p!r} is not a valid regular expression: {exc}") from exc
        return value


class IssuerCatalogSettings(_Settings):
    """The issuers documents are grouped by. The model picks from ``known`` first and names a new
    issuer only when none fits (``PipelineOptions.issuer_classification.allow_new``)."""

    known: list[IssuerSpec] = Field(default_factory=list)
    tier_order: list[str] = Field(
        default_factory=list,
        description="Issuer tiers, highest first (e.g. [law, customer, industry_standard]). Used only for the "
        "'implied by issuer tier' conflict label (conflicts.issuer_tier_precedence), never for stated precedence.",
    )

    @model_validator(mode="after")
    def _tiers_known(self) -> IssuerCatalogSettings:
        for spec in self.known:
            if spec.tier is not None and spec.tier not in self.tier_order:
                raise ValueError(f"issuer {spec.name!r} has tier {spec.tier!r}, which is not in issuers.tier_order {self.tier_order}")
        return self

    @field_validator("known")
    @classmethod
    def _unique(cls, value: list[IssuerSpec]) -> list[IssuerSpec]:
        names = [s.name.casefold() for s in value]
        if len(set(names)) != len(names):
            raise ValueError("issuer names in issuers.known must be unique")
        return value


class AppConfig(_Settings):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    system_prompt: SystemPromptSettings = Field(default_factory=SystemPromptSettings)
    issuers: IssuerCatalogSettings = Field(default_factory=IssuerCatalogSettings)
    processing: ProcessingSettings = Field(default_factory=ProcessingSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    graph_store: GraphStoreSettings = Field(default_factory=GraphStoreSettings)
    input: str | None = Field(
        default=None,
        description="Folder `csr-lab build-graph` reads when none is given on the command line. "
        "Empty: the synthetic demo documents (DEMO_DOCUMENTS), into their own graph (DEMO_GRAPH).",
    )
    input_formats: list[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".xlsx", ".xlsm"],
        description="File types `build-graph` analyses (the data pool). Other files are skipped; they still "
        "become document nodes when an analysed document references them.",
    )
    output_dir: str = "outputs"
    database_path: str = "outputs/experiments.sqlite"

    @model_validator(mode="after")
    def _customers_are_issuers(self) -> AppConfig:
        """Customers and issuers are one list: the customers come from ``issuers.known[*].customers``
        unless the system prompt names its own (a dataset reader); every customer's issuer is in
        ``issuers.known`` (added, named after the customer, when it is missing)."""
        sp = self.system_prompt
        if not sp.customers:
            sp.customers = [c.model_copy(update={"issuer": i.name}) for i in self.issuers.known for c in i.customers]
        known = {i.name.casefold(): i for i in self.issuers.known}
        for spec in self.issuers.known:
            for c in spec.customers:
                known.setdefault(c.name.casefold(), spec)
        for c in sp.customers:
            owner = known.get((c.issuer or c.name).casefold())
            if owner is None:
                owner = IssuerSpec(name=c.issuer or c.name, description=f"customer {c.name}", aliases=[a for a in c.aliases if a not in c.ambiguous_aliases])
                self.issuers.known.append(owner)
                known[owner.name.casefold()] = owner
            c.issuer = owner.name
            if not any(x.name.casefold() == c.name.casefold() for x in owner.customers):
                owner.customers.append(c.model_copy())
        names = [c.name.casefold() for c in sp.customers]
        if len(set(names)) != len(names):
            raise ValueError("customer names must be unique (system_prompt.customers / issuers.known[*].customers)")
        return self

    def resolve_path(self, value: str) -> Path:
        """A configured path: '~' is the home folder; relative paths are relative to the project."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


class ExperimentConfig(_Settings):
    name: str
    description: str = ""
    dataset: str = "data/synthetic/text/manifest.json"
    split: Literal["dev", "heldout", "all"] = "heldout"
    strategies: list[str] = Field(default_factory=lambda: ["single_pass", "staged", "staged_verified", "graph_assisted"])
    repetitions: int = Field(default=1, ge=1)
    base_seed: int = 1000
    llm: dict[str, Any] = Field(
        default_factory=dict,
        description="LLM settings for this experiment: a profile name from llms.yaml, or a mapping "
        "(optionally with `profile:` plus overrides). Empty: the default profile.",
    )
    processing: dict[str, Any] = Field(default_factory=dict)
    system_prompt: dict[str, Any] = Field(
        default_factory=dict,
        description="Overrides of the extra system-prompt text, on top of the dataset's `reader` (manifest.json). "
        "A dataset without a reader starts with it off.",
    )
    evaluation: dict[str, Any] = Field(default_factory=dict)
    case_ids: list[str] | None = None
    saved_graph: dict[str, Any] | None = Field(
        default=None,
        description="A saved graph every graph-assisted strategy starts from (read-only). "
        "{build_from: FOLDER}: build it first with build-graph (this experiment's model) into the output folder; "
        "{path: FILE}: use an existing graph file. Strategies with graph.use_saved: false analyse without it.",
    )

    @field_validator("llm", mode="before")
    @classmethod
    def _profile_name(cls, value: Any) -> Any:
        return {"profile": value} if isinstance(value, str) else (value or {})


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` merged into ``base`` (dicts merge, other values replace)."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing environment variables win."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():  # -sig: Windows Notepad may add a byte-order mark
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")  # noqa: TRY004 (CLI prints ValueError)
    return data


def _read_with_local(path: Path) -> dict[str, Any]:
    """A settings file with ``<name>.local.yaml`` next to it laid over it, when there is one."""
    data = _read_yaml(path)
    local = path.with_suffix(".local.yaml")
    return deep_merge(data, _read_yaml(local)) if USE_LOCAL_FILES and local.is_file() else data


# -- LLM profiles (configs/llms.yaml) ------------------------------------------


def load_llm_profiles(path: str | Path | None = None) -> dict[str, Any]:
    """``{"default": name or None, "profiles": {name: llm settings}}``; empty if the file is missing."""
    path = Path(path) if path else DEFAULT_LLMS_PATH
    if not path.is_file():
        return {"default": None, "profiles": {}}
    data = _read_with_local(path)
    profiles = data.get("profiles") or {}
    if not isinstance(profiles, dict):
        raise ValueError(f"{path}: `profiles` must be a mapping of name -> llm settings")  # noqa: TRY004 (CLI prints ValueError)
    return {"default": data.get("default"), "profiles": profiles}


def default_llm_profile(path: str | Path | None = None) -> str | None:
    """The profile used when none is named: ``$CSR_LAB_LLM`` (also read from .env), else ``default:``."""
    load_dotenv()
    return os.environ.get(LLM_ENV_VAR) or load_llm_profiles(path).get("default")


def llm_profile(name: str, path: str | Path | None = None) -> dict[str, Any]:
    profiles = load_llm_profiles(path)["profiles"]
    if name not in profiles:
        raise KeyError(f"unknown LLM profile {name!r}; available in configs/llms.yaml: {sorted(profiles)}")
    return copy.deepcopy(profiles[name] or {})


def expand_llm_block(block: dict[str, Any] | str | None, path: str | Path | None = None) -> dict[str, Any]:
    """Replace a ``profile:`` key (or a bare profile name) by that profile's settings, keeping overrides."""
    if not block:
        return {}
    if isinstance(block, str):
        block = {"profile": block}
    block = dict(block)
    name = block.pop("profile", None)
    return deep_merge(llm_profile(name, path), block) if name else block


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    llm_profile: str | None = None,
) -> AppConfig:
    """``default.yaml`` with ``default.local.yaml`` over it (or ``path`` alone), then the named LLM
    profile, then ``overrides``.

    No profile is applied unless one is named, so library callers and tests keep the
    ``llm:`` settings of the config file. The CLI names the selected profile.
    """
    load_dotenv()
    data = _read_yaml(Path(path)) if path else _read_with_local(DEFAULT_CONFIG_PATH)
    if llm_profile:
        data = deep_merge(data, {"llm": expand_llm_block(llm_profile)})
    overrides = dict(overrides or {})
    if "llm" in overrides:
        overrides["llm"] = expand_llm_block(overrides["llm"])
    return _install(AppConfig.model_validate(deep_merge(data, overrides)))


def _install(config: AppConfig) -> AppConfig:
    """Settings the pure helper modules read globally: the name aliases (extraction/normalization.py)."""
    from csr_lab.extraction.normalization import set_name_aliases

    set_name_aliases(config.processing.name_aliases)
    return config


def load_experiments_file(path: str | Path | None = None) -> dict[str, Any]:
    return _read_yaml(Path(path) if path else DEFAULT_EXPERIMENTS_PATH)


def load_experiment(name: str, path: str | Path | None = None) -> ExperimentConfig:
    data = load_experiments_file(path)
    experiments = data.get("experiments") or {}
    if name not in experiments:
        raise KeyError(f"unknown experiment {name!r}; available: {sorted(experiments)}")
    return ExperimentConfig.model_validate({"name": name, **experiments[name]})


def dataset_reader(dataset: str | Path) -> dict[str, Any]:
    """The ``reader`` a dataset's manifest declares (who its documents are read for), or {}."""
    path = Path(dataset)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    path = path / "manifest.json" if path.is_dir() else path
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("reader") or {}
    except (OSError, ValueError):
        return {}  # a missing or unreadable manifest is reported when the dataset is loaded


def apply_experiment(config: AppConfig, experiment: ExperimentConfig) -> AppConfig:
    """Return a new AppConfig with the experiment's overrides applied (``profile:`` names expanded).

    Who the documents are read for comes from the dataset (its manifest's ``reader``: system
    prompt and ``evaluation.customer``), replacing the analysis settings in default.yaml; the
    experiment's own ``system_prompt`` / ``evaluation`` entries go on top. A dataset without a
    reader is analysed with the system prompt off.
    """
    reader = dataset_reader(experiment.dataset)
    data = config.model_dump()
    if reader.get("system_prompt"):
        data["system_prompt"] = deep_merge(SystemPromptSettings().model_dump(), reader["system_prompt"])
    else:
        data["system_prompt"]["enabled"] = False
    merged = deep_merge(
        data,
        {
            "llm": expand_llm_block(experiment.llm),
            "system_prompt": experiment.system_prompt,
            "processing": experiment.processing,
            "evaluation": deep_merge(reader.get("evaluation") or {}, experiment.evaluation),
        },
    )
    return _install(AppConfig.model_validate(merged))
