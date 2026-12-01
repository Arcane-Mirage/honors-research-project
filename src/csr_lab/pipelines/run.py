"""src/csr_lab/pipelines/run.py

Run one strategy on one document bundle.
"""

from __future__ import annotations

import time
from pathlib import Path

from csr_lab.config import AppConfig
from csr_lab.extraction.grounding import SourceIndex
from csr_lab.extraction.normalization import NameIndex, canonical_input_identifier
from csr_lab.ids import document_family_id
from csr_lab.ingestion.forms import read_form_purposes
from csr_lab.ingestion.loader import DocumentRegistry, expand_inputs, load_bundle, load_registry, processing_load_options
from csr_lab.ingestion.transcription import make_transcriber
from csr_lab.llm.interface import CallRecorder, LLMProvider, StructuredLLM
from csr_lab.llm.provider import create_provider
from csr_lab.pipelines.base import PipelineContext, StrategySpec
from csr_lab.pipelines.registry import build_workflow, get_strategy
from csr_lab.pipelines.state import initial_state
from csr_lab.prompts import system_prompt
from csr_lab.relationships.store import GraphStore
from csr_lab.schemas import AnalysisResult, InputDocument

RECURSION_LIMIT = 100


def run_analysis(
    documents: list[InputDocument],
    *,
    strategy: str | StrategySpec,
    config: AppConfig,
    case_id: str | None = None,
    run_seed: int | None = None,
    provider: LLMProvider | None = None,
    saved_graph: GraphStore | None = None,
    saved_graph_path: str | Path | None = None,
    registry: DocumentRegistry | None = None,
) -> AnalysisResult:
    """Execute a strategy. A fresh provider, recorder and context are used for every call.

    ``registry``: the bundle's ``documents.yaml`` (``load_inputs``); its names resolve
    name-only references in every strategy.

    ``saved_graph``: a persistent graph whose *documents* (identifiers, names,
    revisions) a graph-assisted strategy may use for alias resolution and the
    known-document audit. Ignored, with a warning, by strategies without graph use.
    The run never writes to it; merge the result afterwards if wanted.
    """
    spec = get_strategy(strategy) if isinstance(strategy, str) else strategy
    spec = StrategySpec(  # private copy of the options: runs cannot affect each other
        name=spec.name,
        description=spec.description,
        options=spec.options.model_copy(deep=True),
        builder=spec.builder,
        base=spec.base,
    )
    seed = run_seed if run_seed is not None else config.llm.seed
    own_provider = provider is None
    provider = provider or create_provider(config.llm, run_seed=seed)
    recorder = CallRecorder()
    ctx = PipelineContext(
        config=config,
        strategy=spec,
        llm=StructuredLLM(
            provider, config.llm, recorder, seed=seed, extra_system=system_prompt.render(config.system_prompt), extra_system_tasks=system_prompt.TASKS
        ),
        provider=provider,
        recorder=recorder,
        sources=SourceIndex(documents, artifact_match=config.processing.grounding_artifact_match, names=registry_names(registry, documents)),
        run_seed=seed,
        case_id=case_id,
        registry_issuers=registry_issuers(registry, documents),
    )
    warnings: list[str] = []
    if config.processing.images.chapter_figures and not config.llm.vision and any(d.images for d in documents):
        warnings.append(f"chapter figures not shown: the model ({config.llm.model}) is not marked `vision: true` in its LLM profile")
    if saved_graph is not None:
        if not spec.options.graph.use_saved:
            warnings.append(f"saved graph not used: strategy {spec.name} has graph.use_saved: false")
        elif spec.options.graph.enabled:
            ctx.saved_graph = saved_graph.document_graph()
            if spec.options.graph.saved_conflicts:
                own = {document_family_id(d.canonical_identifier) for d in documents if d.canonical_identifier}
                own |= {d.document_id for d in documents}
                ctx.saved_units = saved_graph.saved_units(exclude_families=own)
            ctx.saved_graph_info = {
                "path": str(saved_graph_path) if saved_graph_path else None,
                "fingerprint": saved_graph.fingerprint(),
                "documents": len(ctx.saved_graph.nodes),
                "saved_units": len(ctx.saved_units),
                "sources": len(saved_graph.sources),
            }
        else:
            warnings.append(f"saved graph ignored: strategy {spec.name} does not use the graph")
    workflow = build_workflow(spec)
    started = time.perf_counter()
    try:
        final = workflow.invoke(initial_state(documents, case_id), context=ctx, config={"recursion_limit": RECURSION_LIMIT})
    finally:
        if own_provider:
            provider.close()
    result: AnalysisResult = final["result"]
    result.metadata.warnings += warnings
    result.metadata.operational.total_seconds = round(time.perf_counter() - started, 4)
    return result


def load_inputs(paths: list[str | Path], config: AppConfig, root: str | Path | None = None) -> tuple[list[InputDocument], DocumentRegistry | None]:
    """Load a bundle as ``run_analysis`` expects it: the documents, with the ``documents.yaml``
    next to them (``root``: of every folder up to the library folder) applied when
    ``processing.document_registry`` is on, and that registry."""
    root = root or next((p for p in map(Path, paths) if p.is_dir()), None)  # a folder: the library
    registry = (load_registry(expand_inputs(paths), root) or None) if config.processing.document_registry else None
    transcriber, why_not = make_transcriber(config)  # scanned pages (processing.images.scanned_pages)
    try:
        documents = load_bundle(
            paths, registry=registry, transcriber=transcriber, transcription_unavailable=why_not, **processing_load_options(config.processing)
        )
    finally:
        if transcriber is not None:
            transcriber.close()
    if transcriber is not None and transcriber.recorder.calls:
        stats = transcriber.recorder.stats(config.llm.pricing.input_usd_per_million_tokens, config.llm.pricing.output_usd_per_million_tokens)
        note = f"page transcription: {stats.llm_calls} model calls ({stats.llm_failed_calls} failed), about {stats.estimated_tokens:,} tokens"
        documents = [d.model_copy(update={"warnings": [*d.warnings, note]}) if d.transcribed_pages else d for d in documents]
    documents = read_form_purposes(documents, config)  # Excel workbooks of blank forms (processing.spreadsheets)
    return documents, registry


def registry_names(registry: DocumentRegistry | None, documents: list[InputDocument]) -> NameIndex | None:
    """Registered names -> identifiers. A file entry without an identifier takes the loaded document's."""
    if not registry:
        return None
    by_file = {d.filename: d.canonical_identifier for d in documents}
    index = NameIndex()
    for e in registry.entries:
        if ident := e.identifier or by_file.get(e.file or ""):
            for name in e.names:
                index.add(name, ident)
    return index


def registry_issuers(registry: DocumentRegistry | None, documents: list[InputDocument]) -> dict[str, str]:
    """``issuer:`` entries of documents.yaml, by document (family) node."""
    if not registry:
        return {}
    by_file = {d.filename: d.canonical_identifier for d in documents}
    out: dict[str, str] = {}
    for e in registry.entries:
        if e.issuer and (ident := e.identifier or by_file.get(e.file or "")):
            out.setdefault(document_family_id(canonical_input_identifier(ident)), e.issuer)
    return out


def analyze_files(
    paths: list[str | Path],
    *,
    strategy: str,
    config: AppConfig,
    run_seed: int | None = None,
    saved_graph: GraphStore | None = None,
    saved_graph_path: str | Path | None = None,
) -> AnalysisResult:
    documents, registry = load_inputs(paths, config)
    if not documents:
        raise ValueError("no supported input files found")
    return run_analysis(
        documents, strategy=strategy, config=config, run_seed=run_seed, saved_graph=saved_graph, saved_graph_path=saved_graph_path,
        registry=registry,
    )
