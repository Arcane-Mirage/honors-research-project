"""src/csr_lab/pipelines/graph_build.py

Build up a saved graph from a folder of documents (``csr-lab build-graph``).

Drop PDFs into a folder, choose a graph file, run. Only the file types in
``input_formats`` (default: PDF) form the data pool; other files are listed as skipped.
A document that is not in the pool (a Word file, a web page, a document nobody has)
still becomes a document node when an analysed document references it.

Each *bundle* of files is analysed together (so references between them resolve)
and merged into the graph. Files whose bytes were already merged are skipped, so
the same folder can be re-run after adding new files. With ``use``, every new bundle
is also checked for conflicts against the requirements and passages already in the
graph (``graph.saved_conflicts``); conflicts that involve superseded requirements are
dropped after each update (``graph_store.prune_superseded_conflicts``).

How files become bundles and categories, and which files are not analysed: ``pipelines/library.py``.

A file whose chapters were not all analysed (failed model calls) is marked incomplete;
``retry_incomplete`` analyses just those files again. ``max_tokens`` stops the build once that many
tokens were used.

Every build writes ``outputs/graph_builds/<time>-<graph>/``: one result JSON and
graph views per bundle, ``summary.json`` and ``build_report.md`` with what each
bundle added to the graph, model calls, tokens and time.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from csr_lab.config import AppConfig
from csr_lab.pipelines.library import GroupMode, category_of, file_sha256, files_outside_pool, plan_bundles, qualify_duplicates, reference_only_reason
from csr_lab.pipelines.registry import get_strategy
from csr_lab.relationships.builder import RelationshipGraph, graph_from_result
from csr_lab.relationships.issuers import UNKNOWN_ISSUER, summarize_issuers
from csr_lab.relationships.linking import resolve_name_nodes
from csr_lab.relationships.queries import to_mermaid
from csr_lab.relationships.render import to_llm_markdown
from csr_lab.relationships.store import GraphStore


@dataclass
class BuildOutcome:
    out_dir: Path
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    view_paths: list[Path] = field(default_factory=list)


def incomplete_documents(result) -> set[str]:
    """Input documents with chapters or passages the model did not answer for (all of them when the
    token budget cut the run short)."""
    if any("token budget" in e for c in result.metadata.llm_calls for e in c.errors):
        return {d.document_id for d in result.input_documents}
    out = {r.source_document_id for r in result.requirements if r.extraction_metadata.reference_analysis_status in ("failed", "not_run")}
    out |= {p.source_document_id for p in result.document_passages if p.reference_analysis_status in ("failed", "not_run")}
    return out


VIEW_SUFFIXES = (".overview.mmd", ".detail.mmd", ".llm.md")


def view_paths_for(path: Path) -> list[Path]:
    """``graphs/main.json`` -> ``graphs/main.overview.mmd``, ``main.detail.mmd``, ``main.llm.md``."""
    base = path.with_suffix("") if path.suffix == ".json" else path
    return [base.with_name(base.name + suffix) for suffix in VIEW_SUFFIXES]


def write_views(graph: RelationshipGraph, path: Path, title: str) -> list[Path]:
    """Overview Mermaid (one box per document), detailed Mermaid, and Markdown for an LLM."""
    paths = view_paths_for(path)
    paths[0].write_text(to_mermaid(graph, documents_only=True), encoding="utf-8")
    paths[1].write_text(to_mermaid(graph), encoding="utf-8")
    paths[2].write_text(to_llm_markdown(graph, title=title), encoding="utf-8")
    return paths


def real_document_summary(result) -> dict[str, Any]:
    """No-gold checks of one result: how references resolve, customer scope, structure, precedence."""
    rc, cs = result.coverage.references, result.coverage.customer_scope
    kinds = [e.relationship_type.value for e in result.relationships]
    return {
        "mentions": rc.mentions,
        "refs_to_loaded": rc.to_input_documents,
        "refs_to_loaded_rate": rc.input_resolution_rate,
        "name_only_refs": rc.name_only,
        "registry_resolved": rc.by_resolution.get("registry", 0),
        "artifact_quotes": rc.evidence_matches.get("artifact_normalized", 0),
        "quotes_not_found": rc.evidence_matches.get("not_found", 0),
        "other_customer_refs": rc.from_other_customer_blocks,
        "scope_mode": cs.mode,
        "other_customer_blocks": cs.other_customer_blocks,
        "chars_hidden": cs.chars_hidden,
        "follows": [f"{d.canonical_identifier} follows {d.follows_structure_of} ({d.structure_source})" for d in result.input_documents if d.follows_structure_of],
        "inherits_from": kinds.count("inherits_from"),
        "amends": kinds.count("amends"),
        "chapter_refs": kinds.count("references_chapter"),
        "resolved_by_precedence": sum(1 for c in result.potential_conflicts if c.precedence_status == "resolved_by_precedence"),
        "mutual_precedence": sum(1 for c in result.potential_conflicts if c.precedence_status == "mutual_precedence_claims"),
        "implied_by_tier": sum(1 for c in result.potential_conflicts if c.issuer_tier_status == "implied_by_issuer_tier"),
        "possible_missed_labels": rc.customer_specific_unlabelled,
        "issuers": issuer_summary(result),
    }


def issuer_summary(result) -> dict[str, Any]:
    """The bundle's issuer groups: documents per issuer, new issuers, cross-group references, stage cost."""
    rep = result.issuers
    cost = result.metadata.operational.stage_costs.get("classify_issuers")
    return {
        "enabled": rep.enabled,
        "method": rep.method,
        "documents": len(rep.assignments),
        "groups": {g.issuer: len(g.document_ids) for g in rep.groups},
        "new": rep.new_issuers,
        "unclassified": len(rep.unclassified_document_ids),
        "by_source": rep.by_source,
        "cross_links": sum(link.document_pairs for link in rep.links),
        "calls": cost.calls if cost else 0,
        "tokens": cost.estimated_tokens if cost else 0,
    }


def format_real_document_summary(s: dict[str, Any]) -> str:
    rate = "–" if s["refs_to_loaded_rate"] is None else f"{s['refs_to_loaded_rate']:.0%}"
    other = "scoping off" if s["other_customer_refs"] is None else f"{s['other_customer_refs']} from other-customer blocks"
    parts = [
        f"references: {s['mentions']} ({rate} to loaded documents, {s['registry_resolved']} via documents.yaml, {s['name_only_refs']} name-only)",
        f"quotes: {s['artifact_quotes']} artifact-matched, {s['quotes_not_found']} not found",
        f"customer scope ({s['scope_mode']}): {s['other_customer_blocks']} other-customer blocks, {other}"
        + (f", {s['chars_hidden']} chars hidden" if s["chars_hidden"] else ""),
        f"structure: {'; '.join(s['follows']) or 'no delta document'}; {s['inherits_from']} inherits_from, {s['amends']} amends, {s['chapter_refs']} chapter references",
        (
            f"precedence: {s['resolved_by_precedence']} conflicts resolved by stated precedence, {s['mutual_precedence']} with mutual claims; "
            f"{s.get('implied_by_tier', 0)} with a precedence implied by issuer tier (not stated)"
        ),
    ]
    if s.get("possible_missed_labels") is not None:
        parts.append(f"possible missed customer labels: {s['possible_missed_labels']} references in unlabelled text to another customer's documents")
    if (i := s.get("issuers")) and i["enabled"]:
        new = f", new: {', '.join(i['new'])}" if i["new"] else ""
        parts.append(
            f"issuers ({i['method']}): {i['documents']} documents in {len(i['groups'])} groups{new}; {i['unclassified']} unclassified; "
            f"{i['cross_links']} cross-group references; {i['calls']} calls, {i['tokens']} tokens"
        )
    return "\n".join(parts)


def saved_issuer_groups(graph: RelationshipGraph) -> dict[str, Any] | None:
    """Documents per issuer in the saved graph and the references between groups."""
    summary = summarize_issuers(graph)
    if not summary.has_issuers:
        return None
    cross = summary.cross_links
    groups = []
    for issuer in sorted(summary.groups, key=lambda k: (k is None, (k or "").casefold())):
        label = issuer or UNKNOWN_ISSUER
        groups.append(
            {
                "issuer": label,
                "documents": len(summary.groups[issuer]),
                "analysed": len(summary.analysed.get(issuer, [])),
                "out": sum(len(p) for (a, _), p in cross.items() if a == label),
                "in": sum(len(p) for (_, b), p in cross.items() if b == label),
            }
        )
    links = [(a, b, len(p)) for (a, b), p in sorted(cross.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
    return {"groups": groups, "links": links}


def _safe(name: str) -> str:
    """A file name for a bundle. A nested or long one ends in a hash, so 'A/B' and 'A_B' differ and
    Windows path limits are kept."""
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name) or "bundle"
    return safe if safe == name and len(safe) <= 60 else f"{safe[-50:]}_{hashlib.sha1(name.encode()).hexdigest()[:6]}"


def build_graph(
    folder: str | Path,
    *,
    config: AppConfig,
    strategy: str,
    graph_path: str | Path,
    use: bool = True,
    update: bool = True,
    force: bool = False,
    group: GroupMode = "folder",
    run_seed: int | None = None,
    views: bool = True,
    output_root: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    retry_incomplete: bool = False,
    max_tokens: int | None = None,
) -> BuildOutcome:
    from csr_lab.pipelines.run import load_inputs, run_analysis

    folder = Path(folder)
    spec = get_strategy(strategy) if isinstance(strategy, str) else strategy
    # Without a conflict stage only new files need the model; the store links them to the rest.
    only_new_files = not spec.options.conflicts.enabled
    spent = 0
    say = progress or (lambda _m: None)
    graph_path = Path(graph_path)
    store = GraphStore.load_or_new(graph_path)
    before = store.summary()
    known = store.known_file_hashes(complete_only=retry_incomplete)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_root or config.resolve_path(config.output_dir)) / "graph_builds" / f"{stamp}-{graph_path.stem}"
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    outside = [str(f.relative_to(folder)) for f in files_outside_pool(folder, config.input_formats)]
    for name in outside:
        say(f"{name}: skipped, not in the data pool (input_formats: {', '.join(config.input_formats)})")
    bundles = plan_bundles(folder, group, config.input_formats)
    current = {f.relative_to(folder).as_posix(): file_sha256(f) for b in bundles for f in b.files}
    reference_only: list[dict[str, str]] = []
    notes: list[str] = []
    for bundle in bundles:
        leaf = {f: r for f in bundle.files if (r := reference_only_reason(f, folder, config))}
        for f, reason in leaf.items():
            reference_only.append({"file": f.relative_to(folder).as_posix(), "reason": reason})
            say(f"{f.relative_to(folder).as_posix()}: not analysed, {reason}; a leaf node where a document cites it")
        todo = [f for f in bundle.files if f not in leaf]
        if only_new_files and not force:
            todo = [f for f in todo if current[f.relative_to(folder).as_posix()] not in known] or todo
        if not todo:
            continue
        files = [{"name": f.relative_to(folder).as_posix(), "sha256": current[f.relative_to(folder).as_posix()]} for f in todo]
        row: dict[str, Any] = {"bundle": bundle.name, "files": len(files), "file_names": [f["name"] for f in files]}
        if max_tokens is not None and spent >= max_tokens:
            rows.append(row | {"status": "not run (token budget reached)"})
            say(f"{bundle.name}: not run, token budget of {max_tokens:,} reached")
            continue
        if not force and all(f["sha256"] in known for f in files):
            rows.append(row | {"status": "skipped (already in graph)"})
            say(f"{bundle.name}: skipped, already in the graph")
            continue
        say(f"{bundle.name}: analysing {len(files)} file(s)")
        started = time.perf_counter()
        try:
            documents, registry = load_inputs(todo, config, folder)
            for i, f in enumerate(todo):
                documents[i] = documents[i].model_copy(
                    update={"category": category_of(f.parent, folder) or None, "source_path": f.relative_to(folder).as_posix()}
                )
            duplicates = qualify_duplicates(documents, store, bundle.category, current)
            notes += duplicates
            for note in duplicates:
                say(note)
            run_config = config
            if max_tokens is not None:
                run_config = config.model_copy(update={"llm": config.llm.model_copy(update={"max_run_tokens": max(max_tokens - spent, 1)})})
            result = run_analysis(
                documents,
                strategy=spec,
                config=run_config,
                case_id=bundle.name,
                run_seed=run_seed,
                saved_graph=store if use and store.nodes else None,
                saved_graph_path=graph_path,
                registry=registry,
            )
        except Exception as exc:  # noqa: BLE001 - one bad bundle must not stop the build
            rows.append(row | {"status": "error", "error": f"{type(exc).__name__}: {exc}", "seconds": round(time.perf_counter() - started, 2)})
            say(f"{bundle.name}: error: {exc}")
            continue
        calls = result.metadata.llm_calls
        if calls and not any(c.success for c in calls) and not any("token budget" in e for c in calls for e in c.errors):
            first = next((e for c in calls for e in c.errors), "unknown error")
            rows.append(row | {"status": "error", "error": f"every model call failed; build stopped, nothing merged: {first}"})
            say(f"{bundle.name}: every model call failed ({first}); build stopped")
            break
        stem = _safe(bundle.name)
        (out_dir / "results" / f"{stem}.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        if views:
            write_views(graph_from_result(result), out_dir / "results" / stem, title=f"Relationship graph: {bundle.name}")
        op = result.metadata.operational
        spent += op.estimated_tokens
        gaps = incomplete_documents(result)
        for f, d in zip(files, documents, strict=True):
            if d.document_id in gaps:
                f["incomplete"] = "yes"
        row |= {
            "category": bundle.category,
            "incomplete_files": [f["name"] for f in files if f.get("incomplete")],
            "status": result.status,
            "requirements": len(result.requirements),
            "passages": len(result.document_passages),
            "saved_graph_conflicts": sum(1 for c in result.potential_conflicts if c.related_saved_ids),
            "referenced_documents": len(result.referenced_documents),
            "potential_conflicts": len(result.potential_conflicts),
            "used_saved_graph": result.metadata.saved_graph is not None,
            "llm_calls": op.llm_calls,
            "llm_failed_calls": op.llm_failed_calls,
            "tokens": op.estimated_tokens,
            "token_source": op.token_source,
            "seconds": op.total_seconds,
            "warnings": len(result.metadata.warnings),
            "errors": result.metadata.errors[:3],
            "real_document": real_document_summary(result),
        }
        if update and result.status != "failed":
            change = store.merge_result(result, input_files=files, prune_superseded_conflicts=config.graph_store.prune_superseded_conflicts)
            store.save(graph_path)  # after every bundle, so an interrupted build keeps its progress
            known.update(f["sha256"] for f in files)
            row |= {
                "nodes_added": change.nodes_added,
                "edges_added": change.edges_added,
                "requirements_replaced": change.requirements_replaced,
                "conflicts_pruned": change.superseded_conflicts_pruned,
            }
        rows.append(row)
        gap_note = f"; INCOMPLETE: {', '.join(row['incomplete_files'])}" if row["incomplete_files"] else ""
        say(f"{bundle.name}: {result.status}, {len(result.requirements)} requirements, {op.estimated_tokens:,} tokens ({spent:,} so far){gap_note}")

    joined: list[tuple[str, str]] = []
    if update and store.nodes and config.graph_store.resolve_names and any("nodes_added" in r for r in rows):
        joined = resolve_name_nodes(store)
        if joined:
            store.save(graph_path)
            say(f"{len(joined)} documents known only by name joined to an identified document")

    after = store.summary()
    view_paths: list[Path] = []
    changed = any("nodes_added" in r for r in rows)
    missing = not view_paths_for(graph_path)[-1].exists()
    if views and store.nodes and (changed or missing):
        view_paths = write_views(store.to_graph(include_superseded=False), graph_path, title=f"Relationship graph: {graph_path.stem}")
    llm = config.llm
    summary = {
        "issuer_groups": saved_issuer_groups(store.to_graph(include_superseded=False)) if store.nodes else None,
        "graph": str(graph_path),
        "use_graph": use,
        "update_graph": update,
        "group": group,
        "force": force,
        "strategy": spec.name,
        "llm": {"provider": llm.provider, "model": llm.model, "base_url": llm.base_url},
        "graph_before": before,
        "graph_after": after,
        "bundles": rows,
        "reference_only": reference_only,
        "identifier_notes": notes,
        "joined_names": joined,
        "incomplete_files": store.incomplete_files(),
        "tokens_used": spent,
        "max_tokens": max_tokens,
        "outside_pool": outside,
        "input_formats": config.input_formats,
        "views": [str(p) for p in view_paths],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out_dir / "build_report.md").write_text(_report(summary), encoding="utf-8")
    return BuildOutcome(out_dir=out_dir, rows=rows, summary=summary, view_paths=view_paths)


def _report(s: dict[str, Any]) -> str:
    b, a = s["graph_before"], s["graph_after"]
    mode = ("uses" if s["use_graph"] else "does not use") + " and " + ("updates" if s["update_graph"] else "does not update")
    lines = [
        f"# Graph build: {s['graph']}",
        "",
        f"- LLM: {s['llm']['provider']} / {s['llm']['model']}" + (f" at {s['llm']['base_url']}" if s["llm"]["base_url"] else ""),
        f"- Strategy: {s['strategy']}; bundles grouped by {s['group']}; the build {mode} the saved graph",
    ]
    if s["llm"]["provider"] == "mock":
        lines.append("- **Offline mock model: these results test the machinery and are not evidence.**")
    lines += [
        "",
        "## Graph before and after",
        "",
        "| | Documents | Analysed revisions | Requirements | Sources |",
        "|---|---|---|---|---|",
        f"| before | {b['documents']} | {b['analysed_document_revisions']} | {b['requirements']} | {b['sources']} |",
        f"| after | {a['documents']} | {a['analysed_document_revisions']} | {a['requirements']} | {a['sources']} |",
        "",
        "## Bundles",
        "",
        "| Bundle | Files | Status | Requirements | Passages | References | Conflicts | with saved graph | Saved graph used | +Nodes | +Edges | Replaced | Conflicts pruned | LLM calls (failed) | Tokens | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["bundles"]:
        get = lambda k, d="", r=r: r.get(k, d)
        calls = f"{get('llm_calls')} ({get('llm_failed_calls')})" if "llm_calls" in r else ""
        tokens = f"{get('tokens')}{'' if get('token_source') == 'reported' else ' est.'}" if "tokens" in r else ""
        used = {True: "yes", False: "no"}.get(get("used_saved_graph", None), "")
        lines.append(
            f"| {r['bundle']} | {r['files']} | {r['status']} | {get('requirements')} | {get('passages')} | {get('referenced_documents')} | "
            f"{get('potential_conflicts')} | {get('saved_graph_conflicts')} | {used} | {get('nodes_added')} | {get('edges_added')} | "
            f"{get('requirements_replaced')} | {get('conflicts_pruned')} | {calls} | {tokens} | {get('seconds')} |"
        )
    checked = [r for r in s["bundles"] if r.get("real_document")]
    if checked:
        lines += [
            "",
            "## Real-document checks (no gold needed)",
            "",
            "| Bundle | References | To loaded docs | Via documents.yaml | Name-only | Artifact-matched quotes | Quotes not found | Non-customer refs | Possible missed labels | Hidden chars | inherits / amends / chapter refs | Resolved by stated precedence | Implied by issuer tier |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in checked:
            x = r["real_document"]
            rate = "–" if x["refs_to_loaded_rate"] is None else f"{x['refs_to_loaded']} ({x['refs_to_loaded_rate']:.0%})"
            other = "–" if x["other_customer_refs"] is None else x["other_customer_refs"]
            missed = "–" if x.get("possible_missed_labels") is None else x["possible_missed_labels"]
            lines.append(
                f"| {r['bundle']} | {x['mentions']} | {rate} | {x['registry_resolved']} | {x['name_only_refs']} | {x['artifact_quotes']} | "
                f"{x['quotes_not_found']} | {other} | {missed} | {x['chars_hidden']} | {x['inherits_from']} / {x['amends']} / {x['chapter_refs']} | "
                f"{x['resolved_by_precedence']} | {x.get('implied_by_tier', 0)} |"
            )
        follows = [f for r in checked for f in r["real_document"]["follows"]]
        if follows:
            lines += ["", "Delta documents: " + "; ".join(follows)]
        with_issuers = [r for r in checked if (r["real_document"].get("issuers") or {}).get("enabled")]
        if with_issuers:
            lines += [
                "",
                "### Issuer classification per bundle",
                "",
                "| Bundle | Method | Documents | Groups | New issuers | Unclassified | By source | Cross-group refs | Calls | Tokens |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for r in with_issuers:
                i = r["real_document"]["issuers"]
                src = ", ".join(f"{k} {v}" for k, v in i["by_source"].items())
                lines.append(
                    f"| {r['bundle']} | {i['method']} | {i['documents']} | {len(i['groups'])} | {', '.join(i['new']) or '–'} | "
                    f"{i['unclassified']} | {src} | {i['cross_links']} | {i['calls']} | {i['tokens']} |"
                )
    if s.get("issuer_groups"):
        g = s["issuer_groups"]
        lines += [
            "",
            "## Issuer groups in the saved graph",
            "",
            "| Issuer | Documents | Analysed | Refers to other groups | Referred to by other groups |",
            "|---|---|---|---|---|",
            *[f"| {x['issuer']} | {x['documents']} | {x['analysed']} | {x['out']} | {x['in']} |" for x in g["groups"]],
        ]
        if g["links"]:
            lines += ["", "Cross-group references (document pairs): " + "; ".join(f"{a} → {b}: {n}" for a, b, n in g["links"])]
    lines += ["", f"Tokens used by this build: {s.get('tokens_used', 0):,}" + (f" (budget {s['max_tokens']:,})" if s.get("max_tokens") else "")]
    if s.get("incomplete_files"):
        lines += ["", "## Incomplete files (run again with --retry-incomplete)", "", *[f"- {name}" for name in s["incomplete_files"]]]
    if s.get("identifier_notes"):
        lines += ["", "## Files with the same identifier", "", *[f"- {note}" for note in s["identifier_notes"]]]
    if s.get("reference_only"):
        lines += ["", "## Not analysed (leaf nodes where a document cites them)", "", *[f"- {x['file']}: {x['reason']}" for x in s["reference_only"]]]
    if s.get("joined_names"):
        lines += ["", "## Names joined to an identified document", "", *[f"- {name} = {ident}" for name, ident in s["joined_names"]]]
    if s.get("outside_pool"):
        lines += [
            "",
            f"## Not in the data pool (input_formats: {', '.join(s['input_formats'])})",
            "",
            "Not analysed. A document here still becomes a node when an analysed document references it.",
            "",
            *[f"- {name}" for name in s["outside_pool"]],
        ]
    problems = [r for r in s["bundles"] if r.get("error") or r.get("errors")]
    if problems:
        lines += ["", "## Problems", ""]
        for r in problems:
            for msg in [r.get("error")] + list(r.get("errors") or []):
                if msg:
                    lines.append(f"- {r['bundle']}: {msg}")
    if s["views"]:
        lines += ["", "## Views of the saved graph", "", *[f"- {v}" for v in s["views"]]]
    return "\n".join(lines) + "\n"
