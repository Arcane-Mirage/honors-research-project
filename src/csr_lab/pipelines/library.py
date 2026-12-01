"""src/csr_lab/pipelines/library.py

A library folder of documents: how ``build-graph`` reads it.

* Folders nest to any depth. Every folder that directly holds documents is a **category**, and a
  nested folder is a sub-category of its parent: ``TRATON/CVS`` below ``TRATON``. A parent's own files
  come before its subfolders. Each document node stores its category.
* ``group`` decides what is analysed together (a bundle): ``folder`` (default) one category at a time,
  ``file`` one file at a time, ``all`` everything at once. It does not decide what is linked: the store
  completes links between bundles (``relationships/linking.py``).
* ``documents.yaml`` applies to its folder and everything below it (``ingestion/loader.py``).
* Laws are not analysed (``graph_store.reference_only``): they are leaf nodes where a document cites them.
* Two different files with one identifier are kept apart (``qualify_duplicates``).
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from csr_lab.config import AppConfig
from csr_lab.extraction.issuers import IssuerCatalog
from csr_lab.ids import document_node_id, slug
from csr_lab.ingestion.loader import SUPPORTED_SUFFIXES, load_document, load_registry, processing_load_options
from csr_lab.relationships.store import GraphStore
from csr_lab.schemas import InputDocument

GroupMode = Literal["folder", "file", "all"]


@dataclass
class Bundle:
    name: str
    files: list[Path]
    category: str = ""  # folder relative to the library ('' : the library folder itself)


_NOT_DOCUMENTS = {"README.md", "documents.yaml", "documents.yml"}  # the registry describes documents; it is not one


def _files_in(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir() if f.is_file() and not f.name.startswith((".", "~$")) and f.name not in _NOT_DOCUMENTS)  # ~$: Word lock files


def _walk(folder: Path, seen: set[Path] | None = None) -> list[Path]:
    """``folder`` and every folder below it, parents before their subfolders, in name order."""
    seen = seen if seen is not None else set()
    real = folder.resolve()
    if real in seen:  # a link that leads back up
        return []
    seen.add(real)
    out = [folder]
    for d in sorted((d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")), key=lambda d: (d.name.casefold(), d.name)):
        out += _walk(d, seen)
    return out


def category_of(path: Path, root: Path) -> str:
    """The folder of ``path`` relative to ``root``: 'TRATON/CVS' ('' for the root itself)."""
    rel = path.relative_to(root).as_posix()
    return "" if rel == "." else rel


def plan_bundles(folder: str | Path, group: GroupMode = "folder", formats: list[str] | None = None) -> list[Bundle]:
    """Bundles of the files in ``folder``, at any depth, whose type is in ``formats`` (default: every supported type)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"input folder not found: {folder}")
    allowed = {f.lower() if f.startswith(".") else f".{f.lower()}" for f in (formats or SUPPORTED_SUFFIXES)} & SUPPORTED_SUFFIXES
    found = [(d, [f for f in _files_in(d) if f.suffix.lower() in allowed]) for d in _walk(folder)]
    if group == "all":
        files = [f for _, fs in found for f in fs]
        return [Bundle(folder.name, files)] if files else []
    if group == "file":
        return [Bundle(f.relative_to(folder).with_suffix("").as_posix(), [f], category_of(d, folder)) for d, fs in found for f in fs]
    return [Bundle(category_of(d, folder) or folder.name, fs, category_of(d, folder)) for d, fs in found if fs]


def files_outside_pool(folder: str | Path, formats: list[str] | None = None) -> list[Path]:
    """Files in ``folder``, at any depth, that ``plan_bundles`` leaves out."""
    folder = Path(folder)
    inside = {f for b in plan_bundles(folder, "all", formats) for f in b.files}
    return [f for d in _walk(folder) for f in _files_in(d) if f not in inside]


def reference_only_reason(path: Path, folder: Path, config: AppConfig) -> str | None:
    """Why a file is not analysed (``graph_store.reference_only``); None: it is analysed."""
    rules = config.graph_store.reference_only
    category = category_of(path.parent, folder)
    for pattern in rules.folders:
        parts = category.split("/") if category else []
        if any(fnmatch.fnmatch("/".join(parts[: i + 1]).casefold(), pattern.strip("/").casefold()) for i in range(len(parts))):
            return f"folder {category}"
    if rules.tiers and config.processing.document_registry:
        entry = load_registry([path], folder).for_file(path.name)
        if entry is not None and entry.issuer:
            issuer = IssuerCatalog(specs=config.issuers.known).resolve(entry.issuer) or entry.issuer
            tier = next((i.tier for i in config.issuers.known if i.name == issuer), None)
            # documents.yaml names the issuer: it decides, whatever words the first page contains
            return f"issuer {issuer} (documents.yaml)" if tier in rules.tiers else None
    if rules.text_markers:
        try:
            doc = load_document(path, **processing_load_options(config.processing))
        except Exception:  # noqa: BLE001 - an unreadable file is reported when it is analysed
            return None
        head = " ".join([*(doc.running_lines or []), (doc.text or "")[:1500]])
        for marker in rules.text_markers:
            if m := re.search(marker, head, re.IGNORECASE):
                return f"its text says '{' '.join(m.group(0).split())[:60]}'"
    return None


def qualify_duplicates(documents: list[InputDocument], store: GraphStore, category: str, current: dict[str, str]) -> list[str]:
    """Two different files with one identifier (two folders each holding 'Agreement.pdf') must not
    overwrite each other: the later one gets its folder's name in front. ``current``: path -> sha256
    of every file in the library now, so a newer copy at the same path still replaces the old one."""
    notes = []
    for i, d in enumerate(documents):
        node = store.nodes.get(d.document_id)
        path = node.attributes.get("source_path") if node else None
        if not path or path == d.source_path or node.attributes.get("sha256") == d.sha256 or path not in current:
            continue
        base = d.canonical_identifier or Path(d.filename).stem
        parts = [p for p in category.split("/") if p] or [Path(d.source_path or d.filename).stem]
        # The folder's name, more of its path if that is taken too, at last a hash of the path.
        options = ["-".join(parts[-n:]) for n in range(1, len(parts) + 1)] + [hashlib.sha1((d.source_path or "").encode()).hexdigest()[:6]]
        for prefix in options:
            identifier = f"{slug(prefix)}-{base}"
            node_id = document_node_id(identifier, d.revision)
            taken = store.nodes.get(node_id)
            if taken is None or taken.attributes.get("source_path") in (None, d.source_path):
                break
        note = f"{d.source_path}: same identifier as {path}; kept apart as {identifier}"
        documents[i] = d.model_copy(update={"canonical_identifier": identifier, "document_id": node_id, "warnings": [*d.warnings, note]})
        notes.append(note)
    return notes


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
