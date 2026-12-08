"""src/csr_lab/relationships/linking.py

Links between documents that were analysed in different runs (folders of a library).

Within one run the pipeline links what it sees. These functions complete the saved graph from its
stored nodes, so the result does not depend on which documents were analysed together or in which order:

* ``complete_structure``: chapter links, called by ``GraphStore.refresh`` after every change;
* ``resolve_name_nodes``: documents known only by name, called at the end of a build.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from csr_lab.extraction.normalization import NameIndex, canonical_input_identifier
from csr_lab.ids import document_family_id
from csr_lab.relationships.builder import FOLLOWS_RES, chapter_target, is_pointer, make_edge, revision_family
from csr_lab.schemas import RelationshipType

if TYPE_CHECKING:
    from csr_lab.relationships.store import GraphStore

STRUCTURE_TYPES = {RelationshipType.AMENDS, RelationshipType.INHERITS_FROM, RelationshipType.REFERENCES_CHAPTER}


def complete_structure(store: GraphStore) -> None:
    """``amends`` / ``inherits_from`` from a delta document's chapters to its base's, and
    ``references_chapter``, between current requirements. Rebuilt each time (``derived_by: store``)."""
    store.edges = {k: e for k, e in store.edges.items() if e.metadata.get("derived_by") != "store"}
    existing = {(e.source_node_id, e.target_node_id) for e in store.edges.values() if e.relationship_type in STRUCTURE_TYPES}
    container = {e.target_node_id: e.source_node_id for e in store.edges.values() if e.relationship_type == RelationshipType.CONTAINS}
    families: dict[str, dict[str, str]] = {}  # document (family) node -> chapter -> requirement
    for req_id, doc_id in sorted(container.items()):
        node = store.nodes.get(req_id)
        if node is not None and node.attributes.get("revision_status") != "superseded" and node.attributes.get("chapter"):
            families.setdefault(revision_family(store.nodes, doc_id), {}).setdefault(node.attributes["chapter"], req_id)

    def add(source: str, kind: RelationshipType, target: str, evidence: list, **metadata: Any) -> None:
        if source != target and (source, target) not in existing:
            existing.add((source, target))
            edge = make_edge(source, kind, target, evidence, derived_by="store", **metadata)
            store.edges[edge.relationship_id] = edge

    bases = _structure_bases(store, families, container)
    for req_id, doc_id in sorted(container.items()):
        node = store.nodes.get(req_id)
        if node is None or node.attributes.get("revision_status") == "superseded":
            continue
        chapter = node.attributes.get("chapter")
        # A clause the base has no unit for aligns with the base chapter containing it.
        target = chapter_target(chapter, families.get(bases.get(doc_id, ""), {})) if chapter else None
        if target is not None:
            kind = RelationshipType.INHERITS_FROM if is_pointer(node.attributes.get("requirement_text") or "") else RelationshipType.AMENDS
            add(req_id, kind, target, [], origin="document_structure", chapter=chapter)
    for e in list(store.edges.values()):
        if e.relationship_type != RelationshipType.REFERENCES or e.metadata.get("origin") != "extraction" or e.source_node_id not in container:
            continue
        for location in e.metadata.get("locations") or []:
            target = chapter_target(location, families.get(revision_family(store.nodes, e.target_node_id), {}))
            if target is not None:
                add(e.source_node_id, RelationshipType.REFERENCES_CHAPTER, target, e.evidence, origin="extraction", chapter=location)


def _structure_bases(store: GraphStore, families: dict[str, dict[str, str]], container: dict[str, str]) -> dict[str, str]:
    """Delta document -> the analysed document whose chapter structure it follows: what its analysis
    found, else the same sentence search over the stored text (the base may have been added later)."""
    names = document_names(store)
    texts: dict[str, list[str]] = {}
    for req_id, doc_id in sorted(container.items()):
        if (node := store.nodes.get(req_id)) is not None:
            texts.setdefault(doc_id, []).append(node.attributes.get("requirement_text") or "")
    out: dict[str, str] = {}
    for doc_id, units in sorted(texts.items()):
        node = store.nodes.get(doc_id)
        if node is None:
            continue
        own = revision_family(store.nodes, doc_id)
        if ident := node.attributes.get("follows_structure_of"):
            candidates = [ident]
        else:
            found = (m for text in units for rx in FOLLOWS_RES if (m := rx.search(text)))
            candidates = [i for m in found if (i := names.resolve(" ".join(m.group("name").split())))]
        base = next((f for i in candidates if (f := document_family_id(canonical_input_identifier(i))) in families and f != own), None)
        if base is not None:
            out[doc_id] = base
    return out


def document_names(store: GraphStore) -> NameIndex:
    """Names and identifiers of the identified documents of a graph."""
    index = NameIndex()
    for n in store.nodes.values():
        ident = n.attributes.get("canonical_identifier")
        if n.node_type == "document" and ident and not n.attributes.get("revision_of"):
            for name in {ident, n.attributes.get("title"), n.attributes.get("document_name"), *n.attributes.get("names", [])} - {None, ""}:
                index.add(name, ident)
    return index


def resolve_name_nodes(store: GraphStore) -> list[tuple[str, str]]:
    """Join documents known only by name to the one identified document with that name, whichever was
    added first. A name shared by several documents stays as it is. Returns (name, identifier)."""
    index = document_names(store)
    done: list[tuple[str, str]] = []
    for node_id, node in sorted(store.nodes.items()):
        name = node.attributes.get("document_name") or node.label
        if not node_id.startswith("DOC-NAME-") or node.attributes.get("is_input_document") or not (ident := index.resolve(name)):
            continue
        target = document_family_id(canonical_input_identifier(ident))
        if target in store.nodes and target != node_id:
            _move_edges(store, node_id, target)
            attrs = store.nodes[target].attributes
            attrs["names"] = list(dict.fromkeys([*attrs.get("names", []), name, *node.attributes.get("names", [])]))
            attrs["referenced"] = True
            del store.nodes[node_id]
            done.append((name, ident))
    if done:
        store.refresh()
    return done


def _move_edges(store: GraphStore, old: str, new: str) -> None:
    """Point every edge of ``old`` at ``new``; evidence of an edge that already exists is added to it."""
    for rid, e in list(store.edges.items()):
        if old not in (e.source_node_id, e.target_node_id):
            continue
        del store.edges[rid]
        source, target = (new if n == old else n for n in (e.source_node_id, e.target_node_id))
        if source == target:
            continue
        moved = make_edge(source, e.relationship_type, target, e.evidence, **e.metadata)
        kept = store.edges.setdefault(moved.relationship_id, moved)
        if kept is moved:
            continue
        seen = {(x.requirement_id, x.quoted_text) for x in kept.evidence}
        kept.evidence += [x for x in moved.evidence if (x.requirement_id, x.quoted_text) not in seen]
        for key in ("sources", "locations", "mention_ids", "passage_ids"):
            if moved.metadata.get(key) or kept.metadata.get(key):
                kept.metadata[key] = list(dict.fromkeys([*kept.metadata.get(key, []), *moved.metadata.get(key, [])]))
