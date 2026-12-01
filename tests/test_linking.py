"""tests/test_linking.py

Links between documents of different runs (relationships/linking.py) and the `relationships` strategy.
"""

from __future__ import annotations

from helpers import build_library

from csr_lab.relationships.store import GraphStore
from csr_lab.relationships.validation import validate_graph


def test_chapter_links_and_names_do_not_depend_on_folders(library, tmp_path, config):
    build_library(library, tmp_path, config)
    store = GraphStore.load(tmp_path / "g.json")
    kinds = {(e.relationship_type.value, e.source_node_id, e.target_node_id) for e in store.edges.values()}
    # The delta document was analysed first, in another folder than the document it follows.
    assert ("amends", "REQ-HVG-DELTA-200-REV-B-1.1", "REQ-HVG-BASE-100-REV-A-1.1") in kinds
    assert ("inherits_from", "REQ-HVG-DELTA-200-REV-B-2", "REQ-HVG-BASE-100-REV-A-2") in kinds
    assert validate_graph(store.to_graph()).valid
    assert not any("potentially_conflicts_with" == k[0] for k in kinds)  # relationships only
    assert not any(n.startswith("DOC-NAME-HALVARD-BASE") for n in store.nodes)  # the name joined the identified document
