"""tests/test_library.py

Library folders (pipelines/library.py): nesting, categories, documents.yaml, laws, equal identifiers.
"""

from __future__ import annotations

import pytest
from helpers import BASE_DOC, build_library, write_pdf

from csr_lab.cli import main
from csr_lab.ingestion.loader import expand_inputs
from csr_lab.pipelines.graph_build import _safe
from csr_lab.pipelines.library import files_outside_pool, plan_bundles, reference_only_reason
from csr_lab.relationships.render import to_llm_markdown
from csr_lab.relationships.store import GraphStore


def test_every_folder_with_documents_is_a_category_parents_first(library):
    write_pdf(library / "Customers" / "top.pdf", BASE_DOC)
    bundles = plan_bundles(library, "folder", [".pdf"])
    assert [(b.name, b.category, len(b.files)) for b in bundles] == [
        ("Customers", "Customers", 1),
        ("Customers/Alpha", "Customers/Alpha", 1),
        ("Customers/Zeta Base/deep/er", "Customers/Zeta Base/deep/er", 1),
        ("Laws", "Laws", 1),
    ]
    assert [f.name for f in files_outside_pool(library, [".pdf"])] == ["notes.xlsx"]  # nothing is dropped silently
    assert len(plan_bundles(library, "all", [".pdf"])[0].files) == 4
    assert [b.name for b in plan_bundles(library, "file", [".pdf"])][1] == "Customers/Alpha/delta"


def test_a_folder_link_that_leads_back_up_is_not_followed_forever(library):
    try:
        (library / "Customers" / "loop").symlink_to(library, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not create links (Windows)")
    assert len(plan_bundles(library, "all", [".pdf"])[0].files) == 3


def test_result_names_stay_apart_and_short():
    assert _safe("bundle_a") == "bundle_a"
    assert _safe("A/B") != _safe("A_B") and len(_safe("x/" * 200)) < 60


def test_documents_yaml_is_inherited_from_every_folder_above(library, tmp_path, config):
    (library / "documents.yaml").write_text("documents:\n  - file: base.pdf\n    issuer: TRATON\n", encoding="utf-8")
    build_library(library, tmp_path, config)
    node = GraphStore.load(tmp_path / "g.json").nodes["DOC-HVG-BASE-100-REV-A"]
    assert (node.attributes["issuer"], node.attributes["issuer_source"]) == ("TRATON", "registry")


def test_laws_are_not_analysed_unless_asked(library, tmp_path, config):
    law = library / "Laws" / "directive.pdf"
    assert "Official Journal" in reference_only_reason(law, library, config)
    outcome = build_library(library, tmp_path, config)
    assert [x["file"] for x in outcome.summary["reference_only"]] == ["Laws/directive.pdf"]
    assert not any("Member States" in (n.attributes.get("requirement_text") or "") for n in GraphStore.load(tmp_path / "g.json").nodes.values())
    assert "Not analysed (leaf nodes" in (outcome.out_dir / "build_report.md").read_text(encoding="utf-8")
    for name in ("delta.pdf", "base.pdf"):  # customer documents are never caught
        assert reference_only_reason(next(library.rglob(name)), library, config) is None
    # documents.yaml decides when it names the issuer; a folder pattern covers its subfolders
    (library / "Laws" / "documents.yaml").write_text("documents:\n  - file: directive.pdf\n    issuer: TRATON\n", encoding="utf-8")
    assert reference_only_reason(law, library, config) is None
    config.graph_store.reference_only.folders = ["customers/zeta*"]
    assert reference_only_reason(next(library.rglob("base.pdf")), library, config) == "folder Customers/Zeta Base/deep/er"


def test_two_files_with_one_identifier_do_not_overwrite_each_other(library, tmp_path, config):
    write_pdf(library / "Customers" / "Beta" / "base copy.pdf", BASE_DOC.replace("ten years", "eleven years"))
    outcome = build_library(library, tmp_path, config)
    texts = " ".join(n.attributes.get("requirement_text") or "" for n in GraphStore.load(tmp_path / "g.json").nodes.values())
    assert "ten years" in texts and "eleven years" in texts
    assert outcome.summary["identifier_notes"] == ["Customers/Zeta Base/deep/er/base.pdf: same identifier as Customers/Beta/base copy.pdf; kept apart as ER-HVG-BASE-100"]
    # a newer copy at the same path still replaces the old one
    write_pdf(library / "Customers" / "Beta" / "base copy.pdf", BASE_DOC.replace("ten years", "twelve years"))
    build_library(library, tmp_path, config)
    texts = " ".join(n.attributes.get("requirement_text") or "" for n in GraphStore.load(tmp_path / "g.json").nodes.values())
    assert "twelve years" in texts and "eleven years" not in texts


def test_dry_run_lists_every_file_without_model_calls(library, tmp_path, capsys):
    assert main(["build-graph", str(library), "--strategy", "relationships", "--dry-run", "--graph", str(tmp_path / "g.json")]) == 0
    out = capsys.readouterr().out
    assert "Customers/Zeta Base/deep/er/" in out and "leaf  directive.pdf" in out and "words" in out
    assert not (tmp_path / "g.json").exists()


def test_categories_are_stored_and_shown_as_a_tree(library, tmp_path, config):
    build_library(library, tmp_path, config)
    store = GraphStore.load(tmp_path / "g.json")
    assert store.nodes["DOC-HVG-BASE-100-REV-A"].attributes["category"] == "Customers/Zeta Base/deep/er"
    view = to_llm_markdown(store.to_graph())
    assert "## Library folders" in view and "      - **er**" in view


def test_analyze_reads_a_folder_at_any_depth(library):
    write_pdf(library / "top.pdf", BASE_DOC)
    (library / ".hidden").mkdir()
    write_pdf(library / ".hidden" / "x.pdf", BASE_DOC)
    assert [f.name for f in expand_inputs([library])] == ["top.pdf", "delta.pdf", "base.pdf", "directive.pdf"]
