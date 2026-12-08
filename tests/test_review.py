"""tests/test_review.py

`csr-lab review`: one document's requirements and potential conflicts out of a saved graph.
"""

from __future__ import annotations

import json

import pytest
from helpers import DELTA_DOC, ScriptedProvider, build_library, write_pdf

from csr_lab.cli import main
from csr_lab.config import CustomerSpec
from csr_lab.pipelines.graph_build import build_graph
from csr_lab.pipelines.review import find_document, review_document
from csr_lab.pipelines.review_output import outline, review_markdown, write_review
from csr_lab.relationships.store import GraphStore


@pytest.fixture
def graph(library, tmp_path, config):
    build_library(library, tmp_path, config)
    return GraphStore.load(tmp_path / "g.json")


def test_review_reads_the_graph_and_never_changes_it(graph, config, tmp_path):
    before = graph.fingerprint()
    r = review_document(graph, "HVG DELTA 200", config)
    assert graph.fingerprint() == before
    assert len(r.requirements) == 3 and all(q.summary for q in r.requirements) and r.info["problems"] == []
    assert "reference_extraction" not in {c for c in r.info["stage_tokens"]}  # nothing is extracted again
    records = next(q for q in r.requirements if "three years" in q.text)
    assert records.obligations[0]["quote_found"] and any("HVG-BASE-100" in x for x in records.linked_chapters)
    paths = write_review(r, tmp_path / "rev")
    assert [p.name for p in paths] == ["review.md", "conflicts.csv", "review.json"]
    assert not (tmp_path / "rev" / "requirements.csv").exists()
    # The JSON keeps each requirement's parents; chapter '1 Records' has no text of its own.
    saved = json.loads((tmp_path / "rev" / "review.json").read_text(encoding="utf-8"))
    one_one = next(q for q in saved["requirements"] if q["chapter"] == "1.1")
    assert one_one["section_path"] == ["1 Records"] and one_one["text"].strip()
    # The Markdown is an outline: the heading-only chapter appears once, above its clause.
    rows = [(x.level, x.chapter, x.requirement is None) for x in outline(r.requirements)]
    assert rows == [(1, "0", False), (1, "1", True), (2, "1.1", False), (1, "2", False)]
    md = review_markdown(r)
    assert "Offline mock model" in md and md.index("### 1 Records") < md.index("#### 1.1")


def test_review_finds_conflicts_with_a_document_in_another_folder_and_keeps_all_of_them(graph, config):
    def respond(task, payload, request):
        if task == "requirement_summary":
            return {"results": [{"key": x["key"], "summary": "S", "obligations": [{"statement": "Invented.", "quoted_text": "words that are not there"}]} for x in payload["requirements"][:1]]}
        if task == "conflict_analysis":
            return {"assessments": [
                {"pair_id": p["pair_id"], "potential_conflict": True, "conflict_type": "numeric_incompatibility", "description": "ten vs three years",
                 "evidence": [{"requirement_id": k, "quoted_text": p[f"requirement_{k.lower()}"]["text"][:30]} for k in "AB"]}
                for p in payload["pairs"]
            ]}
        return {"results": [{"key": c["key"], "verdict": "not_a_conflict", "reason": "different"} for c in payload["conflicts"][:1]]}

    r = review_document(graph, "HVG-DELTA-200", config, provider=ScriptedProvider(respond))
    cross = [c for c in r.conflicts if not all(s["in_this_document"] for s in c["sides"])]
    assert any({s["document"] for s in c["sides"]} == {"HVG-DELTA-200", "HVG-BASE-100"} for c in cross)
    assert {c["second_check"] for c in r.conflicts} <= {"not checked", "not_a_conflict"} and any(c["second_check"] == "not_a_conflict" for c in r.conflicts)
    assert all(c["review_status"] == "requires_human_review" for c in r.conflicts)
    assert [c["id"] for c in r.conflicts] == [f"C{i}" for i in range(1, len(r.conflicts) + 1)]
    assert len([p for p in r.info["problems"] if "not summarised" in p]) == 2  # unanswered requirements are named, not hidden
    assert "⚠" in review_markdown(r)  # a quote that is not in the text is marked
    off = review_document(graph, "HVG-DELTA-200", config, conflicts=False)
    assert off.conflicts == [] and off.info["conflicts_checked"] is False


def test_review_names_what_it_has_when_the_document_is_unknown(graph, config, tmp_path, capsys):
    with pytest.raises(ValueError, match="HVG-BASE-100, HVG-DELTA-200"):
        find_document(graph, "CVS10")
    assert main(["review", "CVS10", "--graph", str(tmp_path / "g.json"), "--llm", "mock"]) == 1
    assert "Analysed documents" in capsys.readouterr().err
    assert main(["review", "x", "--graph", str(tmp_path / "missing.json"), "--llm", "mock"]) == 1


def test_review_hides_text_for_non_customers_only(tmp_path, config):
    root = tmp_path / "lib"
    write_pdf(root / "a.pdf", DELTA_DOC.replace("See Halvard Base Manual. No additional requirements.", "Labels are required.\n\nOtherCo: Use blue labels.\n\nNavistar/OtherCo: Use red labels."))
    config.system_prompt.customers, config.system_prompt.non_customer_names = [CustomerSpec(name="Navistar")], {"OtherCo": []}
    build_graph(root, config=config, strategy="relationships", graph_path=tmp_path / "g.json", output_root=tmp_path / "out")
    shown = []

    def respond(task, payload, request):
        shown.extend(x["text"] for x in payload.get("requirements", []))
        return {"results": []}

    r = review_document(GraphStore.load(tmp_path / "g.json"), "HVG-DELTA-200", config, conflicts=False, provider=ScriptedProvider(respond))
    text = " ".join(shown)
    assert "blue labels" not in text and "red labels" in text
    assert any(q.hidden == ["OtherCo"] for q in r.requirements)
