"""tests/test_build_resume.py

Adding to, continuing and repairing a graph build: new files, gaps, token budget, a dead connection.
"""

from __future__ import annotations

from helpers import BASE_DOC, ScriptedProvider, build_library, write_pdf

from csr_lab.llm.interface import LLMProviderError


def test_only_new_files_of_a_folder_are_analysed(library, tmp_path, config):
    build_library(library, tmp_path, config)
    write_pdf(library / "Customers" / "Alpha" / "new.pdf", BASE_DOC.replace("HVG-BASE-100", "HVG-NEW-300"))
    rows = build_library(library, tmp_path, config).rows
    assert [(r["bundle"], r["status"], r["file_names"]) for r in rows if not r["status"].startswith("skipped")] == [
        ("Customers/Alpha", "completed", ["Customers/Alpha/new.pdf"])
    ]


def _flaky(monkeypatch, fail):
    """Every run gets a scripted model; ``fail(task)`` says which calls break."""

    def respond(task, payload, request):
        if fail(task):
            return "not json"
        if task == "reference_extraction":
            return {"results": [{"requirement_id": r["requirement_id"], "references": []} for r in payload["requirements"]]}
        return {"results": [], "decisions": []}

    monkeypatch.setattr("csr_lab.pipelines.run.create_provider", lambda *a, **k: ScriptedProvider(respond))


def test_gaps_are_remembered_and_retried(library, tmp_path, config, monkeypatch):
    broken = {"on": True}
    _flaky(monkeypatch, lambda task: broken["on"] and task == "reference_extraction")
    first = build_library(library, tmp_path, config)
    assert set(first.summary["incomplete_files"]) == {"Customers/Alpha/delta.pdf", "Customers/Zeta Base/deep/er/base.pdf"}
    broken["on"] = False
    assert all(r["status"].startswith("skipped") for r in build_library(library, tmp_path, config).rows)  # not silently paid for again
    retried = build_library(library, tmp_path, config, retry_incomplete=True)
    assert [r["status"] for r in retried.rows] == ["completed", "completed"] and retried.summary["incomplete_files"] == []


def test_build_stops_when_every_call_fails(library, tmp_path, config, monkeypatch):
    class Down(ScriptedProvider):
        def generate(self, request):
            raise LLMProviderError("HTTP 401: wrong key")

    monkeypatch.setattr("csr_lab.pipelines.run.create_provider", lambda *a, **k: Down(lambda *x: ""))
    outcome = build_library(library, tmp_path, config)
    assert len(outcome.rows) == 1 and "every model call failed" in outcome.rows[0]["error"]
    assert not (tmp_path / "g.json").exists()


def test_token_budget_stops_the_build_and_a_second_run_continues(library, tmp_path, config):
    outcome = build_library(library, tmp_path, config, max_tokens=1)
    assert outcome.rows[0]["status"] == "completed_with_errors" and outcome.rows[1]["status"].startswith("not run")
    done = build_library(library, tmp_path, config, retry_incomplete=True)
    assert [r["status"] for r in done.rows] == ["completed", "completed"]
