"""src/csr_lab/ingestion/forms.py

What a blank form is for (``processing.spreadsheets.form_purpose``).

An Excel workbook whose sheets are all forms (``xlsx.py``: labels and empty fields, no table, little
prose) is analysed as one passage, since forms rarely state requirements. Its text is sent to the model
once, when it is loaded (``pipelines/run.load_inputs``; task ``form_purpose``), and the answer becomes
``InputDocument.form_purpose``, shown on the document's graph node. The form's printed name becomes the
title when the document has none and the name is found in the text.

Answers are cached in ``purpose_cache`` under the file's hash, the model and the prompt version, so
every strategy and every later run sees the same answer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from csr_lab.config import AppConfig
from csr_lab.ingestion.xlsx import is_form_workbook
from csr_lab.llm.interface import CallRecorder, StructuredLLM
from csr_lab.prompts import forms as prompt
from csr_lab.schemas import InputDocument


class FormReader:
    """Asks the model what each blank form is for; ``close()`` releases the model connection."""

    def __init__(self, config: AppConfig, llm: StructuredLLM | None = None):
        from csr_lab.llm.provider import create_provider  # imported here: provider imports the LLM stack

        self.config = config
        self.settings = config.processing.spreadsheets
        self.recorder = llm.recorder if llm else CallRecorder()
        self._provider = None if llm else create_provider(config.llm)
        self.llm = llm or StructuredLLM(self._provider, config.llm, self.recorder)
        self.cache_dir = config.resolve_path(self.settings.purpose_cache)
        key = json.dumps([config.llm.model, prompt.SPEC.fingerprint, self.settings.form_max_chars])
        self.key = hashlib.sha256(key.encode()).hexdigest()[:10]

    def close(self) -> None:
        if self._provider is not None:
            self._provider.close()

    def _cache_file(self, doc: InputDocument) -> Path:
        return self.cache_dir / f"{doc.sha256[:20]}-{self.key}.json"

    def read(self, documents: list[InputDocument]) -> list[InputDocument]:
        answers: dict[str, dict] = {}
        todo = []
        for d in documents:
            try:
                answers[d.document_id] = json.loads(self._cache_file(d).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                todo.append(d)

        def run(d: InputDocument):
            text = d.text or ""
            payload = {"file": d.filename, "sheets": [s.name for s in d.sheets], "text": text[: self.settings.form_max_chars]}
            if len(text) > self.settings.form_max_chars:
                payload["note"] = f"the text was cut after {self.settings.form_max_chars} characters"
            system, user = prompt.SPEC.render(payload)
            return d, self.llm.call(
                task="form_purpose",
                stage="form_purpose",
                system=system,
                user=user,
                response_model=prompt.FormPurposeResponse,
                prompt_version=prompt.SPEC.fingerprint,
            )

        failed: dict[str, str] = {}
        for d, result in self.llm.map(run, todo):
            if not result.ok or result.value is None:
                failed[d.document_id] = "; ".join(result.errors)[:200]
                continue
            answers[d.document_id] = result.value.model_dump()
            out = self._cache_file(d)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({**answers[d.document_id], "model": self.config.llm.model, "file": d.filename}, ensure_ascii=False, indent=1), encoding="utf-8")

        updated = []
        for d in documents:
            if d.document_id in failed:
                updated.append(d.model_copy(update={"warnings": [*d.warnings, f"form purpose not read: {failed[d.document_id]}"]}))
                continue
            answer = answers.get(d.document_id) or {}
            update: dict = {"form_purpose": (answer.get("purpose") or "").strip() or None}
            name = (answer.get("form_name") or "").strip()
            if d.title is None and name and name.lower() in " ".join((d.text or "").split()).lower():
                update.update(title=name, title_source="form")
            note = f"blank form: its purpose was read by {self.config.llm.model} (form_purpose)"
            updated.append(d.model_copy(update={**update, "warnings": [*d.warnings, note]}))
        return updated


def read_form_purposes(documents: list[InputDocument], config: AppConfig) -> list[InputDocument]:
    """``documents`` with ``form_purpose`` set on the workbooks of blank forms (when enabled)."""
    forms = [d for d in documents if is_form_workbook(d) and d.parse_status in ("ok", "partial")]
    if not forms or not config.processing.spreadsheets.form_purpose:
        return documents
    try:
        reader = FormReader(config)
    except Exception as exc:  # noqa: BLE001 - no model available: the forms are still analysed
        note = f"form purpose not read: the model is not available ({str(exc)[:150]})"
        ids = {d.document_id for d in forms}
        return [d.model_copy(update={"warnings": [*d.warnings, note]}) if d.document_id in ids else d for d in documents]
    try:
        done = {d.document_id: d for d in reader.read(forms)}
    finally:
        reader.close()
    return [done.get(d.document_id, d) for d in documents]
