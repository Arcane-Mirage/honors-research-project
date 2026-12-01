"""src/csr_lab/ingestion/transcription.py

Text for scanned PDF pages, read from the page image by a vision model
(``processing.images.scanned_pages: transcribe``).

A page whose text layer holds fewer than ``pdf_min_chars_per_page`` characters is rendered
(``images.render_page``) and sent to the model (task ``page_transcription``); the reply becomes
the page's text before anything else happens, so running-header removal, chapter splitting,
grounding and offsets work on a transcribed page as on any other. ``InputDocument.transcribed_pages``
says which pages these are: their text is verbatim relative to the transcription, not to the PDF.

This happens when a document is *loaded* (``pipelines/run.load_inputs``), once per bundle, so every
strategy of an experiment analyses the same text. Each page's transcription is cached in
``processing.images.transcription_cache`` under the file's hash, the page, the model, the prompt
version and the image settings; a later run, or ``build-graph`` after a change elsewhere in the
library, reads it back instead of asking again. Delete the folder to transcribe again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from csr_lab.config import AppConfig
from csr_lab.ingestion.images import PILLOW_HINT, PromptImage, encode_for_model, pillow_available, render_page
from csr_lab.llm.interface import CallRecorder, StructuredLLM
from csr_lab.prompts import transcription as prompt


class PageTranscriber:
    """Transcribes pages of one or more PDFs; ``close()`` releases the model connection."""

    def __init__(self, config: AppConfig, llm: StructuredLLM | None = None):
        from csr_lab.llm.provider import create_provider  # imported here: provider imports the LLM stack

        self.config = config
        self.settings = config.processing.images
        self.recorder = llm.recorder if llm else CallRecorder()
        self._provider = None if llm else create_provider(config.llm)
        self.llm = llm or StructuredLLM(self._provider, config.llm, self.recorder)
        self.cache_dir = config.resolve_path(self.settings.transcription_cache)
        key = json.dumps([config.llm.model, prompt.SPEC.fingerprint, self.settings.render_dpi, self.settings.max_side])
        self.key = hashlib.sha256(key.encode()).hexdigest()[:10]
        self.from_cache = 0

    def close(self) -> None:
        if self._provider is not None:
            self._provider.close()

    def _cache_file(self, file_sha: str, page: int) -> Path:
        return self.cache_dir / f"{file_sha[:20]}-p{page:04d}-{self.key}.json"

    def transcribe(self, path: Path, file_sha: str, pages: list[int]) -> tuple[dict[int, str], list[str]]:
        """Text per page (pages the model could not read are missing) and warnings."""
        texts: dict[int, str] = {}
        warnings: list[str] = []
        todo: list[tuple[int, PromptImage]] = []
        for page in pages:
            cached = self._cache_file(file_sha, page)
            if cached.is_file():
                try:
                    texts[page] = json.loads(cached.read_text(encoding="utf-8"))["text"]
                    self.from_cache += 1
                    continue
                except (OSError, ValueError, KeyError):
                    pass  # a damaged cache entry: transcribe again
            raw = render_page(path, page, self.settings)
            if raw is None:
                warnings.append(f"page {page}: no page image to transcribe")
                continue
            mime, data = encode_for_model(raw, self.settings.max_side)
            todo.append((page, PromptImage(label=f"PAGE{page}", caption=f"Page {page}", mime=mime, data=data)))

        def run(item: tuple[int, PromptImage]):
            page, image = item
            system, user = prompt.SPEC.render({"page": page})
            return page, self.llm.call(
                task="page_transcription",
                stage="transcribe_pages",
                system=system,
                user=user,
                response_model=prompt.PageTranscriptionResponse,
                prompt_version=prompt.SPEC.fingerprint,
                images=[image],
            )

        for page, result in self.llm.map(run, todo):
            if not result.ok or result.value is None:
                warnings.append(f"page {page}: transcription failed: {'; '.join(result.errors)[:200]}")
                continue
            texts[page] = result.value.text
            path_out = self._cache_file(file_sha, page)
            path_out.parent.mkdir(parents=True, exist_ok=True)
            record = {"text": result.value.text, "model": self.config.llm.model, "prompt_version": prompt.SPEC.fingerprint, "page": page}
            path_out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        return texts, warnings


def make_transcriber(config: AppConfig) -> tuple[PageTranscriber | None, str | None]:
    """A transcriber when ``scanned_pages: transcribe`` can work, else (None, why not)."""
    if config.processing.images.scanned_pages != "transcribe":
        return None, None
    if not config.llm.vision:
        return None, f"scanned pages were not transcribed: the model ({config.llm.model}) is not marked `vision: true` in its LLM profile"
    if not pillow_available():
        return None, f"scanned pages were not transcribed: {PILLOW_HINT}"
    return PageTranscriber(config), None
