"""src/csr_lab/prompts/transcription.py

Vision prompts: transcribe a scanned page (``ingestion/transcription.py``), and the note sent with
chapter figures (``ingestion/images.py``).
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, ConfigDict, Field

from csr_lab.prompts import PromptSpec


class PageTranscriptionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = Field(description="All text on the page, in reading order.")


SPEC = PromptSpec(
    name="page_transcription",
    version="transcription.v1",
    system=(
        "You transcribe scanned pages of customer-specific requirements (CSR) documents for automotive "
        "supplier quality engineering. Your transcription replaces the page's missing text layer, so it "
        "must be exact."
    ),
    instructions=(
        "The image is one page of a scanned document. Transcribe all of its text in reading order: "
        "headings with their numbers ('4.2 Delivery'), paragraphs, list items, table cells, headers and "
        "footers. Copy every word, number, identifier and punctuation mark as printed; do not correct, "
        "translate, summarise or complete anything. Keep line breaks between headings, paragraphs and "
        "list items. Write a table one row per line with cells separated by ' | '. Do not describe "
        "pictures, logos or stamps; transcribe only text in them. Write [illegible] for text you cannot "
        "read. A page without text gives an empty `text`."
    ),
)

# Sent before the figures of the chapters in a prompt (``StructuredLLM.call(images=...)``).
FIGURES_NOTE = (
    "Figures follow: images printed on the pages of these chapters, labelled FIG1, FIG2, ... "
    "Each chapter's `figures` lists the labels of the figures on its pages. Use them only to "
    "understand what the chapter says. Every quoted_text must still be copied from the input "
    "text, and a document counts as referenced only when the text names it."
)
FIGURES_VERSION = "figures.v1@" + hashlib.sha256(FIGURES_NOTE.encode()).hexdigest()[:8]


def with_figures(user: str, prompt_version: str, sent: bool) -> tuple[str, str]:
    """The user message and prompt version of a call that sends figures (unchanged when none are sent)."""
    if not sent:
        return user, prompt_version
    return f"{user}\n\n{FIGURES_NOTE}", f"{prompt_version}+{FIGURES_VERSION}"
