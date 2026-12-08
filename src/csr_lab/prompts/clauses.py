"""src/csr_lab/prompts/clauses.py

Stage prompt: name the heading lines where the clauses of one chapter begin (``chunking.clause_split``).

The model returns only the heading lines, never the chapter text, so the answer is a few tokens
per clause. ``ingestion/clauses.py`` finds each line in the chapter and cuts there.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from csr_lab.prompts import PromptSpec


class ClauseHeadingsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    headings: list[str] = Field(
        default_factory=list,
        description="The heading line of every clause inside the chapter, copied exactly, in reading order.",
    )


SPEC = PromptSpec(
    name="clause_splitting",
    version="clauses.v1",
    system=(
        "You find where the clauses of one chapter of a customer-specific requirements (CSR) document "
        "begin, so that the chapter can be cut into one row per clause. You never rewrite the text."
    ),
    instructions=(
        "`text` is one chapter of a document (its number is `chapter`, its heading `title`; the chapter's "
        "own heading line is not in `text`). List the heading line of every clause or sub-clause inside "
        "`text` that has a heading of its own, at any depth: a numbered heading such as "
        "'4.4.1.4 Analysis parts with export or transport restrictions' or '4.4.1.1.1 Further details for "
        "...', or an unnumbered heading line that starts a new sub-section.\n"
        "Copy each heading line exactly as it is printed at the start of its line (number and heading "
        "words), in the order they appear. A heading wrapped over two lines is copied whole, its lines "
        "joined with a space. Do not list: the chapter's own heading; numbered or lettered "
        "list items inside a clause ('1. Customer Requirements XS-10', 'a) ...'); customer labels that "
        "start a paragraph ('MAN:', 'Navistar:'); table rows; lines that start with a number only because "
        "a sentence wrapped ('10 years after ...'); mentions of other clauses ('see 4.4.1.3').\n"
        "Return an empty list when the chapter has no clauses of its own. Return nothing else."
    ),
)
