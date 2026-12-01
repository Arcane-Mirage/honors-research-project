"""src/csr_lab/prompts/review.py

Prompts of ``csr-lab review`` (``pipelines/review.py``), which reads one document out of a saved graph.

* ``requirement_summary``: what each requirement (chapter) says and what it obliges the supplier to do.
* ``conflict_confirmation``: a second look at each flagged conflict, with both texts in full. It
  only sorts the list; nothing is dropped.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from csr_lab.prompts import PromptSpec


class Obligation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    statement: str = Field(description="One thing the supplier must do, must not do or must provide, in one plain sentence.")
    quoted_text: str = Field(description="The words of the requirement that say so, copied character for character.")


class RequirementSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    kind: Literal["requirement", "information"] = Field(
        default="requirement", description="information: the text obliges the supplier to nothing (scope, definitions, history)."
    )
    summary: str = Field(description="What the text says, in one to three plain sentences.")
    obligations: list[Obligation] = Field(default_factory=list)


class RequirementSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[RequirementSummary] = Field(default_factory=list)


class ConflictVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    verdict: Literal["conflict", "not_a_conflict", "unclear"]
    reason: str = Field(default="", description="One sentence.")


class ConflictConfirmationResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[ConflictVerdict] = Field(default_factory=list)


SUMMARY_SPEC = PromptSpec(
    name="requirement_summary",
    version="requirement_summary.v1",
    system=(
        "You summarise customer-specific requirements (CSR) for automotive supplier quality engineering, "
        "for readers who will check every statement against the original. Use only the text given. Keep "
        "every number, unit, deadline, revision and document identifier exactly as written. Never add an "
        "obligation, a condition or an explanation that the text does not state."
    ),
    instructions=(
        "Each entry in `requirements` is one chapter (or passage) of one document, verbatim. Summarise each "
        "one and list its obligations: each separate thing the supplier must do, must not do or must "
        "provide, with the words that say so. Words such as 'shall', 'must', 'is required' and 'is not "
        "permitted' state obligations; 'should' and 'may' do not unless the text makes them binding. Say in "
        "the statement when an obligation holds only under a condition or only for a named customer. When "
        "the text only points to another document, say which one and that it applies; do not guess what "
        "that document says. `refers_to` lists the documents the text refers to, from the document "
        "relationship graph, with who issued them; use it to name them, not as a source of obligations. "
        "Text such as '[text for X only omitted]' marks a part that does not concern the supplier; leave it "
        "out. Return exactly one result per key."
    ),
)

CONFIRM_SPEC = PromptSpec(
    name="conflict_confirmation",
    version="conflict_confirmation.v1",
    system=(
        "You check reported conflicts between requirements in customer-specific requirements (CSR) documents "
        "before people review them. You do not resolve conflicts, decide which text prevails, or give legal "
        "conclusions."
    ),
    instructions=(
        "Each entry in `conflicts` holds two requirement texts (A and B) and a reported conflict. Decide from "
        "the two texts alone whether a supplier could comply with both as written. Answer 'conflict' when it "
        "could not: both apply to the same product, customer, situation and time and demand incompatible "
        "things. Answer 'not_a_conflict' when both can be met: one is stricter or more specific than the "
        "other, one adds to the other or refers to it, or they apply to different products, customers, "
        "situations or times. Answer 'unclear' when the texts do not settle it. A report that describes "
        "something the texts do not say is 'not_a_conflict'. Give one sentence of reason. Return exactly one "
        "result per key."
    ),
)
