"""src/csr_lab/prompts/forms.py

What a blank form is for (``ingestion/forms.py``): an Excel workbook of forms only.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from csr_lab.prompts import PromptSpec


class FormPurposeResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    purpose: str = Field(description="One to three sentences: what the form records, who fills it in, and when or for what.")
    form_name: str | None = Field(default=None, description="The form's name as printed on it, copied exactly; null when none is printed.")


SPEC = PromptSpec(
    name="form_purpose",
    version="forms.v1",
    system=(
        "You read blank forms and templates that automotive customers give their suppliers with their "
        "customer-specific requirements (CSR): checklists, declarations, approval requests, report templates."
    ),
    instructions=(
        "The input is the text of an Excel workbook of blank forms: each sheet starts with 'Sheet: <name>', "
        "each line is one row, and cells are separated by ' | '. Empty fields are not shown. Say in `purpose`, "
        "in one to three plain sentences, what the form records, who fills it in, and when or for what "
        "(for example 'Supplier self-assessment of sub-supplier management, filled in by the supplier and "
        "sent with the PPAP submission'). Base it only on the text; say 'unclear' for what the text does not "
        "show. In `form_name` copy the form's name exactly as printed on it, or null when it prints none."
    ),
)
