"""diagnose_from_mri: look up the stored Qiu et al. 2022 MRI-model result.

The model is not run here; mri_model/run_qiu.py ran it offline and the case
builder stored the result in tool_data.mri_model.
"""

from typing import Any

from adni_agent.mri_model import (
    MRI_LABELS,
    TOOL_NAME,
    mri_model_available,
    tool_output,
)
from adni_agent.session import CaseSession


class MRIModelTools:
    """Session-bound diagnose_from_mri tool."""

    def __init__(self, session: CaseSession) -> None:
        self.session = session

    def diagnose_from_mri(self) -> dict[str, Any]:
        """Return the model's stored classification, or {"available": false}."""

        self.session.record_tool_call(TOOL_NAME)

        try:
            block = self.session.get_tool_context().mri_model
        except Exception as error:
            return {
                "status": "error",
                "tool_name": TOOL_NAME,
                "data": {},
                "message": (
                    "An unexpected internal error prevented data "
                    f"retrieval: {error}"
                ),
            }

        # The trace gets the label setting (always nc_mci_de, as in the paper's
        # traces) and nothing else.
        self.session.record_trace_detail({"mri_labels": MRI_LABELS})
        available = mri_model_available(block)

        return {
            "status": "success" if available else "unavailable",
            "tool_name": TOOL_NAME,
            "data": tool_output(block),
            "message": None,
        }
