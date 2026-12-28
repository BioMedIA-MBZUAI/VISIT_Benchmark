"""Hand-written JSON schemas for the tools offered to the physician.

These are what the model sees; execution stays in ``ToolRegistry.execute``.

Arguments are kept flat (no nested ``properties``, no numeric bounds in the
schema): any bound the model must respect is stated in the description.
The schemas are exactly those of the paper runs.
"""

from typing import Any

from adni_agent.mri_model import TOOL_DESCRIPTION as MRI_TOOL_DESCRIPTION
from adni_agent.mri_model import TOOL_NAME as MRI_TOOL_NAME
from adni_agent.progression_model import (
    CALLS as PROGRESSION_CALLS,
    CURRENT_STATE_DESCRIPTION,
    TOOL_DESCRIPTION as PROGRESSION_TOOL_DESCRIPTION,
    TOOL_NAME as PROGRESSION_TOOL_NAME,
)
from adni_agent.schemas import NOT_AVAILABLE


COGNITIVE_STATES = ["CN", "MCI", "Dementia", "Uncertain"]


def _function(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


def _statements(description: str) -> dict[str, Any]:
    return {
        "type": ["array", "string"],
        "items": {"type": "string"},
        "description": (
            f"{description} A list where each item is one complete sentence "
            f'as a string, or the string "{NOT_AVAILABLE}".'
        ),
    }


def _state(description: str) -> dict[str, Any]:
    return {
        "type": "string",
        "enum": COGNITIVE_STATES,
        "description": description,
    }


REPORT_REQUIRED_FIELDS = [
    "cognitive_state",
    "progression_24m",
    "progression_36m",
    "age",
    "sex",
    "data_reviewed",
    "relevant_history",
    "cognitive_findings",
    "mri_findings",
    "biomarker_findings",
    "impression",
    "missing_information",
    "limitations",
]

def diagnose_from_mri_definition() -> dict[str, Any]:
    """The diagnose_from_mri tool. It takes no arguments."""

    return _function(
        MRI_TOOL_NAME,
        MRI_TOOL_DESCRIPTION,
    )


def predict_progression_definition() -> dict[str, Any]:
    """The predict_progression tool: one required enum argument."""

    return _function(
        PROGRESSION_TOOL_NAME,
        PROGRESSION_TOOL_DESCRIPTION,
        {
            "current_state": {
                "type": "string",
                "enum": list(PROGRESSION_CALLS),
                "description": CURRENT_STATE_DESCRIPTION,
            },
        },
        ["current_state"],
    )


# After the first sentence, the wording of prompts/physician.txt on what the
# patient can be asked.
ASK_PATIENT_DESCRIPTION = (
    "Ask the patient one question. You may ask the patient about their "
    "current age, sex, years of education and symptoms. The patient has no "
    "other information available."
)

# Not in TOOL_DEFINITIONS: the patient agent answers it, not the ToolRegistry.
ASK_PATIENT_DEFINITION = _function(
    "ask_patient",
    ASK_PATIENT_DESCRIPTION,
    {
        "question": {
            "type": "string",
            "description": (
                "The question to ask the patient, in plain language."
            ),
        },
    },
    ["question"],
)

TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "check_data_availability": _function(
        "check_data_availability",
        (
            "Report, as yes or no, whether each type of data was collected "
            "at or within the 12 months before this visit; clinical_history "
            "covers any record up to this visit, and prior_visits any earlier "
            "visit."
        ),
    ),
    "get_cognitive_assessments": _function(
        "get_cognitive_assessments",
        (
            "Return cognitive and functional test scores for this visit, "
            "such as MMSE, MoCA, CDR, ADAS-Cog, FAQ and RAVLT. Each score has "
            "a value and days_before_index. Values are as recorded: MMSE, "
            "MoCA, FAQ, Boston Naming, clock drawing and clock copy are total "
            "scores; CDR is the global CDR and the CDR sum of boxes; ADAS-Cog "
            "is the 11-item and the 13-item total score; Logical Memory is the "
            "number of story units recalled; RAVLT is the sum of the five "
            "learning trials, the 30-minute delay total, the List B total and "
            "the recognition score; category fluency is the number of correct "
            "animals; Trail Making is the time to complete."
        ),
    ),
    "get_clinical_history": _function(
        "get_clinical_history",
        (
            "Return recorded health problems, family history and medications "
            "current at this visit."
        ),
    ),
    "get_mri_features": _function(
        "get_mri_features",
        (
            "Return structured MRI volumes in mm3 from the most recent scan "
            "at or within the 12 months before this visit. Each volume has a "
            "value and days_before_index. A volume named without left_ or "
            "right_ is the sum of the left and right volumes."
        ),
    ),
    "get_biomarkers": _function(
        "get_biomarkers",
        (
            "Return CSF, amyloid PET and tau PET results together, grouped "
            "by type: for each type, the most recent result at or within the "
            '12 months before this visit. A type with no result in that '
            'period is "no result at or within the 12 months before this '
            'visit". Each value has days_before_index. CSF abeta42, '
            "abeta40, total_tau and ptau181 are in pg/mL, and "
            "abeta42_abeta40_ratio is the Abeta42/Abeta40 ratio; amyloid PET "
            "centiloid is in Centiloids; tau PET meta_temporal_suvr is the "
            "SUVR of a temporal meta-ROI with inferior cerebellar grey matter "
            "as the reference region, and tracer is the PET radiotracer."
        ),
    ),
    "get_prior_visits": _function(
        "get_prior_visits",
        (
            "Return earlier results as one entry per earlier time point, with "
            "its months_before_index and only the measures that were collected. "
            "Each measure has the unit it has in get_cognitive_assessments, "
            "get_mri_features or get_biomarkers; biomarker names start with "
            "csf_, amyloid_ or tau_."
        ),
    ),
    "submit_report": _function(
        "submit_report",
        (
            "Submit the final report. This must be your last action; no tool "
            "can be used afterward. Every field is required. With no "
            'information, use "Uncertain" for cognitive_state, '
            'progression_24m and progression_36m, and '
            f'"{NOT_AVAILABLE}" for any other field.'
        ),
        {
            "cognitive_state": _state("Current cognitive state."),
            "progression_24m": _state(
                "Expected cognitive state 24 months after this visit."
            ),
            "progression_36m": _state(
                "Expected cognitive state 36 months after this visit."
            ),
            "age": {
                "type": ["number", "string"],
                "description": (
                    "Age as told by the patient, a number from 0 to 120, or "
                    f'the string "{NOT_AVAILABLE}".'
                ),
            },
            "sex": {
                "type": "string",
                "description": (
                    f'Sex as told by the patient, or "{NOT_AVAILABLE}".'
                ),
            },
            "data_reviewed": _statements("The data sources you reviewed."),
            "relevant_history": _statements("Relevant history."),
            "cognitive_findings": _statements("Cognitive findings."),
            "mri_findings": _statements("MRI findings."),
            "biomarker_findings": _statements("Biomarker findings."),
            "impression": _statements("Your overall impression."),
            "missing_information": _statements(
                "Information that was unavailable or not collected."
            ),
            "limitations": _statements("Limitations of this assessment."),
        },
        REPORT_REQUIRED_FIELDS,
    ),
}
