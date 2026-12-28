"""Tools that extract structured information from a patient case.

Tool results hold only what the physician should read. Provenance and other
source detail go to the run trace through ``session.record_trace_detail``.
"""

from copy import deepcopy
from typing import Any

from adni_agent.agent_view import shown_name
from adni_agent.free_text import rewrite_health_text
from adni_agent.mri_model import mri_model_available
from adni_agent.progression_model import progression_model_available
from adni_agent.prior_visits import build_prior_visit_entries, has_prior_visit_values
from adni_agent.relative_dates import parse_day, relative_clinical_view, relative_mri_view
from adni_agent.schemas import ToolAccessibleData
from adni_agent.session import CaseSession


# Stored for the trace, never shown to the physician. The index visit's
# calendar date (index_date in each block, index_visit_date in demographics)
# stays in the case file, gold and trace_detail; the physician gets only
# offsets from it (days_before_index, months_before_index). The other stored
# dates (scan dates, medication dates, onset years) become offsets too, in
# adni_agent/relative_dates.py.
TRACE_ONLY_FIELDS = frozenset(
    {
        "index_date",
        "index_visit_date",
        "provenance",
        "source_values",
        "measurement_metadata",
        "description_dictionary_metadata",
        "image_uid",
        "freesurfer_version",
        "batch",
        "batch_meaning",
        "assay_provenance",
        "excluded_measurements",
        "index_row_offsets",
        # A medication's status as the adapter derived it; the agent gets one
        # plain-words "status" instead (MEDICATION_STATUS_TEXT).
        "status_at_index",
        "status_summary",
        "status_basis",
    }
)

# The one medication field the agent sees, per stored status_at_index. Only
# "active" and "unknown" can reach a case: the adapter keeps a medication only
# when it started on or before the index and had not ended before it
# (medication_current_at_index), which rules the other two out. Their wording
# is here so a change in the adapter cannot show a raw code; any other stored
# value is shown as unknown, never as itself.
MEDICATION_STATUS_TEXT = {
    "active": "taking at this visit",
    "unknown": "recorded before this visit; not known whether still taken",
    "ended_before_index": "recorded as stopped before this visit",
    "not_started_at_index": "recorded as started after this visit",
}

# Fields of a stored block that describe its measurements.
CONTEXT_FIELDS = frozenset(
    {
        "visit",
        "tracer",
        "assay",
        "acquisition_date",
        "acquisition_metadata",
        "morphometry_date",
    }
)

# Acquisition fields kept in the case file and trace_detail but not shown:
# field strength (1.5T/3T, and which column holds it) points to the ADNI phase.
HIDDEN_ACQUISITION_FIELDS = frozenset({"field_strength", "field_strength_t"})

# Biomarker fields kept in the case file and trace_detail but not shown: the
# amyloid tracer points to the ADNI phase, and the agent gets Centiloid only.
# No block shows the "visit" label: a value can be up to 12 months old, and
# its days_before_index gives its age.
# PET rows that failed QC are never selected (adni_agent/adni_adapter.py), so the PET QC
# line is not shown either; the raw flag stays in the case file.
HIDDEN_BIOMARKER_FIELDS = {
    "csf": frozenset({"visit"}),
    "amyloid_pet": frozenset({"tracer", "summary_suvr", "qc_summary", "visit"}),
    "tau_pet": frozenset({"qc_summary", "visit"}),
}

# The 12-month rule (adni_agent/adni_adapter.py, DEFAULT_LOOKBACK_MONTHS): what the
# agent is told when a type has no result in the window, worded alike in every
# tool, with nothing about other tools.
TWELVE_MONTHS = "at or within the 12 months before this visit"
NO_RECENT_RESULT = f"no result {TWELVE_MONTHS}"
NO_RECENT_MESSAGE = {
    "get_cognitive_assessments": f"No cognitive or functional test result {TWELVE_MONTHS}.",
    "get_mri_features": f"No MRI result {TWELVE_MONTHS}.",
    "get_biomarkers": f"No CSF, amyloid PET or tau PET result {TWELVE_MONTHS}.",
}

# Stored availability keys that have a different name for the physician.
AVAILABILITY_NAMES = {"longitudinal_data": "prior_visits"}

# Stored availability keys not reported to the physician. "demographics" is
# the tool-only index-visit block, which no tool returns; age, sex and
# education come from the patient.
AVAILABILITY_HIDDEN = frozenset({"demographics"})

BIOMARKER_SOURCES = {
    "csf": "csf_biomarkers",
    "amyloid_pet": "amyloid_pet",
    "tau_pet": "tau_pet",
}


def trim_for_agent(value: Any) -> Any:
    """Copy stored data without its trace-only fields, at any depth."""

    if isinstance(value, dict):
        return {
            key: trim_for_agent(item)
            for key, item in value.items()
            if key not in TRACE_ONLY_FIELDS
        }

    if isinstance(value, list):
        return [trim_for_agent(item) for item in value]

    return deepcopy(value)


def qc_summary(block: dict[str, Any]) -> str | None:
    """Reduce stored MRI or PET QC to one line."""

    qc = block.get("qc")

    if not isinstance(qc, dict):
        return None

    if "raw_value" in qc:
        meaning = qc.get("meaning")
        return (
            f"QC flag: {qc['raw_value']} ({meaning})."
            if meaning
            else f"QC flag: {qc['raw_value']}."
        )

    parts = [
        f"{label}: {qc[key]}"
        for label, key in (
            ("overall QC", "overall_qc_raw"),
            ("temporal", "temporal_qc_raw"),
            ("ventricular", "ventricular_qc_raw"),
            ("hippocampal", "hippocampal_qc_raw"),
            ("processing", "processing_status_raw"),
        )
        if qc.get(key)
    ]
    summary = "; ".join(parts) if parts else "QC not recorded"
    withheld = len(block.get("excluded_measurements") or [])

    if withheld:
        summary += f"; {withheld} measurements withheld after failed QC"

    return f"{summary}."


def measurement_view(block: dict[str, Any]) -> dict[str, Any]:
    """Present a stored block with days_before_index on each measurement."""

    days_before_index = block.get("days_before_index") or {}
    view: dict[str, Any] = {}

    for key, value in block.items():
        if key in TRACE_ONLY_FIELDS or key in {"qc", "days_before_index"}:
            continue

        if key in CONTEXT_FIELDS:
            view[key] = trim_for_agent(value)
        else:
            # The measure's shown name (adni_agent/agent_view.py); its offset is
            # still stored under the stored name.
            view[shown_name(key)] = {
                "value": deepcopy(value),
                "days_before_index": days_before_index.get(key),
            }

    summary = qc_summary(block)

    if summary is not None:
        view["qc_summary"] = summary

    return view


def mri_features_view(block: dict[str, Any]) -> dict[str, Any]:
    """measurement_view, with the scan dates as offsets from the index,
    without the field strength (an acquisition_metadata left empty is
    dropped), without the QC line and without the "visit" label (the scan
    can be up to 12 months old; days_before_index gives its age). Measurements that failed QC are still
    withheld by the adapter; the QC fields and the line go to trace_detail."""

    view = measurement_view(block)
    view.pop("qc_summary", None)
    view.pop("visit", None)
    acquisition = view.pop("acquisition_metadata", None)

    if isinstance(acquisition, dict):
        acquisition = {
            key: value for key, value in acquisition.items() if key not in HIDDEN_ACQUISITION_FIELDS
        }

    if acquisition:
        view["acquisition_metadata"] = acquisition

    return relative_mri_view(view, parse_day(block.get("index_date")))


def mri_trace_detail(block: dict[str, Any]) -> dict[str, Any]:
    """The stored MRI block, plus the QC line, which only the trace gets."""

    detail = deepcopy(block)
    summary = qc_summary(block)

    if summary is not None:
        detail["qc_summary"] = summary

    return detail


def medication_status(record: Any) -> str | None:
    """The plain-words status of one stored medication record."""

    if not isinstance(record, dict) or record.get("status_at_index") is None:
        return None

    return MEDICATION_STATUS_TEXT.get(record["status_at_index"], MEDICATION_STATUS_TEXT["unknown"])


FAMILY_RELATIVES = ("mother", "father", "siblings")
FAMILY_CONCEPTS = ("dementia", "alzheimers_disease")
FAMILY_VALUES = ("yes", "no", "unknown")


def family_history_view(family: Any) -> Any:
    """The same keys and values from both source layouts.

    FHQ (ADNI1/GO/2) asks whether there are siblings but not about their
    health; FAMHXPAR/FAMHXSIB (ADNI3/4) ask about each sibling but not whether
    there are any. The agent gets mother, father and siblings, each with
    dementia and alzheimers_disease as yes, no or unknown: has_siblings stays
    in the case file and trace_detail, a participant with no siblings gets
    "no" (the stored "not_applicable"), and a question a source does not ask
    is unknown, as an unanswered one is.
    """

    if not isinstance(family, dict):
        return family

    no_siblings = (family.get("siblings") or {}).get("has_siblings") == "no"
    view: dict[str, Any] = {}

    for relative in FAMILY_RELATIVES:
        stored = family.get(relative) or {}
        view[relative] = {}

        for concept in FAMILY_CONCEPTS:
            value = stored.get(concept, "unknown")

            if value == "not_applicable" or (relative == "siblings" and no_siblings and value == "unknown"):
                value = "no"

            view[relative][concept] = value if value in FAMILY_VALUES else "unknown"

    return view


def health_problem_view(entry: Any, stored: Any, index: Any) -> Any:
    """One health problem with its description rewritten for the agent."""

    if not isinstance(entry, dict) or not isinstance(stored, dict):
        return entry

    rewritten = rewrite_health_text(stored.get("description"), index, stored.get("onset_year") is not None)
    entry = {**entry, "description": rewritten.text}

    if rewritten.onset_years_before_index is not None:
        entry["onset_years_before_index"] = rewritten.onset_years_before_index

    return entry


def clinical_history_view(block: dict[str, Any]) -> dict[str, Any]:
    """The stored history without trace-only fields, with onset years and
    medication dates as offsets from the index, each medication's status in
    plain words, health-problem descriptions without calendar dates, years
    or study names (adni_agent/free_text.py; a lone year becomes the onset), and
    family history in one layout for both source tables."""

    index = parse_day(block.get("index_date"))
    statuses = [medication_status(record) for record in block.get("medication_records") or []]
    view = relative_clinical_view(trim_for_agent(block), index)

    if isinstance(view.get("health_problems"), list):
        stored = block.get("health_problems") or []
        view["health_problems"] = [
            health_problem_view(entry, original, index)
            for entry, original in zip(view["health_problems"], stored)
        ]

    if "family_history" in view:
        view["family_history"] = family_history_view(view["family_history"])

    if isinstance(view.get("medication_records"), list):
        view["medication_records"] = [
            {**record, "status": status} if isinstance(record, dict) and status is not None else record
            for record, status in zip(view["medication_records"], statuses)
        ]

    return view


class ExtractionTools:
    """Session-bound tools for retrieving patient information."""

    def __init__(
        self,
        session: CaseSession,
        include_mri_model: bool = False,
        include_progression_model: bool = False,
    ) -> None:
        self.session = session
        # Adds the mri_model line to check_data_availability; set only when
        # diagnose_from_mri is offered.
        self.include_mri_model = include_mri_model
        # The same for predict_progression and the progression_model line.
        self.include_progression_model = include_progression_model

    def check_data_availability(self) -> dict[str, Any]:
        """Report yes or no per data type, with no clinical values."""

        tool_name = "check_data_availability"
        self.session.record_tool_call(tool_name)

        context, error_result = self._get_tool_context(tool_name)

        if error_result is not None:
            return error_result

        assert context is not None

        data = {
            AVAILABILITY_NAMES.get(name, name): (
                "yes" if available else "no"
            )
            for name, available in context.data_availability.items()
            if name not in AVAILABILITY_HIDDEN
        }

        if self.include_mri_model:
            data["mri_model"] = (
                "yes" if mri_model_available(context.mri_model) else "no"
            )

        if self.include_progression_model:
            data["progression_model"] = (
                "yes"
                if progression_model_available(context.progression_model)
                else "no"
            )

        return {
            "status": "success",
            "tool_name": tool_name,
            "data": data,
            "message": None,
        }

    def get_cognitive_assessments(self) -> dict[str, Any]:
        """Retrieve cognitive scores for the index visit."""

        tool_name = "get_cognitive_assessments"
        self.session.record_tool_call(tool_name)

        context, error_result = self._get_tool_context(tool_name)

        if error_result is not None:
            return error_result

        assert context is not None

        return self._index_view_result(
            tool_name=tool_name,
            modality_name="Cognitive-assessment data",
            available=context.data_availability.get(
                "cognitive_assessments",
                False,
            ),
            values=context.cognitive_assessments,
            view=measurement_view,
            unavailable_message=NO_RECENT_MESSAGE[tool_name],
        )

    def get_clinical_history(self) -> dict[str, Any]:
        """Retrieve recorded clinical history as of the index visit."""

        tool_name = "get_clinical_history"
        self.session.record_tool_call(tool_name)

        context, error_result = self._get_tool_context(tool_name)

        if error_result is not None:
            return error_result

        assert context is not None

        return self._index_view_result(
            tool_name=tool_name,
            modality_name="Clinical-history data",
            available=context.data_availability.get(
                "clinical_history",
                False,
            ),
            values=context.clinical_history,
            view=clinical_history_view,
        )

    def get_mri_features(self) -> dict[str, Any]:
        """Retrieve structured MRI features for the index visit.

        This tool does not process raw MRI scans.
        """

        tool_name = "get_mri_features"
        self.session.record_tool_call(tool_name)

        context, error_result = self._get_tool_context(tool_name)

        if error_result is not None:
            return error_result

        assert context is not None

        return self._index_view_result(
            tool_name=tool_name,
            modality_name="MRI features",
            available=context.data_availability.get(
                "mri_features",
                False,
            ),
            values=context.mri_features,
            view=mri_features_view,
            trace_view=mri_trace_detail,
            unavailable_message=NO_RECENT_MESSAGE[tool_name],
        )

    def get_biomarkers(self) -> dict[str, Any]:
        """Retrieve CSF, amyloid PET and tau PET together, grouped by type."""

        tool_name = "get_biomarkers"
        self.session.record_tool_call(tool_name)

        context, error_result = self._get_tool_context(tool_name)

        if error_result is not None:
            return error_result

        assert context is not None
        data: dict[str, Any] = {}
        trace_detail: dict[str, Any] = {}

        for source, availability_key in BIOMARKER_SOURCES.items():
            block = context.biomarkers.get(source)

            if (
                context.data_availability.get(availability_key, False)
                and isinstance(block, dict)
                and block
            ):
                hidden = HIDDEN_BIOMARKER_FIELDS.get(source, frozenset())
                data[source] = {
                    key: value for key, value in measurement_view(block).items() if key not in hidden
                }
                trace_detail[source] = deepcopy(block)
            else:
                data[source] = NO_RECENT_RESULT

        if not trace_detail:
            return {
                "status": "unavailable",
                "tool_name": tool_name,
                "data": data,
                "message": NO_RECENT_MESSAGE[tool_name],
            }

        self.session.record_trace_detail(trace_detail)

        return {
            "status": "success",
            "tool_name": tool_name,
            "data": data,
            "message": None,
        }

    def get_prior_visits(self) -> dict[str, Any]:
        """Retrieve earlier results, one entry per earlier time point."""

        tool_name = "get_prior_visits"
        self.session.record_tool_call(tool_name)

        context, error_result = self._get_tool_context(tool_name)

        if error_result is not None:
            return error_result

        assert context is not None
        longitudinal_data = context.longitudinal_data

        if not (
            context.data_availability.get("longitudinal_data", False)
            and has_prior_visit_values(longitudinal_data)
        ):
            return {
                "status": "unavailable",
                "tool_name": tool_name,
                "data": {},
                "message": "No prior-visit data are available for this patient.",
            }

        self.session.record_trace_detail(deepcopy(longitudinal_data))

        return {
            "status": "success",
            "tool_name": tool_name,
            "data": {"visits": build_prior_visit_entries(longitudinal_data)},
            "message": None,
        }

    def _index_view_result(
        self,
        tool_name: str,
        modality_name: str,
        available: bool,
        values: Any,
        view: Any,
        trace_view: Any = None,
        unavailable_message: str | None = None,
    ) -> dict[str, Any]:
        """Build a result for one index-view modality block. trace_detail is
        trace_view(values), or a copy of values."""

        if not available or not isinstance(values, dict) or not values:
            return {
                "status": "unavailable",
                "tool_name": tool_name,
                "data": {},
                "message": unavailable_message or f"{modality_name} are unavailable for this patient.",
            }

        self.session.record_trace_detail(
            trace_view(values) if trace_view is not None else deepcopy(values)
        )

        return {
            "status": "success",
            "tool_name": tool_name,
            "data": view(values),
            "message": None,
        }

    def _get_tool_context(
        self,
        tool_name: str,
    ) -> tuple[
        ToolAccessibleData | None,
        dict[str, Any] | None,
    ]:
        """Read safe case data or return a structured internal error."""

        try:
            return self.session.get_tool_context(), None
        except Exception as error:
            return None, {
                "status": "error",
                "tool_name": tool_name,
                "data": {},
                "message": (
                    "An unexpected internal error prevented data "
                    f"retrieval: {error}"
                ),
            }
