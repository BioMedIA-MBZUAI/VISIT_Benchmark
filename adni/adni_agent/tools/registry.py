"""Registry for tools available to the physician agent."""

from collections.abc import Callable
from typing import Any

from adni_agent.agent_view import round_result
from adni_agent.mri_model import (
    DEFAULT_MRI_MODEL,
    TOOL_NAME as MRI_TOOL_NAME,
    validate_mri_model_setting,
)
from adni_agent.progression_model import (
    DEFAULT_PROGRESSION_MODEL,
    TOOL_NAME as PROGRESSION_TOOL_NAME,
    validate_progression_settings,
)
from adni_agent.session import CaseSession
from adni_agent.tools.definitions import (
    TOOL_DEFINITIONS,
    diagnose_from_mri_definition,
    predict_progression_definition,
)
from adni_agent.tools.extraction import ExtractionTools
from adni_agent.tools.mri_model import MRIModelTools
from adni_agent.tools.progression_model import ProgressionModelTools
from adni_agent.tools.reporting import ReportingTools


ToolFunction = Callable[..., dict[str, Any]]


class UnknownToolError(KeyError):
    """Raised when the physician requests an unknown tool."""


class ToolRegistry:
    """Store and execute tools available in one case session.

    ``mri_model="off"`` leaves diagnose_from_mri out entirely, together with
    the mri_model line of check_data_availability, so neither
    the tool list nor any result mentions the tool.
    ``progression_model="off"`` does the same for predict_progression and
    the progression_model line.
    """

    def __init__(
        self,
        session: CaseSession,
        mri_model: str = DEFAULT_MRI_MODEL,
        progression_model: str = DEFAULT_PROGRESSION_MODEL,
    ) -> None:
        validate_mri_model_setting(mri_model)
        validate_progression_settings(progression_model)
        self.mri_model = mri_model
        self.progression_model = progression_model
        include_mri_model = mri_model == "on"
        include_progression_model = progression_model == "on"
        extraction_tools = ExtractionTools(
            session,
            include_mri_model=include_mri_model,
            include_progression_model=include_progression_model,
        )
        reporting_tools = ReportingTools(session)

        # The order is the order of the tool definitions sent to the model.
        self._tools: dict[str, ToolFunction] = {
            "check_data_availability":
                extraction_tools.check_data_availability,
            "get_biomarkers":
                extraction_tools.get_biomarkers,
            "get_clinical_history":
                extraction_tools.get_clinical_history,
            "get_cognitive_assessments":
                extraction_tools.get_cognitive_assessments,
            "get_mri_features":
                extraction_tools.get_mri_features,
        }

        if include_mri_model:
            self._tools[MRI_TOOL_NAME] = MRIModelTools(session).diagnose_from_mri

        self._tools["get_prior_visits"] = extraction_tools.get_prior_visits

        if include_progression_model:
            self._tools[PROGRESSION_TOOL_NAME] = ProgressionModelTools(session).predict_progression

        self._tools["submit_report"] = reporting_tools.submit_report

    @property
    def names(self) -> list[str]:
        """Return the names of all registered tools."""

        return sorted(self._tools)

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return the JSON tool schemas offered to the model."""

        definitions = []

        for name in self._tools:
            if name == MRI_TOOL_NAME:
                definitions.append(diagnose_from_mri_definition())
            elif name == PROGRESSION_TOOL_NAME:
                definitions.append(predict_progression_definition())
            else:
                definitions.append(TOOL_DEFINITIONS[name])

        return definitions

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one registered tool with supplied arguments."""

        if tool_name not in self._tools:
            raise UnknownToolError(
                f"Unknown tool: {tool_name!r}"
            )

        tool = self._tools[tool_name]
        arguments = arguments or {}

        # The one place agent-visible numbers are rounded: after the tool
        # trimmed its view; trace_detail and the case keep raw values.
        return round_result(tool_name, tool(**arguments))
