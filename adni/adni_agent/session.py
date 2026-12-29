"""One episode: loading a case, the session state and the trace events.

The session holds the case and what the agent has done; the case loader reads and
checks case and gold files; the trace event types record each step.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from adni_agent.masking import DEFAULT_MASK, MaskSettings, apply_mask
from adni_agent.schemas import (
    AgentCase,
    ClinicalReport,
    GoldEvaluationData,
    PatientVisibleData,
    ToolAccessibleData,
)


class SessionTerminatedError(RuntimeError):
    """Raised when an action is attempted after report submission."""


@dataclass
class CaseSession:
    """State for one active patient-agent encounter."""

    _case: AgentCase
    # Ablation mask for the tool view; the default changes nothing.
    mask: MaskSettings = DEFAULT_MASK

    called_tools: list[str] = field(default_factory=list)
    terminated: bool = False
    submitted_report: ClinicalReport | None = None
    _pending_trace_detail: Any = None

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        mask: MaskSettings = DEFAULT_MASK,
    ) -> "CaseSession":
        """Create a session from a case JSON file."""

        return cls(_case=load_case(path), mask=mask)

    @property
    def case_id(self) -> str:
        """Return the deidentified case ID."""

        return self._case.case_id

    @property
    def source(self) -> str:
        """Return whether the case is synthetic or from ADNI."""

        return self._case.source

    def get_patient_context(self) -> PatientVisibleData:
        """Return only information allowed for the patient agent.

        A deep copy prevents the receiving code from modifying the
        session's original case data.
        """

        return self._case.patient_visible.model_copy(deep=True)

    def get_tool_context(self) -> ToolAccessibleData:
        """Return clinical information available to registered tools.

        This information must never be passed directly to either LLM.
        A mask, if set, removes its fields here, so every tool and the
        trace detail see the same masked view.
        """

        return apply_mask(
            self._case.tool_data.model_copy(deep=True),
            self.mask,
        )

    def record_tool_call(self, tool_name: str) -> None:
        """Record an observable tool call."""

        self._ensure_active()

        if not tool_name.strip():
            raise ValueError("Tool name cannot be empty.")

        self.called_tools.append(tool_name)

    def record_trace_detail(self, detail: Any) -> None:
        """Hold source detail from a tool for the run trace, not the model."""

        self._pending_trace_detail = detail

    def pop_trace_detail(self) -> Any:
        """Return and clear the detail held from the latest tool call."""

        detail = self._pending_trace_detail
        self._pending_trace_detail = None
        return detail

    def submit_report(self, report: ClinicalReport) -> None:
        """Save the final report and terminate the encounter."""

        self._ensure_active()

        if report.case_id != self.case_id:
            raise ValueError(
                "Report case ID does not match the active session: "
                f"{report.case_id!r} != {self.case_id!r}"
            )

        self.called_tools.append("submit_report")
        self.submitted_report = report.model_copy(deep=True)
        self.terminated = True

    def _ensure_active(self) -> None:
        """Reject actions after the encounter has terminated."""

        if self.terminated:
            raise SessionTerminatedError(
                f"Session {self.case_id!r} has already terminated."
            )


# --- Loading a case ---------------------------------------------------------------
# Functions for loading and validating agent cases.


def load_case(path: str | Path) -> AgentCase:
    """Load and validate a patient case JSON file."""

    case_path = Path(path)

    if not case_path.exists():
        raise FileNotFoundError(
            f"Case file does not exist: {case_path}"
        )

    return AgentCase.model_validate_json(
        case_path.read_text(encoding="utf-8")
    )


def load_gold(path: str | Path) -> GoldEvaluationData:
    """Load hidden evaluation data.

    This function should be used only by evaluation code.
    """

    gold_path = Path(path)

    if not gold_path.exists():
        raise FileNotFoundError(
            f"Gold file does not exist: {gold_path}"
        )

    return GoldEvaluationData.model_validate_json(
        gold_path.read_text(encoding="utf-8")
    )


def load_case_and_gold(
    case_path: str | Path,
    gold_path: str | Path,
) -> tuple[AgentCase, GoldEvaluationData]:
    """Load a case and its gold data and verify their IDs."""

    case = load_case(case_path)
    gold = load_gold(gold_path)

    if case.case_id != gold.case_id:
        raise ValueError(
            "Case and gold IDs do not match: "
            f"{case.case_id!r} != {gold.case_id!r}"
        )

    return case, gold


# --- The episode -------------------------------------------------------------------


ProgressCallback = Callable[[str], None]


class MaxStepsExceededError(RuntimeError):
    """Raised when the physician does not finish in time."""


class InvalidActionLimitExceededError(RuntimeError):
    """Raised after too many consecutive plain-text actions."""


@dataclass
class TraceEvent:
    step: int
    actor: str
    action: str
    content: Any
    # Token usage of the model call behind this event (adni_agent/token_usage.py),
    # outside content; for the trace only, never sent to a model.
    usage: dict[str, Any] | None = None


def trace_event_dict(event: TraceEvent) -> dict[str, Any]:
    """An event for the run JSON; events without a model call have no usage key."""

    record = asdict(event)

    if record["usage"] is None:
        del record["usage"]

    return record


@dataclass
class EpisodeResult:
    report: ClinicalReport
    trace: list[TraceEvent]
    steps: int
    submit_report_rejections: int = 0
