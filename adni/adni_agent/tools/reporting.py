"""Final structured-report submission tool."""

from typing import Any

from pydantic import ValidationError

from adni_agent.schemas import ClinicalReport
from adni_agent.session import CaseSession


_STATE_TYPE = 'one of "CN", "MCI", "Dementia", "Uncertain"'
_STATEMENTS_TYPE = 'list[str] or "not available"'

REPORT_FIELD_TYPES = {
    "cognitive_state": _STATE_TYPE,
    "progression_24m": _STATE_TYPE,
    "progression_36m": _STATE_TYPE,
    "age": 'a number from 0 to 120 or "not available"',
    "sex": 'a string, which can be "not available"',
    "data_reviewed": _STATEMENTS_TYPE,
    "relevant_history": _STATEMENTS_TYPE,
    "cognitive_findings": _STATEMENTS_TYPE,
    "mri_findings": _STATEMENTS_TYPE,
    "biomarker_findings": _STATEMENTS_TYPE,
    "impression": _STATEMENTS_TYPE,
    "missing_information": _STATEMENTS_TYPE,
    "limitations": _STATEMENTS_TYPE,
}

# Pydantic error types for a well-typed number that breaks a constraint.
VALUE_ERROR_TYPES = frozenset(
    {
        "greater_than",
        "greater_than_equal",
        "less_than",
        "less_than_equal",
    }
)


def missing_report_fields(arguments: dict[str, Any]) -> list[str]:
    """Name the required report fields absent from the arguments."""

    return [
        field_name
        for field_name in REPORT_FIELD_TYPES
        if field_name not in arguments
    ]


def unexpected_report_fields(arguments: dict[str, Any]) -> list[str]:
    """Name the arguments that are not report fields."""

    return sorted(set(arguments) - set(REPORT_FIELD_TYPES))


def _describe_value_type(value: Any) -> str:
    """Return a concise runtime type description for feedback."""

    if value is None:
        return "None"

    if isinstance(value, list):
        if not value:
            return "list"

        item_types = {
            type(item).__name__
            for item in value
        }

        if len(item_types) == 1:
            return f"list[{next(iter(item_types))}]"

        return "list[mixed]"

    return type(value).__name__


def _field_feedback(
    field_name: str,
    value: Any,
    issues: list[dict[str, Any]],
) -> str:
    """Say what is wrong with one field: its value, or its type."""

    expected = REPORT_FIELD_TYPES[field_name]
    constraint = next(
        (
            issue
            for issue in issues
            if issue["error_type"] in VALUE_ERROR_TYPES
        ),
        None,
    )

    if constraint is not None:
        return (
            f"- {field_name} value {value!r} is invalid: "
            f"{constraint['message']}."
        )

    if all(issue["error_type"] == "literal_error" for issue in issues):
        return f"- {field_name} value {value!r} is invalid: must be {expected}."

    return (
        f"- {field_name} must be {expected}, "
        f"not {_describe_value_type(value)}."
    )


def _rejection_result(
    arguments: dict[str, Any],
    error: ValidationError | None,
) -> dict[str, Any]:
    """Convert a rejected report into concise model-facing feedback."""

    missing = missing_report_fields(arguments)
    unexpected = unexpected_report_fields(arguments)
    errors_by_field: dict[str, list[dict[str, Any]]] = {}

    for detail in error.errors() if error is not None else []:
        location = list(detail["loc"])

        if detail["type"] != "missing":
            errors_by_field.setdefault(str(location[0]), []).append(
                {
                    "location": location,
                    "error_type": detail["type"],
                    "message": detail["msg"],
                }
            )

    feedback_lines = ["Invalid report arguments:"]

    if missing:
        feedback_lines.append(
            f"- Missing required fields: {', '.join(missing)}. "
            'With no information, use "Uncertain" for cognitive_state, '
            'progression_24m and progression_36m, and "not available" for '
            "any other field."
        )

    if unexpected:
        feedback_lines.append(
            f"- Unknown fields: {', '.join(unexpected)}."
        )

    validation_errors: list[dict[str, Any]] = []

    for field_name in REPORT_FIELD_TYPES:
        if field_name not in errors_by_field:
            continue

        value = arguments.get(field_name)
        feedback_lines.append(
            _field_feedback(field_name, value, errors_by_field[field_name])
        )
        validation_errors.append(
            {
                "field": field_name,
                "expected_type": REPORT_FIELD_TYPES[field_name],
                "actual_type": _describe_value_type(value),
                "issues": errors_by_field[field_name],
            }
        )

    feedback_lines.append(
        "Correct these fields and call submit_report again."
    )

    return {
        "status": "error",
        "tool_name": "submit_report",
        "error_type": "ValidationError",
        "missing_fields": missing,
        "unexpected_fields": unexpected,
        "validation_errors": validation_errors,
        "data": {},
        "message": "\n".join(feedback_lines),
    }


class ReportingTools:
    """Tools for submitting the physician's final report."""

    def __init__(self, session: CaseSession) -> None:
        self.session = session

    def submit_report(self, **arguments: Any) -> dict[str, Any]:
        """Submit the final structured clinical report.

        This must be the physician's final action. Every report field is
        required; all but the three cognitive states accept "not available".
        The active case ID and actual tool history are added automatically. No tool may be called after
        successful submission. The arguments offered to the model are defined
        in ``adni_agent/tools/definitions.py``.
        """

        actual_tools = [
            tool_name
            for tool_name in self.session.called_tools
            if tool_name != "submit_report"
        ]
        report_arguments = {
            field_name: value
            for field_name, value in arguments.items()
            if field_name in REPORT_FIELD_TYPES
        }

        try:
            report = ClinicalReport(
                case_id=self.session.case_id,
                **report_arguments,
                tools_used=actual_tools,
            )
        except ValidationError as error:
            return _rejection_result(arguments, error)

        if unexpected_report_fields(arguments):
            return _rejection_result(arguments, None)

        self.session.submit_report(report)

        return {
            "status": "success",
            "tool_name": "submit_report",
            "data": report.model_dump(mode="json"),
            "message": (
                "The final report was submitted successfully. "
                "The encounter is now terminated."
            ),
        }
