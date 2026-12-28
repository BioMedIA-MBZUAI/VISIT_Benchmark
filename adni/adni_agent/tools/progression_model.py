"""predict_progression: look up the stored Zhang et al. 2025 L2C-FNN result.

The model is not run here; progression_model/run_l2c.py ran it offline for
every possible call and the case builder stored the result in
tool_data.progression_model. The result is chosen by the call and the
input variant of the session's view.
"""

from typing import Any

from adni_agent.progression_model import (
    CALLS,
    TOOL_NAME,
    input_variant,
    progression_model_available,
    tool_output,
)
from adni_agent.session import CaseSession


ARGUMENT = "current_state"
_STATES_TEXT = "one of " + ", ".join(f'"{state}"' for state in CALLS)
_MISSING = object()


def _rejection(missing: bool, value: Any, unexpected: list[str]) -> dict[str, Any]:
    """Feedback worded as submit_report's; not counted as an invalid action."""

    lines = [f"Invalid {TOOL_NAME} arguments:"]

    if missing:
        lines.append(f"- Missing required fields: {ARGUMENT}.")
    elif value not in CALLS:
        lines.append(f"- {ARGUMENT} value {value!r} is invalid: must be {_STATES_TEXT}.")

    if unexpected:
        lines.append(f"- Unknown fields: {', '.join(unexpected)}.")

    lines.append(f"Correct these fields and call {TOOL_NAME} again.")
    return {
        "status": "error",
        "tool_name": TOOL_NAME,
        "error_type": "ValidationError",
        "data": {},
        "message": "\n".join(lines),
    }


class ProgressionModelTools:
    """Session-bound predict_progression tool."""

    def __init__(self, session: CaseSession) -> None:
        self.session = session
        # Raises for a view the input variants do not cover, before any call.
        self.variant = input_variant(session.mask.as_record())

    def predict_progression(self, current_state: Any = _MISSING, **unexpected: Any) -> dict[str, Any]:
        """Return the stored forecast for the given current state."""

        self.session.record_tool_call(TOOL_NAME)
        missing = current_state is _MISSING

        if missing or current_state not in CALLS or unexpected:
            return _rejection(missing, None if missing else current_state, sorted(unexpected))

        try:
            block = self.session.get_tool_context().progression_model
        except Exception as error:
            return {
                "status": "error",
                "tool_name": TOOL_NAME,
                "data": {},
                "message": f"An unexpected internal error prevented data retrieval: {error}",
            }

        # No trace detail: the trace holds the call's argument and output only.
        available = progression_model_available(block)
        return {
            "status": "success" if available else "unavailable",
            "tool_name": TOOL_NAME,
            "data": tool_output(block, self.variant, current_state),
            "message": None,
        }
