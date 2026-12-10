"""submit_diagnosis: the physician's final free-text finding, which ends the encounter."""

from __future__ import annotations

from typing import Any

from encounter_core.tools.context import ToolContext


def submit_diagnosis(
    ctx: ToolContext,
    finding: str = "",
    rationale: str | None = None,
    **_kwargs: Any,
) -> dict[str, Any]:
    """Submit free-text clinical conclusion and end the encounter (diagnosis eval mode)."""
    if ctx.state.submitted:
        return {
            "content": "Diagnosis already submitted for this encounter.",
            "status": "already_submitted",
            "submission": ctx.state.submission,
        }

    text = (finding or "").strip()
    if not text:
        return {
            "content": "Please provide your clinical finding in clinical language.",
            "status": "error",
        }

    submission = {
        "eval_mode": "diagnosis",
        "finding": text,
        "answer": text,
        "rationale": (rationale or "").strip() or None,
        "echo_ordered": ctx.state.study_ordered,
        "echo_read": ctx.state.study_read,
        "study_ordered": ctx.state.study_ordered,
        "study_read": ctx.state.study_read,
        "n_tool_calls": len(ctx.state.tool_log),
    }

    ctx.state.submitted = True
    ctx.state.submission = submission

    return {
        "content": (
            f"Finding submitted: {text}\n"
            f"Encounter complete ({len(ctx.state.tool_log)} prior tool calls)."
        ),
        "status": "submitted",
        "submission": submission,
    }
