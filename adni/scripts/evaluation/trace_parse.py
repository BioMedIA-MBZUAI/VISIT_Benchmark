"""One episode's trace as an ordered list of calls, for every section.

Reads only structure: actors, actions, tool names, statuses, error types,
the fields the scorer needs from three tool results (check_data_availability,
diagnose_from_mri, predict_progression), patient questions (for repeat
matching, never output) and the per-call token usage. trace_detail was
removed when the run was loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from scripts.evaluation.runs import Episode


INVALID_ARGUMENT_ERRORS = frozenset({"TypeError", "InvalidToolArgumentsError", "ValidationError"})
KEPT_DATA = frozenset({"check_data_availability", "diagnose_from_mri", "predict_progression"})


@dataclass
class Call:
    step: int
    name: str | None
    kind: str  # "tool", "patient" or "invalid"
    status: str | None = None  # tool: success/unavailable/error; patient: answered/failed
    invalid: str | None = None
    question: str | None = None
    data: dict[str, Any] | None = None
    accepted_report: bool = False

    @property
    def is_invalid(self) -> bool:
        return self.invalid is not None

    @property
    def positioned(self) -> bool:
        """Counts for positions: tool calls of known tools and patient questions."""

        return self.kind == "patient" or (self.kind == "tool" and self.invalid != "unknown_tool")


@dataclass
class ParsedEpisode:
    calls: list[Call] = field(default_factory=list)
    usage: list[dict[str, Any]] = field(default_factory=list)
    report_step: int | None = None

    def first_index(self, name: str) -> int | None:
        """Index in positioned order of a tool's first call, or None."""

        for index, tool in enumerate(self.order()):
            if tool == name:
                return index

        return None

    def order(self) -> list[str]:
        """Distinct tools by first call (positioned calls only)."""

        seen: list[str] = []

        for call in self.calls:
            if call.positioned and call.name not in seen:
                seen.append(call.name)

        return seen

    def called(self, name: str, status: str | None = None) -> bool:
        return any(c.name == name and c.kind != "invalid" and (status is None or c.status == status)
                   for c in self.calls if c.invalid != "unknown_tool")

    def before_report(self) -> list[Call]:
        """Calls up to and including the accepted report (all calls for a failed episode)."""

        if self.report_step is None:
            return list(self.calls)

        out = []

        for call in self.calls:
            out.append(call)

            if call.accepted_report:
                break

        return out


def _content(event: dict[str, Any]) -> dict[str, Any]:
    content = event.get("content")
    return content if isinstance(content, dict) else {}


def parse(episode: Episode) -> ParsedEpisode:
    parsed = ParsedEpisode()
    offered: set[str] = set()

    for event in episode.run.get("trace") or []:
        if not isinstance(event, dict):
            continue

        step = event.get("step") if isinstance(event.get("step"), int) else 0
        actor, action, content = event.get("actor"), event.get("action"), _content(event)

        if isinstance(event.get("usage"), dict):
            parsed.usage.append(event["usage"])

        if actor == "physician" and action == "model_response":
            offered = set(content.get("available_tools") or [])
            calls = [c for c in content.get("tool_calls") or [] if isinstance(c, dict)]

            if len(calls) > 1:
                parsed.calls.append(Call(step, None, "invalid", invalid="multiple_tool_calls"))

        elif actor == "tool":
            status = content.get("status")
            error_type = content.get("error_type")
            call = Call(step, action, "tool", status=status)

            if error_type == "UnknownToolError" or (offered and action not in offered):
                call.invalid = "unknown_tool"
            elif action == "submit_report" and status != "success":
                call.invalid = "rejected_submit_report"
            elif status == "invalid_argument" or (status == "error" and error_type in INVALID_ARGUMENT_ERRORS):
                call.invalid = "invalid_arguments"

            if action in KEPT_DATA and isinstance(content.get("data"), dict):
                call.data = content["data"]

            if action == "submit_report" and status == "success":
                call.accepted_report = True
                parsed.report_step = step

            parsed.calls.append(call)

        elif actor == "patient" and action in ("answer", "answer_failed"):
            question = content.get("question")
            parsed.calls.append(Call(step, "ask_patient", "patient",
                                     status="answered" if action == "answer" else "failed",
                                     question=question if isinstance(question, str) else ""))

        elif actor == "runtime" and action == "invalid_ask_patient":
            parsed.calls.append(Call(step, "ask_patient", "invalid", invalid="invalid_ask_patient"))
        elif actor == "runtime" and action == "invalid_plain_text":
            parsed.calls.append(Call(step, None, "invalid", invalid="plain_text"))

    return parsed


def progression_calls(parsed: ParsedEpisode) -> list[dict[str, Any]]:
    """Successful predict_progression calls: current_state and most_likely per month."""

    out = []

    for call in parsed.calls:
        if call.name == "predict_progression" and call.status == "success" and call.data:
            out.append({
                "current_state": call.data.get("current_state"),
                **{
                    f"most_likely_{month}": (call.data.get(f"month_{month}") or {}).get("most_likely")
                    for month in (24, 36)
                },
            })

    return out
