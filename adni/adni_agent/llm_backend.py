"""Shared interfaces and response types for LLM backends."""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol


ChatMessage = dict[str, Any]
ToolDefinition = dict[str, Any]


@dataclass
class ToolCall:
    """One tool call requested by a language model."""

    name: str
    arguments: dict[str, Any] = field(
        default_factory=dict
    )
    # The server's id of the call, where the API has one (OpenAI-compatible
    # servers); None otherwise.
    id: str | None = None
    # The arguments exactly as the server sent them, when they arrive as a
    # JSON string (OpenAI-compatible servers); None otherwise.
    raw_arguments: str | None = None
    # Why the arguments could not be used (not valid JSON, or not an object);
    # arguments is then empty and the tool is not run. None when they parsed.
    arguments_error: str | None = None


@dataclass
class ModelResponse:
    """Normalized response returned by an LLM backend."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(
        default_factory=list
    )
    # Reasoning text, when the model was asked to think. Kept for the trace.
    thinking: str | None = None


def raw_tool_calls_text(raw_tool_calls: Any) -> str | None:
    """The tool calls exactly as the server returned them, as JSON text."""

    if not raw_tool_calls:
        return None

    def plain(value: Any) -> Any:
        dump = getattr(value, "model_dump", None)
        return dump() if callable(dump) else str(value)

    return json.dumps(raw_tool_calls, ensure_ascii=False, default=plain)


def returned_output(
    text: Any,
    thinking: Any,
    raw_tool_calls: Any,
    finish_reason: Any,
) -> dict[str, Any]:
    """What one model response held, as recorded when the call fails.

    For the trace only (the physician's model_error event): never sent back
    to a model or added to a history.
    """

    return {
        "finish_reason": finish_reason if isinstance(finish_reason, str) else None,
        "text": text if isinstance(text, str) and text.strip() else None,
        "thinking": thinking if isinstance(thinking, str) and thinking.strip() else None,
        "raw_tool_calls": raw_tool_calls_text(raw_tool_calls),
    }


class ChatBackend(Protocol):
    """Backend for an ordinary conversation without tools."""

    def generate(
        self,
        model: str,
        messages: list[ChatMessage],
    ) -> str:
        """Generate the next assistant message."""


class ToolCallingBackend(Protocol):
    """Backend for an agent that can request tools."""

    def generate_with_tools(
        self,
        model: str,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
    ) -> ModelResponse:
        """Generate text, tool calls, or both."""

# History formats
#
# The physician's history is written in the format of the backend it is sent
# to. A backend names its format in a history_style attribute; one without
# the attribute (the test backends) gets the tool-name format: tool results
# named by tool_name, calls without ids. The content of every message is the
# same text in both formats; only the envelope differs.

TOOL_NAME_HISTORY = "tool_name"
OPENAI_HISTORY = "openai"
HISTORY_STYLES = (TOOL_NAME_HISTORY, OPENAI_HISTORY)


def history_style(backend: Any) -> str:
    style = getattr(backend, "history_style", TOOL_NAME_HISTORY)
    return style if style in HISTORY_STYLES else TOOL_NAME_HISTORY


def _arguments_json(call: ToolCall) -> str:
    """A call's arguments as the JSON string an OpenAI-style history holds.

    The server's own string when it was valid JSON; "{}" when it was not,
    since a server may refuse a history whose arguments do not parse.
    """

    if call.raw_arguments is not None:
        try:
            json.loads(call.raw_arguments)
        except ValueError:
            return "{}"

        return call.raw_arguments

    return json.dumps(call.arguments)


def assistant_history_message(
    response: ModelResponse,
    style: str = TOOL_NAME_HISTORY,
) -> ChatMessage:
    """The assistant message kept in the history: content and tool calls.

    Thinking is never included.
    """

    message: ChatMessage = {
        "role": "assistant",
        "content": response.content or "",
    }

    if not response.tool_calls:
        return message

    if style == OPENAI_HISTORY:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": _arguments_json(call),
                },
            }
            for call in response.tool_calls
        ]
    else:
        message["tool_calls"] = [
            {
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.arguments,
                },
            }
            for call in response.tool_calls
        ]

    return message


def tool_history_message(
    tool_name: str,
    content: str,
    style: str = TOOL_NAME_HISTORY,
    tool_call_id: str | None = None,
) -> ChatMessage:
    """A tool result for the history; content is the same text in both styles."""

    if style == OPENAI_HISTORY:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }

    return {
        "role": "tool",
        "tool_name": tool_name,
        "content": content,
    }
