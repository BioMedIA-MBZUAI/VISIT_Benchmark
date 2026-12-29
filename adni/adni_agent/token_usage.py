"""Token usage of each model call and of a whole episode, for the trace.

Logging only: nothing here is ever sent to a model. Field names are provider
neutral (input_tokens, output_tokens), so other backends can fill the same
record; each provider's own field names stay in raw_usage, and the mapping
from a provider's response is one function per provider (OpenAI-compatible
servers such as vLLM).

A field the response does not have is None, never 0, and the call is marked
usage_missing.
"""

from typing import Any


AGENTS = ("physician", "patient")
# An input this close to the context length (num_ctx) may mean the history
# was cut.
NEAR_CTX_SHARE = 0.9

# The duration keys of every usage record (seconds; None when not reported).
DURATION_NAMES = ("total", "load", "prompt_eval", "eval")


def _field(value: Any, name: str) -> Any:
    """A field of an object or dictionary, None if absent."""

    if isinstance(value, dict):
        return value.get(name)

    return getattr(value, name, None)


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    return value


def _text_length(value: Any) -> int | None:
    return len(value) if isinstance(value, str) else None


def call_usage(
    *,
    input_tokens: Any,
    output_tokens: Any,
    done_reason: Any,
    num_ctx: Any,
    num_predict: Any,
    thinking: Any,
    content: Any,
    durations_s: dict[str, Any],
    raw_usage: dict[str, Any] | None,
    usage_missing: bool,
) -> dict[str, Any]:
    """The provider-neutral fields of one call (no agent, step or index)."""

    input_tokens = _number(input_tokens)
    output_tokens = _number(output_tokens)
    num_ctx = _number(num_ctx)
    total_tokens = (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else None
    )
    done_reason = done_reason if isinstance(done_reason, str) else None

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "done_reason": done_reason,
        "hit_output_cap": (
            done_reason == "length" if done_reason is not None else None
        ),
        "num_ctx": num_ctx,
        "num_predict": _number(num_predict),
        "context_fraction": (
            round(total_tokens / num_ctx, 4)
            if total_tokens is not None and num_ctx
            else None
        ),
        "near_ctx_limit": (
            input_tokens >= NEAR_CTX_SHARE * num_ctx
            if input_tokens is not None and num_ctx
            else None
        ),
        "thinking_chars": _text_length(thinking),
        "content_chars": _text_length(content),
        "durations_s": {
            name: _number(durations_s.get(name)) for name in DURATION_NAMES
        },
        "raw_usage": raw_usage,
        "usage_missing": usage_missing,
    }


def _as_dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def openai_call_usage(
    response: Any,
    *,
    max_tokens: Any,
    max_context: Any,
    total_seconds: Any,
) -> dict[str, Any]:
    """Usage of one chat-completions call, from its (non-streamed) response.

    response is the decoded JSON body. usage.prompt_tokens and
    usage.completion_tokens are the input and output tokens;
    completion_tokens_details.reasoning_tokens, when the server reports it,
    is reasoning_tokens. The server sends no timings, so durations_s.total is
    the wall-clock time of the request as measured here. finish_reason is
    also kept as done_reason, the field hit_output_cap is derived from.
    num_ctx holds max_context, the server's context length if it was given;
    num_predict holds the max_tokens sent. A missing field is None.
    """

    body = _as_dict(response) or {}
    usage = _as_dict(body.get("usage"))
    choices = body.get("choices")
    choice = _as_dict(choices[0]) if isinstance(choices, list) and choices else None
    message = _as_dict((choice or {}).get("message")) or {}
    finish_reason = (choice or {}).get("finish_reason")
    finish_reason = finish_reason if isinstance(finish_reason, str) else None
    details = _as_dict((usage or {}).get("completion_tokens_details")) or {}
    reasoning = message.get("reasoning")

    if not isinstance(reasoning, str) or not reasoning:
        reasoning = message.get("reasoning_content")

    input_tokens = _number((usage or {}).get("prompt_tokens"))
    output_tokens = _number((usage or {}).get("completion_tokens"))
    seconds = _number(total_seconds)

    record = call_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        done_reason=finish_reason,
        num_ctx=max_context,
        num_predict=max_tokens,
        thinking=reasoning,
        content=message.get("content"),
        durations_s={"total": round(seconds, 6) if seconds is not None else None},
        raw_usage=usage,
        usage_missing=input_tokens is None or output_tokens is None,
    )
    record["finish_reason"] = finish_reason
    record["reasoning_tokens"] = _number(details.get("reasoning_tokens"))
    return record


def missing_call_usage() -> dict[str, Any]:
    """A call whose backend reported no usage at all (or that failed)."""

    return call_usage(
        input_tokens=None,
        output_tokens=None,
        done_reason=None,
        num_ctx=None,
        num_predict=None,
        thinking=None,
        content=None,
        durations_s={},
        raw_usage=None,
        usage_missing=True,
    )


def usage_record(
    agent: str,
    step: int,
    call_index: int,
    call: dict[str, Any] | None,
) -> dict[str, Any]:
    """The trace's usage record for one call; call is None if unreported."""

    if agent not in AGENTS:
        raise ValueError(f"Unknown agent {agent!r}.")

    return {
        "agent": agent,
        "step": step,
        "call_index": call_index,
        **(call if call is not None else missing_call_usage()),
    }


# Episode totals


def _sum(values: list[Any], calls: int) -> int | float | None:
    """Sum of the values that are set; None if calls had none, 0 if no calls."""

    present = [value for value in values if value is not None]

    if not present:
        return 0 if calls == 0 else None

    return sum(present)


def usage_totals(records: list[dict[str, Any]]) -> dict[str, Any]:
    calls = len(records)
    durations = [
        (record.get("durations_s") or {}).get("total") for record in records
    ]
    total_duration = _sum(durations, calls)
    inputs = [
        record.get("input_tokens")
        for record in records
        if record.get("input_tokens") is not None
    ]

    return {
        "calls": calls,
        "input_tokens": _sum([r.get("input_tokens") for r in records], calls),
        "output_tokens": _sum([r.get("output_tokens") for r in records], calls),
        "total_tokens": _sum([r.get("total_tokens") for r in records], calls),
        "max_input_tokens": max(inputs, default=None),
        "calls_hit_output_cap": sum(r.get("hit_output_cap") is True for r in records),
        "calls_near_ctx_limit": sum(r.get("near_ctx_limit") is True for r in records),
        "calls_usage_missing": sum(r.get("usage_missing") is not False for r in records),
        "total_duration_s": (
            round(total_duration, 6) if total_duration is not None else None
        ),
    }


def episode_token_usage(trace: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-agent and whole-episode totals from the usage records in a trace.

    trace is the serialized trace (a list of event dictionaries).
    """

    records = [
        event["usage"]
        for event in trace
        if isinstance(event, dict) and isinstance(event.get("usage"), dict)
    ]

    return {
        **{
            agent: usage_totals(
                [record for record in records if record.get("agent") == agent]
            )
            for agent in AGENTS
        },
        "episode": usage_totals(records),
    }
