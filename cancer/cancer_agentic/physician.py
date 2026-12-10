"""LLM physician encounter loop and token accounting."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Any

from openai import OpenAI

from cancer_agentic import api_errors
from cancer_agentic.context import EncounterContext
from cancer_agentic.prompts import physician_system_prompt
from cancer_agentic.tools import available_tool_schemas, execute_tool, tool_schemas


def empty_token_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "calls": 0,
        "calls_missing_usage": 0,
    }


def _reasoning_tokens(raw: dict[str, Any]) -> int:
    """Reasoning tokens are a subset of completion/output tokens, already billed as output."""
    details = raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    if not isinstance(details, dict):
        return 0
    try:
        return int(details.get("reasoning_tokens") or 0)
    except (TypeError, ValueError):
        return 0


def _cached_tokens(raw: dict[str, Any]) -> int:
    """Cached input is a subset of prompt/input tokens, not an extra charge on top."""
    details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    if not isinstance(details, dict):
        return 0
    try:
        return int(details.get("cached_tokens") or 0)
    except (TypeError, ValueError):
        return 0


def usage_counts(raw: Any) -> dict[str, int] | None:
    """Prompt, completion, and total tokens from an OpenAI or vLLM usage object.

    The Responses API names the first two input_tokens and output_tokens.
    Returns None when the server sent no counts, which is not treated as zero.
    cached_tokens counts how much of prompt_tokens was a cache read.
    """
    if raw is None:
        return None
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    elif not isinstance(raw, dict):
        raw = {
            "prompt_tokens": getattr(raw, "prompt_tokens", None),
            "completion_tokens": getattr(raw, "completion_tokens", None),
            "total_tokens": getattr(raw, "total_tokens", None),
            "input_tokens": getattr(raw, "input_tokens", None),
            "output_tokens": getattr(raw, "output_tokens", None),
        }
    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    total = raw.get("total_tokens")
    if prompt is None and completion is None and total is None:
        return None
    prompt_n = int(prompt or 0)
    completion_n = int(completion or 0)
    cached = _cached_tokens(raw)
    cache_write = 0
    # Messages API reports cache reads and writes separately from input_tokens.
    if "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:
        cached = int(raw.get("cache_read_input_tokens") or 0)
        cache_write = int(raw.get("cache_creation_input_tokens") or 0)
        prompt_n += cached + cache_write
    total_n = int(total) if total is not None else prompt_n + completion_n
    counted = {
        "prompt_tokens": prompt_n,
        "completion_tokens": completion_n,
        "total_tokens": total_n,
        "cached_tokens": cached,
    }
    if cache_write:
        counted["cache_write_tokens"] = cache_write
    reasoning = _reasoning_tokens(raw)
    if reasoning:
        counted["reasoning_tokens"] = reasoning
    # Gemini's OpenAI-compatible endpoint leaves thinking out of completion_tokens
    # but counts it in total_tokens. Keep the gap so that output is not lost.
    hidden = total_n - prompt_n - completion_n
    if total is not None and hidden > 0:
        counted["uncounted_output_tokens"] = hidden
    return counted


def add_token_usage(total: dict[str, int], raw: Any) -> None:
    """Add one response's usage. A missing usage block is counted, not zeroed."""
    usage = usage_counts(raw)
    if usage is None:
        total["calls_missing_usage"] = total.get("calls_missing_usage", 0) + 1
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"):
        total[key] = total.get(key, 0) + usage[key]
    for key in ("cache_write_tokens", "reasoning_tokens", "uncounted_output_tokens"):
        if usage.get(key):
            total[key] = total.get(key, 0) + usage[key]
    total["calls"] = total.get("calls", 0) + 1


def local_reasoning_effort() -> str | None:
    """Effort sent to the local Qwen server: low, medium, xhigh, none, or None (omit)."""
    effort = (os.environ.get("QWEN_REASONING_EFFORT") or "low").strip() or "low"
    return None if effort == "default" else effort


def completion_kwargs(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    call_options: dict[str, Any] | None,
) -> dict[str, Any]:
    """Request body for one physician turn.

    The local Qwen server keeps temperature 0. Hosted presets omit temperature
    and send their own extra body (Gemini's reasoning effort).
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    }
    if call_options is None:
        kwargs["temperature"] = 0
        # The local Qwen server thinks at xhigh unless told otherwise. Use low, as
        # every hosted physician does. QWEN_REASONING_EFFORT=default omits it.
        effort = local_reasoning_effort()
        if effort:
            kwargs["extra_body"] = {"reasoning_effort": effort}
        return kwargs
    if not call_options.get("omit_temperature"):
        kwargs["temperature"] = 0
    if call_options.get("max_completion_tokens"):
        kwargs["max_completion_tokens"] = call_options["max_completion_tokens"]
    if call_options.get("extra_body"):
        kwargs["extra_body"] = call_options["extra_body"]
    return kwargs


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat Completions tool schemas in the Responses API shape."""
    converted = []
    for tool in tools:
        function = tool.get("function") or {}
        converted.append({
            "type": "function",
            "name": function.get("name"),
            "description": function.get("description") or "",
            "parameters": function.get("parameters") or {"type": "object", "properties": {}},
        })
    return converted


def _responses_input(messages: list[dict[str, Any]], *, start: int) -> tuple[str | None, list[dict[str, Any]]]:
    """Turn chat messages into Responses instructions and input items.

    `start` skips messages already stored on a previous response. Assistant
    tool calls from those earlier turns are not sent again. System messages are
    always returned as instructions: the Responses API does not carry
    `instructions` over through `previous_response_id`, so leaving them out
    after turn 1 would run every later turn without the physician prompt.
    """
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "system":
            text = message.get("content")
            if text:
                instructions.append(str(text))
            continue
        if index < start:
            continue
        if role == "user":
            items.append({"role": "user", "content": message.get("content") or ""})
        elif role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": message.get("tool_call_id"),
                "output": message.get("content") or "",
            })
        elif role == "assistant" and start == 0:
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                items.append({
                    "type": "function_call",
                    "call_id": call.get("id"),
                    "name": function.get("name"),
                    "arguments": function.get("arguments") or "{}",
                })
            if message.get("content") and not message.get("tool_calls"):
                items.append({"role": "assistant", "content": message["content"]})
    return ("\n\n".join(instructions) or None), items


def _message_from_responses(response: Any) -> Any:
    """A chat-shaped message from a Responses API result."""
    data = response.model_dump() if hasattr(response, "model_dump") else response
    texts: list[str] = []
    calls: list[Any] = []
    for item in data.get("output") or []:
        if item.get("type") == "function_call":
            calls.append(SimpleNamespace(
                id=item.get("call_id") or item.get("id"),
                function=SimpleNamespace(
                    name=item.get("name") or "",
                    arguments=item.get("arguments") or "{}",
                ),
            ))
        elif item.get("type") == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                    texts.append(part.get("text") or "")
    content = "".join(texts).strip() or (data.get("output_text") or None) or None

    def model_dump(exclude_none: bool = True) -> dict[str, Any]:
        dumped: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            dumped["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in calls
            ]
        if exclude_none:
            return {key: value for key, value in dumped.items() if value is not None}
        return dumped

    return SimpleNamespace(
        content=content,
        tool_calls=calls or None,
        model_dump=model_dump,
        response_id=data.get("id"),
        usage=data.get("usage"),
        # "incomplete" means the reply hit max_output_tokens and was cut off.
        incomplete=data.get("status") == "incomplete",
    )


def _responses_turn(
    client: OpenAI,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    call_options: dict[str, Any],
    *,
    previous_response_id: str | None,
    sent_count: int,
) -> Any:
    instructions, items = _responses_input(
        messages, start=sent_count if previous_response_id else 0
    )
    kwargs: dict[str, Any] = {"model": model, "input": items}
    if previous_response_id:
        kwargs["previous_response_id"] = previous_response_id
    if instructions:
        kwargs["instructions"] = instructions
    if tools:
        kwargs["tools"] = _responses_tools(tools)
        kwargs["tool_choice"] = "auto"
    if call_options.get("reasoning_effort"):
        kwargs["reasoning"] = {"effort": call_options["reasoning_effort"]}
    if call_options.get("max_output_tokens"):
        kwargs["max_output_tokens"] = call_options["max_output_tokens"]
    return _message_from_responses(client.responses.create(**kwargs))


def _claude_messages_turn(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    call_options: dict[str, Any],
) -> Any:
    """One physician turn on the Messages API so output_config.effort is honored."""
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal pending
        if pending:
            converted.append({"role": "user", "content": pending})
            pending = []

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            flush()
            text = msg.get("content") or ""
            if text:
                system_parts.append(str(text))
            continue
        if role == "tool":
            pending.append({
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id") or "",
                "content": msg.get("content") or "",
            })
            continue
        flush()
        if role == "user":
            converted.append({"role": "user", "content": msg.get("content") or ""})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = msg.get("content")
            if isinstance(text, str) and text:
                blocks.append({"type": "text", "text": text})
            for call in msg.get("tool_calls") or []:
                function = call.get("function") or {}
                raw_args = function.get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed = {}
                if not isinstance(parsed, dict):
                    parsed = {}
                blocks.append({
                    "type": "tool_use",
                    "id": call.get("id") or "tool",
                    "name": function.get("name") or "",
                    "input": parsed,
                })
            if blocks:
                converted.append({"role": "assistant", "content": blocks})
    flush()

    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": int(call_options.get("max_completion_tokens") or 16384),
        "messages": converted,
        "output_config": {"effort": call_options["claude_effort"]},
        "tools": [
            {
                "name": (tool.get("function") or {}).get("name") or "",
                "description": (tool.get("function") or {}).get("description") or "",
                "input_schema": (tool.get("function") or {}).get("parameters")
                or {"type": "object", "properties": {}},
            }
            for tool in tools
        ],
        "tool_choice": {"type": "auto"},
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        call_options["base_url"].rstrip("/") + "/messages",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": call_options["api_key"],
            "anthropic-version": "2026-10-21",
        },
        method="POST",
    )
    data = None
    for attempt in range(1, api_errors.MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=call_options.get("timeout") or 600
            ) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            error = RuntimeError(f"Claude Messages API error {exc.code}: {detail}")
            if api_errors.is_fatal_api_error(error) or exc.code in api_errors.FATAL_STATUSES:
                raise api_errors.FatalAPIError(str(error)) from exc
            if exc.code in api_errors.RETRY_STATUSES and attempt < api_errors.MAX_ATTEMPTS:
                wait = api_errors.backoff_seconds(attempt, exc.headers.get("retry-after"))
                print(f"  Claude API {exc.code}; retry {attempt}/{api_errors.MAX_ATTEMPTS - 1} in {wait:.0f}s", flush=True)
                api_errors.sleep(wait)
                continue
            raise error from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt < api_errors.MAX_ATTEMPTS:
                wait = api_errors.backoff_seconds(attempt)
                print(f"  Claude API connection error ({exc}); retry {attempt}/{api_errors.MAX_ATTEMPTS - 1} in {wait:.0f}s", flush=True)
                api_errors.sleep(wait)
                continue
            raise RuntimeError(f"Claude Messages API unreachable: {exc}") from exc

    texts: list[str] = []
    tool_calls = []
    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(block.get("text") or "")
        elif block.get("type") == "tool_use":
            tool_calls.append(SimpleNamespace(
                id=block.get("id"),
                function=SimpleNamespace(
                    name=block.get("name"),
                    arguments=json.dumps(block.get("input") or {}),
                ),
            ))
    content = "".join(texts).strip() or None

    def model_dump(exclude_none: bool = True) -> dict[str, Any]:
        dumped: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            dumped["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in tool_calls
            ]
        if exclude_none:
            return {key: value for key, value in dumped.items() if value is not None}
        return dumped

    return SimpleNamespace(
        content=content,
        tool_calls=tool_calls or None,
        usage=data.get("usage"),
        model_dump=model_dump,
    )


def run_llm_physician(
    ctx: EncounterContext,
    *,
    model: str,
    base_url: str | None,
    api_key: str,
    max_steps: int = 20,
    max_tool_calls: int = 20,
    call_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    client_kwargs: dict[str, Any] = {"base_url": base_url, "api_key": api_key}
    if call_options and call_options.get("timeout"):
        client_kwargs["timeout"] = call_options["timeout"]
    client = OpenAI(**client_kwargs)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"{physician_system_prompt(ctx.cancer)}\n\n"
                f"You have a hard limit of {max_tool_calls} total tool calls, "
                "including submit_report. Use each tool only when needed."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Assess {ctx.profile.noun} case {ctx.case.case_id}. Begin using the "
                "available tools and submit a final report."
            ),
        },
    ]

    token_usage = empty_token_usage()
    ctx.token_usage = token_usage  # same dict: survives a timeout or crash
    use_responses = bool(call_options and call_options.get("use_responses"))
    previous_response_id: str | None = None
    sent_count = 0
    for _ in range(max_steps):
        if len(ctx.state.tool_log) >= max_tool_calls:
            break

        tools = available_tool_schemas(ctx)
        if use_responses:
            before = len(messages)
            message = _responses_turn(
                client, model, messages, tools, call_options or {},
                previous_response_id=previous_response_id, sent_count=sent_count,
            )
            previous_response_id = message.response_id or None
            sent_count = before
            add_token_usage(token_usage, message.usage)
            if message.incomplete:
                token_usage["truncated_turns"] = token_usage.get("truncated_turns", 0) + 1
        elif call_options and call_options.get("claude_effort"):
            message = _claude_messages_turn(model, messages, tools, call_options)
            add_token_usage(token_usage, message.usage)
        else:
            response = client.chat.completions.create(
                **completion_kwargs(model, messages, tools, call_options)
            )
            add_token_usage(token_usage, getattr(response, "usage", None))
            message = response.choices[0].message
        messages.append(message.model_dump(exclude_none=True))
        if not message.tool_calls:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Continue with a tool call. submit_report should be your "
                        "last action. Aggregate the information you have already "
                        "received into that report."
                    ),
                }
            )
            continue

        for call in message.tool_calls:
            if len(ctx.state.tool_log) >= max_tool_calls:
                break
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            result = execute_tool(ctx, call.function.name, arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": json.dumps(result),
                }
            )
            if ctx.state.submitted:
                break
        if ctx.state.submitted:
            break

    result = encounter_result(ctx, mode="llm")
    result["transcript"] = messages
    result["token_usage"] = token_usage
    return result


def tool_use_summary(ctx: EncounterContext) -> dict[str, Any]:
    """Order, timing, and outcome counts for a (possibly unfinished) encounter."""
    log = ctx.state.tool_log
    statuses = [entry["result"].get("status") for entry in log]
    seconds: dict[str, float] = {}
    for entry in log:
        seconds[entry["tool"]] = round(
            seconds.get(entry["tool"], 0.0) + entry.get("duration_seconds", 0.0), 2
        )
    succeeded = {
        entry["tool"]
        for entry in log
        if entry["result"].get("status") == "ok"
    }
    return {
        "tool_sequence": [entry["tool"] for entry in log],
        "tool_statuses": statuses,
        "premature_calls": sum(s in {"needs_input", "blocked"} for s in statuses),
        "failed_calls": sum(s in {"error", "timeout"} for s in statuses),
        "tool_seconds": seconds,
        "tools_never_succeeded": sorted(
            schema["function"]["name"]
            for schema in tool_schemas(ctx.cancer)
            if schema["function"]["name"] != "submit_report"
            and schema["function"]["name"] not in succeeded
        ),
        "encounter_seconds": round(ctx.elapsed_seconds(), 1),
    }


def encounter_result(ctx: EncounterContext, *, mode: str) -> dict[str, Any]:
    return {
        "case_id": ctx.case.case_id,
        "cancer": ctx.cancer,
        "physician_mode": mode,
        "submitted": ctx.state.submitted,
        "report": ctx.state.report,
        "tool_log": ctx.state.tool_log,
        "tool_call_count": len(ctx.state.tool_log),
        **tool_use_summary(ctx),
    }
