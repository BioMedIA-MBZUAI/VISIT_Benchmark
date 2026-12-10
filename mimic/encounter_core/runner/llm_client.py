"""OpenAI-compatible chat client (stdlib HTTP) for the vLLM servers."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)
# GLM-4.6V wraps its final answer in these two markers; they are not part of the answer.
_GLM_BOX_RE = re.compile(r"<\|(?:begin|end)_of_box\|>")


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
        return "".join(parts)
    return str(content)


def visible_assistant_text(choice_message: dict[str, Any]) -> str | None:
    """Final answer text. Keep JSON even if Qwen stuffed it in reasoning or think tags."""
    raw = _flatten_content(choice_message.get("content"))
    reasoning = _flatten_content(
        choice_message.get("reasoning_content") or choice_message.get("reasoning")
    )
    raw = _GLM_BOX_RE.sub("", raw)
    reasoning = _GLM_BOX_RE.sub("", reasoning)
    # Nemotron Nano v2: the template opens the thinking itself, so the reply holds only
    # the closing tag ("...thinking...</think>answer"). Keep what follows it.
    close = raw.lower().find("</think>")
    if close != -1 and "<think>" not in raw[:close].lower():
        raw = raw[close + len("</think>"):]
    stripped = _THINK_RE.sub("", raw).strip()
    if stripped:
        return stripped
    # Unclosed <think> with JSON after it, or JSON only in reasoning.
    combined = "\n".join(p for p in (raw, reasoning) if p).strip()
    return combined or None


def _with_system_flag(messages: list[dict[str, Any]], flag: str | None) -> list[dict[str, Any]]:
    """Copy of the messages with the flag in the system message (the caller's list,
    which is the saved transcript, is left as it is)."""
    if not flag:
        return messages
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        first = {**messages[0], "content": f"{flag}\n{messages[0]['content']}"}
        return [first, *messages[1:]]
    return [{"role": "system", "content": flag}, *messages]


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
    """Prompt, completion, and total tokens from a chat-completions usage object.

    Returns None when the server sent no counts. That is recorded separately
    from a real zero, so a missing field is not mistaken for a free call.
    cached_tokens counts how much of prompt_tokens was a cache read.
    """
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    total = raw.get("total_tokens")
    if prompt is None and completion is None and total is None:
        return None
    prompt_n = int(prompt or 0)
    completion_n = int(completion or 0)
    cached = _cached_tokens(raw)
    cache_write = 0
    # Some APIs report cache reads and writes separately from input_tokens.
    if "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:
        cached = int(raw.get("cache_read_input_tokens") or 0)
        cache_write = int(raw.get("cache_creation_input_tokens") or 0)
        prompt_n += cached + cache_write
    total_n = int(total) if total is not None else prompt_n + completion_n
    reasoning = _reasoning_tokens(raw)
    # Some endpoints leave thinking tokens out of completion_tokens but count them in
    # total_tokens (they are billed as output).
    # Fold the gap into completion so the output count is complete.
    hidden = total_n - (prompt_n + completion_n)
    if total is not None and hidden > 0 and not reasoning:
        completion_n += hidden
        reasoning = hidden
    counted = {
        "prompt_tokens": prompt_n,
        "completion_tokens": completion_n,
        "total_tokens": total_n,
        "cached_tokens": cached,
    }
    if cache_write:
        counted["cache_write_tokens"] = cache_write
    if reasoning:
        counted["reasoning_tokens"] = reasoning
    return counted


def add_token_usage(total: dict[str, int], raw: Any) -> None:
    usage = usage_counts(raw)
    if usage is None:
        total["calls_missing_usage"] = total.get("calls_missing_usage", 0) + 1
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"):
        total[key] = total.get(key, 0) + usage[key]
    for key in ("cache_write_tokens", "reasoning_tokens"):
        if usage.get(key):
            total[key] = total.get(key, 0) + usage[key]
    total["calls"] = total.get("calls", 0) + 1


USAGE_KEYS = (
    "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens",
    "calls", "calls_missing_usage", "cache_write_tokens", "reasoning_tokens",
)


def usage_delta(after: dict[str, int] | None, before: dict[str, int] | None) -> dict[str, int]:
    """Usage spent between two snapshots of one client's token_usage."""
    after, before = after or {}, before or {}
    out = empty_token_usage()
    for key in USAGE_KEYS:
        if key in after or key in before:
            out[key] = int(after.get(key) or 0) - int(before.get(key) or 0)
    return out


def sum_token_usage(blocks: list[dict[str, int] | None]) -> dict[str, int]:
    """Sum several usage blocks (None entries are skipped)."""
    total = empty_token_usage()
    for b in blocks:
        total = merge_token_usage(total, b)
    return total


def merge_token_usage(
    base: dict[str, int] | None,
    extra: dict[str, int] | None,
) -> dict[str, int]:
    """Add one usage block onto another. Used to fold the vision read into the case total."""
    merged = dict(base or empty_token_usage())
    if not extra:
        return merged
    for key in (
        "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens",
        "calls", "calls_missing_usage", "cache_write_tokens", "reasoning_tokens",
    ):
        if key in extra or key in merged:
            merged[key] = int(merged.get(key) or 0) + int(extra.get(key) or 0)
    return merged


@dataclass
class ChatMessage:
    role: str
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


# HTTP statuses worth retrying: timeouts, conflicts, rate limits, server faults,
# and 529 "overloaded".
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
FATAL_STATUSES = frozenset({401, 403})
FATAL_MARKERS = (
    "credit balance is too low",
    "insufficient_quota",
    "exceeded your current quota",
    "billing",
    "invalid x-api-key",
    "invalid api key",
    "incorrect api key",
    "authentication_error",
)


class FatalAPIError(RuntimeError):
    """The provider refused the request in a way a retry cannot fix (no credit, bad key)."""


def is_fatal_api_error(exc: BaseException) -> bool:
    if isinstance(exc, FatalAPIError):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in FATAL_MARKERS)


@dataclass
class ChatClient:
    model: str
    # Defaults for a model id that is not a preset: any OpenAI-compatible server.
    base_url: str = field(default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", "EMPTY"))
    timeout: int = 180
    retries: int = 5
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    top_p: float | None = None
    extra_body: dict[str, Any] | None = None
    omit_temperature: bool = False
    # Models switched by a flag in the system prompt (Nemotron Nano v2: "/think" or
    # "/no_think"). Added to the system message of every request; the model's chat
    # template removes the flag from the text the model reads.
    system_flag: str | None = None
    token_usage: dict[str, int] = field(default_factory=empty_token_usage)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatMessage:
        if not self.api_key:
            raise RuntimeError("API key is not set. vLLM presets default to 'EMPTY'.")

        url = self.base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _with_system_flag(messages, self.system_flag),
        }
        if not self.omit_temperature:
            payload["temperature"] = temperature
        if self.max_completion_tokens is not None:
            payload["max_completion_tokens"] = self.max_completion_tokens
        elif self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if self.extra_body:
            payload.update(self.extra_body)
        if extra_body:
            payload.update(extra_body)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"

        # vLLM rejects a request when prompt + max_tokens is over the context window.
        # Its error only gives a lower bound on the prompt size, so halve the output
        # allowance and retry (down to MIN_CLAMPED_TOKENS) instead of failing the case.
        key = "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"
        while True:
            try:
                data = self._post_json(url, payload)
                break
            except FatalAPIError:
                raise
            except RuntimeError as exc:
                if not is_context_overflow(str(exc)) or not isinstance(payload.get(key), int):
                    raise
                smaller = payload[key] // 2
                if smaller < MIN_CLAMPED_TOKENS:
                    raise
                print(f"Context window nearly full: {key} {payload[key]} -> {smaller}", flush=True)
                payload[key] = smaller
        choice0 = data["choices"][0]
        choice = choice0.get("message") or {}
        usage = usage_counts(data.get("usage"))
        add_token_usage(self.token_usage, data.get("usage"))
        return ChatMessage(
            role=choice.get("role", "assistant"),
            content=visible_assistant_text(choice),
            tool_calls=choice.get("tool_calls"),
            finish_reason=choice0.get("finish_reason"),
            usage=usage,
        )

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        request_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if headers:
            request_headers.update(headers)
        retry_after = 0.0
        for attempt in range(1, self.retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers=request_headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except TimeoutError as exc:
                last_error = RuntimeError(f"Chat API timed out after {self.timeout}s")
                last_error.__cause__ = exc
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                error = RuntimeError(f"Chat API error {exc.code}: {detail}")
                if exc.code in FATAL_STATUSES or is_fatal_api_error(error):
                    raise FatalAPIError(str(error)) from exc
                if exc.code not in RETRY_STATUSES:
                    raise error from exc
                last_error = error
                last_error.__cause__ = exc
                try:
                    retry_after = float(exc.headers.get("retry-after"))
                except (TypeError, ValueError, AttributeError):
                    retry_after = 0.0
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, TimeoutError):
                    last_error = RuntimeError(f"Chat API timed out after {self.timeout}s")
                else:
                    last_error = RuntimeError(f"Chat API connection error: {exc.reason}")
                last_error.__cause__ = exc
            if attempt < self.retries:
                wait = min(max(2.0 * (2 ** (attempt - 1)), retry_after), 60.0)
                print(f"Chat API retry {attempt}/{self.retries - 1} in {wait:.0f}s: {last_error}", flush=True)
                time.sleep(wait)
                retry_after = 0.0
        assert last_error is not None
        raise last_error


MIN_CLAMPED_TOKENS = 512


def is_context_overflow(error_text: str) -> bool:
    """True for a vLLM 'maximum context length' rejection."""
    return "maximum context length" in error_text


def build_chat_client(model: str, *, timeout: int | None = None) -> ChatClient:
    """ChatClient for a preset name or a served model id (judges)."""
    from encounter_core.runner.model_presets import (
        LLM_PRESETS,
        chat_client_options,
        hosted_vllm_preset_for_model,
        resolve_llm_model,
    )

    if model in LLM_PRESETS:
        model_id, preset = resolve_llm_model(model, None)
        opts = dict(chat_client_options(preset))
    elif hosted_vllm_preset_for_model(model):   # served model id (Qwen, Gemma, ...)
        model_id = model
        opts = dict(chat_client_options(hosted_vllm_preset_for_model(model)))
    else:
        model_id = model
        opts = {}
    if timeout is not None:
        opts["timeout"] = timeout
    return ChatClient(model=model_id, **opts)


_JSON_TOOL_RE = re.compile(
    r"\{[^{}]*\"tool\"\s*:\s*\"(?P<name>[a-z_]+)\"[^{}]*\"arguments\"\s*:\s*(?P<args>\{[^{}]*\})[^{}]*\}",
    re.DOTALL,
)


# GLM-4.6V's own tool-call syntax, written as text: sometimes the model opens the call
# with its answer-box token (<|begin_of_box|>) instead of <tool_call>, so vLLM's glm45
# parser does not see it. The call itself is complete:
#   submit_diagnosis
#   <arg_key>finding</arg_key>
#   <arg_value>...</arg_value>
_GLM_TOOL_RE = re.compile(
    r"(?P<name>[a-z_]+)\s*(?P<body>(?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)+)",
    re.DOTALL,
)
_GLM_ARG_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def _glm_arg_value(raw: str) -> Any:
    """Arguments are plain text, except lists / objects, which the template writes as JSON."""
    text = raw.strip()
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return text


def _parse_glm_tool_calls(content: str) -> list[dict[str, Any]] | None:
    calls = []
    for i, m in enumerate(_GLM_TOOL_RE.finditer(content)):
        args = {k.strip(): _glm_arg_value(v) for k, v in _GLM_ARG_RE.findall(m.group("body"))}
        calls.append(
            {
                "id": f"fallback_{i}",
                "type": "function",
                "function": {"name": m.group("name"), "arguments": json.dumps(args)},
            }
        )
    return calls or None


def parse_fallback_tool_call(content: str) -> list[dict[str, Any]] | None:
    """Parse an inline tool call written as text: JSON ({"tool": ..., "arguments": ...}),
    for models without native tool support, or GLM's own <arg_key>/<arg_value> syntax
    (added 2026-11-24; no earlier run of another model contains that syntax)."""
    if not content:
        return None
    if "<arg_key>" in content:
        return _parse_glm_tool_calls(_GLM_BOX_RE.sub("", content))
    m = _JSON_TOOL_RE.search(content)
    if not m:
        return None
    try:
        args = json.loads(m.group("args"))
    except json.JSONDecodeError:
        return None
    return [
        {
            "id": "fallback_0",
            "type": "function",
            "function": {"name": m.group("name"), "arguments": json.dumps(args)},
        }
    ]


def message_to_api(role: str, content: str) -> dict[str, Any]:
    return {"role": role, "content": content}


def tool_result_message(tool_call_id: str, name: str, content: str) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
    }
