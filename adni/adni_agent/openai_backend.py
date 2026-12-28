"""Backend for a server with an OpenAI-compatible chat API (vLLM).

One non-streaming POST {base_url}/chat/completions per model call, never
retried. The model is sent the messages and the hand-written tool schemas
(adni_agent/tools/definitions.py), as follows:

- sampling values are top-level fields (temperature, top_p, top_k), the
  output cap is max_tokens, and no context length is sent (the server sets
  it);
- a tool call's arguments arrive as a JSON string and its id is kept, so the
  history can name the call a tool result answers (history_style "openai");
- thinking text arrives in message.reasoning (message.reasoning_content on
  other server versions) and is returned for the trace only;
- with raw_output (config/models.json tool_call_repair, GLM only), a
  request also asks for logprobs, and last_raw_output is the generated text
  as produced, special tokens included (the tokens' bytes joined), for the
  GLM tool-call repairs (adni_agent/glm_tool_fallback.py). Without it nothing
  changes.

The API key is used for the Authorization header and nowhere else: it is not
an attribute of the backend, and error messages are scrubbed of it.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from adni_agent.llm_backend import (
    OPENAI_HISTORY,
    ChatMessage,
    ModelResponse,
    ToolCall,
    ToolDefinition,
    returned_output,
)
from adni_agent.sampling import SAMPLING_DEFAULTS, sent_fields, validate_sampling
from adni_agent.token_usage import openai_call_usage


class OpenAIBackendError(RuntimeError):
    """The server could not be reached or its response could not be used."""


class OpenAIHTTPError(OpenAIBackendError):
    """The server answered with an HTTP error status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class OpenAITimeoutError(TimeoutError):
    """The server did not answer within the configured timeout."""


class EmptyResponseError(RuntimeError):
    """The response held neither an answer nor a tool call."""


# Sent as the bearer token: the servers need no key.
PLACEHOLDER_API_KEY = "EMPTY"
# Seconds to wait for a connection, and for GET /models (which is only
# recorded), whatever the response timeout is.
CONNECT_TIMEOUT_SECONDS = 30.0
MODELS_TIMEOUT_SECONDS = 10.0
# Characters of a server error message kept in the failure reason.
ERROR_TEXT_LIMIT = 300

# Tool-result messages for arguments that could not be used. The tool is not
# run; the message goes back to the model as that call's result.
ARGUMENTS_NOT_JSON = (
    "The arguments of this tool call were not valid JSON, so the tool was "
    "not run. Call the tool again with its arguments as one JSON object."
)
ARGUMENTS_NOT_OBJECT = (
    "The arguments of this tool call were not a JSON object, so the tool "
    "was not run. Call the tool again with its arguments as one JSON object."
)


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any], str | None, str | None]:
    """(arguments, the server's own string, error) of one tool call.

    arguments is a JSON string in this API. An empty or missing value means
    no arguments. A string that is not valid JSON, or valid JSON that is not
    an object, gives empty arguments and an error text.
    """

    if raw is None:
        return {}, None, None

    if isinstance(raw, dict):
        # Some servers send the object itself.
        return raw, None, None

    if not isinstance(raw, str):
        return {}, None, ARGUMENTS_NOT_OBJECT

    if not raw.strip():
        return {}, raw, None

    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}, raw, ARGUMENTS_NOT_JSON

    if not isinstance(parsed, dict):
        return {}, raw, ARGUMENTS_NOT_OBJECT

    return parsed, raw, None


def reasoning_text(message: dict[str, Any]) -> str | None:
    """message.reasoning, else message.reasoning_content, else None."""

    for name in ("reasoning", "reasoning_content"):
        value = message.get(name)

        if isinstance(value, str) and value.strip():
            return value

    return None


def raw_generated_text(logprobs: Any) -> str | None:
    """The generated text as produced, from a chat response's logprobs.

    Each token's bytes joined and decoded (a token may hold part of a
    character); a token without bytes gives its text. None when there are no
    logprobs or a token has neither, or the bytes are not UTF-8.
    """

    tokens = logprobs.get("content") if isinstance(logprobs, dict) else None

    if not isinstance(tokens, list) or not tokens:
        return None

    out = bytearray()

    for token in tokens:
        if not isinstance(token, dict):
            return None

        piece = token.get("bytes")

        if isinstance(piece, list) and all(isinstance(b, int) and 0 <= b < 256 for b in piece):
            out.extend(piece)
        elif isinstance(token.get("token"), str):
            out.extend(token["token"].encode("utf-8"))
        else:
            return None

    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return None


class OpenAICompatibleBackend:
    """Patient and physician backend for an OpenAI-compatible chat server."""

    # The physician writes its history in this API's format (adni_agent/llm_backend.py).
    history_style = OPENAI_HISTORY

    def __init__(
        self,
        base_url: str,
        temperature: float = SAMPLING_DEFAULTS["temperature"],
        top_p: float | None = SAMPLING_DEFAULTS["top_p"],
        top_k: int | None = SAMPLING_DEFAULTS["top_k"],
        max_tokens: int = 768,
        timeout_seconds: float = 1800.0,
        seed: int | None = None,
        thinking_fields: dict[str, Any] | None = None,
        max_context: int | None = None,
        transport: httpx.BaseTransport | None = None,
        raw_output: bool = False,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0.")

        if max_context is not None and max_context < 1:
            raise ValueError("max_context must be at least 1.")

        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        validate_sampling(self.sampling)
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        # None sends no seed.
        self.seed = seed
        # Request fields that carry the thinking setting; empty sends nothing.
        self.thinking_fields = dict(thinking_fields or {})
        # The server's context length, for the usage record only; never sent.
        self.max_context = max_context
        # Ask for logprobs to rebuild the raw output (GLM tool-call repairs);
        # False sends nothing more.
        self.raw_output = raw_output
        # The latest response's generated text as produced; None without
        # raw_output or when the logprobs did not give it.
        self.last_raw_output: str | None = None

        # Why the latest response stopped ("stop", "length", "tool_calls");
        # last_done_reason is the name the patient agent reads.
        self.last_finish_reason: str | None = None
        self.last_done_reason: str | None = None
        # Token usage of the latest call (adni_agent/token_usage.py), for the trace
        # only; None until a response arrives.
        self.last_usage: dict[str, Any] | None = None
        # What the latest response held (text, thinking, raw tool calls,
        # finish reason), for the trace of a failed call only; None until a
        # response with a message arrives.
        self.last_output: dict[str, Any] | None = None
        # The model id the server put in its latest response.
        self.model_reported: str | None = None
        # Whether any response so far carried reasoning text.
        self.reasoning_returned = False
        self._call_ids = 0

        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {PLACEHOLDER_API_KEY}"},
            timeout=httpx.Timeout(
                timeout_seconds,
                connect=min(timeout_seconds, CONNECT_TIMEOUT_SECONDS),
            ),
            transport=transport,
        )

    # Requests

    def request_body(
        self,
        model: str,
        messages: list[ChatMessage],
        tools: list[ToolDefinition] | None = None,
    ) -> dict[str, Any]:
        """The JSON body of one chat-completions request."""

        body: dict[str, Any] = {"model": model, "messages": messages}

        if tools:
            body["tools"] = tools

        body.update(sent_fields(self.sampling))
        body["max_tokens"] = self.max_tokens

        if self.seed is not None:
            body["seed"] = self.seed

        body.update(self.thinking_fields)

        if self.raw_output:
            body["logprobs"] = True

        body["stream"] = False
        return body

    def _error_text(self, response: httpx.Response) -> str:
        """The server's own error message, shortened; never a header."""

        try:
            data = response.json()
        except ValueError:
            data = None

        text: Any = None

        if isinstance(data, dict):
            error = data.get("error")
            text = error.get("message") if isinstance(error, dict) else error
            text = text or data.get("message") or data.get("detail")

        if not isinstance(text, str) or not text.strip():
            text = response.text

        text = " ".join(str(text).split())
        return text[:ERROR_TEXT_LIMIT]

    def post_json(self, path: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """One POST to {base_url}{path}, no retry: (decoded JSON body, seconds).

        Raises OpenAITimeoutError, OpenAIHTTPError or OpenAIBackendError.
        """

        started = time.monotonic()

        try:
            response = self.client.post(f"{self.base_url}{path}", json=body)
        except httpx.ConnectTimeout as error:
            raise OpenAITimeoutError(
                "No connection to the model server within "
                f"{min(self.timeout_seconds, CONNECT_TIMEOUT_SECONDS):g} seconds "
                "(is it reachable from this network?)."
            ) from error
        except (httpx.TimeoutException, TimeoutError) as error:
            raise OpenAITimeoutError(
                "The model server did not answer within "
                f"{self.timeout_seconds:g} seconds."
            ) from error
        except httpx.HTTPError as error:
            raise OpenAIBackendError(
                f"The request to the model server failed: {type(error).__name__}."
            ) from error

        seconds = time.monotonic() - started

        if response.status_code >= 400:
            raise OpenAIHTTPError(
                response.status_code,
                f"The model server answered HTTP {response.status_code}: "
                f"{self._error_text(response) or 'no message'}",
            )

        try:
            data = response.json()
        except ValueError as error:
            raise OpenAIBackendError("The model server's response was not JSON.") from error

        return data, seconds

    def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        """One POST, timed; no retry. Sets last_usage from the response."""

        self.last_usage = None
        self.last_output = None
        self.last_raw_output = None
        data, seconds = self.post_json("/chat/completions", body)
        self.last_usage = openai_call_usage(
            data,
            max_tokens=self.max_tokens,
            max_context=self.max_context,
            total_seconds=seconds,
        )
        choices = data.get("choices") if isinstance(data, dict) else None

        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
            or not isinstance(choices[0].get("message"), dict)
        ):
            raise OpenAIBackendError(
                "The model server's response had no choices[0].message."
            )

        reported = data.get("model")
        self.model_reported = reported if isinstance(reported, str) and reported else self.model_reported
        finish_reason = choices[0].get("finish_reason")
        self.last_finish_reason = finish_reason if isinstance(finish_reason, str) else None
        self.last_done_reason = self.last_finish_reason

        if reasoning_text(choices[0]["message"]) is not None:
            self.reasoning_returned = True

        message = choices[0]["message"]
        self.last_output = returned_output(
            message.get("content"), reasoning_text(message), message.get("tool_calls"), self.last_finish_reason
        )

        if self.raw_output:
            self.last_raw_output = raw_generated_text(choices[0].get("logprobs"))

        return data

    def _empty_response(self, data: dict[str, Any], what: str) -> EmptyResponseError:
        """The failure for a response with nothing usable; no thinking text."""

        message = data["choices"][0]["message"]
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        detail = (
            f"finish_reason={self.last_finish_reason!r}, "
            f"completion_tokens={usage.get('completion_tokens')!r}, "
            f"max_tokens={self.max_tokens}, "
            f"reasoning_present={reasoning_text(message) is not None}"
        )

        if self.last_finish_reason == "length":
            return EmptyResponseError(
                f"The output cap was hit: the model server stopped at max_tokens before "
                f"giving {what} ({detail}). Reasoning shares that budget; raise "
                "--physician-max-tokens or --patient-max-tokens."
            )

        return EmptyResponseError(f"The model server returned an empty response: {what} missing ({detail}).")

    # The two calls the agents make

    def generate(
        self,
        model: str,
        messages: list[ChatMessage],
    ) -> str:
        """Generate a plain-text response."""

        data = self.complete(self.request_body(model, messages))
        content = data["choices"][0]["message"].get("content")

        if not isinstance(content, str) or not content.strip():
            raise self._empty_response(data, "a text answer")

        return content.strip()

    def generate_with_tools(
        self,
        model: str,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
    ) -> ModelResponse:
        """Generate physician text or structured tool calls."""

        return self.tool_response(self.complete(self.request_body(model, messages, tools)))

    def tool_response(self, data: dict[str, Any]) -> ModelResponse:
        """The ModelResponse of a chat-completions response (complete's checks passed).

        Tool calls are checked here: a call without a function name fails the
        call, arguments that are not a JSON object become arguments_error.
        """

        message = data["choices"][0]["message"]
        content = message.get("content")
        content = (content.strip() or None) if isinstance(content, str) else None
        raw_tool_calls = message.get("tool_calls") or []

        if not isinstance(raw_tool_calls, list):
            raise OpenAIBackendError("The model server's tool_calls was not a list.")

        if content is None and not raw_tool_calls:
            raise self._empty_response(data, "content or a tool call")

        tool_calls: list[ToolCall] = []

        for raw_call in raw_tool_calls:
            function = raw_call.get("function") if isinstance(raw_call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None

            if not isinstance(name, str) or not name:
                raise OpenAIBackendError(
                    "The model server returned a tool call without a function name."
                )

            arguments, raw_arguments, arguments_error = parse_tool_arguments(
                function.get("arguments")
            )
            call_id = raw_call.get("id")

            if not isinstance(call_id, str) or not call_id:
                # The history needs an id to pair the result with the call.
                self._call_ids += 1
                call_id = f"call_{self._call_ids}"

            tool_calls.append(
                ToolCall(
                    name=name,
                    arguments=arguments,
                    id=call_id,
                    raw_arguments=raw_arguments,
                    arguments_error=arguments_error,
                )
            )

        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            thinking=reasoning_text(message),
        )

    # Server facts, for the run JSON only

    def server_models(self) -> list[dict[str, Any]] | None:
        """GET {base_url}/models: each model's id and max_model_len.

        Any failure gives None: the listing is only recorded. No model input
        is sent.
        """

        try:
            response = self.client.get(
                f"{self.base_url}/models",
                timeout=min(self.timeout_seconds, MODELS_TIMEOUT_SECONDS),
            )
            response.raise_for_status()
            listed = response.json()["data"]

            if not isinstance(listed, list):
                return None

            models = []

            for entry in listed:
                if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                    continue

                length = entry.get("max_model_len")
                models.append(
                    {
                        "id": entry["id"],
                        "max_model_len": (
                            length
                            if isinstance(length, int) and not isinstance(length, bool)
                            else None
                        ),
                    }
                )

            return models
        except Exception:
            return None
