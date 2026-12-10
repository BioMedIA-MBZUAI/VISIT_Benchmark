"""LLM judge client: JSON-only answers, deterministic settings, on-disk cache.

Any OpenAI-compatible endpoint works. The default is a local vLLM
Qwen3.8-27B server (QWEN_BASE_URL). A judge is a (name, model, base_url)
triple, so more judges can be added later without code changes. Identical
requests are answered from the cache, which also makes runs resumable.

Determinism: the local Qwen judge runs at temperature 0 with a fixed seed. The
hosted GPT, Claude and Gemini judges cannot be pinned the same way (GPT and
Claude reject temperature on their reasoning models), so a fresh call may give a
different verdict. The cache freezes the answers once given; it does not make a
re-run from an empty cache reproduce them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from cancer_agentic import api_errors
from cancer_agentic.config import SETTINGS
from cancer_agentic.model_presets import physician_call_options, provider_for_model
from cancer_agentic.physician import add_token_usage, empty_token_usage

DEFAULT_BASE_URL = SETTINGS.llm_base_url
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def judge_effort() -> str:
    """Every judge thinks at low effort, as the physicians do. JUDGE_REASONING_EFFORT overrides."""
    return (os.environ.get("JUDGE_REASONING_EFFORT") or "low").strip() or "low"


class JudgeError(RuntimeError):
    """The judge did not return usable JSON after retries."""


@dataclass(frozen=True)
class JudgeConfig:
    name: str
    model: str
    base_url: str = DEFAULT_BASE_URL
    api_key: str = "ollama"
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = 8192
    timeout_seconds: float = 900.0
    reasoning_effort: str | None = None  # None: provider default; "none" switches thinking off
    provider: str = "local"  # local Qwen, or "gpt" / "claude" / "gemini" for the hosted presets


def parse_judge_spec(spec: str, default_base_url: str = DEFAULT_BASE_URL) -> JudgeConfig:
    """Parse NAME=MODEL or NAME=MODEL@BASE_URL.

    Hosted GPT, Claude and Gemini models select their own API and key. A
    @BASE_URL still overrides the endpoint. Any other model keeps the local
    Qwen server.
    """
    name, _, rest = spec.partition("=")
    if not rest:
        raise ValueError(f"Judge must look like NAME=MODEL[@BASE_URL], got {spec!r}")
    model, _, base_url = rest.partition("@")
    if model.startswith("gemini"):
        # Google's OpenAI-compatible endpoint. Key: GEMINI_API_KEY.
        api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise ValueError(f"Set GEMINI_API_KEY before using {model} as a judge.")
        return JudgeConfig(
            name=name,
            model=model,
            base_url=base_url or GEMINI_BASE_URL,
            api_key=api_key,
            timeout_seconds=float(os.environ.get("GEMINI_TIMEOUT", "600")),
            # Thinking counts toward max_tokens on Gemini.
            max_tokens=16384,
            reasoning_effort=judge_effort(),
            provider="gemini",
        )
    config = JudgeConfig(name=name, model=model, base_url=base_url or default_base_url,
                         max_tokens=16384, reasoning_effort=judge_effort())
    provider = provider_for_model(model)
    if provider is None:
        return config
    options = physician_call_options(model)
    if not options["api_key"]:
        raise ValueError(
            f"Set {options['key_name']} before using {options['model']} as a judge."
        )
    return JudgeConfig(
        name=name,
        model=options["model"],
        base_url=base_url or options["base_url"],
        api_key=options["api_key"],
        max_tokens=options["max_completion_tokens"],
        timeout_seconds=options["timeout"],
        reasoning_effort=judge_effort(),
        provider=provider,
    )


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model reply, tolerating code fences and prose."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object found in the reply")


class LLMJudge:
    def __init__(self, config: JudgeConfig, cache_path: Path | None = None, client=None):
        self.config = config
        self.cache_path = cache_path
        self._client = client
        self.token_usage = empty_token_usage()
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row["response"]

    @property
    def client(self):
        if self._client is None:
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout_seconds,
            )
        return self._client

    def _key(self, system: str, user: str) -> str:
        c = self.config
        parts: list[Any] = [c.name, c.model, c.temperature, c.seed, system, user]
        if c.reasoning_effort is not None:
            parts.append(c.reasoning_effort)
        payload = json.dumps(parts)
        return hashlib.sha256(payload.encode()).hexdigest()

    def ask_json(self, system: str, user: str, *, validate=None, attempts: int = 3) -> dict[str, Any]:
        """Ask for a JSON object. `validate(obj)` returns an error string or None."""
        key = self._key(system, user)
        if key in self._cache:
            return self._cache[key]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_error = "unknown error"
        for _ in range(attempts):
            if self.config.provider == "local":
                # This server runs Qwen with thinking on. A thinking trace fills
                # max_tokens before the JSON object is written. Leave thinking on
                # only when a reasoning effort other than "none" is requested.
                extra_body: dict[str, Any] = {}
                if self.config.reasoning_effort and self.config.reasoning_effort != "none":
                    extra_body["reasoning_effort"] = self.config.reasoning_effort
                else:
                    extra_body["chat_template_kwargs"] = {"enable_thinking": False}
                request = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "seed": self.config.seed,
                    "max_tokens": self.config.max_tokens,
                    "response_format": {"type": "json_object"},
                    "extra_body": extra_body,
                }
            elif self.config.provider == "gemini":
                request = {
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                    "response_format": {"type": "json_object"},
                }
                if self.config.reasoning_effort:
                    request["reasoning_effort"] = self.config.reasoning_effort
            elif self.config.provider == "claude" and self.config.reasoning_effort:
                # The compatible endpoint ignores effort; the Messages API honours it.
                content, usage = self._claude_messages(messages)
                add_token_usage(self.token_usage, usage)
                request = None
            else:
                # Hosted reasoning models reject temperature. Claude's compatible
                # endpoint uses max_completion_tokens.
                request = {
                    "model": self.config.model,
                    "messages": messages,
                    "max_completion_tokens": self.config.max_tokens,
                    "response_format": {"type": "json_object"},
                }
                if self.config.provider == "gpt":
                    request["extra_body"] = {"reasoning_effort": self.config.reasoning_effort or "none"}
            if request is not None:
                response = self.client.chat.completions.create(**request)
                add_token_usage(self.token_usage, getattr(response, "usage", None))
                content = response.choices[0].message.content or ""
            try:
                value = extract_json(content)
                problem = validate(value) if validate else None
            except ValueError as exc:
                value, problem = None, str(exc)
            if problem is None:
                self._store(key, value)
                return value
            last_error = problem
            messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": (
                    f"That answer was not valid: {problem}. "
                    "Reply again with only the corrected JSON object."
                )},
            ]
        raise JudgeError(f"{self.config.name}: {last_error}")

    def _claude_messages(self, messages: list[dict[str, Any]]) -> tuple[str, Any]:
        """One judge call on Anthropic's Messages API with output_config.effort."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        payload = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": system,
            "messages": [{"role": m["role"], "content": m["content"]}
                         for m in messages if m["role"] != "system"],
            "output_config": {"effort": self.config.reasoning_effort},
        }
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": self.config.api_key,
                     "anthropic-version": "2026-10-21"},
            method="POST",
        )
        for attempt in range(1, api_errors.MAX_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in api_errors.FATAL_STATUSES:
                    raise api_errors.FatalAPIError(f"Claude Messages API error {exc.code}: {detail}") from exc
                if exc.code in api_errors.RETRY_STATUSES and attempt < api_errors.MAX_ATTEMPTS:
                    api_errors.sleep(api_errors.backoff_seconds(attempt, exc.headers.get("retry-after")))
                    continue
                raise RuntimeError(f"Claude Messages API error {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt < api_errors.MAX_ATTEMPTS:
                    api_errors.sleep(api_errors.backoff_seconds(attempt))
                    continue
                raise RuntimeError(f"Claude Messages API unreachable: {exc}") from exc
        text = "".join(block.get("text") or "" for block in data.get("content") or []
                       if isinstance(block, dict) and block.get("type") == "text")
        return text, data.get("usage")

    def _store(self, key: str, value: dict[str, Any]) -> None:
        self._cache[key] = value
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "response": value}) + "\n")
