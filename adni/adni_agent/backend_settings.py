"""Which model server a run talks to, and how.

config/run_settings.json names the backend:

    "backend": "openai"   (the only one) a server with an OpenAI-compatible
                          chat API (vLLM), with "base_url", "model",
                          "timeout_s", "thinking_control" and, optionally,
                          "max_context".

Command-line flags (--base-url, --model, --timeout-s, --thinking-control,
--max-context) override the file.

The servers need no API key. The settings file is copied into every run
JSON, so a file that holds a key is refused.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from adni_agent.run_metadata import RunStartError


BACKENDS = ("openai",)
DEFAULT_BACKEND = "openai"

THINKING_CONTROLS = ("none", "chat_template_kwargs", "reasoning_effort")
DEFAULT_THINKING_CONTROL = "none"
REASONING_EFFORTS = ("low", "medium", "high")

# Seconds to wait for one response of the OpenAI-compatible server.
DEFAULT_OPENAI_TIMEOUT_S = 1800.0
# Reasoning shares the max_tokens budget: below this a thinking model can
# spend the whole budget on reasoning and return an empty answer.
MIN_THINKING_MAX_TOKENS = 4096

# The keys config/run_settings.json may hold for the OpenAI-compatible backend.
OPENAI_KEYS = ("base_url", "model", "timeout_s", "thinking_control", "max_context")
# Keys that would hold a secret; refused wherever they appear in the file.
SECRET_KEYS = ("api_key", "apikey", "key", "token", "secret", "password", "authorization")
# A host name or an IPv4/IPv6 address; anything else (e.g. the example
# file's <server-host>) is a placeholder that was not filled in.
HOST_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|[0-9A-Fa-f:.]+")


@dataclass(frozen=True)
class OpenAISettings:
    """Settings of the OpenAI-compatible backend; no secret among them."""

    base_url: str
    model: str
    timeout_s: float
    thinking_control: str
    max_context: int | None

    @property
    def host(self) -> str:
        return base_url_host(self.base_url)


@dataclass(frozen=True)
class BackendSettings:
    backend: str
    openai: OpenAISettings | None = None

    @property
    def is_openai(self) -> bool:
        return self.backend == "openai"


def base_url_host(base_url: str) -> str:
    """host[:port] of a base URL: no scheme, path, query or credentials."""

    parts = urlsplit(base_url)
    host = parts.hostname or ""
    return f"{host}:{parts.port}" if parts.port is not None else host


def add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    """Flags that override the backend keys of config/run_settings.json."""

    parser.add_argument(
        "--base-url",
        default=None,
        help="The API root of the OpenAI-compatible server (vLLM), e.g. http://host:8000/v1.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "The served model id, exactly as the server lists it (not a "
            "config/models.json key: use --model-key for that)."
        ),
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help=(
            "Seconds to wait for one response (default: the value in "
            f"config/run_settings.json; {DEFAULT_OPENAI_TIMEOUT_S:g} if the file sets none)."
        ),
    )
    parser.add_argument(
        "--thinking-control",
        choices=THINKING_CONTROLS,
        default=None,
        help=(
            "How --physician-think is sent. none sends "
            "nothing (the server's default applies); chat_template_kwargs "
            "sends enable_thinking true/false (Qwen on vLLM); "
            "reasoning_effort sends low/medium/high (default: the value in "
            f"config/run_settings.json; {DEFAULT_THINKING_CONTROL} if the file sets none)."
        ),
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=None,
        help=(
            "The server's context length in tokens, for the record; it is not sent."
        ),
    )


OPENAI_FLAGS = {
    "base_url": "--base-url",
    "model": "--model",
    "timeout_s": "--timeout-s",
    "thinking_control": "--thinking-control",
    "max_context": "--max-context",
}


def _secret_paths(value: Any, path: str = "") -> list[str]:
    """Paths of keys in the settings file that look like they hold a secret."""

    found: list[str] = []

    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{path}.{key}" if path else str(key)

            if str(key).lower() in SECRET_KEYS:
                found.append(here)

            found.extend(_secret_paths(item, here))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_secret_paths(item, f"{path}[{index}]"))

    return found


def check_no_secrets(settings_file: dict[str, Any] | None) -> None:
    """Refuse a settings file that holds a key: the run JSON copies the file."""

    paths = _secret_paths(settings_file or {})

    if paths:
        raise RunStartError(
            f"the run settings hold {', '.join(paths)}. An API key is never stored there "
            "(the file is copied into every run JSON): remove it."
        )


# A base_url may name its host as ${VLLM_HOST}: the host of the vLLM servers,
# taken from the environment variable VLLM_HOST (default localhost).
VLLM_HOST_PLACEHOLDER = "${VLLM_HOST}"
DEFAULT_VLLM_HOST = "localhost"


def expand_vllm_host(base_url: str) -> str:
    """base_url with ${VLLM_HOST} replaced by $VLLM_HOST (default localhost)."""

    return base_url.replace(VLLM_HOST_PLACEHOLDER, os.environ.get("VLLM_HOST") or DEFAULT_VLLM_HOST)


def _checked_base_url(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RunStartError(
            f"the openai backend needs a base_url ({where}), e.g. http://host:8000/v1."
        )

    base_url = expand_vllm_host(value.strip()).rstrip("/")

    try:
        parts = urlsplit(base_url)
        port_ok = parts.port is None or parts.port > 0
    except ValueError:
        parts, port_ok = None, False

    if (
        parts is None
        or not port_ok
        or parts.scheme not in ("http", "https")
        or not parts.hostname
        or not HOST_NAME.fullmatch(parts.hostname)
    ):
        raise RunStartError(
            f"base_url ({where}) is not an http(s) URL with a host and a numeric port; "
            "expected e.g. http://host:8000/v1."
        )

    # Never echoed: a URL with credentials would put them in the run JSON.
    if parts.username or parts.password or parts.query or parts.fragment:
        raise RunStartError(
            f"base_url ({where}) must not carry credentials, a query or a fragment."
        )

    return base_url


def resolve_backend(
    settings_file: dict[str, Any] | None,
    parsed: argparse.Namespace | None = None,
) -> BackendSettings:
    """The backend a run uses: flags over the settings file over defaults.

    Raises RunStartError, before any server is contacted.
    """

    settings_file = settings_file or {}
    check_no_secrets(settings_file)

    def flag(name: str) -> Any:
        return getattr(parsed, name, None) if parsed is not None else None

    backend = settings_file.get("backend", DEFAULT_BACKEND)

    if backend not in BACKENDS:
        raise RunStartError(
            f'"backend" in the run settings must be one of {", ".join(BACKENDS)}, not {backend!r}.'
        )

    def value(name: str, default: Any = None) -> tuple[Any, str]:
        if flag(name) is not None:
            return flag(name), OPENAI_FLAGS[name]

        return settings_file.get(name, default), f'"{name}" in the run settings'

    base_url = _checked_base_url(*value("base_url"))
    model, where = value("model")

    if not isinstance(model, str) or not model.strip():
        raise RunStartError(
            f"the openai backend needs a model id ({where}), exactly as the server lists it."
        )

    timeout_s, where = value("timeout_s", DEFAULT_OPENAI_TIMEOUT_S)

    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise RunStartError(f"{where} must be a finite number of seconds above 0, not {timeout_s!r}.")

    thinking_control, where = value("thinking_control", DEFAULT_THINKING_CONTROL)

    if thinking_control not in THINKING_CONTROLS:
        raise RunStartError(
            f"{where} must be one of {', '.join(THINKING_CONTROLS)}, not {thinking_control!r}."
        )

    max_context, where = value("max_context")

    if max_context is not None and (
        isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1
    ):
        raise RunStartError(f"{where} must be a positive number of tokens or null, not {max_context!r}.")

    return BackendSettings(
        backend="openai",
        openai=OpenAISettings(
            base_url=base_url,
            model=model.strip(),
            timeout_s=float(timeout_s),
            thinking_control=thinking_control,
            max_context=max_context,
        ),
    )


# Thinking


def thinking_request(
    thinking_control: str,
    think: str,
    agent: str,
) -> dict[str, Any]:
    """The request fields that carry a --physician-think setting.

    think is the runner's setting (off, on, low, medium, high, xhigh); the
    patient's is always off. Raises RunStartError for a setting the control
    cannot express.

    none                  nothing is sent: the server's default applies.
    chat_template_kwargs  {"enable_thinking": true|false}; a level counts
                          as true, since the template has no levels.
    reasoning_effort      low, medium or high; off sends nothing, because
                          this field cannot switch thinking off.
    """

    if thinking_control == "none":
        return {}

    if thinking_control == "chat_template_kwargs":
        return {"chat_template_kwargs": {"enable_thinking": think != "off"}}

    if thinking_control == "reasoning_effort":
        if think == "off":
            return {}

        if think not in REASONING_EFFORTS:
            raise RunStartError(
                f"thinking_control reasoning_effort takes --physician-think "
                f"{', '.join(REASONING_EFFORTS)} (or off, which sends nothing), not {think} "
                f"(for the {agent})."
            )

        return {"reasoning_effort": think}

    raise RunStartError(f"unknown thinking_control {thinking_control!r}.")


def thinking_can_be_switched_off(thinking_control: str) -> bool:
    """Whether "off" is actually sent, rather than left to the server."""

    return thinking_control == "chat_template_kwargs"


def check_max_tokens(
    thinking_control: str,
    physician_max_tokens: int,
    patient_max_tokens: int,
) -> None:
    """Refuse output caps a thinking model could spend entirely on reasoning.

    The physician's cap must be at least MIN_THINKING_MAX_TOKENS. So must
    the patient's, unless its thinking is switched off in the request
    (thinking_control chat_template_kwargs): with the other controls the
    server decides whether the patient thinks.
    """

    if physician_max_tokens < MIN_THINKING_MAX_TOKENS:
        raise RunStartError(
            f"--physician-max-tokens {physician_max_tokens} is below {MIN_THINKING_MAX_TOKENS}. "
            "On the openai backend it is sent as max_tokens, which reasoning shares: a lower "
            "cap can leave the answer empty."
        )

    if patient_max_tokens < MIN_THINKING_MAX_TOKENS and not thinking_can_be_switched_off(thinking_control):
        raise RunStartError(
            f"--patient-max-tokens {patient_max_tokens} is below {MIN_THINKING_MAX_TOKENS} and "
            f"thinking_control {thinking_control} cannot switch the patient's thinking off, so a "
            "server that thinks by default could spend the whole cap on reasoning and return "
            "empty answers. Set thinking_control to chat_template_kwargs (the patient then sends "
            f"enable_thinking false), or pass --patient-max-tokens {MIN_THINKING_MAX_TOKENS} or more."
        )
