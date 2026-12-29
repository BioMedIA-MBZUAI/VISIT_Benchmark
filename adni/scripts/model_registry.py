"""The model registry (config/models.json) and which model each agent uses.

A run names a model by its registry key (run_batch --model, the runner's
--model-key). The entry gives the served name, the default server and the
per-model settings the code needs:

  thinking_supported               whether the model can think at all;
  thinking_control                 how a thinking setting is sent (none,
                                   chat_template_kwargs, reasoning_effort:
                                   adni_agent/backend_settings.thinking_request);
  mid_conversation_system_allowed  whether the chat template accepts a
                                   system message after the first one. When
                                   false, the physician's runtime feedback
                                   (a mid-episode system message) is sent with
                                   the user role instead, same text.
  thinking_budget                  optional: the physician's reasoning
                                   budget in tokens. When set and the
                                   physician thinks, the request carries
                                   chat_template_kwargs {"enable_thinking":
                                   true, "reasoning_budget": budget} and a
                                   top-level "thinking_token_budget": budget +
                                   THINKING_BUDGET_MARGIN (what the OpenAI
                                   client sends as extra_body). Without it,
                                   nothing changes. Only with
                                   chat_template_kwargs.
  system_prompt_thinking           optional: {"on": "/think", "off":
                                   "/no_think"} for a model whose chat
                                   template switches thinking by a word in
                                   the system prompt (e.g. Nemotron Nano v2)
                                   rather than by enable_thinking. The word
                                   for the agent's setting is appended on its
                                   own line to the agent's first (system)
                                   message when it is sent: the physician's
                                   per --physician-think, the patient's
                                   always "off". The prompt files, the
                                   agents' histories and the trace are not
                                   changed. Needs thinking_control none (no
                                   request field) and no thinking_budget.
  reasoning_in_content             optional: "keep" for a server that returns
                                   the reasoning inside message.content,
                                   before "</think>" (no reasoning parser).
                                   The agent's history keeps the content
                                   unchanged. For the record only, the text
                                   before the first "</think>" is copied into
                                   the trace's physician thinking, and the
                                   call's usage gets a reasoning-token
                                   estimate (the server's /tokenize count of
                                   that text, else output_tokens as an upper
                                   bound) and think_end_found. No
                                   thinking_budget: without a server-side
                                   parser it cannot be enforced.
  client_thinking_budget           optional (tokens, only with
                                   reasoning_in_content keep): the
                                   physician's thinking budget enforced by
                                   the client, as NVIDIA's
                                   ThinkingBudgetClient for Nemotron Nano v2
                                   does (ClientThinkingBudgetBackend). When
                                   the physician thinks, its chat request
                                   gets max_tokens = budget; a response that
                                   stops there (finish_reason length) is
                                   continued in a second request to
                                   /v1/completions: the server's own
                                   rendering of the same messages and tools
                                   (POST /tokenize), the first response's
                                   text, CLOSE_THINKING when it had no
                                   </think> (nothing when it had), with
                                   max_tokens = the physician's cap minus
                                   those assistant tokens. The whole output
                                   as produced (first text, closing text,
                                   continuation) is parsed here as the
                                   server's nemotron_json parser does
                                   (parse_nemotron_tool_calls) and then
                                   checked like any server-parsed call. The
                                   history keeps the whole content as
                                   produced. Each call's usage record gets
                                   client_thinking_budget (cut or not, path,
                                   tokens of each part).
  tool_call_repair                 optional: "glm" for GLM-4.6V, whose
                                   physician tool calls sometimes have
                                   wrong tags (adni_agent/glm_tool_fallback.py):
                                   a call written as text (no <tool_call>,
                                   or </tool_call> in place of the first
                                   <arg_key>) is read as a call, and a
                                   server-parsed call with {} arguments to
                                   a tool with required fields gets its
                                   arguments from the raw output when
                                   complete pairs follow an early
                                   </tool_call>. Tags only, never content.
                                   The physician's requests then also ask
                                   for logprobs (the raw output). Without
                                   it, nothing changes.
  reasoning_effort_levels          optional: {"on": "<level>", "off":
                                   "<level>"} for a model whose renderer
                                   sets thinking by a reasoning_effort
                                   variable rather than by enable_thinking
                                   (Inkling 2 Mini: none, minimal, low,
                                   medium, high, xhigh, max; its minimum
                                   does not switch reasoning off). Sent as
                                   chat_template_kwargs {"reasoning_effort":
                                   level}: the physician's level per
                                   --physician-think (on and off from this
                                   field; low, medium, high, xhigh as
                                   named), the patient's always the "off"
                                   level. The renderer writes it into the
                                   prompt as its own "Thinking effort
                                   level" line; prompts, tools and message
                                   roles are not changed. The run JSON
                                   records each agent's level
                                   (reasoning_effort_sent). Needs
                                   thinking_control none (no other request
                                   field), a model that can think, and no
                                   thinking_budget, system_prompt_thinking
                                   or reasoning_in_content.
  notes                            optional free text.

The patient plays on the physician's model and server. --base-url overrides
that server for one run.

Everything else (timeout, max_context, sampling) still comes from
config/run_settings.json and the runner's flags. A run without
--model-key uses config/run_settings.json alone.

A null value means "not checked yet" and a served_name starting with TODO
means "not filled in": a run refuses such an entry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from adni_agent.backend_settings import (
    THINKING_CONTROLS,
    BackendSettings,
    check_no_secrets,
    expand_vllm_host,
    resolve_backend,
    thinking_can_be_switched_off,
)
from adni_agent.llm_backend import returned_output
from adni_agent.openai_backend import EmptyResponseError, OpenAIBackendError
from adni_agent.run_metadata import RunStartError
from adni_agent.sampling import sent_fields
from adni_agent.token_usage import openai_call_usage


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = PROJECT_ROOT / "config" / "models.json"
TODO_PREFIX = "TODO"
AGENTS = ("physician", "patient")

FIELDS = (
    "served_name",
    "base_url",
    "thinking_supported",
    "thinking_control",
    "mid_conversation_system_allowed",
)
OPTIONAL_FIELDS = ("verified", "thinking_budget", "system_prompt_thinking", "reasoning_in_content",
                   "client_thinking_budget", "tool_call_repair", "reasoning_effort_levels", "notes")
REASONING_IN_CONTENT_MODES = ("keep",)
# config/models.json reasoning_effort_levels values: Inkling 2 Mini's named
# levels (its renderer's effort map: 0.0, 0.1, 0.2, 0.7, 0.9, 0.99, 0.99).
REASONING_EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# config/models.json tool_call_repair values.
TOOL_CALL_REPAIRS = ("glm",)
THINK_END = "</think>"
# Seconds to wait for the server's /tokenize (a reasoning-token estimate).
TOKENIZE_TIMEOUT_S = 10.0
# What joins a system-prompt thinking word to the system prompt.
SYSTEM_PROMPT_SWITCH_SEPARATOR = "\n"
# Tokens the server's own hard stop (thinking_token_budget) allows beyond
# the budget the chat template is told, so the template's limit acts first.
THINKING_BUDGET_MARGIN = 128
# Appended by the client when its thinking budget cuts the reasoning before
# </think> (NVIDIA's ThinkingBudgetClient for Nemotron Nano v2).
CLOSE_THINKING = ".\n</think>\n\n"
# Tokens the physician's cap must leave after a client thinking budget.
CLIENT_BUDGET_MIN_ANSWER_TOKENS = 128


@dataclass(frozen=True)
class ModelEntry:
    key: str
    served_name: str
    base_url: str
    thinking_supported: bool | None
    thinking_control: str
    mid_conversation_system_allowed: bool | None
    verified: str | None = None
    thinking_budget: int | None = None
    # (on word, off word) of a system-prompt thinking switch, or None.
    system_prompt_thinking: tuple[str, str] | None = None
    # "keep": reasoning arrives in content before </think> and stays there.
    reasoning_in_content: str | None = None
    # Tokens; the physician's thinking cut and continued by the client.
    client_thinking_budget: int | None = None
    # "glm": the GLM tool-call repairs (adni_agent/glm_tool_fallback.py).
    tool_call_repair: str | None = None
    # (on level, off level) sent as chat_template_kwargs reasoning_effort, or None.
    reasoning_effort_levels: tuple[str, str] | None = None

    @property
    def served_name_missing(self) -> bool:
        return self.served_name.strip().upper().startswith(TODO_PREFIX)

    def not_ready(self) -> list[str]:
        """What must be filled in before a run may use this entry."""

        problems = []

        if self.served_name_missing:
            problems.append("served_name is not filled in (take it from GET <base_url>/models)")

        for name in ("thinking_supported", "mid_conversation_system_allowed"):
            if getattr(self, name) is None:
                problems.append(f"{name} is null (not checked yet)")

        return problems

    def settings_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "model_key": self.key,
            "served_name": self.served_name,
            "thinking_supported": self.thinking_supported,
            "thinking_control": self.thinking_control,
            "mid_conversation_system_allowed": self.mid_conversation_system_allowed,
        }

        # Only when set: records of models without one stay as they were
        # (so existing out-dirs resume).
        if self.thinking_budget is not None:
            record["thinking_budget"] = self.thinking_budget

        if self.system_prompt_thinking is not None:
            record["system_prompt_thinking"] = dict(zip(("on", "off"), self.system_prompt_thinking))

        if self.reasoning_in_content is not None:
            record["reasoning_in_content"] = self.reasoning_in_content

        if self.client_thinking_budget is not None:
            record["client_thinking_budget"] = self.client_thinking_budget

        if self.tool_call_repair is not None:
            record["tool_call_repair"] = self.tool_call_repair

        if self.reasoning_effort_levels is not None:
            record["reasoning_effort_levels"] = dict(zip(("on", "off"), self.reasoning_effort_levels))

        return record

    def reasoning_effort_level(self, think: str) -> str | None:
        """The reasoning_effort level sent for a thinking setting; None without reasoning_effort_levels.

        on and off take the entry's levels; a setting that names a level
        (low, medium, high, xhigh) is sent as named.
        """

        if self.reasoning_effort_levels is None:
            return None

        on, off = self.reasoning_effort_levels

        if think == "off":
            return off

        if think == "on":
            return on

        if think not in REASONING_EFFORT_LEVELS:
            raise RunStartError(f"{self.key}: --physician-think {think} is not a reasoning_effort level "
                                f"({', '.join(REASONING_EFFORT_LEVELS)}) or on/off.")

        return think

    def reasoning_effort_fields(self, think: str) -> dict[str, Any]:
        """{"chat_template_kwargs": {"reasoning_effort": level}} for the setting; {} without levels."""

        level = self.reasoning_effort_level(think)
        return {} if level is None else {"chat_template_kwargs": {"reasoning_effort": level}}

    def system_prompt_word(self, think: str) -> str | None:
        """The word appended to the system prompt for a thinking setting; None without a switch."""

        if self.system_prompt_thinking is None:
            return None

        on, off = self.system_prompt_thinking
        return off if think == "off" else on

    @property
    def thinking_can_be_switched_off(self) -> bool:
        """Whether an agent's "off" is actually sent (request field, system-prompt word or effort level)."""

        return (self.system_prompt_thinking is not None or self.reasoning_effort_levels is not None
                or thinking_can_be_switched_off(self.thinking_control))

    def physician_thinking_fields(self, thinking: dict[str, Any], think: str) -> dict[str, Any]:
        """The physician's thinking fields with the budget added, if any.

        thinking is what thinking_request gives for the setting; with no
        budget, or thinking off, it is returned unchanged.
        """

        if self.thinking_budget is None or think == "off":
            return thinking

        return {
            **thinking,
            "chat_template_kwargs": {
                **thinking.get("chat_template_kwargs", {}),
                "enable_thinking": True,
                "reasoning_budget": self.thinking_budget,
            },
            "thinking_token_budget": self.thinking_budget + THINKING_BUDGET_MARGIN,
        }


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def load_registry(path: Path | None = None) -> dict[str, ModelEntry]:
    """key -> entry, in file order. Raises RunStartError for a bad file."""

    path = Path(path or MODELS_PATH)
    where = _relative(path)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise RunStartError(f"{where} cannot be read ({error}).") from error
    except ValueError as error:
        raise RunStartError(f"{where} is not valid JSON ({error}).") from error

    # The entries go into run and batch JSONs: no key may sit in the file.
    # (Hence entries are keyed by model key, not given a "key" field.)
    check_no_secrets(data)
    entries = data.get("models") if isinstance(data, dict) else None

    if not isinstance(entries, dict) or not entries:
        raise RunStartError(f'{where} must hold a non-empty "models" object (model key -> entry).')

    registry: dict[str, ModelEntry] = {}

    for key, raw in entries.items():
        here = f"{where} models.{key}"

        if not key.strip() or key != key.strip():
            raise RunStartError(f"{where}: model key {key!r} must be non-empty without spaces around it.")

        if not isinstance(raw, dict):
            raise RunStartError(f"{here} is not an object.")

        missing = [name for name in FIELDS if name not in raw]
        unknown = sorted(set(raw) - set(FIELDS) - set(OPTIONAL_FIELDS))

        if missing or unknown:
            raise RunStartError(
                f"{here}: "
                + "; ".join(
                    part
                    for part in (
                        f"missing {', '.join(missing)}" if missing else "",
                        f"unknown {', '.join(unknown)}" if unknown else "",
                    )
                    if part
                )
                + "."
            )

        for name in ("served_name", "base_url"):
            if not isinstance(raw[name], str) or not raw[name].strip():
                raise RunStartError(f"{here}: {name} must be a non-empty string.")

        for name in ("thinking_supported", "mid_conversation_system_allowed"):
            if raw[name] is not None and not isinstance(raw[name], bool):
                raise RunStartError(f"{here}: {name} must be true, false or null (not checked yet).")

        if raw["thinking_control"] not in THINKING_CONTROLS:
            raise RunStartError(f"{here}: thinking_control must be one of {', '.join(THINKING_CONTROLS)}.")

        if raw["thinking_supported"] is False and raw["thinking_control"] != "none":
            raise RunStartError(f"{here}: a model without thinking takes thinking_control none.")

        if raw.get("verified") is not None and not isinstance(raw["verified"], str):
            raise RunStartError(f"{here}: verified must be text or null.")

        budget = raw.get("thinking_budget")

        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                raise RunStartError(f"{here}: thinking_budget must be a positive number of tokens or null.")

            if raw["thinking_control"] != "chat_template_kwargs" or raw["thinking_supported"] is False:
                raise RunStartError(
                    f"{here}: thinking_budget needs a model that thinks with thinking_control chat_template_kwargs."
                )

        switch = raw.get("system_prompt_thinking")

        if switch is not None:
            if (
                not isinstance(switch, dict)
                or set(switch) != {"on", "off"}
                or not all(isinstance(word, str) and word.strip() for word in switch.values())
                or switch["on"].strip() == switch["off"].strip()
            ):
                raise RunStartError(
                    f'{here}: system_prompt_thinking must be {{"on": "<word>", "off": "<word>"}} with two '
                    "different non-empty words, or null."
                )

            if raw["thinking_control"] != "none" or raw["thinking_supported"] is False or budget is not None:
                raise RunStartError(
                    f"{here}: system_prompt_thinking needs thinking_control none (no request field), a model "
                    "that can think, and no thinking_budget."
                )

            switch = (switch["on"].strip(), switch["off"].strip())

        in_content = raw.get("reasoning_in_content")

        if in_content is not None:
            if in_content not in REASONING_IN_CONTENT_MODES:
                raise RunStartError(f"{here}: reasoning_in_content must be one of {', '.join(REASONING_IN_CONTENT_MODES)} or null.")

            if raw["thinking_supported"] is False or budget is not None:
                raise RunStartError(
                    f"{here}: reasoning_in_content needs a model that can think and no thinking_budget (a budget "
                    "cannot be enforced without the server's reasoning parser)."
                )

        client_budget = raw.get("client_thinking_budget")

        if client_budget is not None:
            if isinstance(client_budget, bool) or not isinstance(client_budget, int) or client_budget < 1:
                raise RunStartError(f"{here}: client_thinking_budget must be a positive number of tokens or null.")

            if in_content != "keep":
                raise RunStartError(
                    f'{here}: client_thinking_budget needs reasoning_in_content "keep" (the client can cut only '
                    "reasoning that arrives in content)."
                )

        repair = raw.get("tool_call_repair")

        if repair is not None and repair not in TOOL_CALL_REPAIRS:
            raise RunStartError(f"{here}: tool_call_repair must be one of {', '.join(TOOL_CALL_REPAIRS)} or null.")

        levels = raw.get("reasoning_effort_levels")

        if levels is not None:
            if (
                not isinstance(levels, dict)
                or set(levels) != {"on", "off"}
                or not all(isinstance(level, str) and level in REASONING_EFFORT_LEVELS for level in levels.values())
            ):
                raise RunStartError(
                    f'{here}: reasoning_effort_levels must be {{"on": "<level>", "off": "<level>"}} with levels '
                    f"from {', '.join(REASONING_EFFORT_LEVELS)}, or null."
                )

            if (raw["thinking_control"] != "none" or raw["thinking_supported"] is False or budget is not None
                    or switch is not None or in_content is not None):
                raise RunStartError(
                    f"{here}: reasoning_effort_levels needs thinking_control none (no other request field), a "
                    "model that can think, and no thinking_budget, system_prompt_thinking or reasoning_in_content."
                )

            levels = (levels["on"], levels["off"])

        if raw.get("notes") is not None and not isinstance(raw["notes"], str):
            raise RunStartError(f"{here}: notes must be text or null.")

        entry = ModelEntry(
            key=key,
            served_name=raw["served_name"].strip(),
            base_url=expand_vllm_host(raw["base_url"].strip()),
            thinking_supported=raw["thinking_supported"],
            thinking_control=raw["thinking_control"],
            mid_conversation_system_allowed=raw["mid_conversation_system_allowed"],
            verified=raw.get("verified"),
            thinking_budget=budget,
            system_prompt_thinking=switch,
            reasoning_in_content=in_content,
            client_thinking_budget=client_budget,
            tool_call_repair=repair,
            reasoning_effort_levels=levels,
        )
        # The URL is checked the way the runner checks it.
        resolve_backend({"backend": "openai", "base_url": entry.base_url, "model": "x"})
        registry[key] = entry

    return registry


def registry_sha256(path: Path | None = None) -> str:
    return hashlib.sha256(Path(path or MODELS_PATH).read_bytes()).hexdigest()


def lookup(registry: dict[str, ModelEntry], key: str) -> ModelEntry:
    if key not in registry:
        raise RunStartError(
            f"no model {key!r} in {_relative(MODELS_PATH)}; the keys are: {', '.join(registry)}."
        )

    return registry[key]


# --- which model each agent uses ------------------------------------------------------


@dataclass(frozen=True)
class AgentModel:
    agent: str
    entry: ModelEntry
    # The settings the agent's backend is built from (served name, URL,
    # thinking control from the entry; the rest from the run settings).
    settings: BackendSettings
    url_source: str

    @property
    def base_url(self) -> str:
        return self.settings.openai.base_url

    def record(self) -> dict[str, Any]:
        """For run and batch JSONs: no secret (the URL holds no credentials)."""

        return {
            **self.entry.settings_record(),
            "base_url": self.base_url,
            "base_url_host": self.settings.openai.host,
            "base_url_source": self.url_source,
        }


@dataclass(frozen=True)
class RunModels:
    physician: AgentModel
    patient: AgentModel
    registry_sha256: str

    def record(self) -> dict[str, Any]:
        return {
            "registry_file": _relative(MODELS_PATH),
            "registry_sha256": self.registry_sha256,
            "physician": self.physician.record(),
            "patient": self.patient.record(),
        }


# The runner's flags a registry model replaces.
REPLACED_FLAGS = {"model": "--model", "thinking_control": "--thinking-control"}


def add_registry_arguments(parser: argparse.ArgumentParser) -> None:
    """The runner's registry flags (--base-url is the backend's own flag)."""

    parser.add_argument(
        "--model-key",
        default=None,
        help=(
            "A model from config/models.json, for the physician and the patient. "
            "Replaces model, base_url and thinking_control of config/run_settings.json; "
            "--base-url still overrides the URL (default: no registry model, run settings only)."
        ),
    )


def resolve_run_models(
    settings_file: dict[str, Any] | None,
    parsed: argparse.Namespace,
    registry: dict[str, ModelEntry] | None = None,
    require_ready: bool = True,
) -> RunModels | None:
    """The physician's and the patient's model; None without --model-key.

    Raises RunStartError before any server is contacted.
    """

    def flag(name: str) -> Any:
        return getattr(parsed, name, None)

    key = flag("model_key")

    if key is None:
        return None

    replaced = [text for name, text in REPLACED_FLAGS.items() if flag(name) is not None]

    if replaced:
        raise RunStartError(
            f"{', '.join(replaced)} cannot be combined with a registry model: config/models.json "
            "sets the served name and the thinking control (use --base-url for another server)."
        )

    registry = registry if registry is not None else load_registry()
    # The patient plays on the physician's model and server.
    physician_entry = patient_entry = lookup(registry, key)

    if require_ready:
        problems = physician_entry.not_ready()

        if problems:
            raise RunStartError(
                f"model {physician_entry.key} is not ready in {_relative(MODELS_PATH)}: "
                f"{'; '.join(problems)}. Check the model against its server, "
                "fill in the values and commit the file."
            )

    if flag("base_url") is not None:
        physician_url, physician_source = flag("base_url"), "--base-url"
    else:
        physician_url, physician_source = physician_entry.base_url, "config/models.json"

    patient_url, patient_source = physician_url, physician_source

    # The run settings' and flags' other openai values (timeout,
    # max_context) apply to both agents; URL, model and control are the entry's.
    others = argparse.Namespace(
        **{**vars(parsed), "backend": "openai", "base_url": None, "model": None, "thinking_control": None}
    )

    def settings(entry: ModelEntry, url: str, source: str) -> BackendSettings:
        merged = {
            **(settings_file or {}),
            "backend": "openai",
            "base_url": url,
            "model": entry.served_name,
            "thinking_control": entry.thinking_control,
        }

        try:
            return resolve_backend(merged, others)
        except RunStartError as error:
            raise RunStartError(f"model {entry.key} ({source}): {error}") from error

    return RunModels(
        physician=AgentModel("physician", physician_entry,
                             settings(physician_entry, physician_url, physician_source), physician_source),
        patient=AgentModel("patient", patient_entry,
                           settings(patient_entry, patient_url, patient_source), patient_source),
        registry_sha256=registry_sha256(),
    )


# --- mid-conversation system messages -------------------------------------------------


def system_as_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every system message after the first sent with the user role.

    The text is unchanged. A converted message that directly follows a user
    message is joined to it (blank line between), since some templates
    refuse two user turns in a row. The first message is never touched.
    """

    sent: list[dict[str, Any]] = []

    for index, message in enumerate(messages):
        if index == 0 or message.get("role") != "system":
            sent.append(message)
            continue

        previous = sent[-1] if sent else None

        if previous is not None and previous.get("role") == "user" and isinstance(previous.get("content"), str):
            sent[-1] = {**previous, "content": f"{previous['content']}\n\n{message.get('content', '')}"}
        else:
            sent.append({"role": "user", "content": message.get("content", "")})

    return sent


class SystemAsUserBackend:
    """A backend whose mid-conversation system messages go as user messages.

    Everything else (attributes the agents and the runner read, such as
    last_usage, thinking_fields, server_models) is the wrapped backend's.
    The agent's own history, and so the trace, is unchanged.
    """

    def __init__(self, backend: Any) -> None:
        self.wrapped = backend

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)

    def generate(self, model: str, messages: list[dict[str, Any]]) -> str:
        return self.wrapped.generate(model=model, messages=system_as_user(messages))

    def generate_with_tools(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        return self.wrapped.generate_with_tools(model=model, messages=system_as_user(messages), tools=tools)


def with_system_word(messages: list[dict[str, Any]], word: str) -> list[dict[str, Any]]:
    """The messages with word appended on its own line to the first (system) message.

    A copy: the list and the first message are new, the rest are the same
    objects. Without a leading system message, the messages are returned as
    they are.
    """

    if not messages or messages[0].get("role") != "system" or not isinstance(messages[0].get("content"), str):
        return messages

    first = {**messages[0], "content": f"{messages[0]['content']}{SYSTEM_PROMPT_SWITCH_SEPARATOR}{word}"}
    return [first, *messages[1:]]


class SystemWordBackend:
    """A backend that appends a thinking word to the system prompt it sends.

    For models whose template reads /think or /no_think from the system
    prompt. The agent's own history (and the trace) keeps the prompt as
    written; everything else is the wrapped backend's.
    """

    def __init__(self, backend: Any, word: str) -> None:
        self.wrapped = backend
        self.system_word = word

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)

    def generate(self, model: str, messages: list[dict[str, Any]]) -> str:
        return self.wrapped.generate(model=model, messages=with_system_word(messages, self.system_word))

    def generate_with_tools(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        return self.wrapped.generate_with_tools(
            model=model, messages=with_system_word(messages, self.system_word), tools=tools
        )


def split_reasoning(content: Any) -> tuple[str | None, str | None, bool]:
    """(reasoning, answer, found) of content split at the first </think>.

    reasoning is the text before it (None if empty), answer the text after it;
    found is whether </think> was there at all (without it, nothing is split).
    """

    if not isinstance(content, str) or THINK_END not in content:
        return None, content if isinstance(content, str) else None, False

    before, after = content.split(THINK_END, 1)
    before = before.replace("<think>", "", 1).strip()
    return (before or None), after.strip(), True


def server_tokenize_count(backend: Any, model: str, text: str) -> int | None:
    """Tokens in text by the server's own tokenizer (vLLM POST /tokenize); None if unavailable.

    The endpoint sits at the server root, beside /v1. Any failure gives None.
    """

    root = str(getattr(backend, "base_url", "")).rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root

    try:
        response = backend.client.post(
            f"{root}/tokenize",
            json={"model": model, "prompt": text, "add_special_tokens": False},
            timeout=TOKENIZE_TIMEOUT_S,
        )
        response.raise_for_status()
        count = response.json().get("count")
        return count if isinstance(count, int) and not isinstance(count, bool) else None
    except Exception:
        return None


class ReasoningInContentBackend:
    """Records reasoning that arrives inside content, without changing what the agent keeps.

    The response's content (which goes into the agent's history) is
    returned unchanged; a copy of the text before the first </think> becomes
    the response's thinking (the trace's reasoning text), and the call's
    usage record gets reasoning_in_content, think_end_found and a reasoning
    token estimate with its method. Everything else is the wrapped backend's.
    """

    def __init__(self, backend: Any, model: str, count_tokens: Any = None) -> None:
        self.wrapped = backend
        self.reasoning_model = model
        self._count = count_tokens or (lambda text: server_tokenize_count(backend, model, text))

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)

    def generate(self, model: str, messages: list[dict[str, Any]]) -> str:
        return self.wrapped.generate(model=model, messages=messages)

    def generate_with_tools(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        response = self.wrapped.generate_with_tools(model=model, messages=messages, tools=tools)

        if response.thinking is not None:
            # The server did split it after all: nothing to do.
            return response

        reasoning, _, found = split_reasoning(response.content)
        usage = self.wrapped.last_usage if isinstance(self.wrapped.last_usage, dict) else None

        if usage is not None:
            estimate, method = None, None

            if reasoning is not None:
                estimate = self._count(reasoning)
                method = "tokenizer"

                if estimate is None:
                    estimate, method = usage.get("output_tokens"), "output_tokens_upper_bound"

            usage.update(
                reasoning_in_content=True,
                think_end_found=found,
                thinking_chars=len(reasoning) if reasoning is not None else None,
                reasoning_tokens_estimate=estimate,
                reasoning_tokens_estimate_method=method,
            )

        if reasoning is None:
            return response

        self.wrapped.reasoning_returned = True
        return replace(response, thinking=reasoning)


# --- client-side thinking budget (Nemotron Nano v2 without a reasoning parser) ---------------

# TOOLCALL_START, TOOLCALL_REGEX and parse_nemotron_tool_calls below are adapted from NVIDIA's
# nemotron_toolcall_parser_no_streaming.py (extract_tool_calls), from
# https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-12B-v2/blob/main/nemotron_toolcall_parser_no_streaming.py
# SPDX-License-Identifier: Apache-2.0 (Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0).
# Changed: a plain function over the raw text that returns the calls as chat-API dicts (no id)
# instead of vLLM's ExtractedToolCallInformation; vLLM's string-only FunctionCall check is written
# out; the parsing steps are the original's.
TOOLCALL_START = "<TOOLCALL>"
# Seconds for each /tokenize of a continuation (a whole physician history).
CLIENT_BUDGET_TOKENIZE_TIMEOUT_S = 60.0
TOOLCALL_REGEX = re.compile(r"<TOOLCALL>(.*?)</TOOLCALL>", re.DOTALL)


def parse_nemotron_tool_calls(model_output: str) -> tuple[bool, list[dict[str, Any]], str | None]:
    """(tools_called, tool calls, content) of raw model text, as vLLM's nemotron_json parser gives them.

    A line-by-line copy of NVIDIA's nemotron_toolcall_parser_no_streaming.py
    (extract_tool_calls), quirks included: the first <TOOLCALL> block is
    parsed, a missing "[" is added in front, a missing "]" is not repaired
    ("]" is put in front, so the JSON fails); a block that does not parse
    gives no tool calls and the whole text as content; a call without a
    name or arguments (or of the wrong type) is dropped; dict arguments
    become json.dumps(..., ensure_ascii=False), string arguments stay as
    they are; content is the text before the last <TOOLCALL>, None if empty.
    The calls are in the chat API's shape, without an id.
    """

    if TOOLCALL_START not in model_output:
        return False, [], model_output

    try:
        text = TOOLCALL_REGEX.findall(model_output)[0].strip()

        if not text.startswith("["):
            text = "[" + text

        if not text.endswith("]"):
            text = "]" + text

        calls = []

        for call in json.loads(text):
            try:
                name, arguments = call["name"], call["arguments"]
                arguments = json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else arguments

                # vLLM's FunctionCall takes strings only; anything else fails and is dropped.
                if not isinstance(name, str) or not isinstance(arguments, str):
                    continue

                calls.append({"type": "function", "function": {"name": name, "arguments": arguments}})
            except Exception:
                continue

        content = model_output[: model_output.rfind(TOOLCALL_START)]
        return True, calls, (content or None)
    except Exception:
        return False, [], model_output


def server_chat_prompt_tokens(backend: Any, model: str, messages: list[dict[str, Any]],
                              tools: list[dict[str, Any]]) -> list[int]:
    """The server's own token ids of a chat request's prompt (vLLM POST /tokenize, generation prompt added)."""

    data = _post_root(backend, "/tokenize",
                      {"model": model, "messages": messages, "tools": tools, "add_generation_prompt": True})
    return _token_ids(data, "the chat prompt")


def server_text_tokens(backend: Any, model: str, text: str) -> list[int]:
    data = _post_root(backend, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})
    return _token_ids(data, "the assistant text")


def _post_root(backend: Any, path: str, body: dict[str, Any]) -> Any:
    """POST to the server root (beside /v1), as vLLM serves /tokenize; any failure is an OpenAIBackendError."""

    root = str(backend.base_url).rstrip("/")
    root = root[: -len("/v1")] if root.endswith("/v1") else root

    try:
        response = backend.client.post(f"{root}{path}", json=body, timeout=CLIENT_BUDGET_TOKENIZE_TIMEOUT_S)
        response.raise_for_status()
        return response.json()
    except Exception as error:
        raise OpenAIBackendError(
            f"The model server's {path} failed ({type(error).__name__}), so the client thinking budget "
            "could not continue the response."
        ) from error


def _token_ids(data: Any, what: str) -> list[int]:
    tokens = data.get("tokens") if isinstance(data, dict) else None

    if not isinstance(tokens, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in tokens):
        raise OpenAIBackendError(f"The model server's /tokenize gave no token ids for {what}.")

    return tokens


class ClientThinkingBudgetBackend:
    """The physician's thinking budget, enforced by the client (config/models.json client_thinking_budget).

    Wraps the OpenAI-compatible backend itself, so it sees the messages as
    sent (system word appended, system messages as user where needed) and
    the server's responses as they came. Not cut (the first response did
    not stop at the budget): that response, server-parsed, exactly as
    without a budget except for max_tokens. Cut: the first response's text
    plus CLOSE_THINKING (or nothing, when its </think> was already there)
    is continued in one /v1/completions request on the server's own prompt
    tokens; the whole output as produced (the server's parser reads a whole
    chat answer; a cut after </think> can fall inside the <TOOLCALL> block)
    is parsed by parse_nemotron_tool_calls and then
    checked by the backend's tool_response like a server-parsed response.
    """

    def __init__(self, backend: Any, budget: int) -> None:
        self.wrapped = backend
        self.client_thinking_budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)

    def generate(self, model: str, messages: list[dict[str, Any]]) -> str:
        return self.wrapped.generate(model=model, messages=messages)

    def generate_with_tools(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        backend, budget = self.wrapped, self.client_thinking_budget
        cap = backend.max_tokens
        body = {**backend.request_body(model, messages, tools), "max_tokens": budget}
        data = backend.complete(body)
        first = backend.last_usage
        choice = data["choices"][0]
        content = choice["message"].get("content")
        record: dict[str, Any] = {
            "budget": budget,
            "cut": False,
            "cut_at": None,
            "path": "chat",
            "first_max_tokens": budget,
            "first_output_tokens": first.get("output_tokens"),
            "first_finish_reason": first.get("finish_reason"),
        }

        if choice.get("finish_reason") != "length" or choice["message"].get("tool_calls"):
            first["client_thinking_budget"] = record
            return backend.tool_response(data)

        text = content if isinstance(content, str) else ""
        closing = "" if THINK_END in text else CLOSE_THINKING
        record.update(cut=True, cut_at="after_think_end" if closing == "" else "in_thinking",
                      path="chat+completions", closing_text=closing)

        try:
            return self._continue(model, messages, tools, data, text, closing, cap, record)
        except Exception:
            if backend.last_usage is None:
                # The continuation failed: the record keeps the first call and says so.
                first["client_thinking_budget"] = {**record, "continuation_failed": True}
                # It stopped at the budget, not at the physician's cap.
                first["hit_output_cap"] = False
                backend.last_usage = first

            raise

    def _continue(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                  first_data: dict[str, Any], text: str, closing: str, cap: int, record: dict[str, Any]) -> Any:
        backend = self.wrapped
        first = backend.last_usage
        backend.last_usage = None
        started = time.monotonic()
        prompt = server_chat_prompt_tokens(backend, model, messages, tools)
        assistant = server_text_tokens(backend, model, text + closing)
        closing_tokens = len(server_text_tokens(backend, model, closing)) if closing else 0
        remaining = cap - len(assistant)

        if remaining < 1:
            raise EmptyResponseError(
                f"The output cap was hit: the client thinking budget left no room for the answer "
                f"(max_tokens={cap}, assistant text so far {len(assistant)} tokens); raise --physician-max-tokens."
            )

        body = {"model": model, "prompt": prompt + assistant, **sent_fields(backend.sampling), "max_tokens": remaining}

        if backend.seed is not None:
            body["seed"] = backend.seed

        body["stream"] = False
        data, _ = backend.post_json("/completions", body)
        choices = data.get("choices") if isinstance(data, dict) else None

        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise OpenAIBackendError("The model server's completions response had no choices[0].")

        output = choices[0].get("text") if isinstance(choices[0].get("text"), str) else ""
        finish = choices[0].get("finish_reason") if isinstance(choices[0].get("finish_reason"), str) else None
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        # The whole output as produced, as the server's parser reads a chat answer (a cut after
        # </think> can fall inside the <TOOLCALL> block, which the continuation then finishes).
        produced = text + closing + output
        tools_called, calls, content = parse_nemotron_tool_calls(produced)
        # As vLLM's chat endpoint reports it: tool_calls whenever the parser found a block.
        finish = "tool_calls" if tools_called else finish
        message: dict[str, Any] = {"role": "assistant", "content": content}

        if tools_called:
            message["tool_calls"] = calls

        continuation_tokens = usage.get("completion_tokens")
        first_usage = first.get("raw_usage") or {}
        seconds = time.monotonic() - started + ((first.get("durations_s") or {}).get("total") or 0)
        combined = {
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": first_usage.get("prompt_tokens"),
                # What the model generated in both requests (the closing text is the client's).
                "completion_tokens": (
                    first_usage["completion_tokens"] + continuation_tokens
                    if isinstance(first_usage.get("completion_tokens"), int) and isinstance(continuation_tokens, int)
                    else None
                ),
            },
        }
        backend.last_usage = openai_call_usage(combined, max_tokens=cap, max_context=backend.max_context,
                                               total_seconds=seconds)
        backend.last_usage["raw_usage"] = {"first": first.get("raw_usage"), "continuation": usage or None}
        record.update(
            closing_tokens=closing_tokens,
            assistant_prefix_tokens=len(assistant),
            continuation_prompt_tokens=usage.get("prompt_tokens"),
            continuation_max_tokens=remaining,
            continuation_output_tokens=continuation_tokens,
            continuation_finish_reason=choices[0].get("finish_reason"),
            toolcall_block=TOOLCALL_START in produced,
            tool_calls_parsed=len(calls) if tools_called else 0,
            parse_failed=TOOLCALL_START in produced and not tools_called,
        )
        backend.last_usage["client_thinking_budget"] = record
        backend.last_finish_reason = backend.last_done_reason = finish
        backend.last_output = returned_output(produced, None, message.get("tool_calls"), finish)
        return backend.tool_response(combined)
