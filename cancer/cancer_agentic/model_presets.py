"""Physician and judge presets for the hosted APIs.

Same endpoints as Exploring_datasets_agents/encounter_core. Keys are read from
the environment and are never written into a run file.

GPT-6.1 Terra, GPT-6.1 Sol, and GPT-6 Astra accept text and images, not
video. Their function tools only work on the Responses API. All three default
to reasoning effort low, the lowest Sol and Astra accept, so the models are
compared at the same effort. Terra also accepts none; set
GPT_REASONING_EFFORT=none to run it that way.
Claude Opus 5.5 and Claude Sonnet 5.5 default to effort low on the Messages
API (output_config.effort), to match the GPT-6 runs. CLAUDE_EFFORT picks
another effort. CLAUDE_EFFORT=default sends them through Anthropic's
OpenAI-compatible endpoint instead, which ignores effort, so each model keeps
its own default.
Gemini 4 Argon and Gemini 3.8 Flash use Google's OpenAI-compatible endpoint
with reasoning_effort low (GEMINI_REASONING_EFFORT overrides it). Key:
GEMINI_API_KEY. GEMINI_ARGON_MODEL and GEMINI_FLASH_MODEL override the model ids.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

OPENAI_API_BASE = "https://api.openai.com/v1"
ANTHROPIC_API_BASE = "https://api.anthropic.com/v1"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODELS = {
    "gemini-4-argon": ("GEMINI_ARGON_MODEL", "gemini-4-argon"),
    "gemini-3.8-flash": ("GEMINI_FLASH_MODEL", "gemini-3.8-flash"),
}

LLM_PRESETS: dict[str, str] = {
    "gpt-6.1-terra": "gpt-6.1-terra",
    "gpt-6.1-sol": "gpt-6.1-sol",
    "gpt-6-astra": "gpt-6-astra",
    "claude-opus-5-5": "claude-opus-5-5",
    "claude-opus-5.5": "claude-opus-5-5",
    "claude-sonnet-5-5": "claude-sonnet-5-5",
    "claude-sonnet-5.5": "claude-sonnet-5-5",
    "gemini-4-argon": "gemini-4-argon",
    "gemini-3.8-flash": "gemini-3.8-flash",
}

LLM_CHOICES = (
    "gpt-6.1-terra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gemini-4-argon",
    "gemini-3.8-flash",
)


def canonical_preset(name: str | None) -> str | None:
    if not name:
        return None
    if name not in LLM_PRESETS:
        raise ValueError(
            f"Unknown --llm preset {name!r}. Choices: {', '.join(LLM_CHOICES)}."
        )
    return LLM_PRESETS[name]


def provider_for_model(model: str) -> str | None:
    """'gpt', 'claude' or 'gemini' when the model id is one of the hosted presets."""
    if model in {"gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra"}:
        return "gpt"
    if model in {"claude-opus-5-5", "claude-opus-5.5", "claude-sonnet-5-5", "claude-sonnet-5.5"}:
        return "claude"
    if model in GEMINI_MODELS:
        return "gemini"
    return None


def physician_call_options(preset: str) -> dict[str, Any]:
    """Model, endpoint, key, and request options for one hosted preset."""
    model = canonical_preset(preset)
    provider = provider_for_model(model or "")
    if provider == "claude":
        options: dict[str, Any] = {
            "provider": "claude",
            "model": model,
            "base_url": (os.environ.get("ANTHROPIC_API_BASE") or "").strip() or ANTHROPIC_API_BASE,
            "api_key": (os.environ.get("ANTHROPIC_API_KEY") or "").strip(),
            "key_name": "ANTHROPIC_API_KEY",
            "timeout": float(os.environ.get("ANTHROPIC_TIMEOUT", "600")),
            "omit_temperature": True,
            "max_completion_tokens": int(os.environ.get("ANTHROPIC_MAX_TOKENS", "16384")),
            "extra_body": None,
        }
        # The compatible chat endpoint ignores effort, so effort goes through the
        # Messages API. CLAUDE_EFFORT=default keeps the compatible endpoint.
        effort = (os.environ.get("CLAUDE_EFFORT") or "low").strip() or "low"
        if effort != "default":
            options["claude_effort"] = effort
        return options
    if provider == "gemini":
        env_name, default_id = GEMINI_MODELS[model]
        effort = (os.environ.get("GEMINI_REASONING_EFFORT") or "low").strip() or "low"
        return {
            "provider": "gemini",
            "model": (os.environ.get(env_name) or "").strip() or default_id,
            "base_url": (os.environ.get("GEMINI_API_BASE") or "").strip() or GEMINI_API_BASE,
            "api_key": (os.environ.get("GEMINI_API_KEY") or "").strip(),
            "key_name": "GEMINI_API_KEY",
            "timeout": float(os.environ.get("GEMINI_TIMEOUT", "600")),
            # Gemini 3+ models are tuned for their default temperature.
            "omit_temperature": True,
            # Thinking tokens count toward this ceiling.
            "max_completion_tokens": int(os.environ.get("GEMINI_MAX_TOKENS", "16384")),
            "extra_body": {"reasoning_effort": effort},
        }
    # GPT-6.x: function tools only work on the Responses API. Sol and Astra do
    # not accept reasoning effort none, so all three run at low.
    effort = (os.environ.get("GPT_REASONING_EFFORT") or "low").strip() or "low"
    # On the Responses API, reasoning tokens count toward max_output_tokens.
    # Reports run to about 1,900 tokens, so 4,096 leaves little room for the
    # reasoning on the final turn. This is a ceiling, not a cost.
    responses_max = int(os.environ.get("GPT_MAX_TOKENS", "16384"))
    return {
        "provider": "gpt",
        "model": model,
        "base_url": OPENAI_API_BASE,
        "api_key": (os.environ.get("OPENAI_API_KEY") or "").strip(),
        "key_name": "OPENAI_API_KEY",
        "timeout": float(os.environ.get("GPT_TIMEOUT", "600")),
        "omit_temperature": True,
        "use_responses": True,
        "reasoning_effort": effort,
        "max_output_tokens": responses_max,
        "max_completion_tokens": responses_max,
        "extra_body": None,
    }


def apply_llm_preset(args: argparse.Namespace) -> None:
    """Point --llm at its API. The local Qwen defaults stay as they are."""
    if not getattr(args, "llm", None):
        args.call_options = None
        return
    options = physician_call_options(args.llm)
    require_api_key(options)
    args.model = options["model"]
    args.base_url = options["base_url"]
    args.api_key = options["api_key"]
    args.call_options = options


def require_api_key(options: dict[str, Any]) -> None:
    if not options["api_key"]:
        raise SystemExit(
            f"Set {options['key_name']} in the environment before running {options['model']}."
        )
    # A key pasted with curly quotes fails every request with an 'ascii' codec
    # error, which is not recognised as fatal, so catch it before the batch.
    if not options["api_key"].isascii() or options["api_key"][0] in "'\"":
        raise SystemExit(
            f"{options['key_name']} contains quote marks or non-ASCII characters "
            "(often curly quotes from a paste). Re-export it with plain quotes."
        )
