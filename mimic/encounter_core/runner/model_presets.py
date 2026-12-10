"""Named LLM presets: the open models served by vLLM.

Every open model runs on its own vLLM server (OpenAI-compatible API). The default URL is
http://$VLLM_HOST:<port>/v1 (VLLM_HOST defaults to localhost); <ENV_PREFIX>_API_BASE
overrides it for one model.
"""

from __future__ import annotations

import os
from typing import Any

VLLM_HOST = os.environ.get("VLLM_HOST", "localhost")


def _vllm_url(port: int) -> str:
    return f"http://{VLLM_HOST}:{port}/v1"


QWEN38_SERVER_BASE = os.environ.get("QWEN_API_BASE", _vllm_url(8123))
QWEN38_SERVER_MODEL = os.environ.get("QWEN38_SERVER_MODEL", "Qwen/Qwen3.8-27B")
# Other open models served by vLLM. One entry per model: served model id, the env var
# prefix that overrides its settings, its default URL (each model has its own port),
# default top_k, and whether the chat template has a thinking switch (sent as
# chat_template_kwargs.enable_thinking; off unless <ENV_PREFIX>_ENABLE_THINKING=1, like
# Qwen). To add a model: one entry here and one line in scripts/run_models.sh.
VLLM_SERVERS: dict[str, dict[str, Any]] = {
    "gemma4-31b-server": {
        "model": os.environ.get("GEMMA_SERVER_MODEL", "google/gemma-4-31B-it"),
        "env_prefix": "GEMMA",
        "default_base": _vllm_url(8124),
        "top_k": 64,          # Google's recommended sampling for Gemma 4 (top_p 0.95)
        "thinking_switch": True,
    },
    # Small models (2026-11-22), same switches as their larger versions.
    "qwen3.5-9b-server": {
        "model": os.environ.get("QWEN9_SERVER_MODEL", "Qwen/Qwen3.5-9B"),
        "env_prefix": "QWEN9",
        "default_base": _vllm_url(8126),
        "top_k": 20,          # as Qwen 3.8 27B. Thinks by default, so the switch is always sent.
        "thinking_switch": True,
    },
    "gemma4-12b-server": {
        "model": os.environ.get("GEMMA12_SERVER_MODEL", "google/gemma-4-12B-it"),
        "env_prefix": "GEMMA12",
        "default_base": _vllm_url(8127),
        "top_k": 64,
        "thinking_switch": True,
    },
    # Nemotron Nano 12B v2 VL has no enable_thinking: thinking is switched by "/think" or
    # "/no_think" in the system prompt (ChatClient.system_flag), and the thinking comes
    # back inside the answer text, which the client cuts off.
    "nemotron-nano-12b-vl-server": {
        "model": os.environ.get(
            "NEMOTRON12_SERVER_MODEL", "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16"
        ),
        "env_prefix": "NEMOTRON12",
        "default_base": _vllm_url(8128),
        "top_k": None,
        "thinking_system_flag": True,
    },
    # NVIDIA Nemotron 3 Nano Omni (text + image + video). Thinking is ON by default in its
    # template, so the switch is always sent. It also takes a thinking budget in tokens
    # (NEMOTRON_REASONING_BUDGET): the model reasons up to that many tokens, the nearest
    # thing to "low" effort an open model here has. Unset or 0 = no budget (full thinking).
    "nemotron3-omni-server": {
        "model": os.environ.get(
            "NEMOTRON_SERVER_MODEL", "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
        ),
        "env_prefix": "NEMOTRON",
        "default_base": _vllm_url(8125),
        "top_k": None,        # the model card sets no top_k for thinking mode
        "thinking_switch": True,
        "thinking_budget": True,
    },
    # GLM-4.6V (106B, FP8 weights, two GPUs) and GLM-4.6V-Flash (9B), added 2026-11-23.
    # The template only has thinking on / off (enable_thinking). For "low" thinking the
    # server cuts the thinking at GLM_REASONING_BUDGET (+ grace) tokens, the same server
    # option as Nemotron 3; the template ignores the reasoning_budget hint.
    # top_k left unset like Nemotron (the model card's leaderboard setting is top_k 2,
    # top_p 0.6, repetition_penalty 1.1; set GLM_TOP_K / GLM_TOP_P to try it).
    "glm4.6v-server": {
        "model": os.environ.get("GLM_SERVER_MODEL", "zai-org/GLM-4.6V-FP8"),
        "env_prefix": "GLM",
        "default_base": _vllm_url(8129),
        "top_k": None,
        "thinking_switch": True,
        "thinking_budget": True,
    },
    "glm4.6v-flash-server": {
        "model": os.environ.get("GLM9_SERVER_MODEL", "zai-org/GLM-4.6V-Flash"),
        "env_prefix": "GLM9",
        "default_base": _vllm_url(8130),
        "top_k": None,
        "thinking_switch": True,
        "thinking_budget": True,
    },
    # Inkling 2 Mini (thinkingmachines, port 8131; needs a vLLM nightly build).
    # Thinking is an effort level, not on/off: chat_template_kwargs.reasoning_effort
    # (none / minimal / low / medium / high / xhigh). INKLING_ENABLE_THINKING=1 sends
    # INKLING_REASONING_EFFORT (default low); thinking off sends "none" (the card: even the
    # lowest level does not switch reasoning off completely). Added 2026-11-26.
    "inkling2-mini-server": {
        "model": os.environ.get("INKLING_SERVER_MODEL", "thinkingmachines/Inkling-2-Mini"),
        "env_prefix": "INKLING",
        "default_base": _vllm_url(8131),
        "top_k": None,
        "thinking_switch": True,
        "thinking_effort": True,
    },
    # MedGemma 2 26B MoE (google/medgemma-2-26B-A4B-it, port 8132).
    # Built on Gemma 4: same sampling and enable_thinking switch as Gemma. Added 2026-12-08.
    "medgemma2-26b-server": {
        "model": os.environ.get("MEDGEMMA2_SERVER_MODEL", "google/medgemma-2-26B-A4B-it"),
        "env_prefix": "MEDGEMMA2",
        "default_base": _vllm_url(8132),
        "top_k": 64,
        "thinking_switch": True,
    },
}
SERVER_PRESETS = frozenset({"qwen3.8-server"}) | frozenset(VLLM_SERVERS)

# Preset key -> served model id passed to ChatClient.
LLM_PRESETS: dict[str, str] = {
    "qwen3.8-server": QWEN38_SERVER_MODEL,
    **{name: spec["model"] for name, spec in VLLM_SERVERS.items()},
}

LLM_PRESET_HELP = (
    "Open model on its vLLM server: qwen3.8-server (Qwen3.8 27B, port 8123), "
    "gemma4-31b-server (8124), nemotron3-omni-server (8125), qwen3.5-9b-server (8126), "
    "gemma4-12b-server (8127), nemotron-nano-12b-vl-server (8128), glm4.6v-server (8129), "
    "glm4.6v-flash-server (8130), inkling2-mini-server (8131), medgemma2-26b-server (8132). "
    "Thinking and limits come from <PREFIX>_ENABLE_THINKING, _REASONING_BUDGET, "
    "_MAX_TOKENS, _TIMEOUT (see scripts/run_models.sh)."
)


def resolve_llm_model(llm_preset: str | None, model: str | None) -> tuple[str, str | None]:
    """Return (model_id, preset_key). --model overrides the preset model id."""
    if model:
        return model, llm_preset
    if llm_preset:
        if llm_preset not in LLM_PRESETS:
            raise ValueError(f"Unknown --llm preset: {llm_preset!r}")
        return LLM_PRESETS[llm_preset], llm_preset
    raise ValueError("Give --llm <preset> or --model <served model id>.")


def is_hosted_vllm_preset(preset: str | None) -> bool:
    return preset in SERVER_PRESETS


def hosted_vllm_model(preset: str | None) -> str:
    """Served model id of a hosted vLLM preset (also the vision model for --vlm openai)."""
    if preset in VLLM_SERVERS:
        return VLLM_SERVERS[preset]["model"]
    return QWEN38_SERVER_MODEL


def hosted_vllm_preset_for_model(model: str) -> str | None:
    """Preset for a served model id, so a judge or reader given the id finds its server."""
    for name, spec in VLLM_SERVERS.items():
        if model == spec["model"]:
            return name
    if model == QWEN38_SERVER_MODEL or model.startswith("Qwen/Qwen3.8"):
        return "qwen3.8-server"
    return None


def _vllm_server_options(preset: str) -> dict[str, Any]:
    spec = VLLM_SERVERS[preset]
    env = spec["env_prefix"]

    def get(name: str, default: str) -> str:
        return (os.environ.get(f"{env}_{name}") or "").strip() or default

    extra_body: dict[str, Any] = {}
    top_k = get("TOP_K", "" if spec["top_k"] is None else str(spec["top_k"]))
    if top_k:
        extra_body["top_k"] = int(top_k)
    if spec.get("thinking_switch"):
        thinking = get("ENABLE_THINKING", "0") in {"1", "true", "True"}
        extra_body["chat_template_kwargs"] = {"enable_thinking": thinking}
        budget = int(get("REASONING_BUDGET", "0")) if spec.get("thinking_budget") else 0
        if thinking and budget > 0:
            # The template tells the model its budget; the server stops the thinking at
            # budget + grace tokens (the model card's pattern: 16384 + 1024).
            extra_body["chat_template_kwargs"]["reasoning_budget"] = budget
            extra_body["thinking_token_budget"] = budget + int(get("REASONING_GRACE", "128"))
        if spec.get("thinking_effort"):
            # enable_thinking stays in the kwargs (the template ignores it) so the run label
            # and the router still see whether thinking is on.
            effort = get("REASONING_EFFORT", "low") if thinking else "none"
            extra_body["chat_template_kwargs"]["reasoning_effort"] = effort
    flag_option: dict[str, Any] = {}
    if spec.get("thinking_system_flag"):
        on = get("ENABLE_THINKING", "0") in {"1", "true", "True"}
        flag_option["system_flag"] = "/think" if on else "/no_think"
    return {
        **flag_option,
        "base_url": get("API_BASE", spec["default_base"]),
        # The server is started without --api-key, so any value is accepted.
        "api_key": get("API_KEY", "EMPTY"),
        "timeout": int(get("TIMEOUT", "600")),
        "max_tokens": int(get("MAX_TOKENS", "4096")),
        "top_p": float(get("TOP_P", "0.95")),
        "extra_body": extra_body,
    }


def chat_client_options(preset: str | None) -> dict[str, Any]:
    """ChatClient kwargs for a preset (server URL, limits, thinking switch)."""
    if not is_hosted_vllm_preset(preset):
        return {}
    if preset in VLLM_SERVERS:
        return _vllm_server_options(preset)
    enable_thinking = os.environ.get("QWEN_ENABLE_THINKING", "0").strip() in {"1", "true", "True"}
    extra_body: dict[str, Any] = {
        "top_k": int(os.environ.get("QWEN_TOP_K", "20")),
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    base_url = (os.environ.get("QWEN_API_BASE") or "").strip() or QWEN38_SERVER_BASE
    # The local vLLM server is started without --api-key, so it accepts any value;
    # default to "EMPTY" instead of failing. A server that does enforce a key answers
    # 401, which stops the run as a fatal error. Set QWEN_API_KEY for such a server.
    api_key = (os.environ.get("QWEN_API_KEY") or "").strip() or "EMPTY"
    return {
        "base_url": base_url,
        "api_key": api_key,
        "timeout": int(os.environ.get("QWEN_TIMEOUT", "600")),
        "max_tokens": int(os.environ.get("QWEN_MAX_TOKENS", "4096")),
        "top_p": float(os.environ.get("QWEN_TOP_P", "0.95")),
        "extra_body": extra_body,
    }
