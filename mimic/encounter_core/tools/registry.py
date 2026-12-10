"""Tool schemas and dispatch for physician agents."""

from __future__ import annotations

import json
from typing import Any, Callable, Literal

from encounter_core.datasets import STUDY_SPECS
from encounter_core.tools.context import ToolContext
from encounter_core.tools.imaging import (
    order_cxr,
    order_ecg,
    order_echo,
    read_cxr,
    read_ecg,
    read_echo,
)
from encounter_core.tools.mimic_tools import (
    access_history,
    get_medications,
    get_procedures,
    get_vitals,
    get_visit_context,
    request_labs,
)
from encounter_core.tools.mimic_tools import LAB_ORDER_ITEMS
from encounter_core.tools.patient_tools import ask_patient
from encounter_core.tools.submit_tools import submit_diagnosis

EvalMode = Literal["diagnosis"]
ToolFn = Callable[..., dict[str, Any]]

CHART_TOOLS: dict[str, ToolFn] = {
    "ask_patient": ask_patient,
    "get_visit_context": get_visit_context,
    "access_history": access_history,
    "get_procedures": get_procedures,
    "get_medications": get_medications,
    "get_vitals": get_vitals,
    "request_labs": request_labs,
}

IMAGING_TOOLS: dict[str, dict[str, ToolFn]] = {
    "echo": {"order_echo": order_echo, "read_echo": read_echo},
    "cxr": {"order_cxr": order_cxr, "read_cxr": read_cxr},
    "ecg": {"order_ecg": order_ecg, "read_ecg": read_ecg},
}

# All imaging tools combined — used when routing is LLM-based
ALL_IMAGING_TOOLS: dict[str, ToolFn] = {
    **IMAGING_TOOLS["echo"],
    **IMAGING_TOOLS["cxr"],
    **IMAGING_TOOLS["ecg"],
}

DIAGNOSIS_SUBMIT_TOOLS: dict[str, ToolFn] = {
    "submit_diagnosis": submit_diagnosis,
}

TOOL_REGISTRY: dict[str, ToolFn] = {
    **CHART_TOOLS,
    **IMAGING_TOOLS["echo"],
    **IMAGING_TOOLS["cxr"],
    **IMAGING_TOOLS["ecg"],
    **DIAGNOSIS_SUBMIT_TOOLS,
}

TOOL_NAMES = list(TOOL_REGISTRY.keys())

ONCE_PER_ENCOUNTER_TOOLS: frozenset[str] = frozenset(
    {
        "get_visit_context",
        "access_history",
        "get_procedures",
        "get_medications",
        # Imaging order/read tools — each study can only be ordered and read once
        "order_echo",
        "read_echo",
        "order_cxr",
        "read_cxr",
        "order_ecg",
        "read_ecg",
        "get_vitals",
        "request_labs",
    }
)

_SCHEMA_CHART: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ask_patient",
            "description": "Ask the patient a history question. Patient only knows their private script.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question in plain language."},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_visit_context",
            "description": "Index admission metadata (type, location, timing). No diagnoses.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "access_history",
            "description": "Prior hospital diagnoses from admissions before the index visit.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_procedures",
            "description": "Prior hospital procedures from admissions before the index visit.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_medications",
            "description": "Medications documented before the index admission.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_vitals",
            "description": "Outpatient vitals (OMR) recorded before the index admission.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_labs",
            "description": (
                "Laboratory results from this visit, drawn before the imaging study "
                "(within 24 hours of arrival). Request one or more tests from the menu; "
                "tests not drawn in that time return 'not resulted'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tests": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(LAB_ORDER_ITEMS)},
                        "description": "Tests to request: " + "; ".join(
                            f"{k} = {v}" for k, v in LAB_ORDER_ITEMS.items()),
                    },
                },
                "required": ["tests"],
            },
        },
    },
]

_SCHEMA_IMAGING: dict[str, list[dict[str, Any]]] = {
    "echo": [
        {
            "type": "function",
            "function": {
                "name": "order_echo",
                "description": "Order an echocardiogram. Required before read_echo.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_echo",
                "description": (
                    "View the echocardiogram clip. Returns VLM interpretation when configured; "
                    "never returns the written echo report."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ],
    "cxr": [
        {
            "type": "function",
            "function": {
                "name": "order_cxr",
                "description": "Order a chest radiograph. Required before read_cxr.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_cxr",
                "description": (
                    "View the chest radiograph images. Returns a visual interpretation "
                    "(generic VLM or MAIRA-2 findings) when configured; never returns "
                    "the radiology report impression."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ],
    "ecg": [
        {
            "type": "function",
            "function": {
                "name": "order_ecg",
                "description": "Order an electrocardiogram. Required before read_ecg.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_ecg",
                "description": (
                    "Review the 12-lead ECG waveform. Returns structured measurements "
                    "(heart rate, PR, QRS, QTc Bazett, QRS axis) plus ECGFounder top-5 "
                    "condition probabilities. Does not return the machine cart statement."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ],
}

_SCHEMA_DIAGNOSIS_SUBMIT: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "submit_diagnosis",
            "description": (
                "Submit your final clinical finding in clinical language and end "
                "the encounter. Do not use multiple-choice letters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "finding": {
                        "type": "string",
                        "description": (
                            "One or two sentences: your conclusion "
                            "(presence/absence, severity, or key imaging/ECG finding)."
                        ),
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Optional brief supporting rationale.",
                    },
                },
                "required": ["finding"],
            },
        },
    },
]


def get_tool_registry(
    eval_mode: EvalMode = "diagnosis",
    *,
    modality: str = "echo",
    all_imaging_tools: bool = False,
) -> dict[str, ToolFn]:
    if all_imaging_tools:
        imaging = ALL_IMAGING_TOOLS
    else:
        imaging = IMAGING_TOOLS.get(modality) or IMAGING_TOOLS["echo"]
    return {**CHART_TOOLS, **imaging, **DIAGNOSIS_SUBMIT_TOOLS}


def _base_schemas(
    eval_mode: EvalMode,
    *,
    modality: str,
    all_imaging_tools: bool = False,
) -> list[dict[str, Any]]:
    if all_imaging_tools:
        imaging_schemas = (
            list(_SCHEMA_IMAGING["echo"])
            + list(_SCHEMA_IMAGING["cxr"])
            + list(_SCHEMA_IMAGING["ecg"])
        )
    else:
        imaging_schemas = list(_SCHEMA_IMAGING.get(modality) or _SCHEMA_IMAGING["echo"])
    common = [s for s in _SCHEMA_CHART if s["function"]["name"] in CHART_TOOLS] + imaging_schemas
    return common + _SCHEMA_DIAGNOSIS_SUBMIT


def get_tool_schemas(
    eval_mode: EvalMode = "diagnosis",
    ctx: ToolContext | None = None,
) -> list[dict[str, Any]]:
    modality = ctx.modality if ctx is not None else "echo"
    all_imaging = bool(ctx.all_imaging_tools) if ctx is not None else False
    schemas = _base_schemas(eval_mode, modality=modality, all_imaging_tools=all_imaging)

    if ctx is None:
        return schemas

    already_called = set(ctx.state.tool_cache.keys())
    return [s for s in schemas if s["function"]["name"] not in already_called]


def _normalize_tool_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Unwrap common malformed tool-call payloads from some LLM backends."""
    args = dict(arguments or {})
    nested = args.get("arguments")
    if isinstance(nested, dict) and nested:
        args = {**args, **nested}
        args.pop("arguments", None)

    if name == "submit_diagnosis":
        for key in ("finding", "rationale"):
            val = args.get(key)
            if isinstance(val, dict):
                args[key] = json.dumps(val, ensure_ascii=False)
            elif val is not None and not isinstance(val, str):
                args[key] = str(val)

    return args


def execute_tool(
    ctx: ToolContext,
    name: str,
    arguments: dict[str, Any] | None = None,
    eval_mode: EvalMode | None = None,
) -> dict[str, Any]:
    mode: EvalMode = eval_mode or ctx.eval_mode  # type: ignore[assignment]
    registry = get_tool_registry(
        mode,
        modality=ctx.modality,
        all_imaging_tools=ctx.all_imaging_tools,
    )
    if name not in registry:
        allowed = ", ".join(sorted(registry.keys()))
        # Return error instead of raising - let model recover
        return {
            "content": (
                f"Tool '{name}' is not available. "
                f"Available tools: {allowed}. "
                "Please use one of the available tools."
            ),
            "status": "tool_not_available",
        }
    args = _normalize_tool_arguments(name, arguments or {})

    if name in ONCE_PER_ENCOUNTER_TOOLS and name in ctx.state.tool_cache:
        cached = dict(ctx.state.tool_cache[name])
        cached["content"] = (
            "(Already retrieved earlier in this encounter — same result as before. "
            "Do not call this tool again; use the prior result in the conversation.)\n"
            + str(cached.get("content", ""))
        )
        cached["status"] = "already_called"
        return cached

    try:
        result = registry[name](ctx, **args)
    except TypeError as exc:
        result = {
            "content": (
                f"Tool {name!r} was called with invalid arguments: {args}. "
                f"Please retry with the required parameters. ({exc})"
            ),
            "status": "error",
        }

    ctx.log_tool(name, args, result)

    # Cache results for once-per-encounter tools (including "not_available" to prevent re-ordering)
    if name in ONCE_PER_ENCOUNTER_TOOLS and result.get("status") not in ("error", "not_ordered"):
        ctx.state.tool_cache[name] = result

    return result


def study_tool_names(modality: str) -> tuple[str, str]:
    spec = STUDY_SPECS.get(modality) or STUDY_SPECS["echo"]
    return spec["order_tool"], spec["read_tool"]
