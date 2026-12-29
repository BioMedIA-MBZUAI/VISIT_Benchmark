"""Everything the physician and patient models could see for one case.

Built with no model: the physician's system prompt, task message and tool
definitions, the result of every tool that takes no arguments, and the
patient's system prompt. The real agent classes do the rendering, so the text
is exactly what an episode sends. ``ask_patient`` and ``submit_report`` take
arguments from the model and are not called. ``predict_progression`` is
called once per possible current state, under "predict_progression:<state>".
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from adni_agent.agents.patient import DEFAULT_PATIENT_PROMPT_VERSION, PatientAgent
from adni_agent.agents.physician import (
    DEFAULT_PHYSICIAN_PROMPT_VERSION,
    PHYSICIAN_TASK,
    PhysicianAgent,
)
from adni_agent.masking import DEFAULT_MASK, MaskSettings
from adni_agent.mri_model import DEFAULT_MRI_MODEL
from adni_agent.progression_model import (
    CALLS as PROGRESSION_CALLS,
    DEFAULT_PROGRESSION_MODEL,
    TOOL_NAME as PROGRESSION_TOOL_NAME,
)
from adni_agent.schemas import AgentCase
from adni_agent.session import CaseSession
from adni_agent.tools.definitions import ASK_PATIENT_DEFINITION
from adni_agent.tools.registry import ToolRegistry


# Tools whose arguments come from the model; the exposure does not call them.
ARGUMENT_TOOLS = frozenset({"ask_patient", "submit_report"})
# Tools called once per allowed argument value.
ENUM_ARGUMENT_TOOLS = {PROGRESSION_TOOL_NAME: ("current_state", PROGRESSION_CALLS)}


def enum_result_key(tool: str, value: str) -> str:
    return f"{tool}:{value}"

# Text that is the same for every case, as opposed to tool results and the
# patient prompt, which depend on the case.
STATIC_SOURCES = ("physician_system_prompt", "physician_task", "tool_definitions")


def build_exposure(
    case: AgentCase,
    physician_prompt: str = DEFAULT_PHYSICIAN_PROMPT_VERSION,
    patient_prompt: str = DEFAULT_PATIENT_PROMPT_VERSION,
    mask: MaskSettings = DEFAULT_MASK,
    mri_model: str = DEFAULT_MRI_MODEL,
    progression_model: str = DEFAULT_PROGRESSION_MODEL,
) -> dict[str, Any]:
    """Return {"static": {...}, "case": {...}} for one case.

    ``static`` holds the physician prompt, task and tool definitions;
    ``case`` holds each no-argument tool's result and the patient prompt.
    """

    session = CaseSession(_case=case.model_copy(deep=True), mask=mask)
    registry = ToolRegistry(
        session,
        mri_model=mri_model,
        progression_model=progression_model,
    )
    # The backends are never called: only the rendered messages are read.
    physician = PhysicianAgent(
        backend=None,
        model="",
        tool_registry=registry,
        task=PHYSICIAN_TASK,
        prompt_version=physician_prompt,
    )
    patient = PatientAgent.from_session(
        session=session,
        backend=None,
        model="",
        prompt_version=patient_prompt,
    )
    tool_definitions = [
        *registry.get_tool_definitions(),
        ASK_PATIENT_DEFINITION,
    ]
    tool_results: dict[str, Any] = {}

    for name in registry.names:
        if name in ARGUMENT_TOOLS:
            continue

        if name in ENUM_ARGUMENT_TOOLS:
            argument, values = ENUM_ARGUMENT_TOOLS[name]

            for value in values:
                tool_results[enum_result_key(name, value)] = registry.execute(name, {argument: value})
                session.pop_trace_detail()

            continue

        tool_results[name] = registry.execute(name)
        # Source detail goes to the run trace, never to the model.
        session.pop_trace_detail()

    messages = physician.messages
    return {
        "static": {
            "physician_system_prompt": messages[0]["content"],
            "physician_task": messages[1]["content"],
            "tool_definitions": tool_definitions,
        },
        "case": {
            "tools": tool_results,
            "patient_system_prompt": patient.system_prompt,
        },
    }


def exposure_hash(exposure: dict[str, Any]) -> str:
    """SHA-256 of the exposure as canonical JSON."""

    return hashlib.sha256(
        json.dumps(exposure, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def exposure_texts(exposure: dict[str, Any]) -> list[tuple[str, str, Any]]:
    """Flatten an exposure into (source, path, item) leaves to scan.

    Prompts and the task are one leaf each. Tool definitions and results are
    walked to every key and scalar value; a key's path ends in "#key".
    """

    from adni_agent.leakage_checks import iter_leaves

    leaves: list[tuple[str, str, Any]] = []
    static = exposure["static"]
    case = exposure["case"]

    leaves.append(("physician_system_prompt", "", static["physician_system_prompt"]))
    leaves.append(("physician_task", "", static["physician_task"]))

    for definition in static["tool_definitions"]:
        name = definition["function"]["name"]

        for path, kind, item in iter_leaves(definition):
            leaves.append(
                (f"tool_definition:{name}", path + ("#key" if kind == "key" else ""), item)
            )

    for name, result in case["tools"].items():
        for path, kind, item in iter_leaves(result):
            leaves.append(
                (f"tool:{name}", path + ("#key" if kind == "key" else ""), item)
            )

    leaves.append(("patient_system_prompt", "", case["patient_system_prompt"]))
    return leaves
