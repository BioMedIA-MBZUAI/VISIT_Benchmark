"""What the tools give for a case under a run's settings, from the case
file only (never gold): data availability, the MRI model's label and the
L2C-FNN forecast for a given current state."""

from __future__ import annotations

from typing import Any

from adni_agent.masking import MaskSettings, mask_settings
from adni_agent.mri_model import DEFAULT_MRI_MODEL, mri_model_available
from adni_agent.progression_model import (
    CALLS,
    CURRENT_ONLY,
    DEFAULT_PROGRESSION_MODEL,
    input_variant,
    progression_model_available,
    tool_output,
)
from adni_agent.schemas import AgentCase
from adni_agent.session import CaseSession
from adni_agent.tools.registry import ToolRegistry


def mask_of(settings: dict[str, Any]) -> MaskSettings:
    return mask_settings(settings.get("mask") or "none")


def dx_history_of(settings: dict[str, Any]) -> str:
    """The recorded L2C-FNN history setting: current_only, the only one
    (traces from before the field existed record none)."""

    history = settings.get("progression_dx_history") or CURRENT_ONLY

    if history != CURRENT_ONLY:
        raise ValueError(f"A run records progression_dx_history {history!r}; only {CURRENT_ONLY} exists.")

    return history


def variant_of(settings: dict[str, Any]) -> str:
    return input_variant(mask_of(settings).as_record())


def availability(case: AgentCase, settings: dict[str, Any]) -> dict[str, bool]:
    """check_data_availability for the case under the run's settings."""

    registry = ToolRegistry(
        CaseSession(_case=case, mask=mask_of(settings)),
        mri_model=settings.get("mri_model") or DEFAULT_MRI_MODEL,
        progression_model=settings.get("progression_model") or DEFAULT_PROGRESSION_MODEL,
    )
    data = registry.execute("check_data_availability").get("data") or {}
    return {name: value == "yes" for name, value in data.items()}


def mri_label(case: AgentCase) -> str | None:
    """The model's class (CN, MCI or Dementia), or None when no result."""

    block = case.tool_data.mri_model

    if not mri_model_available(block):
        return None

    return block.get("label_nc_mci_de")


def l2c_available(case: AgentCase) -> bool:
    return progression_model_available(case.tool_data.progression_model)


def l2c_most_likely(
    case: AgentCase,
    state: Any,
    month: int,
    variant: str,
    mode: str = "shown",
) -> str | None:
    """The forecast's most likely state for a call, or None (no result, or
    a state the tool does not take). "shown": from the probabilities as
    predict_progression shows them (the scorer's rule); "stored": the stored
    most_likely, only for the shown-versus-stored count."""

    block = case.tool_data.progression_model

    if state not in CALLS or not progression_model_available(block):
        return None

    if mode == "stored":
        return block["results"][CURRENT_ONLY][variant][state][f"month_{month}"]["most_likely"]

    return tool_output(block, variant, state)[f"month_{month}"]["most_likely"]
