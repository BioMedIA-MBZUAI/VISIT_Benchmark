"""Section 3: the specialist models alone (no agent), from case and gold
files only. The same numbers for every run folder with the same view
settings; computed once per distinct setting."""

from __future__ import annotations

from typing import Any

from scripts.evaluation.blocks import mci_conversion, progression_block, scored_block
from scripts.evaluation.case_view import (
    dx_history_of,
    l2c_available,
    l2c_most_likely,
    mask_of,
    mri_label,
    variant_of,
)
from scripts.evaluation.inputs import GROUPS, Context
from adni_agent.mri_model import mri_model_available
from adni_agent.progression_model import FORECAST_MONTHS


BUNDLE_NOTE = (
    "The released L2C-FNN models were trained on ADNI, including these participants: "
    "the tool's accuracy here is optimistic."
)
L2C_INPUTS = {
    "a_gold_state": {"oracle": True, "label": "oracle: the gold current diagnosis (the agent never gets this input)"},
}


def setting_key(settings: dict[str, Any]) -> str:
    mask = mask_of(settings)
    return (
        f"mask={mask.preset}, mask_cognitive_drugs=off, "
        f"dx_history={dx_history_of(settings)}"
    )


def _state(value: Any) -> str | None:
    return value if value in GROUPS else None


def case_records(context: Context, settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per case: gold and the tools' answers under the settings."""

    variant = variant_of(settings)
    records = {}

    for case_id, case in sorted(context.cases.items()):
        gold = context.gold(case_id)
        progression = gold.gold_progression if gold else None
        gold_state = _state(gold.gold_cognitive_state) if gold else None
        record: dict[str, Any] = {
            "case_id": case_id,
            "group": context.group(case_id),
            "gold_state": gold_state,
            "dx_24": _state(progression.dx_at_24m) if progression else None,
            "dx_36": _state(progression.dx_at_36m) if progression else None,
            "converted": progression.converted_24m if progression else None,
            "mri_available": mri_model_available(case.tool_data.mri_model),
            "mri_3": mri_label(case),
            "l2c_available": l2c_available(case),
        }

        for month in FORECAST_MONTHS:
            record[f"l2c_a_{month}"] = l2c_most_likely(case, gold_state, month, variant)

        records[case_id] = record

    return records


def mri_section(context: Context, records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The MRI model alone (three classes) against the gold diagnosis."""

    rows = list(records.values())
    available = [r for r in rows if r["mri_available"]]
    return {
        "cases": len(rows),
        "available": len(available),
        "unavailable": sum(context.cases[r["case_id"]].tool_data.mri_model.get("available") is False for r in rows),
        "not_built": sum(context.cases[r["case_id"]].tool_data.mri_model == {} for r in rows),
        "nc_mci_de": scored_block(context.bootstrap, available, "gold_state", "mri_3", by_group=True),
    }


def l2c_section(context: Context, settings: dict[str, Any], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(records.values())
    available = [r for r in rows if r["l2c_available"]]
    rule = context.config["scoring"]["mci_conversion"]
    bundles = sorted({g.progression_model_bundle_id for g in context.golds.values() if g.progression_model_bundle_id})
    out: dict[str, Any] = {
        "bundle_ids": bundles,
        "note": BUNDLE_NOTE,
        "dx_history": dx_history_of(settings),
        "input_variant": variant_of(settings),
        "most_likely": context.config["scoring"]["l2c_most_likely"],
        "available": len(available),
        "unavailable": len(rows) - len(available),
        "inputs": {},
    }

    for name, meta in L2C_INPUTS.items():
        letter = name[0]
        out["inputs"][name] = {
            **meta,
            "no_input": sum(r["gold_state"] is None for r in available),
            **{
                f"{month}m": progression_block(context.bootstrap, available, month, f"l2c_{letter}_{month}")
                for month in FORECAST_MONTHS
            },
            "mci_conversion_24m": mci_conversion(context.bootstrap, available, f"l2c_{letter}_24", rule),
        }

    return out


def tool_accuracy(context: Context, settings_list: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict]]:
    """The section, and the case records per setting key (for section 4)."""

    by_key: dict[str, dict[str, Any]] = {}

    for settings in settings_list:
        by_key.setdefault(setting_key(settings), settings)

    records = {key: case_records(context, settings) for key, settings in by_key.items()}
    first = next(iter(records.values())) if records else {}
    section = {
        "mri_model": mri_section(context, first),
        "by_setting": {
            key: {
                "l2c_fnn": l2c_section(context, settings, records[key]),
            }
            for key, settings in by_key.items()
        },
    }
    return section, records
