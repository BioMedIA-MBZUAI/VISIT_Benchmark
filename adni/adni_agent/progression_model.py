"""The Zhang et al. 2025 L2C-FNN progression model: settings and input variants.

The model runs once, offline (``progression_model/run_l2c.py``), for every
case, every possible call and every input variant. The case builder stores
the results and the ``predict_progression`` tool only looks them up. Nothing
here needs PyTorch.

An input variant is the set of model inputs the agent can see in one view.
``input_variant`` maps the view settings of a session to its variant; the
input builder and the tool both use it, so the tool never returns a result
that used data hidden in the current view.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from adni_agent.agent_view import round_number, rounding_config


MODEL_NAME = "Zhang et al. 2025 L2C-FNN model"
TOOL_NAME = "predict_progression"

# --progression-model: off leaves predict_progression out.
PROGRESSION_MODEL_SETTINGS = ("on", "off")
DEFAULT_PROGRESSION_MODEL = "on"

# Earlier rows enter with DX missing, so the only diagnosis the model receives
# is the current state the agent passes. Results are stored under this key, and
# every trace records it as progression_dx_history.
CURRENT_ONLY = "current_only"

# The agent's possible calls; "Uncertain" is not one.
CALLS = ("CN", "MCI", "Dementia")
# The authors' DX coding.
DX_CODES = {"CN": 0, "MCI": 1, "Dementia": 2}
FORECAST_MONTHS = (24, 36)

FULL = "full"
NO_MMSE_CDR = "no_mmse_cdr"
INPUT_VARIANTS = (FULL, NO_MMSE_CDR)

# Every view setting a session has (MaskSettings.as_record()) and, per
# value, the variant it gives. no_criteria removes both MMSE and CDR, the
# only cognitive model inputs. mask_cognitive_drugs is always "off".
_MASK_VARIANTS = {
    "none": FULL,
    "no_criteria": NO_MMSE_CDR,
}
_COGNITIVE_DRUG_VALUES = frozenset({"off"})
VIEW_SETTING_KEYS = frozenset({"mask", "mask_cognitive_drugs"})


def input_variant(view_settings: Mapping[str, str]) -> str:
    """The model-input variant for one agent view.

    ``view_settings`` is the record of every setting that changes what the
    agent sees (``MaskSettings.as_record()``). Any setting or value not
    listed here raises, so a new way of hiding data cannot silently fall
    back to the full inputs.
    """

    keys = set(view_settings)

    if keys != VIEW_SETTING_KEYS:
        unknown = sorted(keys - VIEW_SETTING_KEYS)
        missing = sorted(VIEW_SETTING_KEYS - keys)
        raise ValueError(
            "No L2C-FNN input variant is defined for these view settings "
            f"(unknown: {unknown or 'none'}, missing: {missing or 'none'})."
        )

    mask = view_settings["mask"]
    drugs = view_settings["mask_cognitive_drugs"]

    if mask not in _MASK_VARIANTS:
        raise ValueError(f"No L2C-FNN input variant is defined for mask {mask!r}.")

    if drugs not in _COGNITIVE_DRUG_VALUES:
        raise ValueError(
            f"No L2C-FNN input variant is defined for mask_cognitive_drugs {drugs!r}."
        )

    return _MASK_VARIANTS[mask]


def validate_progression_settings(progression_model: str) -> None:
    if progression_model not in PROGRESSION_MODEL_SETTINGS:
        raise ValueError(
            f"progression_model must be one of {PROGRESSION_MODEL_SETTINGS}, "
            f"not {progression_model!r}."
        )


# --- stored results ------------------------------------------------------------

TOOL_DESCRIPTION = (
    "Returns a longitudinal model's predicted probabilities of each cognitive "
    "state at 24 and 36 months after the current visit, given the "
    "participant's current cognitive state. most_likely is the state with "
    "the highest probability as shown; on a tie, the first of CN, MCI and "
    "Dementia."
)
CURRENT_STATE_DESCRIPTION = "The participant's current cognitive state."

RESULTS_SUBDIRECTORY = "results"
BUNDLE_RECORD_FILE = "progression_model_bundle.json"

# Why a case's result cannot be used; kept in gold only.
UNAVAILABLE_MISSING_RESULT = "missing_result"
UNAVAILABLE_FAILED = "failed"  # stored as failed:<step>
UNAVAILABLE_INCOMPLETE = "incomplete_result"
UNAVAILABLE_REASONS = (UNAVAILABLE_MISSING_RESULT, UNAVAILABLE_FAILED, UNAVAILABLE_INCOMPLETE)
AVAILABLE = "available"


def most_likely(probabilities: Mapping[str, float]) -> str:
    """The state with the highest probability; on a tie, the first of CALLS.

    The stored results use it on the unrounded values; tool_output on the
    values as shown.
    """

    return max(CALLS, key=lambda state: (probabilities[state], -CALLS.index(state)))


def _forecast_complete(forecast: Any) -> bool:
    if not isinstance(forecast, dict):
        return False

    for month in FORECAST_MONTHS:
        entry = forecast.get(f"month_{month}")

        if not isinstance(entry, dict):
            return False

        probabilities = entry.get("probabilities")

        if not isinstance(probabilities, dict) or set(probabilities) != set(CALLS):
            return False

        if not all(isinstance(p, (int, float)) and not isinstance(p, bool) for p in probabilities.values()):
            return False

        if entry.get("most_likely") != most_likely(probabilities):
            return False

    return True


def results_complete(results: Any) -> bool:
    """Every variant and call of the current_only results, with months 24 and 36."""

    return isinstance(results, dict) and all(
        _forecast_complete(((results.get(CURRENT_ONLY) or {}).get(variant) or {}).get(call))
        for variant in INPUT_VARIANTS
        for call in CALLS
    )


def tool_block(results: dict) -> dict:
    """tool_data.progression_model: probabilities and most likely state only."""

    return {
        "available": True,
        "results": {
            CURRENT_ONLY: {
                variant: {
                    call: {
                        f"month_{month}": {
                            "probabilities": {
                                state: float(results[CURRENT_ONLY][variant][call][f"month_{month}"]["probabilities"][state])
                                for state in CALLS
                            },
                            "most_likely": results[CURRENT_ONLY][variant][call][f"month_{month}"]["most_likely"],
                        }
                        for month in FORECAST_MONTHS
                    }
                    for call in CALLS
                }
                for variant in INPUT_VARIANTS
            }
        },
    }


def progression_model_available(block: Any) -> bool:
    return isinstance(block, dict) and block.get("available") is True


def probability_decimals() -> int:
    """Decimals the probabilities are shown with (config/agent_rounding.json)."""

    return rounding_config()[TOOL_NAME]["probabilities"]


def tool_output(block: Any, variant: str, call: str) -> dict:
    """What predict_progression returns: rounded probabilities, the most likely state.

    most_likely is worked out from the probabilities as shown, so a tie the
    rounding makes is settled by the stated rule (the first of CALLS), not by
    the hidden decimals. The stored most_likely (gold) is the unrounded
    one.
    """

    if not progression_model_available(block):
        return {"available": False}

    forecast = block["results"][CURRENT_ONLY][variant][call]
    output: dict = {"model": MODEL_NAME, "current_state": call}
    places = probability_decimals()

    for month in FORECAST_MONTHS:
        entry = forecast[f"month_{month}"]
        shown = {state: round_number(float(entry["probabilities"][state]), places) for state in CALLS}
        output[f"month_{month}"] = {"probabilities": shown, "most_likely": most_likely(shown)}

    return output


def read_result(results_dir: Any, case_id: str) -> dict | None:
    from pathlib import Path
    import json

    path = Path(results_dir) / RESULTS_SUBDIRECTORY / f"{case_id}.json"

    if not path.is_file():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def bundle_record(result: dict) -> dict:
    return {
        "bundle_id": result.get("bundle_id"),
        "bundle_hashes": result.get("bundle_hashes"),
        "vendored_commit": result.get("vendored_commit"),
    }


def attach_progression_model(case: Any, gold: Any, results_dir: Any) -> tuple[str, str | None, dict | None]:
    """Fill case.tool_data.progression_model and the gold fields in place.

    Returns (outcome, stored reason, bundle record or None). The reason and
    the bundle go to gold only. Gold keeps the same probabilities and most
    likely states as the case file (any other value of a result file is not
    copied).
    """

    result = read_result(results_dir, case.case_id)

    if result is None:
        reason = UNAVAILABLE_MISSING_RESULT
    elif result.get("case_id") != case.case_id:
        raise ValueError("A progression-model result file names another case.")
    elif result.get("status") != "ok":
        reason = f"{UNAVAILABLE_FAILED}:{result.get('failed_step') or 'unknown'}"
    elif not results_complete(result.get("results")):
        reason = UNAVAILABLE_INCOMPLETE
    else:
        reason = None

    record = bundle_record(result) if result is not None else None
    gold.progression_model_available = reason is None
    gold.progression_model_unavailable_reason = reason

    if record is not None:
        gold.progression_model_bundle_id = record["bundle_id"]
        gold.progression_model_bundle_hashes = record["bundle_hashes"]
        gold.progression_model_vendored_commit = record["vendored_commit"]

    if reason is not None:
        case.tool_data.progression_model = {"available": False}
        return reason.split(":", 1)[0], reason, record

    gold.progression_model_results = tool_block(result["results"])["results"]
    case.tool_data.progression_model = tool_block(result["results"])
    return AVAILABLE, None, record


def run_bundle_record(case_path: Any) -> dict:
    """bundle_id and hashes for a run JSON, from the build's bundle record.

    The case builder writes <build>/progression_model_bundle.json next to
    <build>/adni_cases/. Both values are None when there is none (a build
    without L2C-FNN results). The gold folder is never read.
    """

    from pathlib import Path
    import json

    path = Path(case_path).resolve().parent.parent / BUNDLE_RECORD_FILE
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return {
        "progression_model_bundle_id": record.get("bundle_id"),
        "progression_model_bundle_hashes": record.get("bundle_hashes"),
    }
