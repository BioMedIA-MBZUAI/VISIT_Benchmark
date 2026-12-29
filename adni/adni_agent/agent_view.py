"""What the physician sees of a tool result: rounding, names and text.

Rounding: the numbers a data tool shows the physician, per config/agent_rounding.json.

Applied once, in ToolRegistry.execute, to the data of a tool result: after
the tool has trimmed its view, before the physician or the exposure
sees it. The case file and trace_detail keep the raw values.

A value's name is its own key, or the enclosing key for a key named "value"
(the index views' {"value", "days_before_index"}) and for the states under
"probabilities" (predict_progression). An int stays an int; a float stays a
float, except at 0 decimals, where it becomes an int. Booleans and
text are left alone.

A numeric value whose name has no entry is returned unchanged;
unconfigured_names reports it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "agent_rounding.json"

# Keys whose numeric children are named after them.
VALUE_KEYS = frozenset({"value"})
GROUP_KEYS = frozenset({"probabilities"})


@lru_cache(maxsize=1)
def rounding_config() -> dict[str, dict[str, int]]:
    """tool name -> {value name -> decimals}."""

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config = {tool: names for tool, names in raw.items() if isinstance(names, dict)}

    for tool, names in config.items():
        for name, decimals in names.items():
            if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
                raise ValueError(
                    f"{CONFIG_PATH.name}: {tool}.{name} must be a whole number of decimals, "
                    f"not {decimals!r}."
                )

    return config


def rounded_tools() -> frozenset[str]:
    return frozenset(rounding_config())


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _name(key: str | None, parent: str | None) -> str | None:
    if key in VALUE_KEYS or parent in GROUP_KEYS:
        return parent

    return key


def _walk(value: Any, key: str | None, parent: str | None, visit) -> Any:
    if isinstance(value, dict):
        return {child: _walk(item, child, key, visit) for child, item in value.items()}

    if isinstance(value, list):
        return [_walk(item, key, parent, visit) for item in value]

    if is_number(value):
        return visit(_name(key, parent), value)

    return value


def round_number(value: int | float, decimals: int) -> int | float:
    """round() for a float; an int is returned as it is. At 0 decimals a
    float becomes an int (1500000.0 is shown as 1500000), rounded as round()
    rounds (half to even), so only the type changes."""

    if isinstance(value, int):
        return value

    if decimals == 0:
        return int(round(value))

    return round(value, decimals)


def round_data(tool_name: str, data: Any) -> Any:
    """A rounded copy of one tool's data; numbers without an entry unchanged."""

    names = rounding_config().get(tool_name)

    if names is None:
        return data

    def visit(name: str | None, value: int | float) -> int | float:
        decimals = names.get(name) if name is not None else None
        return value if decimals is None else round_number(value, decimals)

    return _walk(data, None, None, visit)


def round_result(tool_name: str, result: Any) -> Any:
    """A tool result with its data rounded; any other field unchanged."""

    if tool_name not in rounded_tools() or not isinstance(result, dict) or "data" not in result:
        return result

    return {
        key: round_data(tool_name, item) if key == "data" else item
        for key, item in result.items()
    }


def unconfigured_names(tool_name: str, data: Any) -> set[str]:
    """Names of numeric values in one tool's data that have no entry.

    Empty for a tool that is not rounded at all (check_data_availability,
    ask_patient, submit_report).
    """

    names = rounding_config().get(tool_name)

    if names is None:
        return set()

    missing: set[str] = set()

    def visit(name: str | None, value: int | float) -> int | float:
        if name not in names:
            missing.add(str(name))

        return value

    _walk(data, None, None, visit)
    return missing


# --- Names the agent sees --------------------------------------------------------
# The names the agent sees for measures whose stored name differs.
#
# Case files, trace_detail, masks, the L2C-FNN input builder and the MRI model
# keep the stored names; only the tool views use the shown names, so a measure
# has one name in every tool (index views and get_prior_visits, where
# biomarkers add a csf_, amyloid_ or tau_ prefix).
#
# - adas_total is the ADAS-Cog 11-item total (ADAS.TOTSCORE), adas_total_13 the
#   13-item total (TOTAL13);
# - copy_score is the clock copy (NEUROBAT.COPYSCOR, next to CLOCKSCOR);
# - the ventricle volumes are the lateral ventricles only (UCSFFSX7 ST37SV, left,
#   and ST96SV, right);
# - phosphorylated_tau is p-tau181 (UPENNBIOMK12_2020.PTAU).


STORED_TO_SHOWN = {
    "adas_total": "adas_cog_11",
    "adas_total_13": "adas_cog_13",
    "copy_score": "clock_copy_score",
    "left_lateral_ventricular_volume_mm3": "left_lateral_ventricle_volume_mm3",
    "right_lateral_ventricular_volume_mm3": "right_lateral_ventricle_volume_mm3",
    "ventricular_volume_mm3": "lateral_ventricle_volume_mm3",
    "phosphorylated_tau": "ptau181",
}


def shown_name(stored: str) -> str:
    return STORED_TO_SHOWN.get(stored, stored)


# --- Tool result text ------------------------------------------------------------
# The text of a tool result as the physician receives it.
#
# Every result is sent as JSON with sorted keys, except the entries of
# get_prior_visits' data.visits: each keeps its own key order
# (months_before_index first, then the measures in series order). For any
# other result the text equals json.dumps(result, sort_keys=True).


ORDERED_ENTRIES_TOOL = "get_prior_visits"


def _sorted(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted(value[key]) for key in sorted(value)}

    if isinstance(value, list):
        return [_sorted(item) for item in value]

    return value


def _ordered_entry(entry: Any) -> Any:
    if isinstance(entry, dict):
        return {key: _sorted(item) for key, item in entry.items()}

    return _sorted(entry)


def has_ordered_entries(result: Any) -> bool:
    """Whether a result is a get_prior_visits result with a visits list."""

    if not isinstance(result, dict) or result.get("tool_name") != ORDERED_ENTRIES_TOOL:
        return False

    data = result.get("data")
    return isinstance(data, dict) and isinstance(data.get("visits"), list)


def tool_result_text(result: Any) -> str:
    """JSON text of one tool result, as PhysicianAgent.add_tool_result sends it."""

    if not has_ordered_entries(result):
        return json.dumps(result, sort_keys=True)

    data = result["data"]
    shaped = _sorted(result)
    shaped["data"]["visits"] = [_ordered_entry(entry) for entry in data["visits"]]
    return json.dumps(shaped)
