"""Sampling settings of both agents.

One defaults table (SAMPLING_DEFAULTS) serves the physician and the patient.
Each value can be set per agent in config/run_settings.json ("sampling":
{"physician": {...}, "patient": {...}}), which holds the paper's settings.
Precedence: settings file > SAMPLING_DEFAULTS.

top_p and top_k may be null (JSON null in the file): the field is then not
sent at all. temperature is always sent.
"""

from __future__ import annotations

import math
from typing import Any

from adni_agent.run_metadata import RunStartError


SAMPLING_FIELDS = ("temperature", "top_p", "top_k")
SAMPLING_AGENTS = ("physician", "patient")

# The one defaults table: Qwen's recommended sampling.
SAMPLING_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
}

# Fields that may be null, which sends nothing for them.
NULLABLE_FIELDS = ("top_p", "top_k")
SETTINGS_KEY = "sampling"
SOURCES = ("default", "settings")


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def sampling_problem(field: str, value: Any) -> str | None:
    """Why a value cannot be used for a field; None when it can."""

    if value is None:
        if field in NULLABLE_FIELDS:
            return None

        return "temperature cannot be null; give a number of at least 0"

    if field == "temperature":
        if not _is_number(value) or value < 0:
            return f"temperature must be a number of at least 0, not {value!r}"
    elif field == "top_p":
        if not _is_number(value) or not 0 < value <= 1:
            return f"top_p must be above 0 and at most 1 (or null), not {value!r}"
    elif field == "top_k":
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return f"top_k must be a positive integer (or null), not {value!r}"
    else:
        return f"unknown sampling field {field!r}"

    return None


def validate_sampling(values: dict[str, Any]) -> None:
    """Raise ValueError unless values holds a usable value for every field."""

    for field in SAMPLING_FIELDS:
        if field not in values:
            raise ValueError(f"sampling value {field} is missing")

        problem = sampling_problem(field, values[field])

        if problem is not None:
            raise ValueError(problem)


def sent_fields(values: dict[str, Any]) -> dict[str, Any]:
    """The fields actually put in a request: every value that is not null."""

    return {
        field: values[field]
        for field in SAMPLING_FIELDS
        if values.get(field) is not None
    }


# Resolution


def _settings_block(settings_file: dict[str, Any] | None) -> dict[str, Any]:
    block = (settings_file or {}).get(SETTINGS_KEY)

    if block is None:
        return {}

    if not isinstance(block, dict):
        raise RunStartError(f'"{SETTINGS_KEY}" in the run settings must be an object.')

    unknown = sorted(set(block) - set(SAMPLING_AGENTS))

    if unknown:
        raise RunStartError(
            f'"{SETTINGS_KEY}" in the run settings names unknown agents: {", ".join(unknown)}; '
            f"expected {' and '.join(SAMPLING_AGENTS)}."
        )

    for agent, values in block.items():
        if not isinstance(values, dict):
            raise RunStartError(f'"{SETTINGS_KEY}.{agent}" in the run settings must be an object.')

        unknown = sorted(set(values) - set(SAMPLING_FIELDS))

        if unknown:
            raise RunStartError(
                f'"{SETTINGS_KEY}.{agent}" in the run settings has unknown fields: '
                f"{', '.join(unknown)}; expected {', '.join(SAMPLING_FIELDS)}."
            )

    return block


def resolve_sampling(
    settings_file: dict[str, Any] | None,
    agents: tuple[str, ...] = SAMPLING_AGENTS,
) -> dict[str, dict[str, Any]]:
    """The sampling values of each agent and where each came from.

    Returns {agent: {"temperature", "top_p", "top_k", "source": {field:
    "default" | "settings"}}}; a null value is not sent. This is the
    record written to the run JSON. Raises RunStartError for an invalid value.
    """

    block = _settings_block(settings_file)
    resolved: dict[str, dict[str, Any]] = {}

    for agent in agents:
        from_file = block.get(agent, {})
        values: dict[str, Any] = {}
        sources: dict[str, str] = {}

        for field in SAMPLING_FIELDS:
            if field in from_file:
                value, source, where = from_file[field], "settings", f'"{SETTINGS_KEY}.{agent}.{field}" in the run settings'
            else:
                value, source, where = SAMPLING_DEFAULTS[field], "default", "the code default"

            problem = sampling_problem(field, value)

            if problem is not None:
                raise RunStartError(f"{where}: {problem}.")

            values[field] = value
            sources[field] = source

        resolved[agent] = {**values, "source": sources}

    return resolved


def sampling_values(record: dict[str, Any]) -> dict[str, Any]:
    """The three values of one agent's record, without the sources."""

    return {field: record[field] for field in SAMPLING_FIELDS}


def sampling_text(record: dict[str, Any]) -> str:
    """One agent's values and sources on one line, for the console."""

    return ", ".join(
        f"{field} {'not sent' if record[field] is None else record[field]} ({record['source'][field]})"
        for field in SAMPLING_FIELDS
    )
