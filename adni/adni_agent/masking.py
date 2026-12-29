"""Feature masks for ablations: what the tools leave out of a case.

A mask changes only the tool view of a case (``CaseSession.get_tool_context``).
The case file, the gold file and the patient's information stay as they are.
Masked fields are removed outright, with no placeholder, and the stored
availability is updated so ``check_data_availability`` matches what is left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from adni_agent.prior_visits import has_prior_visit_values
from adni_agent.schemas import ToolAccessibleData


MASK_PRESETS = ("none", "no_criteria")

# Measure-name prefixes each preset removes from get_cognitive_assessments
# and get_prior_visits. A prefix matches the name itself or "<prefix>_...",
# so MMSE items or single CDR boxes would go too if a case ever had them.
# The diagnostic criteria tests ADNI uses: MMSE, CDR and Logical Memory.
CRITERIA_PREFIXES = ("mmse", "cdr", "logical_memory")

PRESET_PREFIXES: dict[str, tuple[str, ...]] = {
    "none": (),
    "no_criteria": CRITERIA_PREFIXES,
}

# Keys of a stored prior-visit record that are not measures.
PRIOR_RECORD_CONTEXT = frozenset(
    {"visit", "months_before_index", "days_before_index", "provenance", "source"}
)


@dataclass(frozen=True)
class MaskSettings:
    preset: str = "none"

    def __post_init__(self) -> None:
        if self.preset not in MASK_PRESETS:
            raise ValueError(
                f"Unknown mask {self.preset!r}; expected one of "
                f"{', '.join(MASK_PRESETS)}."
            )

    @property
    def is_default(self) -> bool:
        return self.preset == "none"

    @property
    def file_label(self) -> str:
        """The settings as a file-name part: mask_none, mask_no_criteria."""

        return f"mask_{self.preset}"

    def as_record(self) -> dict[str, str]:
        """The settings as written to a run JSON or an audit report.

        mask_cognitive_drugs is always "off": the record keeps the field the
        paper's runs have, which the scorer and the L2C-FNN variant read.
        """

        return {
            "mask": self.preset,
            "mask_cognitive_drugs": "off",
        }


DEFAULT_MASK = MaskSettings()


def mask_settings(preset: str = "none") -> MaskSettings:
    """Build settings from the command-line value."""

    return MaskSettings(preset=preset)


def measure_is_masked(name: str, preset: str) -> bool:
    """Whether a cognitive measure is removed under a preset."""

    return any(
        name == prefix or name.startswith(f"{prefix}_")
        for prefix in PRESET_PREFIXES[preset]
    )


def _non_measure_keys() -> frozenset[str]:
    # Imported here: the tools module imports the session, which imports this.
    from adni_agent.tools.extraction import CONTEXT_FIELDS, TRACE_ONLY_FIELDS

    return CONTEXT_FIELDS | TRACE_ONLY_FIELDS | {"qc", "days_before_index"}


def index_measures(block: dict[str, Any]) -> list[str]:
    """Measure names in a stored index-view block."""

    skip = _non_measure_keys()
    return [key for key in block if key not in skip]


def _keep_keyed(value: Any, keep: set[str]) -> Any:
    """Keep only the entries of a per-measure dictionary that survive."""

    if not isinstance(value, dict):
        return value

    return {key: item for key, item in value.items() if key in keep}


def _mask_index_cognitive(block: dict[str, Any], preset: str) -> dict[str, Any]:
    measures = index_measures(block)
    kept = {name for name in measures if not measure_is_masked(name, preset)}

    if not kept:
        return {}

    masked = {
        key: value
        for key, value in block.items()
        if key not in measures or key in kept
    }

    for per_measure in ("days_before_index", "provenance", "source_values", "measurement_metadata"):
        if per_measure in masked:
            masked[per_measure] = _keep_keyed(masked[per_measure], kept)

    # Keyed by source table (mmse, cdr, faq, neurobat, ...): a table goes when
    # its own name is masked, so nothing hints at what was removed.
    if isinstance(masked.get("index_row_offsets"), dict):
        masked["index_row_offsets"] = {
            table: offset
            for table, offset in masked["index_row_offsets"].items()
            if not measure_is_masked(table, preset)
        }

    return masked


def _mask_prior_cognitive(
    records: list[dict[str, Any]],
    preset: str,
) -> list[dict[str, Any]]:
    masked_records = []

    for record in records:
        measures = [key for key in record if key not in PRIOR_RECORD_CONTEXT]
        kept = {name for name in measures if not measure_is_masked(name, preset)}

        if not kept:
            continue

        masked = {
            key: value
            for key, value in record.items()
            if key not in measures or key in kept
        }

        if "provenance" in masked:
            masked["provenance"] = _keep_keyed(masked["provenance"], kept)

        masked_records.append(masked)

    return masked_records


def apply_mask(tool_data: ToolAccessibleData, mask: MaskSettings) -> ToolAccessibleData:
    """Return the tool view of a case with the mask's fields removed."""

    if mask.is_default:
        return tool_data

    data = tool_data.model_copy(deep=True)
    availability = dict(data.data_availability)

    if mask.preset != "none":
        data.cognitive_assessments = _mask_index_cognitive(
            data.cognitive_assessments, mask.preset
        )
        availability["cognitive_assessments"] = bool(
            availability.get("cognitive_assessments")
            and index_measures(data.cognitive_assessments)
        )

        longitudinal = dict(data.longitudinal_data)
        prior = _mask_prior_cognitive(
            longitudinal.get("cognitive") or [], mask.preset
        )

        if prior:
            longitudinal["cognitive"] = prior
        else:
            longitudinal.pop("cognitive", None)

        data.longitudinal_data = longitudinal
        availability["longitudinal_data"] = bool(
            availability.get("longitudinal_data")
            and has_prior_visit_values(longitudinal)
        )

    data.data_availability = availability
    return data
