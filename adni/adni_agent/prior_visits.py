"""What get_prior_visits returns, built from stored prior-visit records.

Each map below takes the agent-visible measure name to the key used in the
stored records. The names are those of the index-view tools
(adni_agent/agent_view.py), with a csf_, amyloid_ or tau_ prefix for biomarkers. Only these measures are exposed; diagnoses are never among
them. The tool shows one entry per earlier time point
(build_prior_visit_entries); the aligned series (build_prior_visit_series)
are the same information, one array per measure.
"""

from typing import Any


COGNITIVE_SERIES = {
    "mmse": "mmse",
    "moca": "moca",
    "cdr_global": "cdr_global",
    "cdr_sum_of_boxes": "cdr_sum_of_boxes",
    "adas_cog_13": "adas_total_13",
    "faq_total": "faq_total",
    "ravlt_immediate": "ravlt_immediate",
    "ravlt_delayed_recall": "ravlt_delayed_recall",
}

MRI_SERIES = {
    "hippocampal_volume_mm3": "hippocampal_volume_mm3",
    "lateral_ventricle_volume_mm3": "ventricular_volume_mm3",
    "entorhinal_volume_mm3": "entorhinal_volume_mm3",
    "fusiform_volume_mm3": "fusiform_volume_mm3",
    "middle_temporal_volume_mm3": "middle_temporal_volume_mm3",
    "whole_brain_volume_mm3": "whole_brain_volume_mm3",
    "intracranial_volume_mm3": "intracranial_volume_mm3",
}

BIOMARKER_SERIES = {
    "csf_abeta42": ("csf", "abeta42"),
    "csf_abeta40": ("csf", "abeta40"),
    "csf_abeta42_abeta40_ratio": ("csf", "abeta42_abeta40_ratio"),
    "csf_total_tau": ("csf", "total_tau"),
    "csf_ptau181": ("csf", "phosphorylated_tau"),
    "amyloid_centiloid": ("amyloid_pet", "centiloid"),
    "tau_meta_temporal_suvr": ("tau_pet", "meta_temporal_suvr"),
}


def _by_recency(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order records oldest first, so a closer record wins within a month."""

    return sorted(
        records,
        key=lambda record: record.get("days_before_index", 0),
        reverse=True,
    )


def build_prior_visit_series(
    longitudinal: dict[str, Any],
) -> dict[str, Any]:
    """Align each measure to one months_before_index axis, oldest first.

    A measure with no value at any time point is omitted. Where two records
    of one measure fall in the same month, the one closer to the index wins.
    """

    points: dict[int, dict[str, dict[str, Any]]] = {}

    def collect(
        group: str,
        records: list[dict[str, Any]],
        keys_for: Any,
    ) -> None:
        for record in _by_recency(records):
            month = record.get("months_before_index")

            if month is None:
                continue

            for series_name, key in keys_for(record):
                value = record.get(key)

                if value is not None:
                    points.setdefault(month, {}).setdefault(group, {})[
                        series_name
                    ] = value

    collect(
        "cognitive",
        longitudinal.get("cognitive") or [],
        lambda _: COGNITIVE_SERIES.items(),
    )
    collect(
        "mri",
        longitudinal.get("mri") or [],
        lambda _: MRI_SERIES.items(),
    )
    collect(
        "biomarkers",
        longitudinal.get("biomarkers") or [],
        lambda record: (
            (series_name, key)
            for series_name, (source, key) in BIOMARKER_SERIES.items()
            if record.get("source") == source
        ),
    )

    months = sorted(points, reverse=True)
    series: dict[str, Any] = {"months_before_index": months}

    for group, names in (
        ("cognitive", COGNITIVE_SERIES),
        ("mri", MRI_SERIES),
        ("biomarkers", BIOMARKER_SERIES),
    ):
        group_series = {
            name: [
                points[month].get(group, {}).get(name)
                for month in months
            ]
            for name in names
        }
        series[group] = {
            name: values
            for name, values in group_series.items()
            if any(value is not None for value in values)
        }

    return series


SERIES_GROUPS = ("cognitive", "mri", "biomarkers")


def series_to_entries(series: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per time point of aligned series, in the series' order.

    Each entry has months_before_index first, then the measures with a value
    at that time point, in series order (cognitive, MRI, biomarkers). A
    missing value is left out, never written as null; an entry with no
    measure is not written.
    """

    entries = []

    for position, month in enumerate(series["months_before_index"]):
        entry: dict[str, Any] = {"months_before_index": month}

        for group in SERIES_GROUPS:
            for name, values in series[group].items():
                if values[position] is not None:
                    entry[name] = values[position]

        if len(entry) > 1:
            entries.append(entry)

    return entries


def build_prior_visit_entries(
    longitudinal: dict[str, Any],
) -> list[dict[str, Any]]:
    """The get_prior_visits list: one entry per earlier time point, oldest
    first, holding only the measures collected then."""

    return series_to_entries(build_prior_visit_series(longitudinal))


def has_prior_visit_values(longitudinal: dict[str, Any]) -> bool:
    """Return whether any exposed measure has a prior-visit value."""

    series = build_prior_visit_series(longitudinal)
    return any(
        series[group]
        for group in SERIES_GROUPS
    )
