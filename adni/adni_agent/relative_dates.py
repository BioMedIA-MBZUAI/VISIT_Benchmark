"""Offsets from the index visit, for the dates a tool would otherwise show.

The case file, gold and trace_detail keep every absolute date. When a tool
formats its output, each absolute date or calendar year becomes an offset
from the index visit, computed as days_before_index is (index date minus the
other date), so the agent never sees a calendar date:

- MRI acquisition_date -> acquisition_days_before_index (days; 0 on the day);
  morphometry_date is dropped, as every volume already has days_before_index
  from that date;
- medication start_date / end_date -> started_years_before_index /
  ended_years_before_index, in years for every record: a full
  date -> whole months before the index (rounded down; 0 under a month)
  divided by 12, one decimal, rounded half up; a month and year -> the same,
  counted from the 15th of that month; a year alone -> index year minus the
  recorded year, a whole number, as for onset years;
- health-problem onset_year -> onset_years_before_index (index year minus
  onset year; None when no onset is recorded).

The 15th is the middle of what a month and year allow, so such a date is
neither pushed earlier nor later than it can be. A year alone is compared
by calendar year only, the same way for medications and onsets.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any


_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_MONTH_YEAR = re.compile(r"(\d{1,2})[/-](\d{4})")
_YEAR = re.compile(r"\d{4}")


def parse_day(value: Any) -> date | None:
    """An ISO calendar day (YYYY-MM-DD), or None."""

    if not isinstance(value, str) or not _ISO.fullmatch(value.strip()):
        return None

    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


DAY = "day"
MONTH = "month"
YEAR = "year"


def partial_date(value: Any) -> tuple[str, date] | None:
    """(precision, reference day) of a full or partial date, or None.

    Takes the forms the case builder writes for medication dates: YYYY-MM-DD
    (the day itself), MM/YYYY or MM-YYYY (the 15th of the month) and YYYY
    (1 January; only its year is used).
    """

    exact = parse_day(value)

    if exact is not None:
        return DAY, exact

    if not isinstance(value, str):
        return None

    text = value.strip()
    month_year = _MONTH_YEAR.fullmatch(text)

    try:
        if month_year:
            return MONTH, date(int(month_year.group(2)), int(month_year.group(1)), 15)

        if _YEAR.fullmatch(text):
            return YEAR, date(int(text), 1, 1)
    except ValueError:
        return None

    return None


def months_as_years(months: int | None) -> float | None:
    """Whole months as years with one decimal, rounded half up (57 -> 4.8)."""

    if months is None:
        return None

    return float((Decimal(months) / Decimal(12)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def medication_offset(index: date | None, value: Any, verb: str) -> tuple[str, int | float | None]:
    """The one agent-visible field for a medication start or end date, in
    years for every record, so one list has one unit:
    <verb>_years_before_index is index year minus the year for a year alone
    (a whole number), and otherwise the whole months before the index (as
    whole_months_before counts them, from the 15th for a month and year)
    divided by 12, with one decimal, rounded half up. None when the date or
    the index is unknown."""

    parsed = partial_date(value)
    name = f"{verb}_years_before_index"

    if parsed is not None and parsed[0] == YEAR:
        return name, years_before(index, parsed[1].year)

    return name, months_as_years(whole_months_before(index, parsed[1] if parsed else None))


def days_before(index: date | None, day: date | None) -> int | None:
    if index is None or day is None:
        return None

    return (index - day).days


def whole_months_before(index: date | None, day: date | None) -> int | None:
    """Calendar months from day to index, rounded down."""

    if index is None or day is None:
        return None

    months = (index.year - day.year) * 12 + (index.month - day.month)

    if index.day < day.day:
        months -= 1

    return months


def years_before(index: date | None, year: Any) -> int | None:
    if index is None or isinstance(year, bool) or not isinstance(year, int):
        return None

    return index.year - year


def _replace(entry: dict[str, Any], replacements: dict[str, tuple[str, Any]]) -> dict[str, Any]:
    """The entry with each old key replaced in place by (new key, value)."""

    result: dict[str, Any] = {}

    for key, value in entry.items():
        if key in replacements:
            new_key, new_value = replacements[key]

            if new_key is not None:
                result[new_key] = new_value
        else:
            result[key] = value

    return result


def relative_mri_view(view: dict[str, Any], index: date | None) -> dict[str, Any]:
    """An MRI-features view with its scan dates as offsets from the index."""

    return _replace(
        view,
        {
            "acquisition_date": (
                "acquisition_days_before_index",
                days_before(index, parse_day(view.get("acquisition_date"))),
            ),
            "morphometry_date": (None, None),
        },
    )


def relative_clinical_view(view: dict[str, Any], index: date | None) -> dict[str, Any]:
    """A clinical-history view with onset years and medication dates as
    offsets from the index."""

    result = dict(view)

    if isinstance(view.get("health_problems"), list):
        result["health_problems"] = [
            _replace(
                entry,
                {
                    "onset_year": (
                        "onset_years_before_index",
                        years_before(index, entry.get("onset_year")),
                    )
                },
            )
            if isinstance(entry, dict)
            else entry
            for entry in view["health_problems"]
        ]

    if isinstance(view.get("medication_records"), list):
        result["medication_records"] = [
            _replace(
                record,
                {
                    "start_date": medication_offset(index, record.get("start_date"), "started"),
                    "end_date": medication_offset(index, record.get("end_date"), "ended"),
                },
            )
            if isinstance(record, dict)
            else record
            for record in view["medication_records"]
        ]

    return result
