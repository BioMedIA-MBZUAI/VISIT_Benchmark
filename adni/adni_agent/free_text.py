"""Calendar dates, years and study names in health-problem text.

Applied to each health-problem description in the agent view only; the case
file and trace_detail keep the text as recorded. Rules, in the order applied:

1. "ADNI" and its phase names (ADNI1, ADNI 2, ADNIGO, ADNI-GO, ...) become
   "the study".
2. Full dates (YYYY-MM-DD; M/D/YYYY, or D/M/YYYY when the first number is
   above 12, with / - or .; "15 March 2005", "March 15, 2005") and months
   (MM/YYYY, MM-YYYY, YYYY-MM, "March 2005", "Mar. 2005") become
   "N months before this visit", or "N years before this visit" from 24
   months on. Months are whole calendar months, rounded down, from the date,
   or from the 15th for a month (as adni_agent/relative_dates.py counts medication
   dates; the index day if the 15th is later); years are those months // 12.
   A month is after the index only if its first day is.
3. Year ranges ("1998-2001", "1998 to 2001") become "from A to B years
   before this visit", decades ("the 1990s") "the decade from A to B years
   before this visit".
4. A year is a 4-digit number from 1900 to 2039 that is not part of a longer
   number, a decimal or a thousands figure, not after "$", and not followed
   by a unit or dose (mg, mcg, ug, IU, units, ml, %, g, kg, mmol, mEq, cc). Years after
   the index year, and dates after the index date, become "(date removed)".
   - With no structured onset and exactly one year in the text, standing as
     its own word (no other date, range or decade), the year moves to
     onset_years_before_index
     (index year minus the year), and is removed from the text with a
     joining word right before it ("since", "in", "from", "circa", "around",
     "about", "approximately", "approx.", "ca.", "c.").
   - Otherwise each year becomes "N years before this visit".
5. "in" or "on" right before a replaced date or year is dropped.

Every replacement is counted (TextStats), for counts-only reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from adni_agent.relative_dates import whole_months_before


YEARS = range(1900, 2040)
REMOVED = "(date removed)"

MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
            ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
            ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"), ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_MONTH = r"(?P<month_name>" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"

UNIT = r"\s*(?:mg|mcg|µg|ug|iu|units?|u|ml|%|g|kg|mmol|meq|cc)\b"
_YEAR = r"(?:19\d{2}|20[0-3]\d)"
# Not part of a longer number, a decimal or thousands ("1.2009", "1,998"),
# not a price ("$2000") and not a dose ("2000 mg").
_NOT_IN_NUMBER_BEFORE = r"(?<!\d)(?<!\d[.,])(?<!\$)"
_NOT_IN_NUMBER_AFTER = r"(?!\d)(?![.,]\d)"
_FREE_YEAR = rf"{_NOT_IN_NUMBER_BEFORE}(?P<year>{_YEAR}){_NOT_IN_NUMBER_AFTER}(?!{UNIT})"

ADNI = re.compile(r"\bADNI(?:[\s-]?(?:GO|[1-4]))?\b", re.IGNORECASE)

FULL_DATES = (
    ("iso", re.compile(rf"(?<!\d)(?P<y>{_YEAR})-(?P<m>\d{{1,2}})-(?P<d>\d{{1,2}})(?!\d)")),
    ("numeric", re.compile(rf"(?<![\d/.-])(?P<a>\d{{1,2}})[/.-](?P<b>\d{{1,2}})[/.-](?P<y>{_YEAR})(?![\d/.-])")),
    ("day_month_name", re.compile(rf"(?<!\d)(?P<d>\d{{1,2}})\s+{_MONTH},?\s+(?P<y>{_YEAR})(?!\d)", re.IGNORECASE)),
    ("month_name_day", re.compile(rf"\b{_MONTH}\s+(?P<d>\d{{1,2}}),?\s+(?P<y>{_YEAR})(?!\d)", re.IGNORECASE)),
)
MONTH_DATES = (
    ("month_year", re.compile(rf"(?<![\d/.-])(?P<m>\d{{1,2}})[/-](?P<y>{_YEAR})(?![\d/-])")),
    ("year_month", re.compile(rf"(?<![\d/.-])(?P<y>{_YEAR})-(?P<m>\d{{1,2}})(?![\d-])")),
    ("month_name_year", re.compile(rf"\b{_MONTH},?\s+(?P<y>{_YEAR})(?!\d)", re.IGNORECASE)),
)
RANGE = re.compile(
    rf"{_NOT_IN_NUMBER_BEFORE}(?P<y1>{_YEAR})\s*(?:-|–|to)\s*(?P<y2>{_YEAR}){_NOT_IN_NUMBER_AFTER}(?!{UNIT})",
    re.IGNORECASE,
)
DECADE = re.compile(rf"(?:\bthe\s+)?{_NOT_IN_NUMBER_BEFORE}(?P<y>(?:19|20)\d0)'?s\b", re.IGNORECASE)
FREE_YEAR = re.compile(_FREE_YEAR, re.IGNORECASE)
JOINING = r"(?:since|in|from|circa|around|about|approximately|approx\.|ca\.|c\.)"
MOVED_YEAR = re.compile(rf"(?:\b{JOINING}\s+)?{_FREE_YEAR}", re.IGNORECASE)
# A year that stands as its own word (start, space or "(" before it; space,
# punctuation or the end after it) can move to the onset; "post-2001" cannot.
STANDALONE_YEAR = re.compile(rf"(?:^|(?<=[\s(])){_FREE_YEAR}(?=$|[\s,;:.)])", re.IGNORECASE)


@dataclass
class TextStats:
    """Counts of what one rewrite changed."""

    years_moved_to_onset: int = 0
    years_replaced: int = 0
    dates_replaced: int = 0
    future_removed: int = 0
    adni_replaced: int = 0

    def add(self, other: "TextStats") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class Rewritten:
    text: str
    onset_years_before_index: int | None
    stats: TextStats = field(default_factory=TextStats)


def _plural(number: int, unit: str) -> str:
    return f"{number} {unit}{'' if number == 1 else 's'} before this visit"


def _offset_text(index: date, day: date) -> str:
    months = whole_months_before(index, day)
    return _plural(months, "month") if months < 24 else _plural(months // 12, "year")


MONTH_KINDS = frozenset(kind for kind, _ in MONTH_DATES)


def _day(match: re.Match, kind: str) -> date | None:
    groups = match.groupdict()

    try:
        year = int(groups["y"])

        if kind == "numeric":
            first, second = int(groups["a"]), int(groups["b"])
            month, day = (second, first) if first > 12 else (first, second)
            return date(year, month, day)

        month = MONTHS[groups["month_name"].lower()] if groups.get("month_name") else int(groups["m"])
        day = int(groups["d"]) if groups.get("d") else 15
        return date(year, month, day)
    except (ValueError, KeyError, TypeError):
        return None


def _tidy(text: str) -> str:
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,;:.)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = re.sub(r"[,;:]\s*([,;:]|$)", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ,;:-")


# "in" or "on" right before a replaced date reads wrongly ("in 12 years
# before this visit"); it is dropped. "since" and other words stay.
_PREPOSITION = re.compile(
    r"\b(?:in|on)\s+(?=\d+ (?:months?|years?) before this visit|from \d+ to \d+ years before this visit)",
    re.IGNORECASE,
)


def _without_preposition(text: str) -> str:
    return _PREPOSITION.sub("", text)


def rewrite_health_text(text: str, index: date | None, has_onset: bool) -> Rewritten:
    """The agent-visible description, the onset moved from it (or None), and counts."""

    stats = TextStats()

    if not isinstance(text, str) or index is None:
        return Rewritten(text, None, stats)

    def adni(_: re.Match) -> str:
        stats.adni_replaced += 1
        return "the study"

    text = ADNI.sub(adni, text)

    def dated(kind: str):
        def replace(match: re.Match) -> str:
            day = _day(match, kind)

            if day is None:
                return match.group(0)

            # A month is after the index only if its first day is; within the
            # index month it counts from the index day (0 months).
            earliest = day.replace(day=1) if kind in MONTH_KINDS else day

            if earliest > index:
                stats.future_removed += 1
                return REMOVED

            stats.dates_replaced += 1
            return _offset_text(index, min(day, index))

        return replace

    for kind, pattern in (*FULL_DATES, *MONTH_DATES):
        text = pattern.sub(dated(kind), text)

    def year_span(first: int, last: int, prefix: str = "") -> str:
        if first > index.year:
            stats.future_removed += 1
            return REMOVED

        stats.years_replaced += 1
        return f"{prefix}from {index.year - first} to {index.year - min(last, index.year)} years before this visit"

    text = RANGE.sub(lambda m: year_span(int(m["y1"]), int(m["y2"])), text)
    text = DECADE.sub(lambda m: year_span(int(m["y"]), int(m["y"]) + 9, "the decade "), text)

    years = [int(match["year"]) for match in FREE_YEAR.finditer(text)]
    onset = None
    other_dates = stats.dates_replaced or stats.years_replaced or stats.future_removed

    standalone = len(STANDALONE_YEAR.findall(text)) == 1

    if not has_onset and len(years) == 1 and standalone and not other_dates and years[0] <= index.year:
        onset = index.year - years[0]
        stats.years_moved_to_onset += 1
        text = _tidy(MOVED_YEAR.sub("", text, count=1))
        return Rewritten(text, onset, stats)

    def year(match: re.Match) -> str:
        value = int(match["year"])

        if value > index.year:
            stats.future_removed += 1
            return REMOVED

        stats.years_replaced += 1
        return _plural(index.year - value, "year")

    text = FREE_YEAR.sub(year, text)
    return Rewritten(_without_preposition(text), onset, stats)


def calendar_years_in_text(text: str) -> list[int]:
    """The 4-digit numbers in a text that count as calendar years (rule 4),
    including years after the index; doses and longer numbers excluded."""

    if not isinstance(text, str):
        return []

    return [int(match["year"]) for match in FREE_YEAR.finditer(text)]


def four_digit_numbers(text: str) -> dict[str, int]:
    """Kinds of the 4-digit numbers in a text, for report-only counts:
    "year" (rule 4), "dose or unit" (followed by a unit), "other"."""

    kinds = {"year": 0, "dose or unit": 0, "other": 0}

    if not isinstance(text, str):
        return kinds

    for match in re.finditer(r"(?<![\d.,])\d{4}(?![\d.,])", text):
        start, end = match.span()

        if re.match(UNIT, text[end:], re.IGNORECASE):
            kinds["dose or unit"] += 1
        elif FREE_YEAR.match(text, start) and FREE_YEAR.match(text, start).end() == end:
            kinds["year"] += 1
        else:
            kinds["other"] += 1

    return kinds
