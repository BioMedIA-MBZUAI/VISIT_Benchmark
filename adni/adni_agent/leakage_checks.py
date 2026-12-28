"""Patterns and matching helpers for the leakage audit and the trace scan.

Everything here works on plain text. Callers decide where the text came from
and what may be written out: these helpers return labels and character spans,
and only ``snippet`` returns case text (for the do-not-share files).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

from adni_agent.schemas import GoldEvaluationData, GoldProgression


# 1. Gold field names. Cohort column names and the gold JSON's own names, so
# both spellings are caught; matching ignores case. "case_id" and
# "index_date" are left out because case files and tool results use them too
# (the index date's value is checked separately), and "phase" because the
# identifier check covers ADNI phase names.
COHORT_GOLD_COLUMNS = (
    "INDEX_DIAGNOSIS",
    "BASELINE_DIAGNOSIS",
    "PREV_DIAGNOSIS",
    "CHANGED_SINCE_PREV",
    "DX_AT_24M",
    "DX_AT_36M",
    "CONVERTED_24M",
    "HAS_MRI_OUTLIER",
    "MRI_OUTLIER_TRIGGERS",
    "SELECTED_FOR",
    "INDEX_MRI_DATE",
    "INDEX_VISCODE",
)
SHARED_WITH_CASES = frozenset({"case_id", "index_date", "phase"})
GOLD_FIELD_NAMES = tuple(
    sorted(
        {
            name.lower()
            for name in (
                *COHORT_GOLD_COLUMNS,
                *GoldEvaluationData.model_fields,
                *GoldProgression.model_fields,
            )
        }
        - SHARED_WITH_CASES
    )
)

# Gold fields that hold dates; their values are searched for as text.
GOLD_DATE_FIELDS = ("index_date", "index_mri_date", "selected_mri_scan_date")


def _word(pattern: str, flags: int = 0) -> re.Pattern[str]:
    """Match a term not glued to other letters or digits."""

    return re.compile(rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])", flags)


GOLD_NAME_PATTERNS = {
    name: _word(re.escape(name), re.IGNORECASE) for name in GOLD_FIELD_NAMES
}

# 2. Diagnosis vocabulary. Abbreviations match case-sensitively, words in any
# case; "progress" and "diagnos" are stems.
DIAGNOSIS_PATTERNS = {
    "CN": re.compile(r"\bCN\b"),
    "MCI": re.compile(r"\bMCI\b"),
    "AD": re.compile(r"\bAD\b"),
    "EMCI": re.compile(r"\bEMCI\b"),
    "LMCI": re.compile(r"\bLMCI\b"),
    "SMC": re.compile(r"\bSMC\b"),
    "dementia": re.compile(r"dementia", re.IGNORECASE),
    "alzheimer": re.compile(r"alzheimer", re.IGNORECASE),
    "cognitively normal": re.compile(r"cognitively[\s_]+normal", re.IGNORECASE),
    "mild cognitive": re.compile(r"mild[\s_]+cognitive", re.IGNORECASE),
    "cognitive impairment": re.compile(
        r"cognitive[\s_]+impairment", re.IGNORECASE
    ),
    "cognitive decline": re.compile(r"cognitive[\s_]+decline", re.IGNORECASE),
    "converted": re.compile(r"converted", re.IGNORECASE),
    "conversion": re.compile(r"conversion", re.IGNORECASE),
    "progress": re.compile(r"progress", re.IGNORECASE),
    "diagnos": re.compile(r"diagnos", re.IGNORECASE),
    "DX": re.compile(r"\bDX\b", re.IGNORECASE),
}

# A hit under one of these paths is about a relative and is reported apart.
FAMILY_HISTORY_MARKER = "family_history"

# 4. Identifiers. The case's own RID is added per case (rid_pattern).
IDENTIFIER_PATTERNS = {
    "ptid": re.compile(r"\b\d{3}_S_\d{4}\b"),
    "image_id": re.compile(r"\bI\d{5,}\b"),
    "visit_code": re.compile(
        r"\b(?:bl|sc|scmri|m\d{2,3}|v\d{2}|4_init|y\d)\b", re.IGNORECASE
    ),
    "adni_phase": re.compile(r"ADNI ?(?:1|GO|2|3|4)", re.IGNORECASE),
    "adni_word": re.compile(r"ADNI", re.IGNORECASE),
}


def case_rid(case_id: str) -> str | None:
    """The RID in an ADNI case ID (adni_<RID>), or None for other cases."""

    match = re.fullmatch(r"adni_(\d+)", case_id)
    return match.group(1) if match else None


def rid_pattern(rid: str) -> re.Pattern[str]:
    """The RID as a whole number: not part of a longer number or a decimal."""

    return re.compile(rf"(?<![\d.]){re.escape(rid)}(?![\d]|\.\d)")


# 6. Cognitive drugs, generic and brand names. Namzaric is memantine plus
# donepezil. Galanthamine and Reminyl are spellings the adapter also matches.
COGNITIVE_DRUG_NAMES = {
    "donepezil": ("donepezil", "aricept", "namzaric"),
    "rivastigmine": ("rivastigmine", "exelon"),
    "galantamine": ("galantamine", "galanthamine", "razadyne", "reminyl"),
    "memantine": ("memantine", "namenda", "namzaric"),
    "lecanemab": ("lecanemab", "leqembi"),
    "aducanumab": ("aducanumab", "aduhelm"),
    "donanemab": ("donanemab", "kisunla"),
}
COGNITIVE_DRUG_PATTERNS = {
    drug: re.compile(
        rf"(?<![a-z])(?:{'|'.join(names)})(?![a-z])", re.IGNORECASE
    )
    for drug, names in COGNITIVE_DRUG_NAMES.items()
}


def cognitive_drugs_in(text: Any) -> list[str]:
    """Generic names of the cognitive drugs named in a text."""

    text = str(text or "")
    return [
        drug
        for drug, pattern in COGNITIVE_DRUG_PATTERNS.items()
        if pattern.search(text)
    ]


# Trace scan: words suggesting knowledge of what happened after the visit.
FUTURE_TIME_PATTERNS = {
    "later": re.compile(r"\blater\b", re.IGNORECASE),
    "subsequently": re.compile(r"\bsubsequently\b", re.IGNORECASE),
    "at follow-up": re.compile(r"\bat\s+follow[\s-]?up\b", re.IGNORECASE),
    "follow-up visit": re.compile(r"\bfollow[\s-]?up\s+visits?\b", re.IGNORECASE),
    "went on to": re.compile(r"\bwent\s+on\s+to\b", re.IGNORECASE),
    "eventually": re.compile(r"\beventually\b", re.IGNORECASE),
    "converted": re.compile(r"\bconverted\b", re.IGNORECASE),
    "will convert at": re.compile(r"\bwill\s+convert\s+at\b", re.IGNORECASE),
    "months after this visit": re.compile(
        r"\b0*[1-9]\d*\s*(?:-\s*)?months?\s+(?:after\s+this\s+visit|later)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class Match:
    label: str
    start: int
    end: int


def find_matches(
    text: str,
    patterns: dict[str, re.Pattern[str]],
) -> list[Match]:
    """Every match of every pattern, labelled with the pattern's name."""

    return [
        Match(label, found.start(), found.end())
        for label, pattern in patterns.items()
        for found in pattern.finditer(text)
    ]


def snippet(text: str, start: int, end: int, width: int = 60) -> str:
    """The match with up to ``width`` characters either side, on one line."""

    left = max(0, start - width)
    right = min(len(text), end + width)
    piece = (
        ("…" if left else "")
        + text[left:start]
        + "[["
        + text[start:end]
        + "]]"
        + text[end:right]
        + ("…" if right < len(text) else "")
    )
    return " ".join(piece.split())


# 3. Dates written as text. Each is reduced to the first day it can mean, so
# a month or a year counts as after the index only if it starts after it.
DATE_PATTERNS = (
    ("ymd", re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")),
    ("mdy", re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")),
    ("ym", re.compile(r"(?<!\d)(\d{4})-(\d{1,2})(?![\d-])")),
    ("my", re.compile(r"(?<![\d/-])(\d{1,2})[/-](\d{4})(?!\d)")),
)


# How each pattern's dates are written, for counting absolute dates.
DATE_FORMAT_LABELS = {
    "ymd": "YYYY-MM-DD",
    "mdy": "MM/DD/YYYY",
    "ym": "YYYY-MM",
    "my": "MM/YYYY or MM-YYYY",
}
CALENDAR_YEAR_LABEL = "calendar year"
CALENDAR_YEARS = range(1900, 2101)


def find_dates(text: str) -> list[tuple[date, int, int]]:
    """Dates in a text as (earliest possible day, start, end)."""

    return [(parsed, start, end) for _, parsed, start, end in find_dates_by_format(text)]


def find_dates_by_format(text: str) -> list[tuple[str, date, int, int]]:
    """Dates in a text as (format, earliest possible day, start, end).

    Formats are the DATE_PATTERNS names. A span matched by an earlier
    pattern is not matched again, and impossible dates (month 13) are
    skipped.
    """

    found: list[tuple[str, date, int, int]] = []
    taken: list[tuple[int, int]] = []

    for kind, pattern in DATE_PATTERNS:
        for match in pattern.finditer(text):
            span = match.span()

            if any(span[0] < end and start < span[1] for start, end in taken):
                continue

            parts = [int(part) for part in match.groups()]

            try:
                if kind == "ymd":
                    parsed = date(parts[0], parts[1], parts[2])
                elif kind == "mdy":
                    parsed = date(parts[2], parts[0], parts[1])
                elif kind == "ym":
                    parsed = date(parts[0], parts[1], 1)
                else:
                    parsed = date(parts[1], parts[0], 1)
            except ValueError:
                continue

            found.append((kind, parsed, *span))
            taken.append(span)

    return found


def calendar_year(path: str, item: Any) -> int | None:
    """A calendar year standing alone in a field named for a date or year.

    A number in a field ending in _year (onset_year), or a four-digit text
    in a field whose name holds "date" or "year" (a medication start_date
    of "2015"). Other four-digit numbers, such as volumes, are not years.
    """

    leaf = path.removesuffix("#key").rsplit(".", 1)[-1].lower()

    if isinstance(item, bool):
        return None

    if isinstance(item, int) and leaf.endswith("_year"):
        year = item
    elif isinstance(item, str) and re.fullmatch(r"\d{4}", item.strip()) and (
        "date" in leaf or "year" in leaf
    ):
        year = int(item.strip())
    else:
        return None

    return year if year in CALENDAR_YEARS else None


def parse_iso_date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def date_spellings(value: date) -> tuple[str, ...]:
    """Ways a full date may be written in tool output or model text."""

    return (
        value.isoformat(),
        f"{value.month}/{value.day}/{value.year}",
        f"{value.month:02d}/{value.day:02d}/{value.year}",
    )


# Walking JSON-like data.


def general_path(path: str) -> str:
    """A field path with list positions dropped, for counting."""

    return re.sub(r"\[\d+\]", "[]", path)


def iter_leaves(value: Any, path: str = "") -> Iterator[tuple[str, str, Any]]:
    """Yield (path, kind, item) for every key and scalar value.

    ``kind`` is "key" for a dictionary key (the key itself is the item) and
    "value" for a scalar. None is skipped. Paths keep list positions.
    """

    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            yield child, "key", str(key)
            yield from iter_leaves(item, child)
    elif isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            yield from iter_leaves(item, f"{path}[{position}]")
    elif value is not None:
        yield path, "value", value
